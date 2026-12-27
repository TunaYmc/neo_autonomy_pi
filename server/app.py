"""FastAPI + WebSocket application for Neo Autonomy Web UI."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
import json
import mimetypes
import os
from pathlib import Path
import time
from typing import Any, Deque, Dict, Optional, Set

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse

from engine.commands import Command, CommandAck
from engine.flight_engine import FlightEngine
from engine.settings_schema import SETTINGS_SCHEMA
from engine.state import SCHEMA_VERSION
from server.security import (
    SESSION_COOKIE_NAME,
    SlidingWindowRateLimiter,
    build_security_headers,
    is_allowed_host,
    is_allowed_origin,
    is_same_origin_request,
    verify_token,
)
from server.uploads import resolve_safe_upload_path, save_async_streamed_upload
from server.video import PreviewEncoder

CONTROLLER_DISCONNECT_TIMEOUT_SEC: float = 1.5
MAX_WS_MSG_BYTES: int = 65536
MAX_EVENT_QUEUE_SIZE: int = 128
MAX_VIDEO_CLIENTS: int = 4


class _WSClientSlot:
    """Per-client WS state with bounded event/ack queue and latest-only state."""

    def __init__(self, ws: WebSocket, is_controller: bool) -> None:
        self.ws = ws
        self.is_controller = is_controller
        self.event_queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(
            maxsize=MAX_EVENT_QUEUE_SIZE
        )
        self.overflowed = False
        self.last_rx_ts = time.monotonic()
        self.sent_state_seq = 0
        self.sent_states = 0
        self.dropped_states = 0
        self.last_rtt_ms = 0.0


def create_app(
    engine: FlightEngine,
    *,
    port: int,
    session_token: str,
    web_dir: Optional[Path] = None,
    upload_dir: Optional[Path] = None,
    disconnect_timeout_sec: float = CONTROLLER_DISCONNECT_TIMEOUT_SEC,
    controller_shutdown_grace_sec: float = 2.5,
    on_server_shutdown_requested: Optional[Callable[[], None]] = None,
    allow_lan: bool = False,
) -> FastAPI:
    root_dir = Path(__file__).resolve().parent.parent
    static_root = (web_dir or (root_dir / "web")).resolve()
    uploads_root = (upload_dir or (root_dir / ".web_uploads")).resolve()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        nonlocal ws_loop
        ws_loop = asyncio.get_running_loop()
        preview.start()
        try:
            yield
        finally:
            if shutdown_grace_task is not None and not shutdown_grace_task.done():
                shutdown_grace_task.cancel()
            preview.stop()

    app = FastAPI(
        title="Neo Autonomy Web",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=_lifespan,
    )
    sec_headers = build_security_headers(port, allow_lan=allow_lan)
    preview = PreviewEncoder(
        engine.get_latest_raw_frame,
        target_width=640,
        target_fps=20.0 if allow_lan else 45.0,
        jpeg_quality=65 if allow_lan else 70,
    )

    clients: Set[_WSClientSlot] = set()
    controller_slot: Optional[_WSClientSlot] = None
    had_controller: bool = False
    event_seq: int = 0
    ws_loop: Optional[asyncio.AbstractEventLoop] = None
    disconnect_triggered: bool = False
    shutdown_grace_task: Optional[asyncio.Task[Any]] = None
    shutdown_notified: bool = False

    async def _broadcast_server_shutdown() -> None:
        nonlocal shutdown_notified
        if shutdown_notified:
            return
        shutdown_notified = True
        payload = json.dumps({"type": "server_shutdown"})
        for s in list(clients):
            try:
                await s.ws.send_text(payload)
            except Exception:
                pass

    def _notify_server_shutdown_sync() -> None:
        if ws_loop is not None and ws_loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(_broadcast_server_shutdown(), ws_loop)
            try:
                fut.result(timeout=0.25)
            except Exception:
                pass

    app.state.notify_server_shutdown = _notify_server_shutdown_sync

    def _require_cookie(request: Request) -> None:
        cookie = request.cookies.get(SESSION_COOKIE_NAME)
        if not verify_token(cookie, session_token):
            raise HTTPException(status_code=401, detail="unauthorized")

    def _broadcast_event(kind: str, payload: Dict[str, Any]) -> None:
        nonlocal event_seq
        event_seq += 1
        msg = {
            "t": "event",
            "schema_version": SCHEMA_VERSION,
            "seq": event_seq,
            "kind": kind,
            "d": payload,
        }
        for slot in list(clients):
            try:
                slot.event_queue.put_nowait(msg)
            except asyncio.QueueFull:
                slot.overflowed = True

    def _broadcast_ack(ack: CommandAck) -> None:
        msg = {
            "t": "ack",
            "schema_version": SCHEMA_VERSION,
            "id": ack.cmd_id,
            "ok": ack.ok,
            "reason": ack.reason,
            "d": ack.data,
        }
        for slot in list(clients):
            if slot.is_controller:
                try:
                    slot.event_queue.put_nowait(msg)
                except asyncio.QueueFull:
                    slot.overflowed = True

    def _on_engine_event(kind: str, payload: Dict[str, Any]) -> None:
        if ws_loop is not None and not ws_loop.is_closed():
            ws_loop.call_soon_threadsafe(_broadcast_event, kind, payload)

    def _on_engine_ack(ack: CommandAck) -> None:
        if ws_loop is not None and not ws_loop.is_closed():
            ws_loop.call_soon_threadsafe(_broadcast_ack, ack)

    engine.add_event_listener(_on_engine_event)
    engine.add_ack_listener(_on_engine_ack)

    @app.middleware("http")
    async def _security_headers_mw(request: Request, call_next):
        response = await call_next(request)
        for k, v in sec_headers.items():
            response.headers[k] = v
        return response

    @app.get("/health")
    async def get_health() -> JSONResponse:
        return JSONResponse({"ok": True})

    @app.get("/")
    async def get_index(request: Request, token: Optional[str] = None):
        if token is not None:
            clean_token = token.strip()
            if not verify_token(clean_token, session_token):
                raise HTTPException(status_code=401, detail="invalid_token")
            resp = RedirectResponse(url="/", status_code=302)
            resp.set_cookie(
                key=SESSION_COOKIE_NAME,
                value=session_token,
                httponly=True,
                samesite="lax",
                path="/",
            )
            return resp

        cookie = request.cookies.get(SESSION_COOKIE_NAME)
        if not verify_token(cookie, session_token):
            accept = request.headers.get("accept", "")
            if "text/html" in accept.lower():
                return HTMLResponse(
                    "<!doctype html><html><head><meta charset='utf-8'>"
                    "<title>Neo Autonomy — Token Girişi</title></head>"
                    "<body><h2>Neo Autonomy Erişim Tokenı</h2>"
                    "<form method='get' action='/'>"
                    "<input type='password' name='token' placeholder='Token girin' autofocus required>"
                    "<button type='submit'>Bağlan</button>"
                    "</form></body></html>",
                    status_code=401,
                )
            raise HTTPException(status_code=401, detail="unauthorized")

        idx = static_root / "index.html"
        if idx.is_file():
            return FileResponse(str(idx), media_type="text/html; charset=utf-8")
        return HTMLResponse("<!doctype html><html><body><h1>Neo Autonomy Web</h1></body></html>")

    @app.get("/static/{rel_path:path}")
    async def get_static(request: Request, rel_path: str):
        _require_cookie(request)
        try:
            target = (static_root / rel_path).resolve()
            target.relative_to(static_root)
        except ValueError:
            raise HTTPException(status_code=403, detail="forbidden")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="not_found")
        ctype, _ = mimetypes.guess_type(str(target))
        return FileResponse(str(target), media_type=ctype or "application/octet-stream")

    @app.get("/api/settings/schema")
    async def get_settings_schema(request: Request) -> JSONResponse:
        _require_cookie(request)
        visible = [item for item in SETTINGS_SCHEMA if not item.get("hidden", False)]
        cur_vals = engine._collect_settings_dict()
        filtered_vals = {item["key"]: cur_vals.get(item["key"]) for item in visible}
        return JSONResponse({"schema": visible, "values": filtered_vals})

    def _require_same_origin_post(request: Request) -> None:
        _require_cookie(request)
        origin = request.headers.get("origin")
        host = request.headers.get("host")
        if origin and not is_same_origin_request(origin, host, port, allow_lan=allow_lan):
            raise HTTPException(status_code=403, detail="forbidden_origin")

    @app.post("/api/demo/upload")
    async def post_demo_upload(request: Request, filename: str = "") -> JSONResponse:
        _require_same_origin_post(request)
        orig_name = filename or request.headers.get("x-filename", "")
        if not orig_name:
            raise HTTPException(status_code=400, detail="missing_filename")
        ok, saved_name, reason = await save_async_streamed_upload(uploads_root, orig_name, request.stream())
        if not ok:
            code = 413 if reason == "file_too_large" else 400
            raise HTTPException(status_code=code, detail=reason)
        return JSONResponse({"ok": True, "filename": saved_name})

    @app.get("/api/diag")
    async def get_diag(request: Request) -> JSONResponse:
        _require_cookie(request)
        diag = engine.get_diag_snapshot()
        diag["preview"] = preview.get_stats()
        diag["system"] = engine._metrics_sampler.snapshot_dict() if hasattr(engine, "_metrics_sampler") else {
            "proc_cpu_pct": 0.0,
            "proc_ram_mb": 0.0,
            "sys_ram_pct": 0.0,
        }
        diag["ws"] = {
            "clients": len(clients),
            "controller_connected": controller_slot is not None,
            "target_hz": 30,
            "sent_states": sum(c.sent_states for c in clients),
            "dropped_states": sum(c.dropped_states for c in clients),
            "rtt_ms": round(controller_slot.last_rtt_ms, 1) if controller_slot else 0.0,
        }
        return JSONResponse(diag)

    @app.post("/api/shutdown")
    async def post_shutdown(request: Request) -> JSONResponse:
        _require_same_origin_post(request)
        await _broadcast_server_shutdown()
        await asyncio.sleep(0.15)
        engine.enqueue_command(Command(int(time.time() * 1000), "shutdown", {}))
        return JSONResponse({"ok": True})

    @app.post("/api/calibrate/auto")
    async def post_auto_calibrate(request: Request) -> JSONResponse:
        _require_same_origin_post(request)
        if not hasattr(engine, "auto_calibrate_from_frame"):
            raise HTTPException(status_code=501, detail="not_supported")
        res = await asyncio.to_thread(engine.auto_calibrate_from_frame)
        code = 409 if res.get("reason") == "tracking_active" else 200
        return JSONResponse(res, status_code=code)

    @app.get("/video")
    async def get_video(request: Request) -> StreamingResponse:
        _require_cookie(request)
        if preview.get_stats().get("clients", 0) >= MAX_VIDEO_CLIENTS:
            raise HTTPException(status_code=429, detail="too_many_video_clients")

        async def _mjpeg_gen():
            preview.add_client()
            last_seq = -1
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    jpg, seq = preview.get_latest_jpeg()
                    if jpg is not None and seq != last_seq:
                        last_seq = seq
                        hdr = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        )
                        yield hdr + jpg + b"\r\n"
                    await asyncio.sleep(0.02)
            finally:
                preview.remove_client()

        return StreamingResponse(
            _mjpeg_gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        nonlocal controller_slot, had_controller, disconnect_triggered, shutdown_grace_task
        cookie = ws.cookies.get(SESSION_COOKIE_NAME)
        origin = ws.headers.get("origin")
        host = ws.headers.get("host")
        if (
            not verify_token(cookie, session_token)
            or not is_allowed_origin(origin, port, allow_lan=allow_lan)
            or not is_allowed_host(host, port, allow_lan=allow_lan)
        ):
            await ws.close(code=1008)
            return

        await ws.accept()

        # First valid WS is controller; subsequent WS are read-only (no auto-transfer)
        is_ctrl = False
        if controller_slot is None and not had_controller:
            is_ctrl = True
            had_controller = True
            if shutdown_grace_task is not None and not shutdown_grace_task.done():
                shutdown_grace_task.cancel()
                shutdown_grace_task = None
            slot = _WSClientSlot(ws, is_controller=True)
            controller_slot = slot
            disconnect_triggered = False
            engine.on_controller_connected()
        elif controller_slot is None and had_controller:
            # Reconnecting controller (or read-only? Reconnecting original controller regains control safely with tracking OFF)
            is_ctrl = True
            if shutdown_grace_task is not None and not shutdown_grace_task.done():
                shutdown_grace_task.cancel()
                shutdown_grace_task = None
            slot = _WSClientSlot(ws, is_controller=True)
            controller_slot = slot
            disconnect_triggered = False
            engine.on_controller_reconnected()
        else:
            slot = _WSClientSlot(ws, is_controller=False)

        clients.add(slot)
        limiter = SlidingWindowRateLimiter(max_per_sec=50)

        async def _sender_loop() -> None:
            nonlocal disconnect_triggered
            last_state_push = 0.0
            try:
                while True:
                    if slot.overflowed:
                        await ws.close(code=1008)
                        return
                    # Drain queued events/acks immediately (<= 50 ms)
                    while not slot.event_queue.empty():
                        ev = slot.event_queue.get_nowait()
                        await asyncio.wait_for(ws.send_text(json.dumps(ev)), timeout=0.5)
                    now = time.monotonic()
                    if (now - last_state_push) >= (1.0 / 30.0):
                        last_state_push = now
                        snap = engine.get_state_snapshot()
                        cur_seq = int(snap.get("seq", 0))
                        if cur_seq > slot.sent_state_seq:
                            if slot.sent_state_seq > 0 and cur_seq > slot.sent_state_seq + 1:
                                slot.dropped_states += cur_seq - slot.sent_state_seq - 1
                            slot.sent_state_seq = cur_seq
                            slot.sent_states += 1
                            await asyncio.wait_for(
                                ws.send_text(
                                    json.dumps(
                                        {
                                            "t": "state",
                                            "schema_version": SCHEMA_VERSION,
                                            "seq": cur_seq,
                                            "d": snap,
                                        }
                                    )
                                ),
                                timeout=0.5,
                            )
                    if slot.is_controller and not disconnect_triggered:
                        if (now - slot.last_rx_ts) >= disconnect_timeout_sec:
                            disconnect_triggered = True
                            engine.on_controller_disconnected()
                            await ws.close(code=1001)
                            return
                    await asyncio.sleep(0.008)
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, Exception) as exc:
                print(f"[WEB-WS-ERR] sender_loop: {exc}")
                if slot.is_controller and not disconnect_triggered:
                    disconnect_triggered = True
                    engine.on_controller_disconnected()
                try:
                    await ws.close(code=1001)
                except Exception:
                    pass
                return

        sender_task = asyncio.create_task(_sender_loop())
        try:
            while True:
                raw = await ws.receive_text()
                if len(raw.encode("utf-8")) > MAX_WS_MSG_BYTES:
                    await ws.close(code=1009)
                    break
                slot.last_rx_ts = time.monotonic()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    try:
                        slot.event_queue.put_nowait(
                            {
                                "t": "ack",
                                "schema_version": SCHEMA_VERSION,
                                "id": 0,
                                "ok": False,
                                "reason": "invalid_json",
                                "d": {},
                            }
                        )
                    except asyncio.QueueFull:
                        slot.overflowed = True
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("t")
                if mtype == "ping":
                    n = msg.get("n", 0)
                    try:
                        slot.event_queue.put_nowait(
                            {"t": "pong", "schema_version": SCHEMA_VERSION, "n": n}
                        )
                    except asyncio.QueueFull:
                        slot.overflowed = True
                    continue
                if mtype == "cmd":
                    cmd_id = msg.get("id")
                    name = msg.get("name")
                    args = msg.get("args", {})
                    if not isinstance(cmd_id, int) or not isinstance(name, str) or not isinstance(args, dict):
                        try:
                            slot.event_queue.put_nowait(
                                {
                                    "t": "ack",
                                    "schema_version": SCHEMA_VERSION,
                                    "id": cmd_id if isinstance(cmd_id, int) else 0,
                                    "ok": False,
                                    "reason": "invalid_args",
                                    "d": {},
                                }
                            )
                        except asyncio.QueueFull:
                            slot.overflowed = True
                        continue
                    if not slot.is_controller:
                        try:
                            slot.event_queue.put_nowait(
                                {
                                    "t": "ack",
                                    "schema_version": SCHEMA_VERSION,
                                    "id": cmd_id,
                                    "ok": False,
                                    "reason": "read_only",
                                    "d": {},
                                }
                            )
                        except asyncio.QueueFull:
                            slot.overflowed = True
                        continue
                    if name != "emergency_stop" and not limiter.allow():
                        try:
                            slot.event_queue.put_nowait(
                                {
                                    "t": "ack",
                                    "schema_version": SCHEMA_VERSION,
                                    "id": cmd_id,
                                    "ok": False,
                                    "reason": "rate_limited",
                                    "d": {},
                                }
                            )
                        except asyncio.QueueFull:
                            slot.overflowed = True
                        continue
                    if name == "demo_start":
                        fname = str(args.get("filename", ""))
                        try:
                            safe_p = resolve_safe_upload_path(uploads_root, fname)
                        except ValueError:
                            try:
                                slot.event_queue.put_nowait(
                                    {
                                        "t": "ack",
                                        "schema_version": SCHEMA_VERSION,
                                        "id": cmd_id,
                                        "ok": False,
                                        "reason": "path_rejected",
                                        "d": {},
                                    }
                                )
                            except asyncio.QueueFull:
                                slot.overflowed = True
                            continue
                        args = {"file_path": str(safe_p)}
                    engine.enqueue_command(Command(cmd_id=cmd_id, name=name, args=args))
        except WebSocketDisconnect:
            pass
        finally:
            sender_task.cancel()
            clients.discard(slot)
            if slot is controller_slot:
                controller_slot = None
                if not disconnect_triggered:
                    disconnect_triggered = True
                    engine.on_controller_disconnected()
                if (
                    on_server_shutdown_requested is not None
                    and controller_shutdown_grace_sec > 0.0
                    and not shutdown_notified
                ):
                    if shutdown_grace_task is not None and not shutdown_grace_task.done():
                        shutdown_grace_task.cancel()

                    async def _grace_shutdown() -> None:
                        try:
                            await asyncio.sleep(controller_shutdown_grace_sec)
                            if controller_slot is None and not shutdown_notified:
                                on_server_shutdown_requested()
                        except asyncio.CancelledError:
                            return

                    shutdown_grace_task = asyncio.create_task(_grace_shutdown())

    return app
