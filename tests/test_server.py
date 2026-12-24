"""Integration & security tests for FastAPI/WebSocket server and shared process lock."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request

HAS_WEB_DEPS = (
    importlib.util.find_spec("fastapi") is not None
    and importlib.util.find_spec("uvicorn") is not None
    and importlib.util.find_spec("websockets") is not None
)

# Allow importing engine/server when optional desktop/cv deps aren't in this Python
for mod_name, attrs in (
    ("cv2", {}),
    ("numpy", {"zeros": lambda *_a, **_k: None, "ndarray": object, "uint8": int}),
    (
        "pygame",
        {
            "get_init": lambda: True,
            "init": lambda: None,
            "event": types.SimpleNamespace(pump=lambda: None),
            "joystick": types.SimpleNamespace(
                JoystickType=object, get_init=lambda: True, init=lambda: None, quit=lambda: None, get_count=lambda: 0
            ),
        },
    ),
    ("mss", {"mss": lambda: None}),
    ("ultralytics", {"YOLO": object}),
    (
        "torch",
        {
            "cuda": types.SimpleNamespace(is_available=lambda: False),
            "backends": types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        },
    ),
):
    if mod_name not in sys.modules and importlib.util.find_spec(mod_name) is None:
        m = types.ModuleType(mod_name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[mod_name] = m

from engine.process_lock import acquire_process_lock, release_process_lock
from server.security import SESSION_COOKIE_NAME, generate_session_token
from server.uploads import resolve_safe_upload_path, save_streamed_upload


class _StubADB:
    is_estop_latched = False
    supports_dual_touch = True


class _StubEngine:
    """Lightweight engine double for server HTTP/WS tests."""

    def __init__(self) -> None:
        self.adb = _StubADB()
        self.cmds = []
        self.disconnect_calls = 0
        self.connect_calls = 0
        self.reconnect_calls = 0
        self.estop_calls = 0
        self._seq = 1
        self._ev_listeners = []
        self._ack_listeners = []

    def add_event_listener(self, cb) -> None:
        self._ev_listeners.append(cb)

    def add_ack_listener(self, cb) -> None:
        self._ack_listeners.append(cb)

    def enqueue_command(self, cmd) -> None:
        self.cmds.append(cmd)
        if cmd.name == "emergency_stop":
            self.estop_calls += 1
        from engine.commands import CommandAck

        ack = CommandAck(cmd.cmd_id, True, "ok")
        for cb in self._ack_listeners:
            cb(ack)

    def get_state_snapshot(self):
        return {"schema_version": 1, "seq": self._seq, "ts": time.time(), "tracking_active": False}

    def get_latest_raw_frame(self):
        return (None, 0, 0.0)

    def get_diag_snapshot(self):
        return {"dt_p50_ms": 16.0, "dt_p99_ms": 17.5}

    def _collect_settings_dict(self):
        return {"safe_mode_enabled": True}

    def on_controller_connected(self) -> None:
        self.connect_calls += 1

    def on_controller_reconnected(self) -> None:
        self.reconnect_calls += 1

    def on_controller_disconnected(self) -> None:
        self.disconnect_calls += 1


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@unittest.skipUnless(HAS_WEB_DEPS, "fastapi/uvicorn/websockets not installed in this Python")
class TestWebServer(unittest.TestCase):
    def setUp(self) -> None:
        import uvicorn
        from server.app import create_app

        self._tmp = tempfile.TemporaryDirectory()
        self.web_dir = Path(self._tmp.name) / "web"
        self.web_dir.mkdir(parents=True, exist_ok=True)
        (self.web_dir / "index.html").write_text("<html><body>OK</body></html>", encoding="utf-8")
        self.upload_dir = Path(self._tmp.name) / "uploads"

        self.port = _free_port()
        self.token = generate_session_token()
        self.engine = _StubEngine()
        self.app = create_app(
            self.engine,  # type: ignore[arg-type]
            port=self.port,
            session_token=self.token,
            web_dir=self.web_dir,
            upload_dir=self.upload_dir,
        )
        cfg = uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error")
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=0.3) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.05)

    def tearDown(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=2.0)
        self._tmp.cleanup()

    def _get_cookie(self) -> str:
        opener = urllib.request.build_opener(_NoRedirectHandler())
        try:
            opener.open(f"http://127.0.0.1:{self.port}/?token={self.token}")
        except urllib.error.HTTPError as err:
            self.assertEqual(err.code, 302)
            sc = err.headers.get("Set-Cookie", "")
            self.assertIn("HttpOnly", sc)
            self.assertIn("SameSite=lax", sc)
            return sc.split(";")[0]
        self.fail("Expected 302 redirect")
        return ""

    def test_health_token_cookie_csp_and_unauthorized_rejection(self) -> None:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health") as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(json.loads(r.read().decode()), {"ok": True})
            self.assertEqual(r.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(r.headers.get("Referrer-Policy"), "no-referrer")
            self.assertIn("default-src 'self'", r.headers.get("Content-Security-Policy", ""))

        # Unauthenticated requests rejected
        for path in ("/", "/api/settings/schema", "/api/diag", "/video"):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}")
            self.assertEqual(ctx.exception.code, 401)

        cookie = self._get_cookie()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/settings/schema",
            headers={"Cookie": cookie},
        )
        with urllib.request.urlopen(req) as r:
            self.assertEqual(r.status, 200)
            data = json.loads(r.read().decode())
            keys = {item["key"] for item in data["schema"]}
            self.assertNotIn("rth_enabled", keys)
            self.assertNotIn("key_rth_toggle", keys)

    def test_ws_security_single_controller_ratelimit_size_and_disconnect_hover(self) -> None:
        import websockets

        cookie = self._get_cookie()
        ws_url = f"ws://127.0.0.1:{self.port}/ws"
        origin_ok = f"http://127.0.0.1:{self.port}"

        async def _run():
            # Wrong origin rejected
            with self.assertRaises(Exception):
                async with websockets.connect(
                    ws_url,
                    additional_headers={"Cookie": cookie},
                    origin="http://evil.example.com",
                ):
                    pass

            # Controller connects
            async with websockets.connect(
                ws_url,
                additional_headers={"Cookie": cookie},
                origin=origin_ok,
            ) as ws1:
                await ws1.send(json.dumps({"t": "ping", "n": 1}))
                # Read pong (skip initial state if any)
                got_pong = False
                for _ in range(5):
                    msg = json.loads(await asyncio.wait_for(ws1.recv(), timeout=1.0))
                    if msg.get("t") == "pong":
                        got_pong = True
                        break
                self.assertTrue(got_pong)

                # Second WS is read-only
                async with websockets.connect(
                    ws_url,
                    additional_headers={"Cookie": cookie},
                    origin=origin_ok,
                ) as ws2:
                    await ws2.send(json.dumps({"t": "cmd", "id": 100, "name": "toggle_tracking", "args": {}}))
                    ack2 = None
                    for _ in range(5):
                        m = json.loads(await asyncio.wait_for(ws2.recv(), timeout=1.0))
                        if m.get("t") == "ack":
                            ack2 = m
                            break
                    self.assertIsNotNone(ack2)
                    self.assertEqual(ack2["reason"], "read_only")

                # Rate limit (>50/sec) rejects normal cmds, emergency_stop exempt
                for i in range(1, 55):
                    await ws1.send(json.dumps({"t": "cmd", "id": i, "name": "recalibrate", "args": {}}))
                await ws1.send(json.dumps({"t": "cmd", "id": 999, "name": "emergency_stop", "args": {}}))
                reasons = []
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline and len(reasons) < 55:
                    try:
                        m = json.loads(await asyncio.wait_for(ws1.recv(), timeout=0.2))
                        if m.get("t") == "ack":
                            reasons.append((m["id"], m["reason"]))
                    except asyncio.TimeoutError:
                        break
                self.assertIn("rate_limited", [r for _, r in reasons])
                self.assertTrue(any(cid == 999 and r == "ok" for cid, r in reasons))

                # 1.5s silence triggers disconnect -> hover
                t_silent = time.monotonic()
                with self.assertRaises(Exception):
                    while True:
                        await asyncio.wait_for(ws1.recv(), timeout=2.5)
                measured = time.monotonic() - t_silent
                self.assertGreaterEqual(measured, 1.35)
                self.assertLessEqual(measured, 2.3)
                self.assertGreaterEqual(self.engine.disconnect_calls, 1)

        asyncio.run(_run())

    def test_upload_validation_and_process_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            udir = Path(tmp) / "uploads"
            with self.assertRaises(ValueError):
                resolve_safe_upload_path(udir, "../evil.mp4")
            ok, _fn, reason = save_streamed_upload(udir, "bad.exe", [b"1234"])
            self.assertFalse(ok)
            self.assertEqual(reason, "invalid_extension")

            # Shared process lock: stale dead PID cleaned, live PID rejected
            lock_p = Path(tmp) / ".neo_autonomy.lock"
            lock_p.write_text("999999", encoding="utf-8")
            acquired = acquire_process_lock(Path(tmp))
            self.assertEqual(int(acquired.read_text()), os.getpid())
            release_process_lock(acquired)
            self.assertFalse(lock_p.exists())

    def test_settings_schema_excludes_rth_tab(self) -> None:
        from engine.settings_schema import SETTINGS_SCHEMA

        visible = [item for item in SETTINGS_SCHEMA if not item.get("hidden", False)]
        tabs = {item["tab"] for item in visible}
        keys = {item["key"] for item in visible}
        self.assertNotIn("Hibrit RTH", tabs)
        self.assertNotIn("rth_enabled", keys)
        self.assertNotIn("key_rth_toggle", keys)

    def test_web_main_browser_flags_default_app_and_no_browser(self) -> None:
        from unittest.mock import MagicMock, patch
        import web_main

        url = "http://127.0.0.1:12345/?token=abc"
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / ".web_profile"

            # Default mode: opens system default browser via webbrowser.open(url, new=2)
            with patch.object(web_main.webbrowser, "open") as mock_open, patch.object(
                web_main, "_find_chrome_or_edge"
            ) as mock_find:
                web_main._launch_browser(url, pdir)
                mock_open.assert_called_once_with(url, new=2)
                mock_find.assert_not_called()

            # App mode with Chrome present: launches --app subprocess
            with patch.object(web_main, "_find_chrome_or_edge", return_value="/usr/bin/chrome"), patch.object(
                web_main.subprocess, "Popen"
            ) as mock_popen, patch.object(web_main.webbrowser, "open") as mock_open:
                web_main._launch_browser(url, pdir, mode="app")
                mock_popen.assert_called_once()
                mock_open.assert_not_called()

            # --no-browser CLI flag skips _launch_browser; default CLI calls mode="default"
            fake_engine = MagicMock()
            fake_engine.run_loop.return_value = None
            with patch.object(web_main, "acquire_process_lock", return_value=Path(tmp) / ".lock"), patch.object(
                web_main, "release_process_lock"
            ), patch.object(web_main, "FlightEngine", return_value=fake_engine), patch.object(
                web_main, "create_app", return_value=MagicMock()
            ), patch.object(web_main.uvicorn, "Server") as mock_srv, patch.object(
                web_main, "_wait_for_health", return_value=True
            ), patch.object(web_main, "_launch_browser") as mock_launch, patch.object(
                web_main, "is_headless_env", return_value=False
            ):
                mock_srv.return_value.run.return_value = None
                rc1 = web_main.main(["--source", "window", "--no-browser"])
                self.assertEqual(rc1, 0)
                mock_launch.assert_not_called()

                rc2 = web_main.main(["--source", "window"])
                self.assertEqual(rc2, 0)
                mock_launch.assert_called_once()
                self.assertEqual(mock_launch.call_args.kwargs.get("mode"), "default")

    def test_diag_includes_system_cpu_and_ram(self) -> None:
        cookie = self._get_cookie()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/diag",
            headers={"Cookie": cookie},
        )
        with urllib.request.urlopen(req) as r:
            self.assertEqual(r.status, 200)
            data = json.loads(r.read().decode())
            self.assertIn("system", data)
            sys_block = data["system"]
            self.assertIn("proc_cpu_pct", sys_block)
            self.assertIn("proc_ram_mb", sys_block)
            self.assertIn("sys_ram_pct", sys_block)

    def test_post_calibrate_auto_endpoint(self) -> None:
        cookie = self._get_cookie()
        self.engine.auto_calibrate_from_frame = lambda: {  # type: ignore[attr-defined]
            "ok": True,
            "message": "Sol ve sağ sanal joystickler otomatik olarak kalibre edildi.",
            "left": {"cx": 256.0, "cy": 432.0, "radius_px": 72},
            "right": {"cx": 1024.0, "cy": 432.0, "radius_px": 72},
            "frame_w": 1280,
            "frame_h": 576,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/calibrate/auto",
            data=b"{}",
            method="POST",
            headers={"Cookie": cookie, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            self.assertEqual(r.status, 200)
            data = json.loads(r.read().decode())
            self.assertTrue(data["ok"])
            self.assertEqual(data["left"]["cx"], 256.0)
            self.assertEqual(data["right"]["cx"], 1024.0)

    def test_primary_ws_disconnect_grace_reconnect_vs_shutdown_and_broadcast(self) -> None:
        import uvicorn
        import websockets
        from server.app import create_app

        shutdown_calls = 0

        def _on_shutdown() -> None:
            nonlocal shutdown_calls
            shutdown_calls += 1

        eng2 = _StubEngine()
        port2 = _free_port()
        tok2 = "test_token_lifecycle_9876543210"
        app2 = create_app(
            eng2,  # type: ignore[arg-type]
            port=port2,
            session_token=tok2,
            disconnect_timeout_sec=5.0,
            controller_shutdown_grace_sec=0.35,
            on_server_shutdown_requested=_on_shutdown,
        )
        srv2 = uvicorn.Server(uvicorn.Config(app2, host="127.0.0.1", port=port2, log_level="error"))
        th2 = threading.Thread(target=srv2.run, daemon=True)
        th2.start()
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port2}/health", timeout=0.5) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.05)

            class _NoRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req, fp, code, msg, headers, newurl):
                    return None

            opener = urllib.request.build_opener(_NoRedirect())
            cookie2 = None
            try:
                opener.open(f"http://127.0.0.1:{port2}/?token={tok2}")
            except urllib.error.HTTPError as e:
                cookie2 = e.headers.get("Set-Cookie", "").split(";", 1)[0]
            assert cookie2

            ws_url = f"ws://127.0.0.1:{port2}/ws"
            origin_ok = f"http://127.0.0.1:{port2}"

            async def _run():
                # 1. Primary connects, secondary connects & closes -> no HOVER, no shutdown
                ws1 = await websockets.connect(ws_url, additional_headers={"Cookie": cookie2}, origin=origin_ok)
                ws2 = await websockets.connect(ws_url, additional_headers={"Cookie": cookie2}, origin=origin_ok)
                await ws2.close()
                await asyncio.sleep(0.45)
                self.assertEqual(eng2.disconnect_calls, 0)
                self.assertEqual(shutdown_calls, 0)

                # 2. Primary disconnects -> immediate HOVER, reconnects within grace -> stays alive
                await ws1.close()
                await asyncio.sleep(0.10)
                self.assertEqual(eng2.disconnect_calls, 1)
                ws1b = await websockets.connect(ws_url, additional_headers={"Cookie": cookie2}, origin=origin_ok)
                await asyncio.sleep(0.45)
                self.assertEqual(shutdown_calls, 0)

                # 3. POST /api/shutdown broadcasts {"type": "server_shutdown"} to connected client
                req_sd = urllib.request.Request(
                    f"http://127.0.0.1:{port2}/api/shutdown",
                    data=b"{}",
                    method="POST",
                    headers={"Cookie": cookie2},
                )
                await asyncio.to_thread(urllib.request.urlopen, req_sd)
                got_shutdown_msg = False
                for _ in range(10):
                    raw = await asyncio.wait_for(ws1b.recv(), timeout=1.0)
                    msg = json.loads(raw)
                    if msg.get("type") == "server_shutdown":
                        got_shutdown_msg = True
                        break
                self.assertTrue(got_shutdown_msg)
                await ws1b.close()

            asyncio.run(_run())
        finally:
            srv2.should_exit = True
            th2.join(timeout=2.0)

        # 4. Separate grace-expiry check without /api/shutdown
        shutdown_calls2 = 0

        def _on_shutdown2() -> None:
            nonlocal shutdown_calls2
            shutdown_calls2 += 1

        eng3 = _StubEngine()
        port3 = _free_port()
        tok3 = "test_token_grace_expiry_123456"
        app3 = create_app(
            eng3,  # type: ignore[arg-type]
            port=port3,
            session_token=tok3,
            disconnect_timeout_sec=5.0,
            controller_shutdown_grace_sec=0.30,
            on_server_shutdown_requested=_on_shutdown2,
        )
        srv3 = uvicorn.Server(uvicorn.Config(app3, host="127.0.0.1", port=port3, log_level="error"))
        th3 = threading.Thread(target=srv3.run, daemon=True)
        th3.start()
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port3}/health", timeout=0.5) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.05)

            class _NoRedirect3(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req, fp, code, msg, headers, newurl):
                    return None

            opener3 = urllib.request.build_opener(_NoRedirect3())
            cookie3 = None
            try:
                opener3.open(f"http://127.0.0.1:{port3}/?token={tok3}")
            except urllib.error.HTTPError as e:
                cookie3 = e.headers.get("Set-Cookie", "").split(";", 1)[0]
            assert cookie3

            async def _run3():
                ws = await websockets.connect(
                    f"ws://127.0.0.1:{port3}/ws",
                    additional_headers={"Cookie": cookie3},
                    origin=f"http://127.0.0.1:{port3}",
                )
                await ws.close()
                await asyncio.sleep(0.45)

            asyncio.run(_run3())
            self.assertEqual(eng3.disconnect_calls, 1)
            self.assertEqual(shutdown_calls2, 1)
        finally:
            srv3.should_exit = True
            th3.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
