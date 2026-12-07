"""Unit tests for Raspberry Pi 4B optimizations, NCNN auto-export, headless/service mode, and LAN security."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

from config import AppConfig
from engine.detector import configure_cpu_threads, ensure_ncnn_model, is_valid_ncnn_dir
from server.security import build_security_headers, is_allowed_host, is_allowed_origin


class TestPiDetector(unittest.TestCase):
    def test_configure_cpu_threads_sets_env_and_torch(self) -> None:
        calls: list[int] = []
        fake_torch = types.SimpleNamespace(set_num_threads=lambda n: calls.append(int(n)))
        threads = configure_cpu_threads(4, torch_module=fake_torch)
        self.assertEqual(threads, 4)
        self.assertEqual(calls, [4])
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "4")

    def test_ensure_ncnn_model_auto_exports_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pt_file = root / "yolov8n.pt"
            pt_file.write_bytes(b"pt-bytes")
            export_calls: list[tuple[str, int]] = []

            class _FakeExportYOLO:
                def __init__(self, path: str) -> None:
                    self.path = path

                def export(self, format: str = "ncnn", imgsz: int = 320) -> str:  # noqa: A002
                    export_calls.append((format, imgsz))
                    out_dir = root / "yolov8n_ncnn_model"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "model.ncnn.param").write_text("7767517\n", encoding="utf-8")
                    (out_dir / "model.ncnn.bin").write_bytes(b"\x00\x01")
                    return str(out_dir)

            with patch("engine.detector.gc.collect") as mock_gc:
                resolved = ensure_ncnn_model(
                    str(pt_file),
                    use_ncnn=True,
                    imgsz=320,
                    models_dir=None,
                    auto_export=True,
                    yolo_cls=_FakeExportYOLO,
                )
            self.assertEqual(export_calls, [("ncnn", 320)])
            self.assertTrue(is_valid_ncnn_dir(Path(resolved)))
            self.assertGreaterEqual(mock_gc.call_count, 1)


class TestPiDualSenseFallback(unittest.TestCase):
    def test_dualsense_guard_graceful_without_pygame_or_evdev(self) -> None:
        import core.dualsense_guard as dg_mod

        orig_pg = dg_mod.pygame
        orig_ev = dg_mod.evdev
        dg_mod.pygame = None
        dg_mod.evdev = None
        try:
            guard = dg_mod.DualSenseGuard()
            self.assertFalse(guard.is_connected())
            self.assertEqual(guard.poll(), (0.0, 0.0, 0.0, 0.0, False))
            guard.stop()
        finally:
            dg_mod.pygame = orig_pg
            dg_mod.evdev = orig_ev


class TestPiLanSecurityAndHeadless(unittest.TestCase):
    def test_lan_host_origin_and_csp(self) -> None:
        self.assertFalse(is_allowed_host("192.168.1.50:8000", 8000, allow_lan=False))
        self.assertTrue(is_allowed_host("192.168.1.50:8000", 8000, allow_lan=True))
        self.assertFalse(is_allowed_host("192.168.1.50:9999", 8000, allow_lan=True))

        self.assertFalse(is_allowed_origin("http://192.168.1.50:8000", 8000, allow_lan=False))
        self.assertTrue(is_allowed_origin("http://192.168.1.50:8000", 8000, allow_lan=True))

        hdrs = build_security_headers(8000, allow_lan=True)
        self.assertIn("ws: wss:", hdrs["Content-Security-Policy"])

    def test_is_headless_env_linux(self) -> None:
        import web_main

        with patch.object(sys, "platform", "linux"):
            with patch.dict(os.environ, {}, clear=True):
                self.assertTrue(web_main.is_headless_env())
            with patch.dict(os.environ, {"DISPLAY": ":0"}, clear=True):
                self.assertFalse(web_main.is_headless_env())
            with patch.dict(os.environ, {"WAYLAND_DISPLAY": "wayland-0"}, clear=True):
                self.assertFalse(web_main.is_headless_env())


class TestPiStaleFrameDrop(unittest.TestCase):
    def test_inference_worker_drops_stale_frame(self) -> None:
        from core.desktop_workers import InferenceWorker

        calls: list[np.ndarray] = []

        class _FakeTracker:
            config = AppConfig(inference_stale_timeout_sec=0.05)
            models_ready = True

            def update(self, frame: np.ndarray, frame_ts: float = 0.0):
                calls.append(frame)
                return types.SimpleNamespace(
                    detections=[], locked_target=None, target_lost=False, missing_duration_sec=0.0
                )

        worker = InferenceWorker(_FakeTracker())  # type: ignore[arg-type]
        worker.start()
        try:
            stale_frame = np.zeros((32, 32, 3), dtype=np.uint8)
            worker.submit_frame(stale_frame, frame_ts=time.monotonic() - 1.0)
            time.sleep(0.08)
            self.assertEqual(len(calls), 0)
            self.assertGreaterEqual(worker._dropped_stale_frames, 1)
        finally:
            worker.stop()


class TestScrcpyStreamResilience(unittest.TestCase):
    def test_direct_stream_retries_without_video_codec_options_on_early_exit(self) -> None:
        from engine.frame_source import DirectStreamSource

        src = DirectStreamSource()
        cmds: list[list[str]] = []

        class _FakeProc:
            def __init__(self, cmd: list[str], fail: bool) -> None:
                self._cmd = cmd
                self._fail = fail
                self.stderr = types.SimpleNamespace(read=lambda: b"codec option unsupported")

            def poll(self):
                return 1 if self._fail else None

            def terminate(self) -> None:
                pass

            def wait(self, timeout: float = 1.0) -> int:
                return 0

        def _fake_popen(cmd, **_kwargs):
            cmds.append(list(cmd))
            return _FakeProc(cmd, fail=(len(cmds) == 1))

        fake_sock = types.SimpleNamespace(
            recv=lambda _n: b"\x00",
            setsockopt=lambda *_a: None,
            settimeout=lambda *_a: None,
            close=lambda: None,
        )

        with patch("engine.frame_source.shutil.which", return_value="/usr/bin/adb"), patch(
            "engine.frame_source.ADBBridge._find_scrcpy_server_and_version",
            return_value=("/usr/local/share/scrcpy/scrcpy-server", "2.1"),
        ), patch(
            "engine.frame_source.subprocess.run",
            return_value=types.SimpleNamespace(returncode=0, stderr=""),
        ), patch(
            "engine.frame_source.subprocess.Popen",
            side_effect=_fake_popen,
        ), patch(
            "engine.frame_source.socket.create_connection",
            return_value=fake_sock,
        ):
            sock = src._open_scrcpy_socket()

        self.assertIs(sock, fake_sock)
        self.assertEqual(len(cmds), 2)
        self.assertTrue(any("video_codec_options=" in arg for arg in cmds[0]))
        self.assertFalse(any("video_codec_options=" in arg for arg in cmds[1]))

    def test_decode_loop_captures_stderr_and_skips_codec_options_on_immediate_eof(self) -> None:
        from engine.frame_source import DirectStreamSource

        src = DirectStreamSource(av_module=types.SimpleNamespace(
            codec=types.SimpleNamespace(
                CodecContext=types.SimpleNamespace(
                    create=lambda *_a: types.SimpleNamespace(thread_type=None, thread_count=1, flags=0)
                ),
                context=types.SimpleNamespace(Flags=types.SimpleNamespace(LOW_DELAY=0)),
            )
        ))
        src._proc = types.SimpleNamespace(  # type: ignore[assignment]
            stderr=types.SimpleNamespace(read=lambda: b"ERROR: MediaCodec configure failed"),
            wait=lambda timeout=0.3: 1,
            poll=lambda: 1,
            terminate=lambda: None,
        )
        fake_sock = types.SimpleNamespace(
            recv=lambda _n: b"",
            close=lambda: None,
        )
        diag_events: list[tuple[str, dict]] = []
        src.diagnostic_event = lambda ev, **kw: (diag_events.append((ev, kw)), src._stop_event.set())

        src._decode_loop(fake_sock)  # type: ignore[arg-type]

        self.assertTrue(src._skip_codec_options)
        self.assertIn("MediaCodec configure failed", src.last_error)
        self.assertEqual(diag_events[0][0], "video_disconnected")
        self.assertIn("MediaCodec configure failed", diag_events[0][1]["reason"])

    def test_flight_engine_retries_frame_source_when_start_returns_false(self) -> None:
        from core.health_guard import Alert
        from engine.flight_engine import FlightEngine

        eng = FlightEngine(AppConfig(), load_models_async=False, start_workers=False)
        try:
            start_calls = 0

            def _fake_start() -> bool:
                nonlocal start_calls
                start_calls += 1
                return start_calls >= 2

            eng.frame_source = types.SimpleNamespace(  # type: ignore[assignment]
                start=_fake_start,
                stop=lambda: None,
                close=lambda: None,
                last_error="transient scrcpy error",
                is_demo_mode=False,
                is_running=False,
                last_frame_is_stale=False,
                last_fresh_frame_ts=0.0,
                dropped_frames=0,
                get_latest_frame_with_ts=lambda: (False, None, 0.0),
            )
            eng.health_worker = types.SimpleNamespace(  # type: ignore[assignment]
                set_context=lambda *_a, **_kw: None,
                stop=lambda: None,
                get_latest=lambda: (
                    (True, False, False, True, "cpu", False),
                    Alert("ok", "Hazır", "OK"),
                ),
            )

            eng.status_tick()
            self.assertFalse(eng._scrcpy_started)
            self.assertEqual(start_calls, 1)

            # Force retry window elapsed and verify second attempt succeeds
            eng._next_scrcpy_retry_ts = time.monotonic() - 0.1
            eng.status_tick()
            self.assertTrue(eng._scrcpy_started)
            self.assertEqual(start_calls, 2)
        finally:
            eng.shutdown()


class TestTokenAuthUX(unittest.TestCase):
    def test_token_whitespace_trim_and_html_login_form(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore
        from server.app import create_app

        fake_engine = types.SimpleNamespace(
            add_event_listener=lambda _cb: None,
            add_ack_listener=lambda _cb: None,
            get_latest_raw_frame=lambda: (None, 0, 0.0),
            on_controller_connected=lambda: None,
            on_controller_reconnected=lambda: None,
            on_controller_disconnected=lambda: None,
        )
        app = create_app(
            fake_engine,  # type: ignore[arg-type]
            port=8000,
            session_token="secret123",
            allow_lan=True,
        )
        client = TestClient(app)

        # Browser without token gets 401 HTML token form instead of raw JSON
        r_html = client.get("/", headers={"Accept": "text/html"})
        self.assertEqual(r_html.status_code, 401)
        self.assertIn("<form", r_html.text)

        # Token with accidental whitespace works and sets SameSite=lax cookie
        r_tok = client.get("/?token=%20secret123%20", follow_redirects=False)
        self.assertEqual(r_tok.status_code, 302)
        set_cookie = r_tok.headers.get("set-cookie", "").lower()
        self.assertIn("neo_session=secret123", set_cookie)
        self.assertIn("samesite=lax", set_cookie)


if __name__ == "__main__":
    unittest.main()
