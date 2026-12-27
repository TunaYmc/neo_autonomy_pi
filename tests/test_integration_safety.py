"""End-to-end integration safety tests and scripts/pi_preflight.py unit tests."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from config import AppConfig
from core.desktop_workers import InferenceWorker
from core.dualsense_guard import DualSenseGuard
from core.vision_tracker import Detection, TrackResult
from engine.flight_engine import FlightEngine
from server.app import MAX_VIDEO_CLIENTS, MAX_WS_MSG_BYTES, create_app
from server.video import PreviewEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_preflight_module():
    path = PROJECT_ROOT / "scripts" / "pi_preflight.py"
    spec = importlib.util.spec_from_file_location("pi_preflight", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pi_preflight"] = mod
    spec.loader.exec_module(mod)
    return mod


class IntegrationDualSenseEngineTests(unittest.TestCase):
    def _make_engine(self, tmp: str) -> FlightEngine:
        cfg = AppConfig()
        cfg.calibration_profile_path = str(Path(tmp) / "cal.json")
        cfg.blackbox_logs_dir = str(Path(tmp) / "bb")
        eng = FlightEngine(cfg, load_models_async=False, start_workers=False)
        eng.frame_source = mock.MagicMock(
            last_frame_is_stale=False, last_fresh_frame_ts=0.0, dropped_frames=0
        )
        eng.frame_source.get_latest_frame_with_ts.return_value = (False, None, 0.0)
        eng.demo_source = mock.MagicMock(is_demo_mode=False)
        return eng

    def test_real_dualsense_override_estop_and_manual_disconnect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = self._make_engine(tmp)
            try:
                guard = DualSenseGuard(
                    deadzone=eng.config.dualsense_deadzone,
                    estop_button_index=eng.config.dualsense_estop_button,
                    triangle_button_index=eng.config.dualsense_triangle_button,
                )
                eng.dualsense = guard

                state = {"rx": 0.0, "btn1": 0, "raise": False}

                class _FakePad:
                    def get_name(self) -> str:
                        return "Sony DualSense Wireless Controller"

                    def get_init(self) -> bool:
                        return True

                    def get_numaxes(self) -> int:
                        if state["raise"]:
                            raise RuntimeError("usb unplugged")
                        return 6

                    def get_axis(self, idx: int) -> float:
                        if idx == 3:
                            return state["rx"]
                        if idx in (2, 5):
                            return -1.0
                        return 0.0

                    def get_numbuttons(self) -> int:
                        return 10

                    def get_button(self, idx: int) -> int:
                        return state["btn1"] if idx == 1 else 0

                fake_pygame = types.SimpleNamespace(
                    error=RuntimeError,
                    event=types.SimpleNamespace(pump=lambda: None),
                    joystick=types.SimpleNamespace(get_count=lambda: 1),
                )
                guard.joystick = _FakePad()
                guard._evdev_device = None
                guard._connected = True

                # 1. Right-stick override during active tracking -> MANUAL
                eng._is_tracking = True
                eng._flight_mode = "FOLLOW"
                guard.set_autonomous_active(True)
                state["rx"] = 0.85
                with (
                    mock.patch("core.dualsense_guard.pygame", fake_pygame),
                    mock.patch("core.dualsense_guard.os.sys.platform", "linux"),
                    mock.patch.object(eng.adb, "release_touch", return_value=True) as rel,
                ):
                    eng.step_tick()
                self.assertFalse(eng._is_tracking)
                self.assertEqual(eng._flight_mode, "MANUAL")
                rel.assert_called()

                # 2. Circle button -> emergency_stop + emergency release
                state["rx"] = 0.0
                state["btn1"] = 1
                eng._is_tracking = True
                with (
                    mock.patch("core.dualsense_guard.pygame", fake_pygame),
                    mock.patch("core.dualsense_guard.os.sys.platform", "linux"),
                    mock.patch.object(eng.adb, "release_touch", return_value=True) as rel,
                ):
                    eng.step_tick()
                self.assertFalse(eng._is_tracking)
                rel.assert_called_with(emergency=True)

                # 3. MANUAL active + disconnect exception -> emergency release
                state["btn1"] = 0
                state["rx"] = 0.70
                guard._connected = True
                guard._manual_was_active = True
                guard._prev_estop_pressed = False
                eng._last_ds_sticks = (0.0, 0.0, 0.70, 0.0, True)
                state["raise"] = True
                with (
                    mock.patch("core.dualsense_guard.pygame", fake_pygame),
                    mock.patch("core.dualsense_guard.os.sys.platform", "linux"),
                    mock.patch.object(eng.adb, "release_touch", return_value=True) as rel,
                ):
                    eng.step_tick()
                rel.assert_called_with(emergency=True)
            finally:
                eng.shutdown()


class IntegrationInferenceWorkerEngineTests(unittest.TestCase):
    def test_five_consecutive_inference_errors_stop_tracking_with_critical_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig()
            cfg.calibration_profile_path = str(Path(tmp) / "cal.json")
            cfg.blackbox_logs_dir = str(Path(tmp) / "bb")
            eng = FlightEngine(cfg, load_models_async=False, start_workers=False)
            try:
                class _BrokenTracker:
                    config = cfg
                    models_ready = True

                    def update(self, _frame, frame_ts=0.0):
                        raise RuntimeError("ncnn boom")

                worker = InferenceWorker(_BrokenTracker())
                eng.inference_worker = worker
                worker.start()

                eng._is_tracking = True
                eng.demo_source = mock.MagicMock(is_demo_mode=False)
                eng.dualsense = mock.MagicMock()
                eng.dualsense.poll.return_value = (0.0, 0.0, 0.0, 0.0, False)
                eng.dualsense.consume_estop_event.return_value = False
                eng.dualsense.consume_disconnect_event.return_value = False
                eng.dualsense.consume_override_event.return_value = False
                eng.dualsense.consume_bookmark_event.return_value = False

                frame = np.zeros((180, 320, 3), dtype=np.uint8)
                with mock.patch.object(eng.adb, "release_touch", return_value=True) as rel:
                    for i in range(5):
                        worker.submit_frame(frame, frame_ts=time.monotonic())
                        deadline = time.monotonic() + 1.0
                        while worker.get_error_stats()[1] < i + 1 and time.monotonic() < deadline:
                            time.sleep(0.01)
                    eng.frame_source = mock.MagicMock(
                        last_frame_is_stale=False, last_fresh_frame_ts=time.monotonic(), dropped_frames=0
                    )
                    eng.frame_source.get_latest_frame_with_ts.return_value = (True, frame, time.monotonic())
                    eng.step_tick()

                err_cnt, consec, failed, last_err = worker.get_error_stats()
                self.assertTrue(failed)
                self.assertGreaterEqual(consec, 5)
                self.assertIn("ncnn boom", last_err)
                self.assertFalse(eng._is_tracking)
                self.assertTrue(bool(eng._critical_overlay))
                rel.assert_called_with(emergency=True)
            finally:
                eng.inference_worker.stop()
                eng.shutdown()


class IntegrationServerSecurityTests(unittest.TestCase):
    def test_lan_csrf_video_cap_and_oversized_ws_1009(self) -> None:
        from starlette.testclient import TestClient
        from starlette.websockets import WebSocketDisconnect

        engine = mock.MagicMock()
        engine.config = AppConfig()
        engine.get_state_snapshot.return_value = {"seq": 1}
        engine.auto_calibrate_from_frame.return_value = {"ok": False, "message": "x"}
        engine.get_latest_raw_frame.return_value = (None, 0, 0.0)

        app = create_app(engine, port=8000, session_token="sectok", allow_lan=True)
        client = TestClient(app)
        client.get("/?token=sectok", headers={"host": "192.168.1.50:8000"}, follow_redirects=False)

        for ep in ("/api/shutdown", "/api/calibrate/auto"):
            resp = client.post(
                ep,
                headers={"host": "192.168.1.50:8000", "origin": "http://evil.local:8000"},
            )
            self.assertEqual(resp.status_code, 403, ep)

        with mock.patch("server.video.PreviewEncoder.get_stats", return_value={"clients": MAX_VIDEO_CLIENTS}):
            self.assertEqual(
                client.get("/video", headers={"host": "192.168.1.50:8000"}).status_code,
                429,
            )

        with client.websocket_connect(
            "/ws",
            headers={"host": "192.168.1.50:8000", "origin": "http://192.168.1.50:8000"},
        ) as ws:
            ws.send_text("x" * (MAX_WS_MSG_BYTES + 10))
            with self.assertRaises(WebSocketDisconnect) as ctx:
                for _ in range(5):
                    ws.receive_text()
            self.assertEqual(ctx.exception.code, 1009)


class IntegrationPreviewEncoderTests(unittest.TestCase):
    def test_preview_encoder_thread_survives_encode_exception(self) -> None:
        seq = {"n": 0}
        frame = np.zeros((180, 320, 3), dtype=np.uint8)

        def getter():
            seq["n"] += 1
            return (frame, seq["n"], time.monotonic())

        enc = PreviewEncoder(getter, target_fps=60.0)
        enc.add_client()
        call_count = {"n": 0}
        import cv2

        orig_imencode = cv2.imencode

        def flaky_imencode(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("encode glitch")
            return orig_imencode(*args, **kwargs)

        try:
            with mock.patch("server.video.cv2.imencode", side_effect=flaky_imencode):
                enc.start()
                deadline = time.monotonic() + 1.0
                while enc.get_latest_jpeg()[0] is None and time.monotonic() < deadline:
                    time.sleep(0.02)

            self.assertTrue(enc._thread is not None and enc._thread.is_alive())
            self.assertGreaterEqual(call_count["n"], 2)
            self.assertIsNotNone(enc.get_latest_jpeg()[0])
        finally:
            enc.stop()


class PreflightUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pf = _load_preflight_module()

    def test_scrcpy_numeric_version_checks(self) -> None:
        with mock.patch.object(self.pf.shutil, "which", return_value="/usr/bin/scrcpy"):
            self.assertEqual(self.pf.check_scrcpy_version(lambda _: (0, "scrcpy 2.0")).status, "FAIL")
            self.assertEqual(self.pf.check_scrcpy_version(lambda _: (0, "scrcpy 2.1")).status, "WARN")
            self.assertEqual(self.pf.check_scrcpy_version(lambda _: (0, "scrcpy 2.10")).status, "WARN")
            self.assertEqual(self.pf.check_scrcpy_version(lambda _: (0, "scrcpy 3.1")).status, "OK")
            self.assertEqual(self.pf.check_scrcpy_version(lambda _: (0, "scrcpy 4.0")).status, "OK")

    def test_models_ncnn_imgsz_match_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ncnn = root / "models" / "yolov8n_ncnn_model"
            ncnn.mkdir(parents=True)
            (ncnn / "model.ncnn.param").write_text("p", encoding="utf-8")
            (ncnn / "model.ncnn.bin").write_bytes(b"b")
            (ncnn / "metadata.yaml").write_text("imgsz:\n- 416\n- 416\n", encoding="utf-8")

            self.assertEqual(self.pf.check_models(root, expected_imgsz=416).status, "OK")
            self.assertEqual(self.pf.check_models(root, expected_imgsz=320).status, "WARN")

    def test_adb_states_and_throttled_undervoltage(self) -> None:
        with mock.patch.object(self.pf.shutil, "which", return_value="/usr/bin/adb"):
            self.assertEqual(
                self.pf.check_adb_and_device(lambda _: (0, "List of devices attached\n\n")).status,
                "WARN",
            )
            self.assertEqual(
                self.pf.check_adb_and_device(lambda _: (0, "List of devices attached\nabc unauthorized\n")).status,
                "FAIL",
            )
            def ok_runner(cmd):
                if "devices" in cmd:
                    return (0, "List of devices attached\nabc device\n")
                if "battery" in cmd:
                    return (0, "level: 77\n")
                return (0, "mWakefulness=Awake\n")
            res = self.pf.check_adb_and_device(ok_runner)
            self.assertEqual(res.status, "OK")
            self.assertIn("pil=77%", res.detail)

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp) / "temp"
            mp = Path(tmp) / "meminfo"
            tp.write_text("55000\n", encoding="utf-8")
            mp.write_text("MemTotal: 4000000 kB\nMemAvailable: 2500000 kB\n", encoding="utf-8")
            with mock.patch.object(self.pf.shutil, "which", return_value="/usr/bin/vcgencmd"):
                uv = self.pf.check_thermal_ram_throttle(tp, mp, lambda _: (0, "throttled=0x1"))
                self.assertEqual(uv.status, "FAIL")
                self.assertIn("DÜŞÜK_VOLTAJ", uv.detail)

    def test_main_exit_codes(self) -> None:
        with mock.patch.object(
            self.pf, "run_all_checks", return_value=[self.pf.CheckResult("A", "OK", "ok")]
        ):
            self.assertEqual(self.pf.main([]), 0)
        with mock.patch.object(
            self.pf, "run_all_checks", return_value=[self.pf.CheckResult("A", "FAIL", "bad")]
        ):
            self.assertEqual(self.pf.main([]), 1)


if __name__ == "__main__":
    unittest.main()
