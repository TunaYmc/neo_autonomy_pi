"""Phase 3 regression tests: non-blocking loop, BlackBox bounded RAM/SD safety, flock, ADB lock-free cleanup, HealthGuard cache."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from config import AppConfig
from core.adb_bridge import ADBBridge
from core.blackbox import BlackBoxRecorder, BlackBoxSample, _PendingIncident
from core.health_guard import HealthGuard
from engine.detector import ensure_ncnn_model
from engine.flight_engine import FlightEngine
from engine.process_lock import acquire_process_lock, release_process_lock
from engine.profile_store import AsyncProfileSaver


class Phase3BlackBoxTests(unittest.TestCase):
    def test_5000_samples_keep_summary_deques_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig()
            cfg.blackbox_logs_dir = "logs"
            rec = BlackBoxRecorder(cfg, base_dir=Path(tmp))
            rec.start_session({"profile": "BALANCED"})
            try:
                for i in range(5000):
                    s = BlackBoxSample(
                        timestamp_ms=1000 + i,
                        dt_ms=16.0,
                        frame_age_ms=20.0,
                        yolo_inf_ms=50.0,
                        adb_write_ms=2.0,
                        dropped_frames=0,
                        flight_mode="CIRCLE",
                        err_dist=0.1,
                        proc_cpu_pct=40.0,
                        proc_ram_mb=200.0,
                        sys_ram_pct=30.0,
                    )
                    rec._process_sample(s, None)

                for attr in (
                    "_dt_samples",
                    "_inf_samples",
                    "_adb_samples",
                    "_age_samples",
                    "_jerk_samples",
                    "_circle_err_dist_samples",
                    "_proc_cpu_samples",
                    "_proc_ram_samples",
                    "_sys_ram_samples",
                ):
                    self.assertLessEqual(len(getattr(rec, attr)), 2000, attr)
                self.assertEqual(rec._sample_count, 5000)
            finally:
                report = rec.stop_session()
                self.assertIsNotNone(report)
                self.assertTrue(report.is_file())

    def test_incident_cap_and_oserror_tolerance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig()
            rec = BlackBoxRecorder(cfg, base_dir=Path(tmp))
            rec.start_session({"profile": "BALANCED"})
            try:
                for i in range(40):
                    pending = _PendingIncident(
                        event_type="MANUAL_BOOKMARK",
                        reason=f"test-{i}",
                        trigger_ts_ms=1_700_000_000_000 + i * 10,
                        post_deadline_mono=0.0,
                        pre_frames=[],
                    )
                    rec._write_incident_to_disk(pending)
                self.assertEqual(rec._written_incidents_count, 30)
                incidents = list((rec.session_dir / "incidents").iterdir())
                self.assertEqual(len(incidents), 30)

                # Simulate disk full / read-only OSError on incident write
                rec._written_incidents_count = 0
                pending_err = _PendingIncident(
                    event_type="MANUAL_BOOKMARK",
                    reason="oserror",
                    trigger_ts_ms=1_700_000_001_000,
                    post_deadline_mono=0.0,
                    pre_frames=[(1, b"abc")],
                )
                with mock.patch.object(Path, "mkdir", side_effect=OSError("disk full")):
                    rec._write_incident_to_disk(pending_err)
                self.assertEqual(rec._written_incidents_count, 0)
            finally:
                rec.stop_session()


class Phase3ProcessLockTests(unittest.TestCase):
    @unittest.skipIf(os.name != "posix", "POSIX flock test")
    def test_flock_blocks_concurrent_acquire_and_releases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock_path = acquire_process_lock(root)
            try:
                # Even if PID text is overwritten with a dead PID, flock must still block
                lock_path.write_text("999999", encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    acquire_process_lock(root)
            finally:
                release_process_lock(lock_path)
            lock2 = acquire_process_lock(root)
            release_process_lock(lock2)
            self.assertFalse(lock2.exists())


class Phase3ADBAndHealthTests(unittest.TestCase):
    def test_finalize_scrcpy_control_runs_outside_lock(self) -> None:
        bridge = ADBBridge()
        fake_sock = mock.MagicMock()
        fake_proc = mock.MagicMock()
        bridge._scrcpy_ctrl_sock = fake_sock
        bridge._scrcpy_ctrl_port = 27183
        bridge._scrcpy_ctrl_proc = fake_proc

        lock_was_free = []

        def check_lock(*_args, **_kwargs):
            acquired = bridge._lock.acquire(blocking=False)
            lock_was_free.append(acquired)
            if acquired:
                bridge._lock.release()
            return mock.MagicMock(returncode=0)

        with bridge._lock:
            sock, port, proc = bridge._detach_scrcpy_control_locked()
        with mock.patch("core.adb_bridge.subprocess.run", side_effect=check_lock):
            bridge._finalize_scrcpy_control(sock, port, proc)

        self.assertEqual(lock_was_free, [True])
        fake_sock.close.assert_called_once()
        fake_proc.terminate.assert_called_once()

    def test_health_guard_battery_cache_per_serial_and_stale_expiry(self) -> None:
        HealthGuard._battery_cache.clear()
        with mock.patch(
            "core.health_guard.subprocess.run",
            side_effect=[
                mock.MagicMock(stdout="level: 88\n"),
                mock.MagicMock(stdout="level: 42\n"),
            ],
        ):
            self.assertEqual(HealthGuard.get_battery_level("SER_A"), 88)
            self.assertEqual(HealthGuard.get_battery_level("SER_B"), 42)

        # Backdate SER_A beyond 60s; failed ADB must return None instead of stale 88%
        HealthGuard._battery_cache["SER_A"] = (88, time.monotonic() - 120.0)
        with mock.patch(
            "core.health_guard.subprocess.run",
            side_effect=FileNotFoundError("adb offline"),
        ):
            self.assertIsNone(HealthGuard.get_battery_level("SER_A"))


class Phase3EngineAndDetectorTests(unittest.TestCase):
    def test_async_profile_saver_debounces_and_flushes_on_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cal.json"
            saver = AsyncProfileSaver(debounce_sec=0.2)
            saver.schedule(path, {"v": 1})
            saver.schedule(path, {"v": 2})
            saver.close(timeout=2.0)
            self.assertTrue(path.is_file())
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"v": 2})

    def test_engine_reconnect_deferred_and_is_touch_active_property_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig()
            cfg.calibration_profile_path = str(Path(tmp) / "cal.json")
            cfg.blackbox_logs_dir = str(Path(tmp) / "bb")
            engine = FlightEngine(cfg, load_models_async=False, start_workers=False)
            try:
                engine.frame_source = mock.MagicMock(
                    last_frame_is_stale=False, last_fresh_frame_ts=0.0, dropped_frames=0
                )
                engine.frame_source.get_latest_frame_with_ts.return_value = (False, None, 0.0)
                engine.dualsense = mock.MagicMock()
                engine.dualsense.poll.return_value = (0.0, 0.0, 0.0, 0.0, False)
                engine.dualsense.consume_estop_event.return_value = False
                engine.dualsense.consume_disconnect_event.return_value = True
                engine.dualsense.consume_override_event.return_value = False
                engine.dualsense.consume_bookmark_event.return_value = False
                engine.demo_source = mock.MagicMock(is_demo_mode=False)

                # Must not raise TypeError: 'bool' object is not callable
                engine.step_tick()

                # on_controller_reconnected must defer publish to engine thread
                with mock.patch.object(engine, "_publish_snapshot") as pub:
                    engine.on_controller_reconnected()
                    pub.assert_not_called()
                    self.assertTrue(engine._reconnect_pending.is_set())
                    engine.step_tick()
                    self.assertFalse(engine._reconnect_pending.is_set())
                    pub.assert_called()
            finally:
                engine.shutdown()

    def test_detector_warns_on_ncnn_imgsz_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ncnn_dir = Path(tmp) / "yolov8n_ncnn_model"
            ncnn_dir.mkdir()
            (ncnn_dir / "model.ncnn.param").write_text("param", encoding="utf-8")
            (ncnn_dir / "model.ncnn.bin").write_bytes(b"bin")
            (ncnn_dir / "metadata.yaml").write_text("imgsz:\n- 416\n- 416\n", encoding="utf-8")
            pt_path = str(Path(tmp) / "yolov8n.pt")

            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                resolved = ensure_ncnn_model(pt_path, use_ncnn=True, imgsz=320, models_dir=tmp)
            self.assertEqual(resolved, str(ncnn_dir))
            self.assertIn("imgsz=416", buf.getvalue())
            self.assertIn("imgsz=320", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
