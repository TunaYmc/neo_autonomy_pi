"""Unit tests for Qt-free FlightEngine, schema, profile store, and hardened InferenceWorker."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest

import numpy as np

if "pygame" not in sys.modules and importlib.util.find_spec("pygame") is None:
    fake_pygame = types.ModuleType("pygame")
    fake_pygame.get_init = lambda: True  # type: ignore[attr-defined]
    fake_pygame.init = lambda: None  # type: ignore[attr-defined]
    fake_pygame.event = types.SimpleNamespace(pump=lambda: None)  # type: ignore[attr-defined]
    fake_pygame.joystick = types.SimpleNamespace(  # type: ignore[attr-defined]
        JoystickType=object,
        get_init=lambda: True,
        init=lambda: None,
        quit=lambda: None,
        get_count=lambda: 0,
    )
    sys.modules["pygame"] = fake_pygame

if "mss" not in sys.modules and importlib.util.find_spec("mss") is None:
    fake_mss = types.ModuleType("mss")
    fake_mss.mss = lambda: None  # type: ignore[attr-defined]
    sys.modules["mss"] = fake_mss

if "ultralytics" not in sys.modules and importlib.util.find_spec("ultralytics") is None:
    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = object  # type: ignore[attr-defined]
    sys.modules["ultralytics"] = fake_ultra

if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))  # type: ignore[attr-defined]
    sys.modules["torch"] = fake_torch

from config import AppConfig
from core.adb_bridge import ADBBridge
from core.blackbox import BlackBoxRecorder
from core.desktop_workers import InferenceWorker
from core.health_guard import Alert, HealthGuard
from core.pd_controller import PDController
from core.vision_tracker import Detection, TrackResult, VisionTracker
from engine.commands import Command
from engine.flight_engine import FlightEngine
from engine.frame_source import AutoFallbackFrameSource, DirectStreamSource
from engine.profile_store import load_profile, save_profile_atomic
from engine.settings_schema import SETTINGS_KEYS, get_default_settings_dict, validate_settings_dict


class _SpyADB:
    def __init__(self, dual_touch: bool = True, dual_ok: bool = True) -> None:
        self.supports_dual_touch = dual_touch
        self.dual_ok = dual_ok
        self.is_estop_latched = False
        self.release_calls: list[bool] = []
        self.dual_calls: list[tuple] = []
        self.single_calls: list[tuple] = []
        self.clear_latch_calls = 0

    def release_touch(self, emergency: bool = False) -> bool:
        self.release_calls.append(emergency)
        if emergency:
            self.is_estop_latched = True
        return True

    def clear_estop_latch(self) -> None:
        self.is_estop_latched = False
        self.clear_latch_calls += 1

    def send_dual_touch(self, left_xy, right_xy, fw: int, fh: int, autonomous: bool = True) -> bool:
        self.dual_calls.append((left_xy, right_xy, fw, fh, autonomous))
        return self.dual_ok

    def send_touch_move(self, x: int, y: int, fw: int, fh: int, autonomous: bool = True):
        self.single_calls.append((x, y, fw, fh, autonomous))
        return (True, x, y)

    def close(self) -> None:
        pass


class _FakeDualSense:
    def __init__(self) -> None:
        self.deadzone = 0.12
        self.rth_hold_sec = 0.8
        self.bookmark_debounce_sec = 0.5
        self.estop_button_index = 1
        self.pilot_save_button_index = 2
        self.triangle_button_index = 3
        self.rth_button_index = 9
        self._connected = True
        self.auto_active = False

    def set_manual_sticks_callback(self, _cb) -> None:
        pass

    def is_connected(self) -> bool:
        return self._connected

    def set_autonomous_active(self, active: bool) -> None:
        self.auto_active = active

    def poll(self):
        return (0.0, 0.0, 0.0, 0.0, False)

    def consume_estop_event(self) -> bool:
        return False

    def consume_disconnect_event(self) -> bool:
        return False

    def consume_override_event(self) -> bool:
        return False

    def consume_bookmark_event(self) -> bool:
        return False

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class _FakeFrameSource:
    def __init__(self, fw: int = 1280, fh: int = 720, demo: bool = False) -> None:
        self._demo = demo
        self._running = True
        self._stale = False
        self._fresh_ts = time.monotonic()
        self._dropped = 0
        self.frame = np.zeros((fh, fw, 3), dtype=np.uint8)
        self.ok = True

    @property
    def is_demo_mode(self) -> bool:
        return self._demo

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_frame_is_stale(self) -> bool:
        return self._stale

    @property
    def last_fresh_frame_ts(self) -> float:
        return self._fresh_ts

    @property
    def dropped_frames(self) -> int:
        return self._dropped

    def start(self) -> bool:
        self._running = True
        return True

    def stop(self) -> None:
        self._running = False

    def close(self) -> None:
        self._running = False

    def get_latest_frame_with_ts(self):
        return (self.ok, self.frame, time.monotonic())


class _FakeDemoSource(_FakeFrameSource):
    def __init__(self) -> None:
        super().__init__(demo=False)

    def start_file(self, _path: str) -> bool:
        self._demo = True
        return True

    def stop(self) -> None:
        self._demo = False


class _FakeBlackBox:
    def __init__(self) -> None:
        self.is_active = False
        self.bookmark_count = 0
        self.samples: list = []

    def start_session(self, _meta: dict) -> None:
        self.is_active = True

    def stop_session(self) -> None:
        self.is_active = False

    def submit_sample(self, sample, _frame) -> None:
        self.samples.append(sample)

    def trigger_incident(self, _kind: str, _reason: str) -> None:
        self.bookmark_count += 1


class _SpyTracker:
    def __init__(self) -> None:
        self.models_ready = True
        self.device = "CPU"
        self.locked_track_id: int | None = None
        self.target_area: float | None = None
        self.target_height: float | None = None
        self.alpha_pos = 0.25
        self.alpha_area = 0.12
        self.distance_offset = 0
        self.yaw_search = False
        self.ego_px = 0.0
        self.raise_on_update = False

    def load_model(self) -> None:
        self.models_ready = True
        self.load_model_called = getattr(self, "load_model_called", 0) + 1

    def warmup_models_async(self) -> None:
        self.warmup_called = getattr(self, "warmup_called", 0) + 1

    def set_ema_alphas(self, a_pos: float, a_area: float) -> None:
        self.alpha_pos = a_pos
        self.alpha_area = a_area

    def set_relative_distance_offset(self, offset: int) -> None:
        self.distance_offset = offset

    def set_yaw_search_active(self, active: bool) -> None:
        self.yaw_search = active

    def set_ego_motion_px(self, px: float) -> None:
        self.ego_px = px

    def clear_target(self) -> None:
        self.locked_track_id = None
        self.target_area = None
        self.target_height = None

    def select_target_at(self, _fx: float, _fy: float):
        det = Detection(track_id=3, cls_id=0, label="person", conf=0.9, x1=500, y1=200, x2=600, y2=400)
        self.locked_track_id = 3
        self.target_area = float(det.area)
        self.target_height = float(det.height)
        return det

    def select_roi(self, x1: float, y1: float, x2: float, y2: float):
        det = Detection(track_id=99, cls_id=-1, label="ROI", conf=1.0, x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2))
        self.locked_track_id = 99
        self.target_area = float(det.area)
        self.target_height = float(det.height)
        return det

    def update(self, _frame, frame_ts: float = 0.0) -> TrackResult:
        if self.raise_on_update:
            raise RuntimeError("boom inference")
        det = (
            Detection(track_id=self.locked_track_id, cls_id=0, label="person", conf=0.9, x1=500, y1=200, x2=600, y2=400)
            if self.locked_track_id is not None
            else None
        )
        return TrackResult(
            detections=[det] if det is not None else [],
            locked_target=det,
            target_lost=False,
            missing_duration_sec=0.0,
            smooth_cx=550.0 if det is not None else None,
            smooth_cy=300.0 if det is not None else None,
            smooth_area=20000.0 if det is not None else None,
            smooth_height=200.0 if det is not None else None,
            seq=1,
            frame_ts=frame_ts or time.monotonic(),
            track_state="LOCKED" if det is not None else "STANDBY",
        )


class _FakeInferenceWorker(InferenceWorker):
    def __init__(self, tracker) -> None:
        super().__init__(tracker)
        self.next_res: TrackResult | None = None

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def submit_frame(self, frame: np.ndarray, frame_ts: float = 0.0) -> None:
        pass

    def get_latest_result(self):
        if self.next_res is not None:
            return (self.next_res, 4.2, time.monotonic())
        return (self._tracker.update(np.zeros((10, 10, 3), dtype=np.uint8), frame_ts=time.monotonic()), 4.2, time.monotonic())


class _FakeHealthWorker:
    def __init__(self) -> None:
        self.phone_ok = True
        self.ds_ok = True
        self.is_demo = False
        self.landscape_ok = True
        self.dual_touch = True
        self.alert = Alert("ok", "Hazır", "Sistem hazır.")

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def set_context(self, *_args, **_kwargs) -> None:
        pass

    def get_latest(self):
        return (
            (self.phone_ok, self.ds_ok, self.is_demo, self.landscape_ok, "CPU", self.dual_touch),
            self.alert,
        )


class _FakeCaptureWorker:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


def _make_engine(tmp_dir: str, dual_touch: bool = True, dual_ok: bool = True):
    cfg = AppConfig()
    cfg.calibration_profile_path = str(Path(tmp_dir) / "calibration_profile.json")
    adb = _SpyADB(dual_touch=dual_touch, dual_ok=dual_ok)
    tracker = _SpyTracker()
    src = _FakeFrameSource(1280, 720)
    demo = _FakeDemoSource()
    inf_w = _FakeInferenceWorker(tracker)
    hw = _FakeHealthWorker()
    bb = _FakeBlackBox()
    ds = _FakeDualSense()
    eng = FlightEngine(
        cfg,
        adb=adb,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        dualsense=ds,  # type: ignore[arg-type]
        health=HealthGuard(cfg),
        blackbox=bb,  # type: ignore[arg-type]
        frame_source=src,
        demo_source=demo,  # type: ignore[arg-type]
        capture_worker=_FakeCaptureWorker(),  # type: ignore[arg-type]
        inference_worker=inf_w,
        health_worker=hw,  # type: ignore[arg-type]
        load_models_async=False,
        start_workers=False,
    )
    return eng, adb, tracker, src, inf_w, hw


class TestFlightEngine(unittest.TestCase):
    def test_step_transitions_and_recalibrate_and_mode_drop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, _adb, _tr, _src, _iw, _hw = _make_engine(tmp)
            acks = []
            eng.add_ack_listener(acks.append)

            eng.status_tick()
            self.assertEqual(eng.get_state_snapshot()["step"], 2)

            # Calibrate right and left centers -> step 3
            eng.enqueue_command(Command(1, "calibrate_side", {"side": "RIGHT"}))
            eng.enqueue_command(Command(2, "canvas_click", {"fx": 1000, "fy": 540, "fw": 1280, "fh": 720}))
            eng.enqueue_command(Command(3, "calibrate_side", {"side": "LEFT"}))
            eng.enqueue_command(Command(4, "canvas_click", {"fx": 280, "fy": 540, "fw": 1280, "fh": 720}))
            eng.step_tick()
            self.assertEqual(eng.get_state_snapshot()["step"], 3)

            # Select target -> step 4
            eng.enqueue_command(Command(5, "canvas_click", {"fx": 550, "fy": 300, "fw": 1280, "fh": 720}))
            eng.step_tick()
            self.assertEqual(eng.get_state_snapshot()["step"], 4)

            # Recalibrate -> resets custom centers & drops to step 2
            eng._sync_default_joystick_geometry = lambda *_a: None  # type: ignore[method-assign]
            eng.enqueue_command(Command(6, "recalibrate", {}))
            eng.step_tick()
            snap = eng.get_state_snapshot()
            self.assertEqual(snap["step"], 2)
            self.assertIsNone(snap["joystick"]["right"]["center"])
            self.assertIsNone(snap["joystick"]["left"]["center"])

            # Calibrate only right in FOLLOW -> step 3; switching to CIRCLE without left drops to step 2
            eng.enqueue_command(Command(7, "calibrate_side", {"side": "RIGHT"}))
            eng.enqueue_command(Command(8, "canvas_click", {"fx": 1000, "fy": 540, "fw": 1280, "fh": 720}))
            eng.step_tick()
            self.assertEqual(eng.get_state_snapshot()["step"], 3)
            eng.enqueue_command(Command(9, "set_flight_mode", {"mode": "CIRCLE"}))
            eng.step_tick()
            self.assertEqual(eng.get_state_snapshot()["step"], 2)
            eng.shutdown()

    def test_presets_speed_limit_safe_mode_and_radius_clamping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, _adb, tr, _src, _iw, _hw = _make_engine(tmp)
            acks = []
            eng.add_ack_listener(acks.append)

            eng.enqueue_command(Command(1, "set_flight_profile", {"profile": "CINEMATIC"}))
            eng.step_tick()
            self.assertAlmostEqual(eng.pd.kp_roll, 0.95)
            self.assertAlmostEqual(eng.pd.kp_pitch, 180.0)
            self.assertAlmostEqual(tr.alpha_pos, 0.20)

            eng.enqueue_command(Command(2, "set_flight_profile", {"profile": "DYNAMIC"}))
            eng.step_tick()
            self.assertAlmostEqual(eng.pd.kp_roll, 1.60)
            self.assertAlmostEqual(eng.pd.kp_pitch, 270.0)
            self.assertAlmostEqual(tr.alpha_area, 0.25)

            # Safe mode speed clamp (80 -> 50)
            eng.enqueue_command(Command(3, "set_max_speed", {"pct": 80}))
            eng.step_tick()
            self.assertEqual(eng.get_state_snapshot()["max_speed"], 50)
            self.assertEqual(acks[-1].reason, "clamped_to_safe_mode")

            # Radius clamping (9 -> 10, 600 -> 500)
            eng.enqueue_command(Command(4, "set_joystick_radius", {"side": "RIGHT", "radius_px": 9}))
            eng.enqueue_command(Command(5, "set_joystick_radius", {"side": "LEFT", "radius_px": 600}))
            eng.step_tick()
            snap = eng.get_state_snapshot()
            self.assertEqual(snap["joystick"]["right"]["radius_px"], 10)
            self.assertEqual(snap["joystick"]["left"]["radius_px"], 500)
            self.assertTrue(acks[-2].data["clamped"])
            self.assertTrue(acks[-1].data["clamped"])
            eng.shutdown()

    def test_center_validation_and_roi_min_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, _adb, _tr, _src, _iw, _hw = _make_engine(tmp)
            acks = []
            eng.add_ack_listener(acks.append)
            eng.status_tick()

            # Portrait rejected
            eng.enqueue_command(Command(1, "canvas_click", {"fx": 200, "fy": 400, "fw": 400, "fh": 800}))
            # Invalid right joystick zone (too close to edge)
            eng.enqueue_command(Command(2, "calibrate_side", {"side": "RIGHT"}))
            eng.enqueue_command(Command(3, "canvas_click", {"fx": 1275, "fy": 715, "fw": 1280, "fh": 720}))
            eng.step_tick()
            self.assertEqual(acks[0].reason, "portrait_rejected")
            self.assertEqual(acks[2].reason, "invalid_joystick_zone")

            # Calibrate valid right -> step 3, then ROI < 20 px rejected
            eng.enqueue_command(Command(4, "canvas_click", {"fx": 1000, "fy": 540, "fw": 1280, "fh": 720}))
            eng.enqueue_command(Command(5, "roi_select", {"x1": 100, "y1": 100, "x2": 115, "y2": 115, "fw": 1280, "fh": 720}))
            eng.step_tick()
            self.assertEqual(acks[-1].reason, "roi_too_small")
            self.assertFalse(acks[-1].ok)
            eng.shutdown()

    def test_target_lost_frame_freeze_and_estop_latch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, adb, tr, src, iw, _hw = _make_engine(tmp)
            eng.status_tick()
            eng.step_tick()
            eng.enqueue_command(Command(1, "canvas_click", {"fx": 1000, "fy": 540, "fw": 1280, "fh": 720}))
            eng.enqueue_command(Command(2, "canvas_click", {"fx": 550, "fy": 300, "fw": 1280, "fh": 720}))
            eng.enqueue_command(Command(3, "toggle_tracking", {}))
            eng.step_tick()
            self.assertTrue(eng.get_state_snapshot()["tracking_active"])

            # Target lost -> hover + step 3
            iw.next_res = TrackResult(detections=[], locked_target=None, target_lost=True, missing_duration_sec=1.3)
            eng.step_tick()
            snap = eng.get_state_snapshot()
            self.assertFalse(snap["tracking_active"])
            self.assertEqual(snap["step"], 3)

            # Re-lock, start tracking, then emergency stop -> latch set, cleared on next start
            iw.next_res = None
            eng.enqueue_command(Command(4, "canvas_click", {"fx": 550, "fy": 300, "fw": 1280, "fh": 720}))
            eng.enqueue_command(Command(5, "toggle_tracking", {}))
            eng.step_tick()
            self.assertTrue(eng.get_state_snapshot()["tracking_active"])

            eng.request_emergency_stop()
            eng.step_tick()
            self.assertFalse(eng.get_state_snapshot()["tracking_active"])
            self.assertTrue(adb.is_estop_latched)
            self.assertIn(True, adb.release_calls)

            eng.enqueue_command(Command(6, "toggle_tracking", {}))
            eng.step_tick()
            self.assertFalse(adb.is_estop_latched)
            self.assertTrue(eng.get_state_snapshot()["tracking_active"])

            # Frame freeze stops tracking
            src._stale = True
            eng.health._last_frame_ts = time.monotonic() - 2.0
            eng.step_tick()
            self.assertFalse(eng.get_state_snapshot()["tracking_active"])
            eng.shutdown()

    def test_watchdog_and_dual_touch_drop_and_dedup_and_invalid_cmd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, adb, _tr, _src, _iw, _hw = _make_engine(tmp, dual_touch=True, dual_ok=False)
            acks = []
            eng.add_ack_listener(acks.append)
            eng.config.ui_watchdog_timeout_sec = 0.08
            eng.status_tick()
            eng.step_tick()

            # Calibrate both + select target
            eng.enqueue_command(Command(1, "calibrate_side", {"side": "RIGHT"}))
            eng.enqueue_command(Command(2, "canvas_click", {"fx": 1000, "fy": 540, "fw": 1280, "fh": 720}))
            eng.enqueue_command(Command(3, "calibrate_side", {"side": "LEFT"}))
            eng.enqueue_command(Command(4, "canvas_click", {"fx": 280, "fy": 540, "fw": 1280, "fh": 720}))
            eng.enqueue_command(Command(5, "canvas_click", {"fx": 550, "fy": 300, "fw": 1280, "fh": 720}))
            eng.enqueue_command(Command(6, "set_flight_mode", {"mode": "CIRCLE"}))
            eng.enqueue_command(Command(7, "toggle_tracking", {}))
            eng.step_tick()
            # CIRCLE mode with dual_ok=False stops tracking on dual-touch drop
            self.assertFalse(eng.get_state_snapshot()["tracking_active"])

            # FOLLOW also stops when a dual-touch command fails.
            eng.enqueue_command(Command(8, "set_flight_mode", {"mode": "FOLLOW"}))
            eng.enqueue_command(Command(9, "toggle_tracking", {}))
            eng.step_tick()
            self.assertFalse(eng.get_state_snapshot()["tracking_active"])
            self.assertEqual(len(adb.single_calls), 0)
            self.assertIn(True, adb.release_calls)
            adb.dual_ok = True
            eng._critical_overlay = ""  # Simulate an operator clearing the fault.
            eng.enqueue_command(Command(11, "toggle_tracking", {}))
            eng.step_tick()
            self.assertTrue(eng.get_state_snapshot()["tracking_active"])

            # Duplicate command id rejected
            rej = eng.enqueue_command(Command(9, "toggle_tracking", {}))
            self.assertIsNotNone(rej)
            self.assertEqual(rej.reason, "duplicate_id")  # type: ignore[union-attr]

            # Invalid command does not mutate state
            eng.enqueue_command(Command(10, "nonexistent_cmd", {}))
            eng.step_tick()
            self.assertEqual(acks[-1].reason, "unknown_command")
            self.assertTrue(eng.get_state_snapshot()["tracking_active"])

            # Watchdog triggers when heartbeat stops > ui_watchdog_timeout_sec
            eng.start_watchdog()
            eng._heartbeat_ts = time.monotonic() - 0.5
            time.sleep(0.15)
            self.assertFalse(eng._is_tracking)
            self.assertIn(True, adb.release_calls)
            eng.shutdown()

    def test_schema_keys_match_main_window_and_atomic_validation(self) -> None:
        mw_path = Path(__file__).resolve().parent.parent / "ui" / "main_window.py"
        if mw_path.is_file():
            src = mw_path.read_text(encoding="utf-8")
            tree = ast.parse(src)
            mw_keys = None
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == "_collect_settings_dict":
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
                            mw_keys = tuple(ast.literal_eval(k) for k in sub.value.keys)
                            break
            self.assertIsNotNone(mw_keys)
            self.assertEqual(
                set(SETTINGS_KEYS),
                set(mw_keys) | {"min_effective_stick", "circle_feedforward_yaw_gain"},  # type: ignore[arg-type]
            )

        # Atomic apply_settings validation
        ok, _cleaned, errors = validate_settings_dict(
            {"safe_mode_speed_limit": 0.6, "key_emergency_stop": ""}
        )
        self.assertFalse(ok)
        self.assertIn("key_emergency_stop", errors)
        defaults = get_default_settings_dict()
        ok2, cleaned2, errors2 = validate_settings_dict(defaults)
        self.assertTrue(ok2)
        self.assertEqual(errors2, {})
        self.assertEqual(set(cleaned2.keys()), set(SETTINGS_KEYS))

    def test_profile_store_compat_and_inference_worker_hardening(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "calibration_profile.json"
            sample = {
                "left_center": [280.0, 540.0],
                "right_center": [1000.0, 540.0],
                "left_center_ratio": [0.22, 0.75],
                "right_center_ratio": [0.78, 0.75],
                "left_radius": 120,
                "right_radius": 130,
                "flight_profile": "BALANCED",
                "follow_distance_pct": 14,
                "max_speed_pct": 50,
                "advanced_settings": {"safe_mode_enabled": True},
            }
            self.assertTrue(save_profile_atomic(p, sample))
            loaded = load_profile(p)
            self.assertEqual(loaded["right_radius"], 130)  # type: ignore[index]

        # InferenceWorker survives 5 exceptions and raises inference_failed flag
        tr = _SpyTracker()
        tr.raise_on_update = True
        worker = InferenceWorker(tr)  # type: ignore[arg-type]
        worker.start()
        try:
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            for _ in range(5):
                worker.submit_frame(frame)
                time.sleep(0.03)
            err_cnt, consec, failed, last_err = worker.get_error_stats()
            self.assertGreaterEqual(err_cnt, 5)
            self.assertGreaterEqual(consec, 5)
            self.assertTrue(failed)
            self.assertIn("boom", last_err)
            self.assertTrue(worker._thread.is_alive())  # type: ignore[union-attr]
        finally:
            worker.stop()

    def test_direct_stream_source_header_decode_stale_and_fallback(self) -> None:
        # 1. Strip 12-byte scrcpy codec meta and sync to 4-byte Annex-B start code
        raw = bytearray(b"h264\x00\x00\x05\x00\x00\x00\x02\xd0\x00\x00\x00\x01\x67\x42")
        payload = DirectStreamSource.strip_scrcpy_header(raw)
        self.assertEqual(payload, b"\x00\x00\x00\x01\x67\x42")

        # 2. Decode via PyAV-compatible codec mock and verify freeze/stale detection
        class _FakeAvFrame:
            def __init__(self, val: int) -> None:
                self._arr = np.full((360, 640, 3), val, dtype=np.uint8)

            def to_ndarray(self, format: str = "bgr24"):  # noqa: A002
                return self._arr

        class _FakeCodec:
            def parse(self, data: bytes):
                return [data] if data else []

            def decode(self, pkt: bytes):
                return [_FakeAvFrame(120)] if pkt else []

        src = DirectStreamSource()
        n = src.feed_h264_bytes(_FakeCodec(), b"\x00\x00\x00\x01\x65\x88")
        self.assertEqual(n, 1)
        ok, frame, _ts = src.get_latest_frame_with_ts()
        self.assertTrue(ok)
        self.assertEqual(frame.shape, (360, 640, 3))  # type: ignore[union-attr]
        self.assertFalse(src.last_frame_is_stale)

        # Simulate stream stall > 0.5s -> last_frame_is_stale becomes True
        src._last_fresh_frame_ts = time.monotonic() - 1.0
        self.assertTrue(src.last_frame_is_stale)

        # 3. AutoFallbackFrameSource falls back when primary.start() fails
        fallback_msgs: list[str] = []
        primary = DirectStreamSource(av_module=None)
        primary.start = lambda: False  # type: ignore[method-assign]
        primary.last_error = "no device"
        win_fb = _FakeFrameSource(1280, 720)
        win_fb._running = False
        auto = AutoFallbackFrameSource(primary, win_fb, on_fallback=fallback_msgs.append)
        self.assertTrue(auto.start())
        self.assertTrue(auto.using_fallback)
        self.assertTrue(win_fb.is_running)
        self.assertEqual(len(fallback_msgs), 1)

    def test_default_constructors_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig()
            cfg.calibration_profile_path = str(Path(tmp) / "calibration_profile.json")
            eng = FlightEngine(cfg, load_models_async=False, start_workers=False)
            try:
                snap = eng.get_state_snapshot()
                self.assertEqual(snap["schema_version"], 1)
                self.assertEqual(snap["step"], 1)
            finally:
                eng.shutdown()

    def test_async_model_loader_calls_load_model_and_warmup(self) -> None:
        self.assertTrue(hasattr(VisionTracker, "load_model"))
        self.assertTrue(hasattr(VisionTracker, "warmup_models_async"))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig()
            cfg.calibration_profile_path = str(Path(tmp) / "calibration_profile.json")
            adb = _SpyADB()
            tr = _SpyTracker()
            tr.models_ready = False
            eng = FlightEngine(
                cfg,
                adb=adb,  # type: ignore[arg-type]
                tracker=tr,  # type: ignore[arg-type]
                dualsense=_FakeDualSense(),  # type: ignore[arg-type]
                health=HealthGuard(cfg),
                blackbox=_FakeBlackBox(),  # type: ignore[arg-type]
                frame_source=_FakeFrameSource(),
                demo_source=_FakeDemoSource(),  # type: ignore[arg-type]
                capture_worker=_FakeCaptureWorker(),  # type: ignore[arg-type]
                inference_worker=_FakeInferenceWorker(tr),
                health_worker=_FakeHealthWorker(),  # type: ignore[arg-type]
                load_models_async=True,
                start_workers=False,
            )
            try:
                if eng._model_thread is not None:
                    eng._model_thread.join(timeout=2.0)
                self.assertEqual(getattr(tr, "load_model_called", 0), 1)
                self.assertEqual(getattr(tr, "warmup_called", 0), 1)
                self.assertIsNone(eng._model_load_error)
                self.assertTrue(tr.models_ready)
            finally:
                eng.shutdown()

    def test_loop_exception_resilience_and_queue_memory_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, adb, _tr, _src, _iw, _hw = _make_engine(tmp)
            eng._is_tracking = True
            calls = {"n": 0}
            orig_step = eng.step_tick

            def _flaky_step() -> None:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("transient tick boom")
                if calls["n"] >= 5:
                    eng._stop_event.set()
                orig_step()

            eng.step_tick = _flaky_step  # type: ignore[method-assign]
            eng.run_loop()
            self.assertGreaterEqual(calls["n"], 5)
            self.assertEqual(eng._loop_error_count, 1)
            self.assertFalse(eng._is_tracking)
            self.assertIn(True, adb.release_calls)

            # Queue & dt sample bounds over 1500 iterations
            for i in range(1500):
                eng._dt_samples_ms.append(16.0)
                eng.enqueue_command(Command(1000 + i, "recalibrate", {}))
            self.assertLessEqual(len(eng._dt_samples_ms), 512)
            self.assertLessEqual(len(eng._cmd_queue._recent_order), 1024)
            eng.shutdown()

    def test_real_core_classes_active_tracking_and_blackbox_bookmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig()
            cfg.calibration_profile_path = str(Path(tmp) / "calibration_profile.json")
            cfg.blackbox_logs_dir = str(Path(tmp) / "logs")
            adb = _SpyADB(dual_touch=True, dual_ok=True)
            tracker = VisionTracker(cfg, load_model=False)
            tracker._det_model = object()  # type: ignore[assignment]
            tracker._pose_model = object()  # type: ignore[assignment]
            pd = PDController(cfg)
            health = HealthGuard(cfg)
            bb = BlackBoxRecorder(cfg, base_dir=Path(tmp))
            src = _FakeFrameSource(1280, 720)
            demo = _FakeDemoSource()
            inf_w = _FakeInferenceWorker(tracker)
            hw = _FakeHealthWorker()

            det = Detection(track_id=7, cls_id=0, label="person", conf=0.92, x1=520, y1=220, x2=620, y2=420)
            inf_w.next_res = TrackResult(
                detections=[det],
                locked_target=det,
                target_lost=False,
                missing_duration_sec=0.0,
                smooth_cx=570.0,
                smooth_cy=320.0,
                smooth_area=20000.0,
                smooth_height=200.0,
                seq=1,
                frame_ts=time.monotonic(),
                track_state="LOCKED",
            )

            eng = FlightEngine(
                cfg,
                adb=adb,  # type: ignore[arg-type]
                tracker=tracker,
                pd=pd,
                dualsense=_FakeDualSense(),  # type: ignore[arg-type]
                health=health,
                blackbox=bb,
                frame_source=src,
                demo_source=demo,  # type: ignore[arg-type]
                capture_worker=_FakeCaptureWorker(),  # type: ignore[arg-type]
                inference_worker=inf_w,
                health_worker=hw,  # type: ignore[arg-type]
                load_models_async=False,
                start_workers=False,
            )
            try:
                eng.status_tick()
                eng.step_tick()
                # Calibrate right & left + lock target directly on real tracker
                eng.enqueue_command(Command(1, "calibrate_side", {"side": "RIGHT"}))
                eng.enqueue_command(Command(2, "canvas_click", {"fx": 1000, "fy": 540, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(3, "calibrate_side", {"side": "LEFT"}))
                eng.enqueue_command(Command(4, "canvas_click", {"fx": 280, "fy": 540, "fw": 1280, "fh": 720}))
                eng.step_tick()
                tracker.locked_track_id = 7
                tracker.target_area = 20000.0
                tracker.target_height = 200.0
                eng._set_step(4)

                # Start tracking in FOLLOW mode -> BlackBoxRecorder active, submit_sample runs cleanly
                eng.enqueue_command(Command(5, "toggle_tracking", {}))
                eng.step_tick()
                self.assertTrue(eng.get_state_snapshot()["tracking_active"])
                self.assertTrue(bb.is_active)

                # Bookmark (G) + coasting + CIRCLE mode ticks
                eng.enqueue_command(Command(6, "blackbox_bookmark", {}))
                inf_w.next_res.frame_ts = time.monotonic()
                inf_w.next_res.seq = 2
                eng.step_tick()
                self.assertEqual(eng.get_state_snapshot()["blackbox"]["bookmark_count"], 1)

                inf_w.next_res.is_coasting = True
                inf_w.next_res.track_state = "KALMAN_COAST"
                eng.step_tick()

                # Emergency stop cleanly stops tracking & blackbox
                eng.request_emergency_stop()
                eng.step_tick()
                self.assertFalse(eng.get_state_snapshot()["tracking_active"])
                self.assertEqual(eng._loop_error_count, 0)
            finally:
                eng.shutdown()


class CenterLockTests(unittest.TestCase):
    def test_engine_enforces_exact_center_setpoint_and_tight_deadzone(self) -> None:
        cfg = AppConfig(
            framing_offset_x_ratio=0.15,
            framing_offset_y_ratio=-0.10,
            orbit_auto_lead_framing=True,
        )
        eng = FlightEngine(cfg, load_models_async=False, start_workers=False)
        try:
            self.assertEqual(eng.config.framing_offset_x_ratio, 0.0)
            self.assertEqual(eng.config.framing_offset_y_ratio, 0.0)
            self.assertFalse(eng.config.orbit_auto_lead_framing)
            self.assertLessEqual(eng.pd.deadzone_x_px, 6.0)
        finally:
            eng.shutdown()

    def test_follow_center_lock_for_person_and_vehicle(self) -> None:
        from core.vision_tracker import Detection

        for cls_id, label in ((0, "person"), (2, "car")):
            eng = FlightEngine(AppConfig(), load_models_async=False, start_workers=False)
            try:
                eng.pd.set_mode("FOLLOW")
                det_rb = Detection(
                    track_id=1,
                    cls_id=cls_id,
                    label=label,
                    conf=0.9,
                    x1=760.0,
                    y1=420.0,
                    x2=840.0,
                    y2=540.0,
                )
                self.assertAlmostEqual(det_rb.cx, 800.0)
                self.assertAlmostEqual(det_rb.cy, 480.0)
                out_rb = eng.pd.compute(
                    target_cx=det_rb.cx,
                    current_area=det_rb.area,
                    target_area=det_rb.area,
                    frame_width=1280,
                    joy_cx=1000.0,
                    joy_cy=500.0,
                    dt=0.03,
                    left_joy_cx=280.0,
                    left_joy_cy=500.0,
                    target_cy=det_rb.cy,
                    frame_height=720,
                )
                self.assertGreater(out_rb.err_x, 0.0)
                self.assertGreater(out_rb.err_y, 0.0)
                self.assertGreater(out_rb.roll_offset, 0.0)
                self.assertGreater(out_rb.yaw_offset, 0.0)
                self.assertIsNotNone(out_rb.left_touch_y)
                self.assertGreater(out_rb.left_touch_y, 500)

                eng.pd.reset()
                det_lt = Detection(
                    track_id=1,
                    cls_id=cls_id,
                    label=label,
                    conf=0.9,
                    x1=440.0,
                    y1=180.0,
                    x2=520.0,
                    y2=300.0,
                )
                out_lt = eng.pd.compute(
                    target_cx=det_lt.cx,
                    current_area=det_lt.area,
                    target_area=det_lt.area,
                    frame_width=1280,
                    joy_cx=1000.0,
                    joy_cy=500.0,
                    dt=0.03,
                    left_joy_cx=280.0,
                    left_joy_cy=500.0,
                    target_cy=det_lt.cy,
                    frame_height=720,
                )
                self.assertLess(out_lt.err_x, 0.0)
                self.assertLess(out_lt.err_y, 0.0)
                self.assertLess(out_lt.roll_offset, 0.0)
                self.assertLess(out_lt.yaw_offset, 0.0)
                self.assertIsNotNone(out_lt.left_touch_y)
                self.assertLess(out_lt.left_touch_y, 500)
            finally:
                eng.shutdown()

    def test_circle_center_lock_and_yaw_feedforward(self) -> None:
        from core.vision_tracker import Detection

        for cls_id, label in ((0, "person"), (2, "car")):
            eng = FlightEngine(AppConfig(), load_models_async=False, start_workers=False)
            try:
                eng.pd.set_mode("CIRCLE")
                eng.pd.orbit_direction = 1
                eng.pd.orbit_speed_pct = 0.35
                # Target centered: feedforward yaw must counter right orbit (< 0)
                out_center = None
                for _ in range(15):
                    out_center = eng.pd.compute(
                        target_cx=640.0,
                        current_area=9600.0,
                        target_area=9600.0,
                        frame_width=1280,
                        joy_cx=1000.0,
                        joy_cy=500.0,
                        dt=0.03,
                        left_joy_cx=280.0,
                        left_joy_cy=500.0,
                        target_cy=360.0,
                        frame_height=720,
                    )
                assert out_center is not None
                self.assertEqual(out_center.err_x, 0.0)
                self.assertEqual(out_center.err_y, 0.0)
                self.assertGreater(out_center.roll_offset, 0.0)
                self.assertLess(out_center.yaw_offset, 0.0)

                # Target drifts right & down: PD adds positive yaw correction and downward throttle
                det = Detection(
                    track_id=2,
                    cls_id=cls_id,
                    label=label,
                    conf=0.92,
                    x1=820.0,
                    y1=450.0,
                    x2=900.0,
                    y2=550.0,
                )
                out_drift = eng.pd.compute(
                    target_cx=det.cx,
                    current_area=det.area,
                    target_area=det.area,
                    frame_width=1280,
                    joy_cx=1000.0,
                    joy_cy=500.0,
                    dt=0.03,
                    left_joy_cx=280.0,
                    left_joy_cy=500.0,
                    target_cy=det.cy,
                    frame_height=720,
                )
                self.assertGreater(out_drift.err_x, 0.0)
                self.assertGreater(out_drift.err_y, 0.0)
                self.assertGreater(out_drift.p_yaw, 0.0)
                self.assertIsNotNone(out_drift.left_touch_y)
                self.assertGreater(out_drift.left_touch_y, 500)
            finally:
                eng.shutdown()

    def test_rth_and_pilot_profile_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, _adb, tr, _src, _iw, _hw = _make_engine(tmp)
            tr.pilot_profile = None  # type: ignore[attr-defined]
            tr.set_pilot_capture_mode = lambda active: None  # type: ignore[attr-defined]
            tr.capture_pilot_profile = lambda: (None, "Aday yok")  # type: ignore[attr-defined]
            tr.clear_pilot_profile = lambda: None  # type: ignore[attr-defined]
            tr.get_active_pilot_candidate = lambda fw, fh, dets: None  # type: ignore[attr-defined]
            tr.set_active_model_mode = lambda mode: None  # type: ignore[attr-defined]
            acks: List[CommandAck] = []
            eng.add_ack_listener(acks.append)
            try:
                eng.step_tick()
                # 1. RTH blocked when rth_enabled is False
                eng.enqueue_command(Command(1, "set_rth_enabled", {"enabled": False}))
                eng.enqueue_command(Command(2, "toggle_rth", {}))
                eng.step_tick()
                self.assertEqual(acks[-1].cmd_id, 2)
                self.assertFalse(acks[-1].ok)
                self.assertEqual(acks[-1].reason, "rth_blocked")

                # 2. Enable RTH + calibrate joysticks + start RTH
                eng.enqueue_command(Command(3, "set_rth_enabled", {"enabled": True}))
                eng.enqueue_command(Command(4, "calibrate_side", {"side": "LEFT"}))
                eng.enqueue_command(Command(5, "canvas_click", {"fx": 280.0, "fy": 520.0, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(6, "calibrate_side", {"side": "RIGHT"}))
                eng.enqueue_command(Command(7, "canvas_click", {"fx": 1000.0, "fy": 520.0, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(8, "toggle_rth", {}))
                eng.step_tick()
                self.assertEqual(acks[-1].cmd_id, 8)
                self.assertTrue(acks[-1].ok)
                snap = eng.get_state_snapshot()
                self.assertTrue(snap["rth"]["enabled"])
                self.assertTrue(snap["rth"]["active"])
                self.assertIn(snap["rth"]["state"], ("CLIMB_SAFE", "STEP_SCAN"))
                self.assertEqual(eng._loop_error_count, 0)

                # 3. Cancel RTH cleanly
                eng.enqueue_command(Command(9, "toggle_rth", {}))
                eng.step_tick()
                snap2 = eng.get_state_snapshot()
                self.assertFalse(snap2["rth"]["active"])
                self.assertEqual(snap2["rth"]["stop_reason"], "USER_CANCEL")

                # 4. Pilot capture mode & save/reset commands
                eng.enqueue_command(Command(10, "set_pilot_capture_mode", {"active": True}))
                eng.step_tick()
                self.assertTrue(eng.get_state_snapshot()["rth"]["pilot_capture_mode"])
                eng.enqueue_command(Command(11, "pilot_save", {}))
                eng.step_tick()
                self.assertFalse(acks[-1].ok)
                eng.enqueue_command(Command(12, "pilot_reset", {}))
                eng.step_tick()
                self.assertTrue(acks[-1].ok)
            finally:
                eng.shutdown()

    def test_real_core_classes_run_loop_follow_circle_manual_rth_and_deadzone(self) -> None:
        import threading
        from core.rth_controller import RTHController

        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig()
            cfg.calibration_profile_path = str(Path(tmp) / "cal.json")
            cfg.blackbox_dir = str(Path(tmp) / "bb")
            cfg.blackbox_enabled = True
            cfg.ui_timer_interval_ms = 16
            cfg.circle_ramp_up_sec = 0.05

            adb = _SpyADB(dual_touch=True, dual_ok=True)
            adb.send_dual_touch = lambda lxy, rxy, fw, fh, autonomous=True: (  # type: ignore[method-assign]
                adb.dual_calls.append((lxy, rxy, fw, fh)) or True
            )
            adb.dual_calls = []  # type: ignore[attr-defined]

            tr = _SpyTracker()
            tr.models_ready = True
            tr.pilot_profile = None  # type: ignore[attr-defined]
            tr.set_pilot_capture_mode = lambda active: None  # type: ignore[attr-defined]
            tr.set_active_model_mode = lambda mode: None  # type: ignore[attr-defined]
            tr.target_area = 10000.0
            tr.target_height = 200.0
            det = Detection(
                track_id=1, cls_id=0, label="person", conf=0.9,
                x1=720.0, y1=260.0, x2=820.0, y2=460.0,
            )
            tr.locked_track_id = 1

            src = _FakeFrameSource(1280, 720)
            iw = _FakeInferenceWorker(tr)
            iw.next_res = TrackResult(
                detections=[det],
                locked_target=det,
                track_state="LOCKED",
                target_lost=False,
                missing_duration_sec=0.0,
                smooth_cx=det.cx,
                smooth_cy=det.cy,
                smooth_area=det.area,
                smooth_height=det.height,
                frame_ts=time.monotonic(),
                seq=1,
            )
            hw = _FakeHealthWorker()
            eng = FlightEngine(
                cfg,
                adb=adb,  # type: ignore[arg-type]
                tracker=tr,  # type: ignore[arg-type]
                pd=PDController(cfg),
                dualsense=_FakeDualSense(),  # type: ignore[arg-type]
                health=HealthGuard(cfg),
                blackbox=BlackBoxRecorder(cfg),
                rth=RTHController(cfg),
                frame_source=src,
                demo_source=_FakeDemoSource(),  # type: ignore[arg-type]
                capture_worker=_FakeCaptureWorker(),  # type: ignore[arg-type]
                inference_worker=iw,  # type: ignore[arg-type]
                health_worker=hw,  # type: ignore[arg-type]
                load_models_async=False,
                start_workers=False,
            )
            try:
                # Calibrate left + right joysticks, select target (step 4), and start FOLLOW tracking
                eng.step_tick()
                eng.status_tick()
                eng.enqueue_command(Command(1, "calibrate_side", {"side": "LEFT"}))
                eng.enqueue_command(Command(2, "canvas_click", {"fx": 280.0, "fy": 520.0, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(3, "calibrate_side", {"side": "RIGHT"}))
                eng.enqueue_command(Command(4, "canvas_click", {"fx": 1000.0, "fy": 520.0, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(40, "canvas_click", {"fx": det.cx, "fy": det.cy, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(5, "toggle_tracking", {}))

                # Run real run_loop() briefly on a worker thread
                def _stop_later():
                    time.sleep(0.50)
                    eng._stop_event.set()

                stopper = threading.Thread(target=_stop_later, daemon=True)
                stopper.start()
                eng.run_loop()
                stopper.join(timeout=1.0)
                eng._stop_event.clear()

                self.assertEqual(eng._loop_error_count, 0)
                self.assertTrue(eng._is_tracking)
                self.assertEqual(len(adb.release_calls), 0)
                self.assertGreater(len(adb.dual_calls), 0)  # type: ignore[attr-defined]
                # Smooth deadzone compensation applies above 0.035 noise band without harsh jump
                last_l, last_r, _fw, _fh = adb.dual_calls[-1]  # type: ignore[attr-defined]
                self.assertGreaterEqual(abs(last_l[0] - 280), 8)

                # Switch to CIRCLE Right (+1) and advance ramp
                eng.enqueue_command(Command(6, "set_flight_mode", {"mode": "CIRCLE"}))
                eng.enqueue_command(Command(7, "set_orbit_params", {"direction": 1, "speed_pct": 0.25}))
                eng.enqueue_command(Command(8, "toggle_tracking", {}))
                for seq_i in range(2, 15):
                    iw.next_res = TrackResult(
                        detections=[det],
                        locked_target=det,
                        track_state="LOCKED",
                        target_lost=False,
                        missing_duration_sec=0.0,
                        smooth_cx=640.0,
                        smooth_cy=360.0,
                        smooth_area=det.area,
                        smooth_height=det.height,
                        frame_ts=time.monotonic(),
                        seq=seq_i,
                    )
                    time.sleep(0.012)
                    eng.step_tick()
                self.assertEqual(eng._loop_error_count, 0)
                l_r, r_r, _, _ = adb.dual_calls[-1]  # type: ignore[attr-defined]
                self.assertGreater(r_r[0], 1005)
                self.assertLess(l_r[0], 280)

                # Switch to CIRCLE Left (-1)
                eng.enqueue_command(Command(9, "set_orbit_params", {"direction": -1, "speed_pct": 0.25}))
                for seq_i in range(15, 40):
                    iw.next_res = TrackResult(
                        detections=[det],
                        locked_target=det,
                        track_state="LOCKED",
                        target_lost=False,
                        missing_duration_sec=0.0,
                        smooth_cx=640.0,
                        smooth_cy=360.0,
                        smooth_area=det.area,
                        smooth_height=det.height,
                        frame_ts=time.monotonic(),
                        seq=seq_i,
                    )
                    time.sleep(0.02)
                    eng.step_tick()
                self.assertEqual(eng._loop_error_count, 0)
                l_l, r_l, _, _ = adb.dual_calls[-1]  # type: ignore[attr-defined]
                self.assertLess(r_l[0], 995)
                self.assertGreater(l_l[0], 280)

                # MANUAL mode stops tracking cleanly
                eng.enqueue_command(Command(10, "set_flight_mode", {"mode": "MANUAL"}))
                eng.step_tick()
                self.assertFalse(eng._is_tracking)

                # RTH lifecycle with real RTHController
                eng.enqueue_command(Command(11, "set_rth_enabled", {"enabled": True}))
                eng.enqueue_command(Command(12, "toggle_rth", {}))
                eng.step_tick()
                self.assertTrue(eng.get_state_snapshot()["rth"]["active"])
                eng.enqueue_command(Command(13, "toggle_rth", {}))
                eng.step_tick()
                self.assertFalse(eng.get_state_snapshot()["rth"]["active"])
                self.assertEqual(eng._loop_error_count, 0)
            finally:
                eng.shutdown()

    def test_long_running_3000_ticks_bounded_queues_coasting_vehicle_and_estop(self) -> None:
        from core.rth_controller import RTHController

        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig()
            cfg.calibration_profile_path = str(Path(tmp) / "cal.json")
            cfg.blackbox_dir = str(Path(tmp) / "bb")
            cfg.blackbox_enabled = False
            adb = _SpyADB(dual_touch=True, dual_ok=True)
            adb.dual_calls = []  # type: ignore[attr-defined]
            adb.send_dual_touch = lambda lxy, rxy, fw, fh, autonomous=True: (  # type: ignore[method-assign]
                adb.dual_calls.append((lxy, rxy, fw, fh)) or True
            )

            tr = _SpyTracker()
            tr.models_ready = True
            tr.pilot_profile = None  # type: ignore[attr-defined]
            tr.set_pilot_capture_mode = lambda active: None  # type: ignore[attr-defined]
            tr.set_active_model_mode = lambda mode: None  # type: ignore[attr-defined]
            tr.target_area = 20000.0
            tr.target_height = 100.0
            car_det = Detection(
                track_id=7, cls_id=2, label="car", conf=0.92,
                x1=540.0, y1=310.0, x2=740.0, y2=410.0,
            )
            tr.locked_track_id = 7

            src = _FakeFrameSource(1280, 720)
            iw = _FakeInferenceWorker(tr)
            iw.next_res = TrackResult(
                detections=[car_det],
                locked_target=car_det,
                track_state="LOCKED",
                target_lost=False,
                missing_duration_sec=0.0,
                smooth_cx=car_det.cx,
                smooth_cy=car_det.cy,
                smooth_area=car_det.area,
                smooth_height=car_det.height,
                frame_ts=time.monotonic(),
                seq=1,
            )
            eng = FlightEngine(
                cfg,
                adb=adb,  # type: ignore[arg-type]
                tracker=tr,  # type: ignore[arg-type]
                pd=PDController(cfg),
                dualsense=_FakeDualSense(),  # type: ignore[arg-type]
                health=HealthGuard(cfg),
                blackbox=BlackBoxRecorder(cfg),
                rth=RTHController(cfg),
                frame_source=src,
                demo_source=_FakeDemoSource(),  # type: ignore[arg-type]
                capture_worker=_FakeCaptureWorker(),  # type: ignore[arg-type]
                inference_worker=iw,  # type: ignore[arg-type]
                health_worker=_FakeHealthWorker(),  # type: ignore[arg-type]
                load_models_async=False,
                start_workers=False,
            )
            try:
                eng.step_tick()
                eng.status_tick()
                eng.enqueue_command(Command(1, "calibrate_side", {"side": "LEFT"}))
                eng.enqueue_command(Command(2, "canvas_click", {"fx": 280.0, "fy": 520.0, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(3, "calibrate_side", {"side": "RIGHT"}))
                eng.enqueue_command(Command(4, "canvas_click", {"fx": 1000.0, "fy": 520.0, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(5, "canvas_click", {"fx": car_det.cx, "fy": car_det.cy, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(6, "toggle_tracking", {}))
                eng.step_tick()
                self.assertTrue(eng._is_tracking)

                # 3000-tick endurance run with centered car target -> zero errors & bounded buffers
                for i in range(2, 3002):
                    iw.next_res = TrackResult(
                        detections=[car_det],
                        locked_target=car_det,
                        track_state="LOCKED",
                        target_lost=False,
                        missing_duration_sec=0.0,
                        smooth_cx=640.0,
                        smooth_cy=360.0,
                        smooth_area=car_det.area,
                        smooth_height=car_det.height,
                        frame_ts=time.monotonic(),
                        seq=i,
                    )
                    eng.step_tick()

                self.assertEqual(eng._loop_error_count, 0)
                self.assertLessEqual(len(eng._dt_samples_ms), 512)
                self.assertTrue(eng._is_tracking)
                self.assertEqual(len(adb.release_calls), 0)

                # Coasting -> target_lost -> safe HOVER
                iw.next_res = TrackResult(
                    detections=[],
                    locked_target=None,
                    track_state="KALMAN_COAST",
                    is_coasting=True,
                    target_lost=False,
                    missing_duration_sec=0.2,
                    smooth_cx=660.0,
                    smooth_cy=360.0,
                    smooth_area=car_det.area,
                    smooth_height=car_det.height,
                    frame_ts=time.monotonic(),
                    seq=3003,
                )
                eng.step_tick()
                self.assertTrue(eng._is_tracking)

                iw.next_res = TrackResult(
                    detections=[],
                    locked_target=None,
                    track_state="STANDBY",
                    is_coasting=False,
                    target_lost=True,
                    missing_duration_sec=1.3,
                    frame_ts=time.monotonic(),
                    seq=3004,
                )
                eng.step_tick()
                self.assertFalse(eng._is_tracking)
                self.assertGreaterEqual(len(adb.release_calls), 1)

                # Re-lock and test immediate Escape emergency stop latch
                tr.locked_track_id = 7
                iw.next_res = TrackResult(
                    detections=[car_det],
                    locked_target=car_det,
                    track_state="LOCKED",
                    target_lost=False,
                    missing_duration_sec=0.0,
                    smooth_cx=car_det.cx,
                    smooth_cy=car_det.cy,
                    smooth_area=car_det.area,
                    smooth_height=car_det.height,
                    frame_ts=time.monotonic(),
                    seq=3005,
                )
                eng.enqueue_command(Command(7, "canvas_click", {"fx": car_det.cx, "fy": car_det.cy, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(8, "toggle_tracking", {}))
                eng.step_tick()
                self.assertTrue(eng._is_tracking)
                eng.request_emergency_stop()
                eng.step_tick()
                self.assertFalse(eng._is_tracking)
                self.assertTrue(adb.is_estop_latched)
            finally:
                eng.shutdown()

    def test_system_metrics_sampler_and_blackbox_csv_columns(self) -> None:
        import csv
        from core.blackbox import BlackBoxSample
        from engine.system_metrics import SystemMetricsSampler

        sampler = SystemMetricsSampler(interval_sec=1.0)
        m = sampler.sample_once()
        snap = sampler.snapshot()
        self.assertEqual(m, snap)
        self.assertGreaterEqual(snap.proc_cpu_pct, 0.0)
        self.assertGreater(snap.proc_ram_mb, 0.0)
        self.assertGreaterEqual(snap.sys_ram_pct, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig()
            bb = BlackBoxRecorder(cfg, base_dir=Path(tmp))
            sdir = bb.start_session({"profile": "BALANCED"})
            bb.submit_sample(
                BlackBoxSample(
                    timestamp_ms=int(time.time() * 1000),
                    dt_ms=16.0,
                    frame_age_ms=4.0,
                    yolo_inf_ms=5.0,
                    adb_write_ms=1.0,
                    dropped_frames=0,
                    proc_cpu_pct=12.3,
                    proc_ram_mb=145.6,
                    sys_ram_pct=48.2,
                )
            )
            report = bb.stop_session()
            assert sdir is not None and report is not None
            with open(sdir / "telemetry.csv", "r", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(rows[0][-3:], ["proc_cpu_pct", "proc_ram_mb", "sys_ram_pct"])
            self.assertEqual(rows[1][-3:], ["12.3", "145.6", "48.2"])
            self.assertIn("Sistem ve Kaynak Kullanımı", report.read_text(encoding="utf-8"))

    def test_auto_joystick_detection_and_scaling_1280x576_to_2400x1080(self) -> None:
        import cv2
        from engine.joystick_detector import detect_virtual_joysticks

        # Synthetic 1280x576 dark HUD with concentric left & right rings
        img = np.full((576, 1280, 3), 24, dtype=np.uint8)
        # Left joystick: (256, 432), outer r=72, inner r=24 (ratio=0.333)
        cv2.circle(img, (256, 432), 72, (210, 210, 210), 3)
        cv2.circle(img, (256, 432), 24, (240, 240, 240), 2)
        # Right joystick: (1024, 432), outer r=72, inner r=24
        cv2.circle(img, (1024, 432), 72, (210, 210, 210), 3)
        cv2.circle(img, (1024, 432), 24, (240, 240, 240), 2)

        res = detect_virtual_joysticks(img, target_width=2400, target_height=1080)
        self.assertTrue(res.ok, res.message)
        assert res.left is not None and res.right is not None
        # Expected: 256*(2400/1280)=480, 432*(1080/576)=810, r=72*(1080/576)=135
        self.assertLessEqual(abs(res.left.cx - 480.0), 4.0)
        self.assertLessEqual(abs(res.left.cy - 810.0), 4.0)
        self.assertLessEqual(abs(res.left.radius_px - 135), 4)
        self.assertLessEqual(abs(res.right.cx - 1920.0), 4.0)
        self.assertLessEqual(abs(res.right.cy - 810.0), 4.0)
        self.assertLessEqual(abs(res.right.radius_px - 135), 4)

        # Blank white frame must fail gracefully with Turkish message
        white = np.full((576, 1280, 3), 255, dtype=np.uint8)
        res_blank = detect_virtual_joysticks(white, target_width=2400, target_height=1080)
        self.assertFalse(res_blank.ok)
        self.assertIn("algılanamadı", res_blank.message)

        # FlightEngine.auto_calibrate_from_frame applies calibration & blocks when tracking
        with tempfile.TemporaryDirectory() as tmp:
            eng, _adb, _tr, src, _iw, _hw = _make_engine(tmp)
            src.frame = img  # type: ignore[attr-defined]
            eng._latest_raw_frame = img
            try:
                out = eng.auto_calibrate_from_frame()
                self.assertTrue(out["ok"], out.get("message"))
                eng.step_tick()
                self.assertIsNotNone(eng._left_joystick_center)
                self.assertIsNotNone(eng._joystick_center)
                self.assertLessEqual(abs(eng._left_joystick_center[0] - 256.0), 3.0)  # type: ignore[index]
                self.assertLessEqual(abs(eng._joystick_center[0] - 1024.0), 3.0)  # type: ignore[index]

                eng._is_tracking = True
                blocked = eng.auto_calibrate_from_frame()
                self.assertFalse(blocked["ok"])
                self.assertEqual(blocked["reason"], "tracking_active")
            finally:
                eng.shutdown()

    def test_neutral_center_anchor_on_first_touch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, adb, tr, _src, iw, _hw = _make_engine(tmp)
            adb.dual_calls = []  # type: ignore[attr-defined]
            adb.send_dual_touch = lambda lxy, rxy, fw, fh, autonomous=True: (  # type: ignore[method-assign]
                adb.dual_calls.append((lxy, rxy, fw, fh)) or True
            )
            off_det = Detection(
                track_id=5, cls_id=0, label="person", conf=0.95,
                x1=820.0, y1=260.0, x2=920.0, y2=460.0,
            )
            tr.target_area = off_det.area
            tr.target_height = off_det.height
            tr.locked_track_id = 5
            iw.next_res = TrackResult(
                detections=[off_det],
                locked_target=off_det,
                track_state="LOCKED",
                target_lost=False,
                missing_duration_sec=0.0,
                smooth_cx=off_det.cx,
                smooth_cy=off_det.cy,
                smooth_area=off_det.area,
                smooth_height=off_det.height,
                frame_ts=time.monotonic(),
                seq=1,
            )
            try:
                eng.step_tick()
                eng.status_tick()
                eng.enqueue_command(Command(1, "calibrate_side", {"side": "LEFT"}))
                eng.enqueue_command(Command(2, "canvas_click", {"fx": 280.0, "fy": 520.0, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(3, "calibrate_side", {"side": "RIGHT"}))
                eng.enqueue_command(Command(4, "canvas_click", {"fx": 1000.0, "fy": 520.0, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(5, "canvas_click", {"fx": off_det.cx, "fy": off_det.cy, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(6, "toggle_tracking", {}))
                eng.step_tick()

                # Very first touch MUST be exact neutral center (no deflection on ACTION_DOWN)
                self.assertEqual(len(adb.dual_calls), 1)  # type: ignore[attr-defined]
                first_l, first_r, _, _ = adb.dual_calls[0]  # type: ignore[attr-defined]
                self.assertEqual(first_l, (280, 520))
                self.assertEqual(first_r, (1000, 520))

                # After ~20ms settle window, deflection ramps smoothly without ACTION_UP
                for seq_i in range(2, 14):
                    time.sleep(0.025)
                    iw.next_res = TrackResult(
                        detections=[off_det],
                        locked_target=off_det,
                        track_state="LOCKED",
                        target_lost=False,
                        missing_duration_sec=0.0,
                        smooth_cx=off_det.cx,
                        smooth_cy=off_det.cy,
                        smooth_area=off_det.area,
                        smooth_height=off_det.height,
                        frame_ts=time.monotonic(),
                        seq=seq_i,
                    )
                    eng.step_tick()
                self.assertEqual(len(adb.release_calls), 0)
                last_l, last_r, _, _ = adb.dual_calls[-1]  # type: ignore[attr-defined]
                self.assertGreaterEqual(last_r[0], 1000)
                self.assertGreater(last_l[0], 290)
            finally:
                eng.shutdown()

    def test_dji_fly_low_contrast_knob_and_arrows_detection_and_static_frame_freshness(self) -> None:
        import cv2
        from engine.frame_source import DirectStreamSource
        from engine.joystick_detector import detect_virtual_joysticks

        # Low-contrast DJI Fly-like HUD + bottom-left telemetry text ("0.5m 0.0m/s")
        rng = np.random.default_rng(42)
        dji = rng.integers(32, 46, size=(576, 1280, 3), dtype=np.uint8)
        cv2.putText(dji, "0.5m  0.0m/s  12ms", (40, 548), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2)
        for cx, cy in ((256, 405), (1024, 405)):
            # Faint outer dashed-like arcs (low contrast)
            for ang in range(20, 360, 90):
                cv2.ellipse(dji, (cx, cy), (70, 70), 0, ang, ang + 50, (70, 70, 70), 2)
            # 4 directional arrow triangles around the knob
            cv2.fillPoly(dji, [np.array([[cx, cy - 58], [cx - 7, cy - 46], [cx + 7, cy - 46]])], (160, 160, 160))
            cv2.fillPoly(dji, [np.array([[cx, cy + 58], [cx - 7, cy + 46], [cx + 7, cy + 46]])], (160, 160, 160))
            cv2.fillPoly(dji, [np.array([[cx - 58, cy], [cx - 46, cy - 7], [cx - 46, cy + 7]])], (160, 160, 160))
            cv2.fillPoly(dji, [np.array([[cx + 58, cy], [cx + 46, cy - 7], [cx + 46, cy + 7]])], (160, 160, 160))
            # Center thumb knob
            cv2.circle(dji, (cx, cy), 25, (195, 195, 195), -1)
            cv2.circle(dji, (cx, cy), 25, (230, 230, 230), 2)

        res = detect_virtual_joysticks(dji, target_width=2400, target_height=1080)
        self.assertTrue(res.ok, res.message)
        assert res.left is not None and res.right is not None
        self.assertLessEqual(abs(res.left.cx - 480.0), 8.0)
        self.assertLessEqual(abs(res.left.cy - 759.4), 8.0)
        self.assertLessEqual(abs(res.right.cx - 1920.0), 8.0)
        self.assertLessEqual(abs(res.right.cy - 759.4), 8.0)

        # Static repeated frames from DirectStreamSource must keep stream fresh (not stale)
        src = DirectStreamSource()
        static_bgr = np.full((360, 640, 3), 50, dtype=np.uint8)
        src._record_decoded_frame(static_bgr)
        ts1 = src.last_fresh_frame_ts
        time.sleep(0.12)
        src._record_decoded_frame(static_bgr.copy())
        self.assertFalse(src.last_frame_is_stale)
        self.assertGreater(src.last_fresh_frame_ts, ts1)

    def test_blackbox_micro_jitter_neutral_and_circle_yaw_pd_priority(self) -> None:
        # 1. Micro bbox jitter (~0.002) must stay at exact neutral center (0 px jump) on Throttle & Pitch
        with tempfile.TemporaryDirectory() as tmp:
            eng, _adb, _tr, _src, _iw, _hw = _make_engine(tmp)
            try:
                pd = eng.pd
                pd.set_mode("FOLLOW")
                pd.set_joystick_radii(105, 105)
                # Tiny vertical jitter (target_cy=362 on 720p -> err_y ~ 0.005) & tiny area jitter
                out = pd.compute(
                    target_cx=640.0,
                    current_area=10020.0,
                    target_area=10000.0,
                    frame_width=1280,
                    joy_cx=1000.0,
                    joy_cy=428.0,
                    dt=0.016,
                    left_joy_cx=280.0,
                    left_joy_cy=428.0,
                    current_height=200.4,
                    target_height=200.0,
                    target_cy=362.0,
                    frame_height=720,
                )
                # Noise deadband (0.035) suppresses micro jitter -> exact neutral 428
                self.assertEqual(out.touch_y, 428)
                self.assertEqual(out.left_touch_y, 428)

                # 2. CIRCLE mode with orbit_speed=0.15 and target drifting left (err_x ~ -0.35):
                # Feedforward attenuates and PD pulls Yaw negative (toward target) instead of positive runaway.
                pd.set_mode("CIRCLE")
                pd.set_orbit_direction(1)
                pd.set_orbit_speed(0.15)
                for _ in range(30):
                    out_c = pd.compute(
                        target_cx=416.0,  # (416 - 640) / 640 = -0.35
                        current_area=10000.0,
                        target_area=10000.0,
                        frame_width=1280,
                        joy_cx=1000.0,
                        joy_cy=428.0,
                        dt=0.05,
                        left_joy_cx=280.0,
                        left_joy_cy=428.0,
                        current_height=200.0,
                        target_height=200.0,
                        target_cy=360.0,
                        frame_height=720,
                    )
                self.assertLess(out_c.post_slew_yaw, 0.0)
                assert out_c.left_touch_x is not None
                self.assertLess(out_c.left_touch_x, 280)
            finally:
                eng.shutdown()

    def test_cinematic_slew_zero_crossing_fast_and_circle_pitch_deadzone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, _adb, _tr, _src, _iw, _hw = _make_engine(tmp)
            try:
                eng.enqueue_command(Command(1, "set_flight_profile", {"profile": "CINEMATIC"}))
                eng.step_tick()
                pd = eng.pd
                pd.set_mode("FOLLOW")
                pd.set_joystick_radii(105, 105)

                # 1. Build positive Yaw (target on right), then flip target to left:
                # post_slew_yaw must cross <= 0 within 5 frames (100 ms)
                for _ in range(20):
                    pd.compute(
                        target_cx=1150.0,
                        current_area=10000.0,
                        target_area=10000.0,
                        frame_width=1280,
                        joy_cx=1000.0,
                        joy_cy=428.0,
                        dt=0.02,
                        left_joy_cx=280.0,
                        left_joy_cy=428.0,
                    )
                self.assertGreater(pd._prev_yaw_offset, 10.0)

                crossed = False
                for _ in range(5):
                    out_rev = pd.compute(
                        target_cx=420.0,
                        current_area=10000.0,
                        target_area=10000.0,
                        frame_width=1280,
                        joy_cx=1000.0,
                        joy_cy=428.0,
                        dt=0.02,
                        left_joy_cx=280.0,
                        left_joy_cy=428.0,
                    )
                    if out_rev.post_slew_yaw <= 0.0:
                        crossed = True
                        break
                self.assertTrue(crossed, f"post_slew_yaw lagged: {pd._prev_yaw_offset}")

                # 2. CIRCLE mode with orbit_speed=0.15, err_x=0.0, err_dist=-0.058:
                # Feedforward stays <= 8% of left_max_radius and Pitch stays at exact neutral 428
                pd.set_mode("CIRCLE")
                pd.set_orbit_direction(1)
                pd.set_orbit_speed(0.15)
                out_c = None
                for _ in range(30):
                    out_c = pd.compute(
                        target_cx=640.0,
                        current_area=10000.0,
                        target_area=10000.0,
                        frame_width=1280,
                        joy_cx=1000.0,
                        joy_cy=428.0,
                        dt=0.05,
                        left_joy_cx=280.0,
                        left_joy_cy=428.0,
                        current_height=211.6,
                        target_height=200.0,
                        target_cy=360.0,
                        frame_height=720,
                    )
                assert out_c is not None
                self.assertLessEqual(abs(out_c.pre_expo_yaw), 0.08 * pd.left_max_radius + 1e-6)
                self.assertEqual(out_c.touch_y, 428)
            finally:
                eng.shutdown()

    def test_pretrack_distance_pitch_only_and_speed_limit_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng, adb, tr, _src, iw, _hw = _make_engine(tmp)
            adb.dual_calls = []  # type: ignore[attr-defined]
            adb.send_dual_touch = lambda lxy, rxy, fw, fh, autonomous=True: (  # type: ignore[method-assign]
                adb.dual_calls.append((lxy, rxy, fw, fh)) or True
            )
            det = Detection(
                track_id=9, cls_id=0, label="person", conf=0.95,
                x1=820.0, y1=260.0, x2=920.0, y2=460.0,
            )
            tr.locked_track_id = None
            iw.next_res = TrackResult(
                detections=[det],
                locked_target=None,
                track_state="STANDBY",
                target_lost=False,
                missing_duration_sec=0.0,
                frame_ts=time.monotonic(),
                seq=1,
            )
            try:
                eng.step_tick()
                eng.status_tick()
                eng.enqueue_command(Command(1, "calibrate_side", {"side": "LEFT"}))
                eng.enqueue_command(Command(2, "canvas_click", {"fx": 280.0, "fy": 520.0, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(3, "calibrate_side", {"side": "RIGHT"}))
                eng.enqueue_command(Command(4, "canvas_click", {"fx": 1000.0, "fy": 520.0, "fw": 1280, "fh": 720}))
                eng.step_tick()

                # 1. No target selected: changing distance & speed sends ZERO touch commands
                eng.enqueue_command(Command(5, "set_follow_distance", {"offset": 30}))
                eng.enqueue_command(Command(6, "set_max_speed", {"pct": 40}))
                eng.step_tick()
                self.assertEqual(len(adb.dual_calls), 0)  # type: ignore[attr-defined]
                self.assertAlmostEqual(eng.pd.speed_limit_pct, 0.40, places=2)
                self.assertEqual(eng.get_state_snapshot()["max_speed"], 40)

                # 2. Target selected (step 4), tracking_active=False: Pitch-only pre-approach
                def _scale_offset(off: int) -> None:
                    scale = 1.0 + (float(off) / 100.0)
                    tr.target_area = det.area * scale
                    tr.target_height = det.height * (scale ** 0.5)

                tr.set_relative_distance_offset = _scale_offset  # type: ignore[method-assign]
                tr.locked_track_id = 9
                tr.target_area = det.area
                tr.target_height = det.height
                iw.next_res = TrackResult(
                    detections=[det],
                    locked_target=det,
                    track_state="LOCKED",
                    target_lost=False,
                    missing_duration_sec=0.0,
                    smooth_cx=det.cx,
                    smooth_cy=det.cy,
                    smooth_area=det.area,
                    smooth_height=det.height,
                    frame_ts=time.monotonic(),
                    seq=2,
                )
                eng.enqueue_command(Command(7, "canvas_click", {"fx": det.cx, "fy": det.cy, "fw": 1280, "fh": 720}))
                eng.enqueue_command(Command(8, "set_follow_distance", {"offset": 45}))
                eng.step_tick()
                self.assertFalse(eng._is_tracking)

                # After 20ms anchor settle + S-curve ramp, Pitch moves forward (touch_y < 520) while Roll=0, Yaw=0, Throttle=0
                for _ in range(12):
                    time.sleep(0.025)
                    eng.step_tick()
                self.assertTrue(eng._pretrack_pitch_active)
                last_l, last_r, _, _ = adb.dual_calls[-1]  # type: ignore[attr-defined]
                self.assertEqual(last_l, (280, 520))
                self.assertEqual(last_r[0], 1000)
                self.assertLess(last_r[1], 520)

                # 3. Target arrives at new setpoint -> Pitch stops & touch releases (HOVER)
                iw.next_res = TrackResult(
                    detections=[det],
                    locked_target=det,
                    track_state="LOCKED",
                    target_lost=False,
                    missing_duration_sec=0.0,
                    smooth_cx=det.cx,
                    smooth_cy=det.cy,
                    smooth_area=float(tr.target_area),
                    smooth_height=float(tr.target_height),
                    frame_ts=time.monotonic(),
                    seq=3,
                )
                eng.step_tick()
                self.assertFalse(eng._pretrack_pitch_active)
                self.assertGreaterEqual(len(adb.release_calls), 1)
            finally:
                eng.shutdown()


if __name__ == "__main__":
    unittest.main()
