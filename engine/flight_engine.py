"""Qt-free FlightEngine: main-thread ~60 Hz control loop ported from ui/main_window.py."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import ctypes
from dataclasses import asdict
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Tuple

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

import numpy as np

from config import AppConfig
from core.adb_bridge import ADBBridge
from core.blackbox import BlackBoxRecorder, BlackBoxSample
from core.desktop_workers import CaptureWorker, HealthPollWorker, InferenceWorker
from core.dualsense_guard import DualSenseGuard
from core.health_guard import Alert, HealthGuard
from core.pd_controller import PDController, PDOutput
from core.rth_controller import RTHController, RTHStepOutput
from core.scrcpy_manager import ScrcpyManager
from core.vision_tracker import TrackResult, VisionTracker
from engine.commands import Command, CommandAck, CommandQueue
from engine.frame_source import DemoVideoSource, FrameSource, WindowCaptureSource
from engine.joystick_detector import detect_virtual_joysticks
from engine.profile_store import load_profile, save_profile_atomic
from engine.settings_schema import (
    SETTINGS_KEYS,
    get_default_settings_dict,
    validate_settings_dict,
)
from engine.state import build_state_snapshot
from engine.system_metrics import get_system_metrics_sampler


@contextmanager
def _windows_high_res_timer() -> Iterator[None]:
    """Request 1 ms timer resolution on Windows during the main engine loop."""
    if sys.platform != "win32":
        yield
        return
    winmm = None
    try:
        winmm = ctypes.windll.winmm  # type: ignore[attr-defined]
        winmm.timeBeginPeriod(1)
    except Exception:
        winmm = None
    try:
        yield
    finally:
        if winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except Exception:
                pass


class FlightEngine:
    """Single-writer Qt-free flight control engine running on the main thread."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        *,
        adb: Optional[ADBBridge] = None,
        scrcpy: Optional[ScrcpyManager] = None,
        tracker: Optional[VisionTracker] = None,
        pd: Optional[PDController] = None,
        dualsense: Optional[DualSenseGuard] = None,
        health: Optional[HealthGuard] = None,
        blackbox: Optional[BlackBoxRecorder] = None,
        rth: Optional[RTHController] = None,
        frame_source: Optional[FrameSource] = None,
        demo_source: Optional[DemoVideoSource] = None,
        capture_worker: Optional[CaptureWorker] = None,
        inference_worker: Optional[InferenceWorker] = None,
        health_worker: Optional[HealthPollWorker] = None,
        load_models_async: bool = True,
        start_workers: bool = True,
    ) -> None:
        self.config = config or AppConfig()

        self.adb = adb or ADBBridge(device_serial=self.config.adb_device_serial)
        self.scrcpy = scrcpy or ScrcpyManager(
            window_title=self.config.scrcpy_window_title,
            max_size=self.config.scrcpy_max_size,
            bitrate=self.config.scrcpy_bitrate,
            max_fps=self.config.scrcpy_max_fps,
            bounds_cache_sec=self.config.scrcpy_bounds_cache_sec,
            device_serial=self.config.adb_device_serial,
        )
        self.tracker = tracker or VisionTracker(self.config, load_model=False)
        self.pd = pd or PDController(self.config)
        self.dualsense = dualsense or DualSenseGuard(
            deadzone=self.config.dualsense_deadzone,
            poll_hz=self.config.dualsense_poll_hz,
            triangle_button_index=self.config.dualsense_triangle_button,
            bookmark_debounce_sec=self.config.dualsense_bookmark_debounce_sec,
            estop_button_index=self.config.dualsense_estop_button,
            pilot_save_button_index=self.config.dualsense_pilot_save_button,
            rth_button_index=self.config.dualsense_rth_button,
            rth_hold_sec=self.config.dualsense_rth_hold_sec,
        )
        self.health = health or HealthGuard(self.config)
        self.blackbox = blackbox or BlackBoxRecorder(self.config)
        self.rth = rth or RTHController(self.config)

        self.capture_worker = capture_worker or CaptureWorker(
            self.scrcpy, target_fps=self.config.target_fps
        )
        self.inference_worker = inference_worker or InferenceWorker(self.tracker)
        self.health_worker = health_worker or HealthPollWorker(
            self.config, self.adb, self.dualsense, self.health, self.tracker
        )
        self.frame_source: FrameSource = frame_source or WindowCaptureSource(
            self.scrcpy, self.capture_worker
        )
        self.demo_source: DemoVideoSource = demo_source or DemoVideoSource(self.scrcpy)

        # FSM & runtime state (PORT: MainWindow.__init__)
        self._step: int = 1
        self._flight_mode: str = "FOLLOW"
        self._flight_profile: str = "BALANCED"
        self._follow_distance_pct: int = 0
        self._max_speed_pct: int = int(round(self.config.safe_mode_speed_limit * 100))
        self._safe_mode_enabled: bool = self.config.safe_mode_enabled_default
        self._is_tracking: bool = False
        self._scrcpy_started: bool = False
        self._next_scrcpy_retry_ts: float = 0.0
        self._loading_profile: bool = False
        self._calibrating_side: Optional[str] = None
        self._joystick_center: Optional[Tuple[float, float]] = None
        self._left_joystick_center: Optional[Tuple[float, float]] = None
        self._left_radius_px: int = self.config.joystick_max_radius_px
        self._right_radius_px: int = self.config.joystick_max_radius_px
        self._left_center_ratio: Optional[Tuple[float, float]] = None
        self._right_center_ratio: Optional[Tuple[float, float]] = None
        self._left_radius_ratio: Optional[float] = None
        self._right_radius_ratio: Optional[float] = None
        self._has_custom_radii: bool = False

        self._last_frame_w: int = 0
        self._last_frame_h: int = 0
        self._frame_seq: int = 0
        self._latest_frame_lock = threading.Lock()
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._latest_raw_frame_ts: float = 0.0

        self._last_tick_ts: float = time.perf_counter()
        self._fps_smooth: float = 0.0
        self._last_track_seq: int = 0
        self._last_inf_frame_ts: float = 0.0
        self._ego_motion_ema_px: float = 0.0
        self._prev_cmd_tuple: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._was_coasting: bool = False
        self._yaw_search_active: bool = False
        self._apply_center_lock_tuning()
        self._yaw_search_start_ts: float = 0.0
        self._yaw_search_dir: int = 1
        self._last_err_x_sign: int = 1
        self._model_load_error: Optional[str] = None
        self._rth_enabled: bool = bool(self.config.rth_enabled)
        self._rth_active: bool = False
        self._rth_last_inf_ts: float = 0.0
        self._rth_last_seq: int = 0
        self._rth_fps: float = 0.0
        self._rth_last_corr: float = 0.0
        self._rth_last_stop_reason: str = ""
        self._rth_last_output: Optional[RTHStepOutput] = None
        self._pilot_capture_mode: bool = False
        self._pilot_candidate_bbox: Optional[Tuple[float, float, float, float]] = None
        self._blackbox_bookmark_count: int = 0

        self._critical_overlay: str = ""
        self._latest_alert: Alert = Alert(
            "warning", "Görüntü Bekleniyor", "Akış henüz başlamadı."
        )
        self._last_track_res: Optional[TrackResult] = None
        self._last_inf_ms: float = 0.0
        self._last_pd_out: Optional[PDOutput] = None
        self._last_adb_right_xy: Optional[Tuple[int, int]] = None
        self._last_adb_left_xy: Optional[Tuple[int, int]] = None
        self._last_adb_packet_sent: bool = False
        self._last_adb_write_ms: float = 0.0
        self._touch_anchored: bool = False
        self._touch_anchor_until: float = 0.0
        self._pretrack_pitch_active: bool = False
        self._last_ds_sticks: Tuple[float, float, float, float, bool] = (
            0.0,
            0.0,
            0.0,
            0.0,
            False,
        )

        # Link & concurrency primitives
        self._cmd_queue = CommandQueue()
        self._estop_flag = threading.Event()
        self._stop_event = threading.Event()
        self._shutdown_requested = False
        self._state_lock = threading.Lock()
        self._state_seq: int = 0
        self._snapshot: Dict[str, Any] = {}
        self._controller_connected: bool = False
        self._controller_active: bool = False
        self._metrics_sampler = get_system_metrics_sampler()
        self._dt_samples_ms: Deque[float] = deque(maxlen=512)
        self._loop_error_count: int = 0
        self._last_status_tick_ts: float = 0.0

        self.ai_log = None  # Optional; initialized by the web entry point.
        self._event_listeners: List[Callable[[str, Dict[str, Any]], None]] = []
        self._ack_listeners: List[Callable[[CommandAck], None]] = []
        self._listeners_lock = threading.Lock()

        # Watchdog & BlackBox async stop
        self._heartbeat_ts: float = time.monotonic()
        self._watchdog_stop_event = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._bb_stop_thread: Optional[threading.Thread] = None
        self._model_thread: Optional[threading.Thread] = None
        self._closed = False

        # Web / Engine flight authority defaults (overridable by calibration_profile.json)
        if float(self.config.min_effective_stick) <= 0.0:
            self.config.min_effective_stick = 0.15
        if abs(float(self.config.circle_feedforward_yaw_gain) - 0.65) < 1e-6 or abs(
            float(self.config.circle_feedforward_yaw_gain) - 1.15
        ) < 1e-6:
            self.config.circle_feedforward_yaw_gain = 0.22
        self.pd.set_min_effective_stick(float(self.config.min_effective_stick))

        # Manual sticks callback (PORT: MainWindow.__init__)
        self.dualsense.set_manual_sticks_callback(self._on_dualsense_manual_sticks)
        self._load_calibration_profile()

        if start_workers:
            self.capture_worker.start()
            self.inference_worker.start()
            self.health_worker.start()
            self.dualsense.start()
            self.start_watchdog()

        if load_models_async:
            self._start_model_loader_async()

        self._publish_snapshot()

    @property
    def _autonomy_active(self) -> bool:
        return self._is_tracking or self._rth_active

    def start_watchdog(self) -> None:
        if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
            return
        self._watchdog_stop_event.clear()
        self._watchdog_thread = threading.Thread(
            target=self._ui_watchdog_loop,
            name="EngineWatchdogThread",
            daemon=True,
        )
        self._watchdog_thread.start()

    def _start_model_loader_async(self) -> None:
        """PORT: MainWindow._start_model_loader_async"""

        def _load_and_warmup() -> None:
            try:
                self.tracker.load_model()
                self._model_load_error = None
                self.tracker.warmup_models_async()
            except Exception as exc:
                self._model_load_error = str(exc)
                self._emit_event(
                    "critical",
                    {"title": "Model Yükleme Hatası", "instruction": str(exc)},
                )

        self._model_thread = threading.Thread(
            target=_load_and_warmup, name="ModelLoaderThread", daemon=True
        )
        self._model_thread.start()

    # ------------------------------------------------------------------
    # Listeners & Thread-Safe Public API
    # ------------------------------------------------------------------
    def add_event_listener(self, cb: Callable[[str, Dict[str, Any]], None]) -> None:
        with self._listeners_lock:
            self._event_listeners.append(cb)

    def add_ack_listener(self, cb: Callable[[CommandAck], None]) -> None:
        with self._listeners_lock:
            self._ack_listeners.append(cb)

    def _emit_event(self, kind: str, payload: Dict[str, Any]) -> None:
        with self._listeners_lock:
            listeners = list(self._event_listeners)
        for cb in listeners:
            try:
                cb(kind, payload)
            except Exception as exc:
                print(f"[ENGINE-EVENT-ERR] {kind}: {exc}")

    def _emit_ack(self, ack: CommandAck) -> None:
        with self._listeners_lock:
            listeners = list(self._ack_listeners)
        for cb in listeners:
            try:
                cb(ack)
            except Exception as exc:
                print(f"[ENGINE-ACK-ERR] {ack.cmd_id}: {exc}")

    def enqueue_command(self, cmd: Command) -> Optional[CommandAck]:
        """Thread-safe command submission from server thread."""
        if cmd.name == "emergency_stop":
            self.request_emergency_stop()
            ack = CommandAck(cmd.cmd_id, True, "ok")
            self._emit_ack(ack)
            return ack
        rej = self._cmd_queue.enqueue(cmd)
        if rej is not None:
            self._emit_ack(rej)
        return rej

    def request_emergency_stop(self) -> None:
        """Immediate flag: handled at the very start of next tick without waiting in queue."""
        self._estop_flag.set()

    def get_state_snapshot(self) -> Dict[str, Any]:
        with self._state_lock:
            return dict(self._snapshot)

    def get_latest_raw_frame(self) -> Tuple[Optional[np.ndarray], int, float]:
        with self._latest_frame_lock:
            return (self._latest_raw_frame, self._frame_seq, self._latest_raw_frame_ts)

    def auto_calibrate_from_frame(self) -> Dict[str, Any]:
        """Detect left/right virtual joysticks on latest frame and enqueue calibration update."""
        if self._is_tracking or self._rth_active:
            return {
                "ok": False,
                "reason": "tracking_active",
                "message": "Takip veya RTH aktifken otomatik kalibrasyon çalıştırılamaz.",
            }
        frame: Optional[np.ndarray] = None
        with self._latest_frame_lock:
            if self._latest_raw_frame is not None:
                frame = self._latest_raw_frame.copy()
        if frame is None:
            active_src: FrameSource = (
                self.demo_source if self.demo_source.is_demo_mode else self.frame_source
            )
            ok, src_frame, _ = active_src.get_latest_frame_with_ts()
            if ok and src_frame is not None:
                frame = src_frame.copy()
        if frame is None:
            return {
                "ok": False,
                "reason": "no_frame",
                "message": "Canlı video karesi henüz alınamadı.",
            }

        fh, fw = frame.shape[:2]
        res = detect_virtual_joysticks(frame, target_width=fw, target_height=fh)
        if not res.ok or res.left is None or res.right is None:
            return {
                "ok": False,
                "reason": "not_detected",
                "message": res.message,
            }

        payload = {
            "left": {
                "cx": res.left.cx,
                "cy": res.left.cy,
                "radius_px": res.left.radius_px,
            },
            "right": {
                "cx": res.right.cx,
                "cy": res.right.cy,
                "radius_px": res.right.radius_px,
            },
            "fw": fw,
            "fh": fh,
            "message": res.message,
        }
        cmd_id = int(time.monotonic_ns() // 1000)
        self.enqueue_command(Command(cmd_id, "apply_auto_calibration", payload))
        return {
            "ok": True,
            "message": res.message,
            "left": payload["left"],
            "right": payload["right"],
            "frame_w": fw,
            "frame_h": fh,
        }

    def get_diag_snapshot(self) -> Dict[str, Any]:
        dts = sorted(self._dt_samples_ms)
        if dts:
            p50 = dts[len(dts) // 2]
            p99 = dts[min(len(dts) - 1, int(len(dts) * 0.99))]
        else:
            p50 = 0.0
            p99 = 0.0
        err_cnt, consec_err, inf_failed, last_err = self.inference_worker.get_error_stats()
        return {
            "dt_p50_ms": round(p50, 2),
            "dt_p99_ms": round(p99, 2),
            "inference_ms": round(self._last_inf_ms, 2),
            "inference_errors": err_cnt,
            "inference_consecutive_errors": consec_err,
            "inference_failed": inf_failed,
            "inference_last_error": last_err,
            "loop_errors": self._loop_error_count,
            "cmd_queue_len": self._cmd_queue.qsize(),
            "threads": {
                "capture_alive": bool(
                    getattr(self.capture_worker, "_thread", None)
                    and self.capture_worker._thread.is_alive()  # type: ignore[union-attr]
                ),
                "inference_alive": bool(
                    getattr(self.inference_worker, "_thread", None)
                    and self.inference_worker._thread.is_alive()  # type: ignore[union-attr]
                ),
                "health_alive": bool(
                    getattr(self.health_worker, "_thread", None)
                    and self.health_worker._thread.is_alive()  # type: ignore[union-attr]
                ),
                "watchdog_alive": bool(
                    self._watchdog_thread is not None and self._watchdog_thread.is_alive()
                ),
            },
        }

    def on_controller_connected(self) -> None:
        if self.ai_log is not None:
            self.ai_log.emit("controller_connected")
        self._controller_connected = True
        self._controller_active = True

    def on_controller_reconnected(self) -> None:
        if self.ai_log is not None:
            self.ai_log.emit("controller_reconnected")
        self._controller_connected = True
        self._controller_active = True
        self._emit_event(
            "mode",
            {
                "title": "Bağlantı Yeniden Kuruldu",
                "instruction": "Bağlantı yeniden kuruldu. Takip kapalı.",
            },
        )
        self._publish_snapshot()

    def on_controller_disconnected(self) -> None:
        if self.ai_log is not None:
            self.ai_log.emit("controller_disconnected")
        self._controller_connected = False
        self._controller_active = False
        if self._is_tracking:
            released = self._set_tracking(False, emergency=True)
            if not released:
                self._publish_snapshot()
                return
            msg = "Arayüz bağlantısı koptu. Takip durdu ve joystick bırakma komutu gönderildi; kontrolü devralın."
            self._critical_overlay = msg
            self._latest_alert = Alert("critical", "Bağlantı Koptu", msg)
            self._emit_event(
                "critical", {"title": "Bağlantı Koptu", "instruction": msg}
            )
        self._publish_snapshot()

    # ------------------------------------------------------------------
    # Calibration Profile Persistence (PORT: MainWindow._load/_save_calibration_profile)
    # ------------------------------------------------------------------
    def _profile_path(self) -> Path:
        return Path(__file__).resolve().parent.parent / self.config.calibration_profile_path

    def _load_calibration_profile(self) -> None:
        """PORT: MainWindow._load_calibration_profile"""
        data = load_profile(self._profile_path())
        if data is None:
            return
        self._loading_profile = True
        try:
            try:
                left_rad = int(data.get("left_radius", self.config.joystick_max_radius_px))
                right_rad = int(data.get("right_radius", self.config.joystick_max_radius_px))
            except (ValueError, TypeError):
                left_rad = self.config.joystick_max_radius_px
                right_rad = self.config.joystick_max_radius_px
            if "left_radius" in data or "right_radius" in data:
                self._has_custom_radii = True
            self._apply_radii(left_rad, right_rad, save=False)

            lcr = data.get("left_center_ratio")
            rcr = data.get("right_center_ratio")
            if isinstance(lcr, list) and len(lcr) == 2:
                try:
                    self._left_center_ratio = (float(lcr[0]), float(lcr[1]))
                except (ValueError, TypeError):
                    self._left_center_ratio = None
            if isinstance(rcr, list) and len(rcr) == 2:
                try:
                    self._right_center_ratio = (float(rcr[0]), float(rcr[1]))
                except (ValueError, TypeError):
                    self._right_center_ratio = None
            for attr, key in (
                ("_left_radius_ratio", "left_radius_ratio"),
                ("_right_radius_ratio", "right_radius_ratio"),
            ):
                val = data.get(key)
                if isinstance(val, (int, float)) and float(val) > 0.0:
                    setattr(self, attr, float(val))

            lc = data.get("left_center")
            rc = data.get("right_center")
            if isinstance(lc, list) and len(lc) == 2 and self._left_center_ratio is None:
                try:
                    self._left_joystick_center = (float(lc[0]), float(lc[1]))
                except (ValueError, TypeError):
                    pass
            if isinstance(rc, list) and len(rc) == 2 and self._right_center_ratio is None:
                try:
                    self._joystick_center = (float(rc[0]), float(rc[1]))
                except (ValueError, TypeError):
                    pass

            profile = str(data.get("flight_profile", "BALANCED"))
            try:
                dist_pct = int(
                    data.get("follow_distance_pct", self.config.follow_distance_pct_default)
                )
            except (ValueError, TypeError):
                dist_pct = self.config.follow_distance_pct_default
            try:
                speed_pct = int(
                    data.get("max_speed_pct", int(self.config.safe_mode_speed_limit * 100))
                )
            except (ValueError, TypeError):
                speed_pct = int(self.config.safe_mode_speed_limit * 100)
            self._flight_profile = profile
            self._follow_distance_pct = dist_pct
            self._max_speed_pct = max(20, min(100, speed_pct))
            self._on_flight_profile_changed(profile, save=False)
            self.pd.set_speed_limit(self._max_speed_pct / 100.0)
            adv = data.get("advanced_settings")
            if isinstance(adv, dict):
                self._apply_settings_dict(adv, save=False)
        finally:
            self._loading_profile = False

    def _save_calibration_profile(self) -> None:
        """PORT: MainWindow._save_calibration_profile (atomic os.replace)"""
        if self._loading_profile:
            return
        if self._last_frame_w > 0 and self._last_frame_h > 0:
            if self._left_joystick_center is not None:
                self._left_center_ratio = (
                    self._left_joystick_center[0] / float(self._last_frame_w),
                    self._left_joystick_center[1] / float(self._last_frame_h),
                )
            if self._joystick_center is not None:
                self._right_center_ratio = (
                    self._joystick_center[0] / float(self._last_frame_w),
                    self._joystick_center[1] / float(self._last_frame_h),
                )
            self._left_radius_ratio = self._left_radius_px / float(self._last_frame_h)
            self._right_radius_ratio = self._right_radius_px / float(self._last_frame_h)
        payload = {
            "left_center": list(self._left_joystick_center)
            if self._left_joystick_center is not None
            else None,
            "right_center": list(self._joystick_center)
            if self._joystick_center is not None
            else None,
            "left_center_ratio": list(self._left_center_ratio)
            if self._left_center_ratio is not None
            else None,
            "right_center_ratio": list(self._right_center_ratio)
            if self._right_center_ratio is not None
            else None,
            "left_radius": self._left_radius_px,
            "right_radius": self._right_radius_px,
            "left_radius_ratio": self._left_radius_ratio,
            "right_radius_ratio": self._right_radius_ratio,
            "flight_profile": self._flight_profile,
            "follow_distance_pct": self._follow_distance_pct,
            "max_speed_pct": self._max_speed_pct,
            "advanced_settings": self._collect_settings_dict(),
        }
        save_profile_atomic(self._profile_path(), payload)

    @staticmethod
    def _clamp_frame_touch(
        x: float, y: float, fw: int, fh: int, margin: int = 8
    ) -> Tuple[int, int]:
        """PORT: MainWindow._clamp_frame_touch"""
        cx = max(margin, min(max(margin, fw - margin), int(round(x))))
        cy = max(margin, min(max(margin, fh - margin), int(round(y))))
        return (cx, cy)

    def _apply_radii(
        self, left_rad: int, right_rad: int, save: bool = True
    ) -> Tuple[int, int]:
        """PORT: MainWindow._apply_radii"""
        lo = self.config.min_joystick_radius_px
        hi = self.config.max_joystick_radius_px_limit
        left_rad = max(lo, min(hi, int(left_rad)))
        right_rad = max(lo, min(hi, int(right_rad)))
        self._left_radius_px = left_rad
        self._right_radius_px = right_rad
        self.pd.set_joystick_radii(left_rad, right_rad)
        if save:
            self._save_calibration_profile()
        return (left_rad, right_rad)

    def _sync_default_joystick_geometry(self, fw: int, fh: int) -> None:
        """PORT: MainWindow._sync_default_joystick_geometry"""
        if fw <= 0 or fh <= 0 or fh > fw:
            return
        left_def, right_def = ADBBridge.get_normalized_joystick_centers(fw, fh)
        if self._left_center_ratio is not None:
            left_def = (self._left_center_ratio[0] * fw, self._left_center_ratio[1] * fh)
        if self._right_center_ratio is not None:
            right_def = (self._right_center_ratio[0] * fw, self._right_center_ratio[1] * fh)
        if self._left_joystick_center is None or self._left_center_ratio is not None:
            self._left_joystick_center = left_def
        if self._joystick_center is None or self._right_center_ratio is not None:
            self._joystick_center = right_def
        if not self._has_custom_radii:
            drag_r = max(
                self.config.min_joystick_radius_px,
                min(
                    self.config.max_joystick_radius_px_limit,
                    int(round(fh * self.config.joystick_max_drag_height_ratio)),
                ),
            )
            if drag_r != self._left_radius_px or drag_r != self._right_radius_px:
                self._apply_radii(drag_r, drag_r, save=False)
        elif self._left_radius_ratio is not None or self._right_radius_ratio is not None:
            lo = self.config.min_joystick_radius_px
            hi = self.config.max_joystick_radius_px_limit
            lr = (
                max(lo, min(hi, int(round(fh * self._left_radius_ratio))))
                if self._left_radius_ratio is not None
                else self._left_radius_px
            )
            rr = (
                max(lo, min(hi, int(round(fh * self._right_radius_ratio))))
                if self._right_radius_ratio is not None
                else self._right_radius_px
            )
            if lr != self._left_radius_px or rr != self._right_radius_px:
                self._apply_radii(lr, rr, save=False)

    # ------------------------------------------------------------------
    # Main Loop & Tick (PORT: MainWindow._on_frame_tick + _on_status_tick)
    # ------------------------------------------------------------------
    def run_loop(self) -> None:
        """Blocking ~60 Hz control loop; MUST run on process main thread (DualSense/SDL2)."""
        interval_sec = max(0.005, float(self.config.ui_timer_interval_ms) / 1000.0)
        self._last_tick_ts = time.perf_counter()
        self._last_status_tick_ts = time.monotonic()

        with _windows_high_res_timer():
            while not self._stop_event.is_set() and not self._shutdown_requested:
                tick_start = time.perf_counter()
                try:
                    self.step_tick()
                    now_mono = time.monotonic()
                    if (now_mono - self._last_status_tick_ts) >= self.config.health_poll_interval_sec:
                        self._last_status_tick_ts = now_mono
                        self.status_tick()
                except Exception as exc:
                    self._loop_error_count += 1
                    try:
                        self.adb.release_touch(emergency=True)
                    except Exception as rel_exc:
                        print(f"[ENGINE-ERR] release_touch failed: {rel_exc}")
                    self._is_tracking = False
                    self._rth_active = False
                    msg = f"Kontrol döngüsü hatası: {exc}"
                    self._critical_overlay = msg
                    self._latest_alert = Alert("critical", "Kontrol Hatası", msg)
                    self._emit_event("critical", {"title": "Kontrol Hatası", "instruction": msg})
                    print(f"[ENGINE-ERR] {msg}")

                elapsed = time.perf_counter() - tick_start
                remain = interval_sec - elapsed
                if remain > 0.002:
                    time.sleep(remain - 0.0015)
                while (time.perf_counter() - tick_start) < interval_sec:
                    if self._stop_event.is_set() or self._shutdown_requested:
                        break
                    time.sleep(0)

    def _drain_commands(self) -> None:
        for cmd in self._cmd_queue.drain_all():
            ack = self._handle_command(cmd)
            self._emit_ack(ack)

    def step_tick(self) -> None:
        """Single control tick preserving MainWindow._on_frame_tick 9-step order."""
        self._heartbeat_ts = time.monotonic()
        now = time.perf_counter()
        dt = max(1e-4, now - self._last_tick_ts)
        self._last_tick_ts = now
        self._dt_samples_ms.append(dt * 1000.0)

        # Immediate emergency stop flag bypasses command queue
        if self._estop_flag.is_set():
            self._estop_flag.clear()
            self.emergency_stop()
            self._publish_snapshot()
            return

        self._drain_commands()
        if self._shutdown_requested:
            return

        # (1) DualSense poll and events (PORT: MainWindow._on_frame_tick)
        lx, ly, rx, ry, ds_active = self.dualsense.poll()
        self._last_ds_sticks = (lx, ly, rx, ry, ds_active)
        if self.dualsense.consume_estop_event():
            if self._rth_active:
                self._stop_rth("USER_CANCEL", emergency=False)
            else:
                self.emergency_stop()
            self._publish_snapshot()
            return
        if hasattr(self.dualsense, "consume_rth_hold_event") and self.dualsense.consume_rth_hold_event():
            if self._rth_active:
                self._stop_rth("USER_CANCEL", emergency=True)
            else:
                self._try_start_rth(notify_if_blocked=True)
            self._publish_snapshot()
            return
        if self.dualsense.consume_disconnect_event() and self._autonomy_active:
            if self._rth_active:
                self._stop_rth("GAMEPAD_DISCONNECT", emergency=True)
            else:
                self._on_dualsense_disconnected()
            self._publish_snapshot()
            return
        if self.dualsense.consume_override_event():
            if self._rth_active:
                self._on_rth_stick_override()
            else:
                self._on_dualsense_override()
        if self.dualsense.consume_bookmark_event():
            self._trigger_manual_bookmark("DualSense Ucgen tusu")
        if hasattr(self.dualsense, "consume_pilot_save_event") and self.dualsense.consume_pilot_save_event():
            self._on_pilot_save_requested()

        # (2) Frame acquisition & freeze check (PORT: MainWindow._on_frame_tick)
        demo_mode = self.demo_source.is_demo_mode
        active_src: FrameSource = self.demo_source if demo_mode else self.frame_source
        ok, frame, frame_ts = active_src.get_latest_frame_with_ts()

        if ok and frame is not None:
            if not active_src.last_frame_is_stale:
                self.health.mark_frame_received()
            else:
                if self._autonomy_active:
                    alert = Alert("critical", "Görüntü Durdu", "Yeni video karesi alınamadı; takip durduruldu. Kontrolü devralın.")
                    self._on_freeze_alert(alert)
                    self._publish_snapshot()
                    return

            # (3) Frame size & default joystick geometry
            fh, fw = frame.shape[:2]
            self._last_frame_h, self._last_frame_w = fh, fw
            with self._latest_frame_lock:
                self._latest_raw_frame = frame
                self._latest_raw_frame_ts = frame_ts
                self._frame_seq += 1
            self._sync_default_joystick_geometry(fw, fh)

            # (4) Submit frame to InferenceWorker & check worker failures
            self.inference_worker.submit_frame(frame, frame_ts=frame_ts)
            track_res, inf_ms, result_ts = self.inference_worker.get_latest_result()
            self._last_track_res = track_res
            self._last_inf_ms = inf_ms

            _err_cnt, _consec, inf_failed, last_err = self.inference_worker.get_error_stats()
            if inf_failed:
                release_ok = self._set_tracking(False, emergency=True) if self._is_tracking else True
                if release_ok and not self._critical_overlay:
                    msg = f"Algılama (Inference) hatası: {last_err}"
                    self._critical_overlay = msg
                    self._latest_alert = Alert("critical", "Algılama Hatası", msg)
                    self._emit_event("critical", {"title": "Algılama Hatası", "instruction": msg})

            # (5) Yaw-search / target_lost / inference_stale handling
            if self._yaw_search_active and (
                track_res.locked_target is not None or track_res.reacquired
            ):
                self._yaw_search_active = False
                self.tracker.set_yaw_search_active(False)
                self.pd.begin_reacquire_ramp(0.45)

            if self._is_tracking and track_res.target_lost:
                if self._yaw_search_active:
                    if (
                        time.monotonic() - self._yaw_search_start_ts
                    ) >= self.config.yaw_search_duration_sec:
                        self._yaw_search_active = False
                        self.tracker.set_yaw_search_active(False)
                        self._on_target_lost()
                else:
                    safe_mode_off = self.pd.speed_limit_pct > (
                        self.config.safe_mode_speed_limit + 1e-6
                    )
                    if (
                        self.config.yaw_search_enabled
                        and safe_mode_off
                        and self.adb.supports_dual_touch
                    ):
                        self._yaw_search_active = True
                        self._yaw_search_start_ts = time.monotonic()
                        self._yaw_search_dir = (
                            (1 if track_res.target_vel_x >= 0.0 else -1)
                            if abs(track_res.target_vel_x) >= 10.0
                            else self._last_err_x_sign
                        )
                        self.tracker.set_yaw_search_active(True)
                    else:
                        self._on_target_lost()

            ref_ts = track_res.frame_ts if track_res.frame_ts > 0.0 else result_ts
            inference_stale = (
                ref_ts > 0.0
                and (time.monotonic() - ref_ts) > self.config.inference_stale_timeout_sec
            )
            if inference_stale and self._is_tracking:
                if self._set_tracking(False, emergency=True):
                    msg = "Algılama sonucu eskidi; takip durduruldu ve joystick bırakma komutu gönderildi."
                    self._critical_overlay = msg
                    self._latest_alert = Alert("critical", "Algılama Gecikti", msg)
                    self._emit_event("critical", {"title": "Algılama Gecikti", "instruction": msg})
            has_active_target = (
                self._yaw_search_active
                or (track_res.locked_target is not None)
                or (
                    track_res.is_coasting
                    and track_res.smooth_cx is not None
                    and track_res.smooth_area is not None
                )
            )

            # (6) Control branches
            pd_out: Optional[PDOutput] = None
            adb_write_ms: float = 0.0
            adb_packet_sent: bool = False
            adb_right_xy: Optional[Tuple[int, int]] = None
            adb_left_xy: Optional[Tuple[int, int]] = None
            if (
                self._is_tracking
                and has_active_target
                and not inference_stale
                and self._joystick_center is not None
                and self.tracker.target_area is not None
            ):
                if fh > fw:
                    self._set_tracking(False)
                else:
                    jcx, jcy = self._joystick_center
                    ljcx, ljcy = (
                        self._left_joystick_center
                        if self._left_joystick_center is not None
                        else (None, None)
                    )
                    if self._yaw_search_active and ljcx is not None and ljcy is not None:
                        pd_out = self.pd.compute_yaw_search(
                            direction=self._yaw_search_dir,
                            speed_pct=self.config.yaw_search_speed_pct,
                            dt=dt,
                            joy_cx=jcx,
                            joy_cy=jcy,
                            left_joy_cx=ljcx,
                            left_joy_cy=ljcy,
                        )
                    elif track_res.is_coasting:
                        if not self._was_coasting:
                            self.pd.sync_slew_to_zero()
                            self._was_coasting = True
                        safe_mode_off = self.pd.speed_limit_pct > (
                            self.config.safe_mode_speed_limit + 1e-6
                        )
                        if (
                            self.config.coast_soft_taper_enabled
                            and safe_mode_off
                            and track_res.coast_taper > 0.0
                            and track_res.smooth_cx is not None
                        ):
                            taper_scale = min(0.5, track_res.coast_taper)
                            pd_out = self.pd.compute(
                                target_cx=track_res.smooth_cx,
                                current_area=self.tracker.target_area,
                                target_area=self.tracker.target_area,
                                frame_width=fw,
                                joy_cx=jcx,
                                joy_cy=jcy,
                                dt=dt,
                                left_joy_cx=ljcx,
                                left_joy_cy=ljcy,
                                user_lx=lx,
                                user_ly=ly,
                                speed_scale=taper_scale,
                                target_cy=track_res.smooth_cy,
                                frame_height=fh,
                            )
                        else:
                            pd_out = PDOutput(
                                touch_x=int(round(jcx)),
                                touch_y=int(round(jcy)),
                                roll_offset=0.0,
                                pitch_offset=0.0,
                                err_x=0.0,
                                norm_area_err=0.0,
                                left_touch_x=int(round(ljcx)) if ljcx is not None else None,
                                left_touch_y=int(round(ljcy)) if ljcy is not None else None,
                                yaw_offset=0.0,
                            )
                    else:
                        if self._was_coasting or track_res.reacquired:
                            self._was_coasting = False
                            self.pd.begin_reacquire_ramp(0.45)

                        target_cx = (
                            track_res.smooth_cx
                            if track_res.smooth_cx is not None
                            else track_res.locked_target.cx  # type: ignore[union-attr]
                        )
                        target_cy = (
                            track_res.smooth_cy
                            if track_res.smooth_cy is not None
                            else (
                                track_res.locked_target.cy
                                if track_res.locked_target is not None
                                else None
                            )
                        )
                        target_area_now = (
                            track_res.smooth_area
                            if track_res.smooth_area is not None
                            else track_res.locked_target.area  # type: ignore[union-attr]
                        )
                        target_height_now = (
                            track_res.smooth_height
                            if track_res.smooth_height is not None
                            else (
                                track_res.locked_target.height
                                if track_res.locked_target is not None
                                else None
                            )
                        )
                        speed_scale = (
                            0.5 if track_res.track_state == "VISUAL_FALLBACK" else 1.0
                        )
                        if track_res.seq != self._last_track_seq:
                            inf_dt = (
                                (track_res.frame_ts - self._last_inf_frame_ts)
                                if (
                                    self._last_inf_frame_ts > 0.0
                                    and track_res.frame_ts > self._last_inf_frame_ts
                                )
                                else dt
                            )
                            self._last_track_seq = track_res.seq
                            self._last_inf_frame_ts = track_res.frame_ts
                            pd_out = self.pd.compute(
                                target_cx=target_cx,
                                current_area=target_area_now,
                                target_area=self.tracker.target_area,
                                frame_width=fw,
                                joy_cx=jcx,
                                joy_cy=jcy,
                                dt=inf_dt,
                                left_joy_cx=ljcx,
                                left_joy_cy=ljcy,
                                user_lx=lx,
                                user_ly=ly,
                                current_height=target_height_now,
                                target_height=self.tracker.target_height,
                                speed_scale=speed_scale,
                                target_cy=target_cy,
                                frame_height=fh,
                            )
                            if abs(pd_out.err_x) > 1e-4:
                                self._last_err_x_sign = 1 if pd_out.err_x >= 0.0 else -1
                        else:
                            pd_out = self.pd.step_slew_only(
                                dt=dt,
                                joy_cx=jcx,
                                joy_cy=jcy,
                                left_joy_cx=ljcx,
                                left_joy_cy=ljcy,
                                user_lx=lx,
                                user_ly=ly,
                                speed_scale=speed_scale,
                            )

                    if self.config.ego_comp_enabled and pd_out is not None:
                        yaw_norm = pd_out.post_slew_yaw / max(
                            1.0, float(self.pd.left_max_radius)
                        )
                        raw_ego = (
                            0.0
                            if abs(yaw_norm) < 0.05
                            else (-yaw_norm * self.config.ego_yaw_px_per_unit * dt)
                        )
                        self._ego_motion_ema_px = (0.4 * raw_ego) + (
                            0.6 * self._ego_motion_ema_px
                        )
                        self.tracker.set_ego_motion_px(self._ego_motion_ema_px)
                    else:
                        self._ego_motion_ema_px = 0.0
                        self.tracker.set_ego_motion_px(0.0)

                    if not demo_mode and self._is_tracking and pd_out is not None:
                        right_xy = self._clamp_frame_touch(
                            pd_out.touch_x, pd_out.touch_y, fw, fh
                        )
                        left_xy_raw = (
                            self._clamp_frame_touch(
                                pd_out.left_touch_x, pd_out.left_touch_y, fw, fh
                            )
                            if (
                                pd_out.left_touch_x is not None
                                and pd_out.left_touch_y is not None
                            )
                            else None
                        )
                        right_xy, left_xy = self._apply_neutral_anchor_if_needed(
                            right_xy, left_xy_raw, fw, fh
                        )
                        adb_right_xy = right_xy
                        adb_t0 = time.perf_counter()
                        if left_xy is not None:
                            adb_left_xy = left_xy
                            dual_ok = (
                                self.adb.send_dual_touch(left_xy, right_xy, fw, fh)
                                if self._is_tracking
                                else False
                            )
                            adb_packet_sent = bool(dual_ok)
                        else:
                            if self._is_tracking:
                                res_single = self.adb.send_touch_move(
                                    right_xy[0], right_xy[1], fw, fh
                                )
                                adb_packet_sent = bool(
                                    res_single[0]
                                    if isinstance(res_single, tuple)
                                    else res_single
                                )
                        adb_write_ms = (time.perf_counter() - adb_t0) * 1000.0
                        if not adb_packet_sent and self._is_tracking:
                            if self._set_tracking(False, emergency=True):
                                msg = "Kontrol komutu iletilemedi; takip durduruldu. Kontrolü devralın."
                                self._critical_overlay = msg
                                self._latest_alert = Alert("critical", "Kontrol Bağlantısı Hatası", msg)
                                self._emit_event("critical", {"title": "Kontrol Bağlantısı Hatası", "instruction": msg})
            elif (
                self._rth_active
                and not inference_stale
                and self._joystick_center is not None
                and self._left_joystick_center is not None
            ):
                if fh > fw:
                    self._stop_rth("ORIENTATION_PORTRAIT", emergency=True)
                else:
                    prev_rth_inf_ts = self._rth_last_inf_ts
                    if track_res.seq != self._rth_last_seq:
                        if (
                            self._rth_last_inf_ts > 0.0
                            and track_res.frame_ts > self._rth_last_inf_ts
                        ):
                            inst_rth_fps = 1.0 / max(
                                1e-3, track_res.frame_ts - self._rth_last_inf_ts
                            )
                            self._rth_fps = (
                                inst_rth_fps
                                if self._rth_fps == 0.0
                                else (0.7 * self._rth_fps + 0.3 * inst_rth_fps)
                            )
                        self._rth_last_seq = track_res.seq
                        self._rth_last_inf_ts = track_res.frame_ts

                    inf_dt = (
                        max(0.01, min(0.25, track_res.frame_ts - prev_rth_inf_ts))
                        if (
                            prev_rth_inf_ts > 0.0
                            and track_res.frame_ts > prev_rth_inf_ts
                        )
                        else dt
                    )
                    rth_out = self.rth.step(frame, track_res.detections, dt=inf_dt)
                    self._rth_last_output = rth_out
                    self._rth_last_corr = rth_out.matched_corr
                    if rth_out.reject_reason == "AMBIGUOUS_CANDIDATE":
                        alert = Alert(
                            "warning",
                            "Birden fazla aday",
                            "Pilot doğrulanamıyor; kontrolü devralmaya hazır olun.",
                        )
                        self._latest_alert = alert
                    elif (
                        rth_out.state == "VISUAL_APPROACH"
                        and rth_out.matched_det is None
                    ):
                        alert = Alert(
                            "warning",
                            "Pilot kayboldu",
                            "Yaklaşma durduruldu; pilot yeniden aranıyor.",
                        )
                        self._latest_alert = alert

                    if rth_out.finished:
                        is_ok = rth_out.stop_reason in ("PILOT_FOUND", "PILOT_REACHED")
                        self._stop_rth(rth_out.stop_reason, emergency=not is_ok)
                    else:
                        jcx, jcy = self._joystick_center
                        ljcx, ljcy = self._left_joystick_center
                        if (
                            rth_out.state == "VISUAL_APPROACH"
                            and rth_out.matched_det is None
                        ):
                            self.pd.reset()
                            if not demo_mode and not self._release_touch_or_alarm(
                                emergency=True
                            ):
                                self._stop_rth("COMMAND_FAILED", emergency=True)
                            continue_rth = False
                        else:
                            continue_rth = True

                        if not continue_rth:
                            pass
                        elif (
                            rth_out.state == "VISUAL_APPROACH"
                            and rth_out.matched_det is not None
                        ):
                            pd_out = self.pd.compute_approach_step(
                                target_cx=rth_out.matched_det.cx,
                                frame_width=fw,
                                pitch_pct=rth_out.pitch_pct,
                                dt=inf_dt,
                                joy_cx=jcx,
                                joy_cy=jcy,
                                left_joy_cx=ljcx,
                                left_joy_cy=ljcy,
                            )
                        else:
                            pd_out = self.pd.apply_open_loop_slew(
                                rth_out.roll_pct,
                                rth_out.pitch_pct,
                                rth_out.yaw_pct,
                                rth_out.throttle_pct,
                                inf_dt,
                                jcx,
                                jcy,
                                ljcx,
                                ljcy,
                            )

                        if continue_rth and not demo_mode and self._rth_active and pd_out is not None:
                            right_xy = self._clamp_frame_touch(
                                pd_out.touch_x, pd_out.touch_y, fw, fh
                            )
                            left_xy_raw = (
                                self._clamp_frame_touch(
                                    pd_out.left_touch_x, pd_out.left_touch_y, fw, fh
                                )
                                if (
                                    pd_out.left_touch_x is not None
                                    and pd_out.left_touch_y is not None
                                )
                                else None
                            )
                            right_xy, left_xy = self._apply_neutral_anchor_if_needed(
                                right_xy, left_xy_raw, fw, fh
                            )
                            adb_right_xy = right_xy
                            adb_t0 = time.perf_counter()
                            if left_xy is not None:
                                adb_left_xy = left_xy
                                adb_packet_sent = bool(
                                    self.adb.send_dual_touch(
                                        left_xy, right_xy, fw, fh, autonomous=True
                                    )
                                )
                            else:
                                res_single = self.adb.send_touch_move(
                                    right_xy[0], right_xy[1], fw, fh, autonomous=True
                                )
                                adb_packet_sent = bool(
                                    res_single[0]
                                    if isinstance(res_single, tuple)
                                    else res_single
                                )
                            adb_write_ms = (time.perf_counter() - adb_t0) * 1000.0
                            if not adb_packet_sent:
                                self._stop_rth("COMMAND_FAILED", emergency=True)
            elif self._autonomy_active:
                self._release_touch_or_alarm()
            elif (
                self._step == 4
                and self._flight_mode != "MANUAL"
                and self._follow_distance_pct != 0
                and not inference_stale
                and track_res.locked_target is not None
                and not track_res.is_coasting
                and not track_res.target_lost
                and self._joystick_center is not None
                and self.tracker.target_area is not None
                and not self.adb.is_estop_latched
                and not self._critical_overlay
                and fh <= fw
            ):
                jcx, jcy = self._joystick_center
                ljcx, ljcy = (
                    self._left_joystick_center
                    if self._left_joystick_center is not None
                    else (None, None)
                )
                cur_area = (
                    track_res.smooth_area
                    if track_res.smooth_area is not None
                    else track_res.locked_target.area
                )
                cur_h = (
                    track_res.smooth_height
                    if track_res.smooth_height is not None
                    else track_res.locked_target.height
                )
                pd_raw = self.pd.compute(
                    target_cx=float(self._last_frame_w) * 0.5,
                    current_area=cur_area,
                    target_area=self.tracker.target_area,
                    frame_width=fw,
                    joy_cx=jcx,
                    joy_cy=jcy,
                    dt=dt,
                    left_joy_cx=ljcx,
                    left_joy_cy=ljcy,
                    current_height=cur_h,
                    target_height=self.tracker.target_height,
                    target_cy=float(self._last_frame_h) * 0.5,
                    frame_height=fh,
                )
                if abs(pd_raw.norm_area_err) <= 1e-6 or pd_raw.touch_y == int(round(jcy)):
                    if self._pretrack_pitch_active:
                        self._release_touch_or_alarm()
                        self._pretrack_pitch_active = False
                else:
                    pd_out = PDOutput(
                        touch_x=int(round(jcx)),
                        touch_y=pd_raw.touch_y,
                        roll_offset=0.0,
                        pitch_offset=pd_raw.pitch_offset,
                        err_x=0.0,
                        norm_area_err=pd_raw.norm_area_err,
                        left_touch_x=int(round(ljcx)) if ljcx is not None else None,
                        left_touch_y=int(round(ljcy)) if ljcy is not None else None,
                        yaw_offset=0.0,
                        soft_deadzone_dist=pd_raw.soft_deadzone_dist,
                        p_pitch=pd_raw.p_pitch,
                        d_pitch=pd_raw.d_pitch,
                        pre_expo_pitch=pd_raw.pre_expo_pitch,
                        post_slew_pitch=pd_raw.post_slew_pitch,
                    )
                    if not demo_mode:
                        right_xy = self._clamp_frame_touch(
                            pd_out.touch_x, pd_out.touch_y, fw, fh
                        )
                        left_xy_raw = (
                            self._clamp_frame_touch(
                                pd_out.left_touch_x, pd_out.left_touch_y, fw, fh
                            )
                            if (
                                pd_out.left_touch_x is not None
                                and pd_out.left_touch_y is not None
                            )
                            else None
                        )
                        right_xy, left_xy = self._apply_neutral_anchor_if_needed(
                            right_xy, left_xy_raw, fw, fh
                        )
                        adb_right_xy = right_xy
                        adb_t0 = time.perf_counter()
                        if left_xy is not None:
                            adb_left_xy = left_xy
                            adb_packet_sent = bool(
                                self.adb.send_dual_touch(left_xy, right_xy, fw, fh)
                            )
                        else:
                            res_single = self.adb.send_touch_move(
                                right_xy[0], right_xy[1], fw, fh
                            )
                            adb_packet_sent = bool(
                                res_single[0]
                                if isinstance(res_single, tuple)
                                else res_single
                            )
                        adb_write_ms = (time.perf_counter() - adb_t0) * 1000.0
                        self._pretrack_pitch_active = True
            elif self._pretrack_pitch_active:
                self._release_touch_or_alarm()
                self._pretrack_pitch_active = False

            self._last_pd_out = pd_out
            self._last_adb_right_xy = adb_right_xy
            self._last_adb_left_xy = adb_left_xy
            self._last_adb_packet_sent = adb_packet_sent
            self._last_adb_write_ms = adb_write_ms

            # (7) BlackBox sample
            if self.blackbox.is_active:
                cur_cmd = (
                    (pd_out.post_slew_roll, pd_out.post_slew_pitch, pd_out.post_slew_yaw)
                    if pd_out is not None
                    else (0.0, 0.0, 0.0)
                )
                cmd_jerk = math.sqrt(
                    (cur_cmd[0] - self._prev_cmd_tuple[0]) ** 2
                    + (cur_cmd[1] - self._prev_cmd_tuple[1]) ** 2
                    + (cur_cmd[2] - self._prev_cmd_tuple[2]) ** 2
                )
                self._prev_cmd_tuple = cur_cmd
                frame_age_ms = (
                    (time.monotonic() - active_src.last_fresh_frame_ts) * 1000.0
                    if active_src.last_fresh_frame_ts > 0.0
                    else 0.0
                )
                small_frame = None
                if cv2 is not None:
                    try:
                        small_frame = cv2.resize(
                            frame,
                            (
                                self.config.blackbox_frame_width,
                                self.config.blackbox_frame_height,
                            ),
                            interpolation=cv2.INTER_AREA,
                        )
                    except Exception:
                        small_frame = None
                bb_sample = BlackBoxSample(
                    timestamp_ms=int(time.time() * 1000),
                    dt_ms=dt * 1000.0,
                    frame_age_ms=frame_age_ms,
                    yolo_inf_ms=inf_ms,
                    adb_write_ms=adb_write_ms,
                    dropped_frames=active_src.dropped_frames,
                    track_state=track_res.track_state,
                    target_class=(
                        track_res.locked_target.label
                        if track_res.locked_target is not None
                        else ""
                    ),
                    yolo_conf=track_res.yolo_conf,
                    hsv_score=track_res.hsv_score,
                    iou_score=track_res.iou_score,
                    raw_bbox=track_res.raw_bbox,
                    ema_bbox=track_res.ema_bbox,
                    kalman_pred=track_res.kalman_pred,
                    target_vel_x=track_res.target_vel_x,
                    target_vel_y=track_res.target_vel_y,
                    bbox_aspect_ratio=track_res.bbox_aspect_ratio,
                    reject_reason=track_res.reject_reason,
                    flight_mode=self._flight_mode,
                    orbit_dir=self.pd.orbit_direction,
                    orbit_speed=self.pd.orbit_speed_pct,
                    dist_setpoint=self.tracker.target_area or 0.0,
                    err_x=pd_out.err_x if pd_out is not None else 0.0,
                    err_dist=pd_out.norm_area_err if pd_out is not None else 0.0,
                    soft_deadzone_x=pd_out.soft_deadzone_x if pd_out is not None else 0.0,
                    soft_deadzone_dist=pd_out.soft_deadzone_dist if pd_out is not None else 0.0,
                    p_roll=pd_out.p_roll if pd_out is not None else 0.0,
                    d_roll=pd_out.d_roll if pd_out is not None else 0.0,
                    p_pitch=pd_out.p_pitch if pd_out is not None else 0.0,
                    d_pitch=pd_out.d_pitch if pd_out is not None else 0.0,
                    p_yaw=pd_out.p_yaw if pd_out is not None else 0.0,
                    d_yaw=pd_out.d_yaw if pd_out is not None else 0.0,
                    yaw_pitch_suppress=pd_out.yaw_pitch_suppress if pd_out is not None else 1.0,
                    pre_expo_roll=pd_out.pre_expo_roll if pd_out is not None else 0.0,
                    pre_expo_pitch=pd_out.pre_expo_pitch if pd_out is not None else 0.0,
                    pre_expo_yaw=pd_out.pre_expo_yaw if pd_out is not None else 0.0,
                    post_slew_roll=cur_cmd[0],
                    post_slew_pitch=cur_cmd[1],
                    post_slew_yaw=cur_cmd[2],
                    cmd_jerk=cmd_jerk,
                    saturated_axes=pd_out.saturated_axes if pd_out is not None else "",
                    adb_right_x=adb_right_xy[0] if adb_right_xy is not None else None,
                    adb_right_y=adb_right_xy[1] if adb_right_xy is not None else None,
                    adb_left_x=adb_left_xy[0] if adb_left_xy is not None else None,
                    adb_left_y=adb_left_xy[1] if adb_left_xy is not None else None,
                    adb_packet_sent=adb_packet_sent,
                    ds_lx=lx,
                    ds_ly=ly,
                    ds_rx=rx,
                    ds_ry=ry,
                    frame_w=fw,
                    frame_h=fh,
                    frame_luma=track_res.frame_luma,
                    blur_score=track_res.blur_score,
                    ego_motion_px=track_res.ego_motion_px,
                    dynamic_conf_thresh=track_res.dynamic_conf_thresh,
                    coast_taper=track_res.coast_taper,
                    search_yaw_active=self._yaw_search_active,
                    rth_state=self.rth.state if self._rth_active else "",
                    rth_scan_step=int(self.rth.scan_step) if self._rth_active else 0,
                    rth_fps=self._rth_fps if self._rth_active else 0.0,
                    pilot_hist_corr=self._rth_last_corr,
                    rth_stop_reason=self._rth_last_stop_reason,
                    proc_cpu_pct=self._metrics_sampler.snapshot().proc_cpu_pct,
                    proc_ram_mb=self._metrics_sampler.snapshot().proc_ram_mb,
                    sys_ram_pct=self._metrics_sampler.snapshot().sys_ram_pct,
                )
                self.blackbox.submit_sample(bb_sample, small_frame)

            if self._pilot_capture_mode:
                pilot_cand = self.tracker.get_active_pilot_candidate(
                    fw, fh, track_res.detections
                )
                self._pilot_candidate_bbox = (
                    (
                        float(pilot_cand.x1),
                        float(pilot_cand.y1),
                        float(pilot_cand.x2),
                        float(pilot_cand.y2),
                    )
                    if pilot_cand is not None
                    else None
                )
            else:
                self._pilot_candidate_bbox = None

            inst_fps = 1.0 / dt
            self._fps_smooth = (
                inst_fps
                if self._fps_smooth == 0.0
                else (0.85 * self._fps_smooth + 0.15 * inst_fps)
            )
        else:
            if self._autonomy_active:
                freeze_alert = self.health.check_frame_freeze(is_flying=True)
                if freeze_alert is not None:
                    if self._rth_active:
                        self._stop_rth("FRAME_FREEZE", emergency=True)
                    else:
                        self._on_freeze_alert(freeze_alert)
            else:
                self.health.mark_frame_received()

        # (8) & (9) Publish state snapshot (includes DualSense manual active flag)
        self._publish_snapshot()

    def status_tick(self) -> None:
        """1 Hz status poll (PORT: MainWindow._on_status_tick)."""
        user_handles = self._get_win_user_handle_count()
        if user_handles is not None and user_handles > 200:
            print(
                f"[WIN-HANDLES] HIGH (>200): {user_handles} step={self._step} "
                f"mode={self._flight_mode} tracking={self._is_tracking} "
                f"demo={self.demo_source.is_demo_mode}"
            )

        is_streaming = self._fps_smooth > 0.0 and self._last_frame_w > 0
        is_demo = self.demo_source.is_demo_mode
        self.health_worker.set_context(
            is_demo,
            self._autonomy_active,
            self._last_frame_w,
            self._last_frame_h,
            is_streaming=is_streaming,
        )
        (phone_ok, _ds_ok, is_demo, _landscape_ok, _compute_dev, _dual_touch), alert = (
            self.health_worker.get_latest()
        )
        _lx, _ly, _rx, _ry, ds_active = self._last_ds_sticks

        if self._autonomy_active and alert.severity == "critical":
            if self._rth_active:
                reason = (
                    "PHONE_BATTERY_LOW"
                    if "Telefon Bataryası" in alert.title
                    else "HEALTH_CRITICAL"
                )
                self._stop_rth(reason, emergency=True)
            else:
                rel_ok = self._set_tracking(False)
                if rel_ok:
                    self._critical_overlay = alert.instruction
                    self._latest_alert = alert
                self._emit_event(
                    "critical", {"title": alert.title, "instruction": alert.instruction}
                )
        elif not (ds_active and not self._autonomy_active):
            if self._model_load_error:
                self._latest_alert = Alert(
                    "critical", "Model Yükleme Hatası", self._model_load_error
                )
            elif not self.tracker.models_ready:
                self._latest_alert = Alert(
                    "warning",
                    "Modeller Hazırlanıyor",
                    "YOLOv8n ve Pose modelleri indiriliyor / yükleniyor...",
                )
            else:
                self._latest_alert = alert

        if not phone_ok and self._scrcpy_started and not is_demo:
            self._scrcpy_started = False
            self._next_scrcpy_retry_ts = 0.0
            self.frame_source.stop()
        elif phone_ok and not self._scrcpy_started and not is_demo:
            now_retry = time.monotonic()
            if now_retry >= self._next_scrcpy_retry_ts:
                started = bool(self.frame_source.start())
                if started:
                    self._scrcpy_started = True
                    self._next_scrcpy_retry_ts = 0.0
                else:
                    self._next_scrcpy_retry_ts = now_retry + 2.5
                    src_err = getattr(self.frame_source, "last_error", "")
                    if src_err:
                        self._latest_alert = Alert("warning", "Video Akışı Bekleniyor", src_err)

        if self._step == 1 and (is_demo or phone_ok):
            self._set_step(3 if self._joystick_center is not None else 2)

        self._publish_snapshot()

    @staticmethod
    def _get_win_user_handle_count() -> Optional[int]:
        if sys.platform != "win32":
            return None
        try:
            proc = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
            return int(ctypes.windll.user32.GetGuiResources(proc, 1))  # type: ignore[attr-defined]
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Command Handlers (PORT: MainWindow._on_*, _set_*, _toggle_*)
    # ------------------------------------------------------------------
    def _handle_command(self, cmd: Command) -> CommandAck:
        name = cmd.name
        args = cmd.args or {}

        if name == "toggle_tracking":
            return self._cmd_toggle_tracking(cmd.cmd_id)
        if name == "set_flight_mode":
            return self._cmd_set_flight_mode(cmd.cmd_id, args)
        if name == "set_flight_profile":
            return self._cmd_set_flight_profile(cmd.cmd_id, args)
        if name == "set_follow_distance":
            return self._cmd_set_follow_distance(cmd.cmd_id, args)
        if name == "set_max_speed":
            return self._cmd_set_max_speed(cmd.cmd_id, args)
        if name == "set_orbit_params":
            return self._cmd_set_orbit_params(cmd.cmd_id, args)
        if name == "set_joystick_radius":
            return self._cmd_set_joystick_radius(cmd.cmd_id, args)
        if name == "calibrate_side":
            return self._cmd_calibrate_side(cmd.cmd_id, args)
        if name == "apply_auto_calibration":
            return self._cmd_apply_auto_calibration(cmd.cmd_id, args)
        if name == "canvas_click":
            return self._cmd_canvas_click(cmd.cmd_id, args)
        if name == "roi_select":
            return self._cmd_roi_select(cmd.cmd_id, args)
        if name == "recalibrate":
            self._on_recalibrate()
            return CommandAck(cmd.cmd_id, True, "ok")
        if name == "apply_settings":
            return self._cmd_apply_settings(cmd.cmd_id, args)
        if name == "reset_settings_defaults":
            defaults = get_default_settings_dict()
            self._apply_settings_dict(defaults, save=True)
            self._emit_event(
                "toast",
                {
                    "title": "Ayarlar Güncellendi",
                    "instruction": "Gelişmiş uçuş ayarları ve tuş atamaları uygulandı.",
                },
            )
            return CommandAck(cmd.cmd_id, True, "ok")
        if name == "demo_start":
            path = str(args.get("file_path", "")).strip()
            if not path:
                return CommandAck(cmd.cmd_id, False, "invalid_file")
            if self.demo_source.start_file(path):
                self._critical_overlay = ""
                if self._step == 1:
                    self._set_step(3 if self._joystick_center is not None else 2)
                return CommandAck(cmd.cmd_id, True, "ok")
            return CommandAck(cmd.cmd_id, False, "invalid_file")
        if name == "demo_stop":
            if self.demo_source.is_demo_mode:
                self._set_tracking(False)
                self.demo_source.stop()
                self._scrcpy_started = False
                self._last_frame_w = 0
                self._last_frame_h = 0
                self._fps_smooth = 0.0
                self._critical_overlay = ""
            return CommandAck(cmd.cmd_id, True, "ok")
        if name == "blackbox_bookmark":
            if not self.blackbox.is_active:
                return CommandAck(cmd.cmd_id, False, "blackbox_inactive")
            self._trigger_manual_bookmark("Web Arayuz (G)")
            return CommandAck(cmd.cmd_id, True, "ok")
        if name == "set_rth_enabled":
            enabled = bool(args.get("enabled", False))
            self._rth_enabled = enabled
            self.config.rth_enabled = enabled
            self._save_calibration_profile()
            return CommandAck(cmd.cmd_id, True, "ok", {"rth_enabled": enabled})
        if name == "toggle_rth":
            if self._rth_active:
                self._stop_rth("USER_CANCEL", emergency=True)
                return CommandAck(cmd.cmd_id, True, "ok", {"rth_active": False})
            ok = self._try_start_rth(notify_if_blocked=True)
            return CommandAck(
                cmd.cmd_id,
                ok,
                "ok" if ok else "rth_blocked",
                {"rth_active": self._rth_active},
            )
        if name == "set_pilot_capture_mode":
            active = bool(args.get("active", False))
            self._on_pilot_capture_mode_changed(active)
            return CommandAck(cmd.cmd_id, True, "ok", {"pilot_capture_mode": active})
        if name == "pilot_save":
            ok, err_msg = self._on_pilot_save_requested()
            return CommandAck(
                cmd.cmd_id,
                ok,
                "ok" if ok else "pilot_save_failed",
                {"error": err_msg} if err_msg else {},
            )
        if name == "pilot_reset":
            self._on_pilot_reset_requested()
            return CommandAck(cmd.cmd_id, True, "ok")
        if name == "shutdown":
            self._shutdown_requested = True
            return CommandAck(cmd.cmd_id, True, "ok")
        return CommandAck(cmd.cmd_id, False, "unknown_command")

    def _cmd_toggle_tracking(self, cmd_id: int) -> CommandAck:
        """PORT: MainWindow._toggle_tracking with full server-side preconditions."""
        if self._is_tracking:
            self._set_tracking(False)
            return CommandAck(cmd_id, True, "ok", {"tracking_active": False})

        if self._step != 4:
            return CommandAck(cmd_id, False, "invalid_step")
        if self._flight_mode == "MANUAL":
            return CommandAck(cmd_id, False, "manual_mode_blocked")
        if not self.tracker.models_ready:
            return CommandAck(cmd_id, False, "models_not_ready")
        active_src: FrameSource = (
            self.demo_source if self.demo_source.is_demo_mode else self.frame_source
        )
        if active_src.last_frame_is_stale or self._last_frame_w <= 0:
            return CommandAck(cmd_id, False, "stale_frame")
        if self._critical_overlay:
            return CommandAck(cmd_id, False, "critical_alert_active")
        if self.tracker.locked_track_id is None:
            return CommandAck(cmd_id, False, "no_locked_target")

        self._set_tracking(True)
        return CommandAck(cmd_id, True, "ok", {"tracking_active": True})

    def _cmd_set_flight_mode(self, cmd_id: int, args: Dict[str, Any]) -> CommandAck:
        mode = str(args.get("mode", "")).upper()
        if mode not in ("FOLLOW", "CIRCLE", "MANUAL"):
            return CommandAck(cmd_id, False, "invalid_args")
        self._on_flight_mode_changed(mode)
        return CommandAck(cmd_id, True, "ok", {"mode": mode})

    def _cmd_set_flight_profile(self, cmd_id: int, args: Dict[str, Any]) -> CommandAck:
        profile = str(args.get("profile", "")).upper()
        if profile not in ("CINEMATIC", "BALANCED", "DYNAMIC"):
            return CommandAck(cmd_id, False, "invalid_args")
        self._on_flight_profile_changed(profile, save=True)
        return CommandAck(cmd_id, True, "ok", {"profile": profile})

    def _cmd_set_follow_distance(self, cmd_id: int, args: Dict[str, Any]) -> CommandAck:
        offset = args.get("offset")
        if isinstance(offset, bool) or not isinstance(offset, (int, float)):
            return CommandAck(cmd_id, False, "invalid_args")
        val = int(offset)
        if val < -50 or val > 50:
            return CommandAck(cmd_id, False, "invalid_args")
        self._on_follow_distance_changed(val)
        return CommandAck(cmd_id, True, "ok", {"offset": val})

    def _cmd_set_max_speed(self, cmd_id: int, args: Dict[str, Any]) -> CommandAck:
        pct_raw = args.get("pct")
        if isinstance(pct_raw, bool) or not isinstance(pct_raw, (int, float)):
            return CommandAck(cmd_id, False, "invalid_args")
        pct = int(pct_raw)
        if pct < 20 or pct > 100:
            return CommandAck(cmd_id, False, "invalid_args")
        clamped = False
        if self._safe_mode_enabled:
            limit_pct = int(round(self.config.safe_mode_speed_limit * 100))
            if pct > limit_pct:
                pct = limit_pct
                clamped = True
        self._max_speed_pct = pct
        self.pd.set_speed_limit(pct / 100.0)
        self._save_calibration_profile()
        return CommandAck(
            cmd_id,
            True,
            "clamped_to_safe_mode" if clamped else "ok",
            {"pct": pct, "clamped": clamped},
        )

    def _cmd_set_orbit_params(self, cmd_id: int, args: Dict[str, Any]) -> CommandAck:
        direction = args.get("direction")
        speed_pct = args.get("speed_pct")
        if (
            isinstance(direction, bool)
            or not isinstance(direction, int)
            or direction not in (-1, 1)
        ):
            return CommandAck(cmd_id, False, "invalid_args")
        if isinstance(speed_pct, bool) or not isinstance(speed_pct, (int, float)):
            return CommandAck(cmd_id, False, "invalid_args")
        sp = float(speed_pct)
        if sp < self.config.orbit_min_speed_pct or sp > self.config.orbit_max_speed_pct:
            return CommandAck(cmd_id, False, "invalid_args")
        self.pd.set_orbit_direction(direction)
        self.pd.set_orbit_speed(sp)
        return CommandAck(cmd_id, True, "ok", {"direction": direction, "speed_pct": sp})

    def _cmd_set_joystick_radius(self, cmd_id: int, args: Dict[str, Any]) -> CommandAck:
        side = str(args.get("side", "")).upper()
        rad_raw = args.get("radius_px")
        if side not in ("LEFT", "RIGHT") or isinstance(rad_raw, bool) or not isinstance(
            rad_raw, (int, float)
        ):
            return CommandAck(cmd_id, False, "invalid_args")
        if side == "LEFT" and not (
            self.demo_source.is_demo_mode or self.adb.supports_dual_touch
        ):
            return CommandAck(cmd_id, False, "left_joystick_disabled")
        req_rad = int(round(float(rad_raw)))
        self._has_custom_radii = True
        if side == "LEFT":
            lr, _ = self._apply_radii(req_rad, self._right_radius_px, save=False)
            if self._last_frame_h > 0:
                self._left_radius_ratio = lr / float(self._last_frame_h)
            self._save_calibration_profile()
            actual = lr
        else:
            _, rr = self._apply_radii(self._left_radius_px, req_rad, save=False)
            if self._last_frame_h > 0:
                self._right_radius_ratio = rr / float(self._last_frame_h)
            self._save_calibration_profile()
            actual = rr
        clamped = actual != req_rad
        return CommandAck(
            cmd_id,
            True,
            "clamped" if clamped else "ok",
            {"side": side, "radius_px": actual, "clamped": clamped},
        )

    def _cmd_calibrate_side(self, cmd_id: int, args: Dict[str, Any]) -> CommandAck:
        side = str(args.get("side", "")).upper()
        if side not in ("", "LEFT", "RIGHT"):
            return CommandAck(cmd_id, False, "invalid_args")
        if side == "LEFT" and not (
            self.demo_source.is_demo_mode or self.adb.supports_dual_touch
        ):
            self._calibrating_side = None
            return CommandAck(cmd_id, False, "left_joystick_disabled")
        self._calibrating_side = side or None
        return CommandAck(cmd_id, True, "ok", {"calibrating_side": self._calibrating_side})

    def _cmd_apply_auto_calibration(self, cmd_id: int, args: Dict[str, Any]) -> CommandAck:
        if self._is_tracking or self._rth_active:
            return CommandAck(cmd_id, False, "tracking_active")
        try:
            left = args["left"]
            right = args["right"]
            fw = int(args["fw"])
            fh = int(args["fh"])
            lx, ly, lrad = float(left["cx"]), float(left["cy"]), int(left["radius_px"])
            rx, ry, rrad = float(right["cx"]), float(right["cy"]), int(right["radius_px"])
        except (KeyError, TypeError, ValueError):
            return CommandAck(cmd_id, False, "invalid_args")
        if fw <= 0 or fh <= 0:
            return CommandAck(cmd_id, False, "invalid_args")

        self._left_joystick_center = (lx, ly)
        self._joystick_center = (rx, ry)
        self._left_center_ratio = (lx / float(fw), ly / float(fh))
        self._right_center_ratio = (rx / float(fw), ry / float(fh))
        self._has_custom_radii = True
        lr, rr = self._apply_radii(lrad, rrad, save=False)
        self._left_radius_ratio = lr / float(fh)
        self._right_radius_ratio = rr / float(fh)
        self._calibrating_side = None
        if self._step < 3:
            self._set_step(3)
        self._save_calibration_profile()
        self._emit_event(
            "toast",
            {
                "title": "Otomatik Kalibrasyon",
                "instruction": str(
                    args.get("message")
                    or "Sol ve sağ sanal joystickler otomatik olarak kalibre edildi."
                ),
            },
        )
        return CommandAck(
            cmd_id,
            True,
            "ok",
            {"left": [lx, ly, lr], "right": [rx, ry, rr]},
        )

    def _cmd_canvas_click(self, cmd_id: int, args: Dict[str, Any]) -> CommandAck:
        """PORT: MainWindow._on_canvas_clicked (excluding RTH/pilot)"""
        try:
            fx = float(args["fx"])
            fy = float(args["fy"])
            fw = int(args["fw"])
            fh = int(args["fh"])
        except (KeyError, TypeError, ValueError):
            return CommandAck(cmd_id, False, "invalid_args")
        if fw <= 0 or fh <= 0:
            return CommandAck(cmd_id, False, "invalid_args")

        orient_alert = self.health.check_orientation(fw, fh)
        if orient_alert is not None:
            self._latest_alert = orient_alert
            self._emit_event(
                "alert",
                {"title": orient_alert.title, "instruction": orient_alert.instruction},
            )
            return CommandAck(cmd_id, False, "portrait_rejected")

        dual_allowed = self.demo_source.is_demo_mode or self.adb.supports_dual_touch
        if dual_allowed and (
            self._calibrating_side == "LEFT" or (self._step == 2 and fx < (fw * 0.5))
        ):
            click_alert = self.health.validate_left_joystick_click(fx, fy, fw, fh)
            if click_alert is not None:
                self._latest_alert = click_alert
                self._emit_event(
                    "alert",
                    {"title": click_alert.title, "instruction": click_alert.instruction},
                )
                return CommandAck(cmd_id, False, "invalid_joystick_zone")
            self._left_joystick_center = (fx, fy)
            self._left_center_ratio = (fx / float(fw), fy / float(fh))
            self._calibrating_side = None
            self._save_calibration_profile()
            if self._step == 2 and self._joystick_center is not None:
                self._set_step(3)
            return CommandAck(cmd_id, True, "ok", {"calibrated": "LEFT"})

        if self._calibrating_side == "RIGHT" or self._step == 2:
            click_alert = self.health.validate_joystick_click(fx, fy, fw, fh)
            if click_alert is not None:
                self._latest_alert = click_alert
                self._emit_event(
                    "alert",
                    {"title": click_alert.title, "instruction": click_alert.instruction},
                )
                return CommandAck(cmd_id, False, "invalid_joystick_zone")
            self._joystick_center = (fx, fy)
            self._right_center_ratio = (fx / float(fw), fy / float(fh))
            self._calibrating_side = None
            self._save_calibration_profile()
            if self._step == 2 and (
                not dual_allowed
                or self._flight_mode == "FOLLOW"
                or self._left_joystick_center is not None
            ):
                self._set_step(3)
            return CommandAck(cmd_id, True, "ok", {"calibrated": "RIGHT"})

        if self._pilot_capture_mode:
            self.tracker.select_pilot_candidate_at(fx, fy, fw, fh)
            return CommandAck(cmd_id, True, "ok", {"pilot_candidate_selected": True})

        if self._step in (3, 4) and self._flight_mode != "MANUAL":
            chosen = self.tracker.select_target_at(fx, fy)
            if chosen is not None:
                self._follow_distance_pct = 0
                self.tracker.set_relative_distance_offset(0)
                self._set_step(4)
                return CommandAck(
                    cmd_id, True, "ok", {"locked_track_id": int(chosen.track_id)}
                )
        return CommandAck(cmd_id, True, "ok")

    def _cmd_roi_select(self, cmd_id: int, args: Dict[str, Any]) -> CommandAck:
        """PORT: MainWindow._on_canvas_roi_selected"""
        try:
            x1 = float(args["x1"])
            y1 = float(args["y1"])
            x2 = float(args["x2"])
            y2 = float(args["y2"])
            fw = int(args["fw"])
            fh = int(args["fh"])
        except (KeyError, TypeError, ValueError):
            return CommandAck(cmd_id, False, "invalid_args")
        if fw <= 0 or fh <= 0:
            return CommandAck(cmd_id, False, "invalid_args")
        if self.health.check_orientation(fw, fh) is not None:
            return CommandAck(cmd_id, False, "portrait_rejected")
        if abs(x2 - x1) < 20.0 or abs(y2 - y1) < 20.0:
            return CommandAck(cmd_id, False, "roi_too_small")

        if self._pilot_capture_mode:
            self.tracker.select_pilot_candidate_at(
                (x1 + x2) * 0.5, (y1 + y2) * 0.5, fw, fh
            )
            return CommandAck(cmd_id, True, "ok", {"pilot_candidate_selected": True})

        if self._step in (3, 4) and self._flight_mode != "MANUAL":
            chosen = self.tracker.select_roi(x1, y1, x2, y2)
            if chosen is not None:
                self._follow_distance_pct = 0
                self.tracker.set_relative_distance_offset(0)
                self._set_step(4)
                return CommandAck(
                    cmd_id, True, "ok", {"locked_track_id": int(chosen.track_id)}
                )
        return CommandAck(cmd_id, True, "ok")

    def _cmd_apply_settings(self, cmd_id: int, args: Dict[str, Any]) -> CommandAck:
        values = args.get("values")
        ok, cleaned, errors = validate_settings_dict(values)
        if not ok:
            return CommandAck(cmd_id, False, "validation_failed", {"errors": errors})
        self._apply_settings_dict(cleaned, save=True)
        self._emit_event(
            "toast",
            {
                "title": "Ayarlar Güncellendi",
                "instruction": "Gelişmiş uçuş ayarları ve tuş atamaları uygulandı.",
            },
        )
        return CommandAck(cmd_id, True, "ok")

    # ------------------------------------------------------------------
    # Internal Ported Helpers (PORT: MainWindow.*)
    # ------------------------------------------------------------------
    def _set_step(self, step: int) -> None:
        """PORT: MainWindow._set_step"""
        if step != self._step:
            self._step = step
            self._emit_event("step", {"step": step})

    def _on_recalibrate(self) -> None:
        """PORT: MainWindow._on_recalibrate"""
        self._set_tracking(False)
        self._joystick_center = None
        self._left_joystick_center = None
        self._left_center_ratio = None
        self._right_center_ratio = None
        self._left_radius_ratio = None
        self._right_radius_ratio = None
        self.tracker.clear_target()
        self._follow_distance_pct = 0
        self.tracker.set_relative_distance_offset(0)
        self._save_calibration_profile()
        self._set_step(2)

    def _on_flight_mode_changed(self, mode: str) -> None:
        """PORT: MainWindow._on_flight_mode_changed"""
        self._set_tracking(False)
        self._flight_mode = mode
        if mode in ("FOLLOW", "CIRCLE"):
            self.pd.set_mode(mode)
        if mode == "MANUAL" and not self.dualsense.is_connected():
            self._latest_alert = Alert(
                severity="warning",
                title="DualSense Bağlı Değil",
                instruction="Manuel kontrol için DualSense bağlayın (otonom modlar kol olmadan çalışır).",
            )
            self._emit_event(
                "alert",
                {
                    "title": self._latest_alert.title,
                    "instruction": self._latest_alert.instruction,
                },
            )
        if (
            (self.demo_source.is_demo_mode or self.adb.supports_dual_touch)
            and mode in ("CIRCLE", "MANUAL")
            and self._step >= 3
            and self._left_joystick_center is None
        ):
            self._set_step(2)

    def _apply_center_lock_tuning(self) -> None:
        """Enforce exact (0.50, 0.50) center setpoint and tight deadband for active tracking."""
        self.config.framing_offset_x_ratio = 0.0
        self.config.framing_offset_y_ratio = 0.0
        self.config.orbit_auto_lead_framing = False
        self.pd.deadzone_x_px = min(float(self.config.deadzone_x_px), 6.0)

    def _on_flight_profile_changed(self, profile: str, save: bool = True) -> None:
        """PORT: MainWindow._on_flight_profile_changed"""
        presets = {
            "CINEMATIC": (0.95, 0.90, 0.70, 1.15, 180.0, 0.20, 0.10, 0.95, 1.15),
            "BALANCED": (1.40, 1.35, 0.45, 1.08, 220.0, 0.30, 0.14, 1.10, 1.25),
            "DYNAMIC": (1.60, 1.55, 0.25, 0.85, 270.0, 0.45, 0.25, 1.40, 1.60),
        }
        kp_r, kp_y, expo, kd_s, kp_p, a_pos, a_area, slew, jerk_s = presets.get(
            profile, presets["BALANCED"]
        )
        self._flight_profile = profile
        self.pd.kp_roll = kp_r
        self.pd.kp_yaw = kp_y
        self.pd.kp_pitch = kp_p
        self.pd.kd_roll = self.config.kd_roll * kd_s
        self.pd.kd_yaw = self.config.kd_yaw * kd_s
        self.pd.kd_pitch = self.config.kd_pitch * kd_s
        self.pd.set_expo_factor(expo)
        self.pd.set_slew_rate(slew)
        self.pd.set_jerk_scale(jerk_s)
        self.tracker.set_ema_alphas(a_pos, a_area)
        if save:
            self._save_calibration_profile()

    def _on_follow_distance_changed(self, offset: int) -> None:
        """PORT: MainWindow._on_follow_distance_changed"""
        self._follow_distance_pct = offset
        self.tracker.set_relative_distance_offset(offset)

    def _collect_settings_dict(self) -> Dict[str, Any]:
        """PORT: MainWindow._collect_settings_dict"""
        raw = asdict(self.config)
        out: Dict[str, Any] = {}
        for key in SETTINGS_KEYS:
            if key == "safe_mode_enabled":
                out[key] = self._safe_mode_enabled
            elif key == "rth_enabled":
                out[key] = self._rth_enabled
            else:
                out[key] = raw[key]
        return out

    def _apply_settings_dict(self, vals: Dict[str, Any], save: bool = True) -> None:
        """PORT: MainWindow._apply_settings_dict"""
        if "safe_mode_enabled" in vals:
            self._safe_mode_enabled = bool(vals["safe_mode_enabled"])
        for key, val in vals.items():
            if key == "safe_mode_enabled":
                continue
            if hasattr(self.config, key):
                setattr(self.config, key, val)

        self._rth_enabled = bool(self.config.rth_enabled)
        self.pd.deadzone_x_px = min(float(self.config.deadzone_x_px), 6.0)
        self.pd.deadzone_area_ratio = float(self.config.deadzone_area_ratio)
        self.pd.set_min_effective_stick(float(self.config.min_effective_stick))
        limit_pct = int(round(self.config.safe_mode_speed_limit * 100))
        if self._safe_mode_enabled:
            new_speed = min(self._max_speed_pct, limit_pct)
        else:
            new_speed = (
                max(self._max_speed_pct, 80)
                if self._max_speed_pct <= limit_pct
                else self._max_speed_pct
            )
        self._max_speed_pct = max(20, min(100, new_speed))
        self.pd.set_speed_limit(self._max_speed_pct / 100.0)

        self.dualsense.deadzone = float(self.config.dualsense_deadzone)
        self.dualsense.rth_hold_sec = float(self.config.dualsense_rth_hold_sec)
        self.dualsense.bookmark_debounce_sec = float(
            self.config.dualsense_bookmark_debounce_sec
        )
        self.dualsense.estop_button_index = int(self.config.dualsense_estop_button)
        self.dualsense.pilot_save_button_index = int(
            self.config.dualsense_pilot_save_button
        )
        self.dualsense.triangle_button_index = int(self.config.dualsense_triangle_button)
        self.dualsense.rth_button_index = int(self.config.dualsense_rth_button)

        if save:
            self._save_calibration_profile()

    def _trigger_manual_bookmark(self, source: str = "DualSense Ucgen tusu") -> None:
        """PORT: MainWindow._trigger_manual_bookmark"""
        if not self.blackbox.is_active:
            return
        self.blackbox.trigger_incident("MANUAL_BOOKMARK", source)
        self._blackbox_bookmark_count += 1
        alert = Alert(
            severity="info",
            title="KARA KUTU KAYDEDİLDİ",
            instruction=f"{source}: son 10 sn + sonraki 2 sn incidents/ klasörüne kaydediliyor.",
        )
        self._latest_alert = alert
        self._emit_event("toast", {"title": alert.title, "instruction": alert.instruction})

    def _apply_neutral_anchor_if_needed(
        self,
        right_xy: Tuple[int, int],
        left_xy: Optional[Tuple[int, int]],
        fw: int,
        fh: int,
    ) -> Tuple[Tuple[int, int], Optional[Tuple[int, int]]]:
        """Anchor ACTION_DOWN at exact neutral centers for ~20 ms before any stick deflection."""
        now = time.monotonic()
        if not self._touch_anchored or now < self._touch_anchor_until:
            r_anchor = (
                self._clamp_frame_touch(
                    self._joystick_center[0], self._joystick_center[1], fw, fh
                )
                if self._joystick_center is not None
                else right_xy
            )
            l_anchor = (
                self._clamp_frame_touch(
                    self._left_joystick_center[0],
                    self._left_joystick_center[1],
                    fw,
                    fh,
                )
                if (left_xy is not None and self._left_joystick_center is not None)
                else left_xy
            )
            if not self._touch_anchored:
                self._touch_anchored = True
                self._touch_anchor_until = now + 0.020
            return (r_anchor, l_anchor)
        return (right_xy, left_xy)

    def _release_touch_or_alarm(self, emergency: bool = False) -> bool:
        """PORT: MainWindow._release_touch_or_alarm"""
        self._touch_anchored = False
        self._touch_anchor_until = 0.0
        self._pretrack_pitch_active = False
        try:
            ok = self.adb.release_touch(emergency=emergency)
        except Exception as exc:
            print(f"[ENGINE-ERR] Joystick bırakma başarısız: {type(exc).__name__}")
            ok = False
        if self.ai_log is not None:
            self.ai_log.emit("joystick_release", success=bool(ok), emergency=emergency)
        if not ok:
            alarm = Alert(
                severity="critical",
                title="Sanal Joystick Bırakılamadı! Kontrolü Devralın",
                instruction="Sanal joystick bırakma komutu başarısız oldu! Kontrolü derhal devralın.",
            )
            self._critical_overlay = alarm.instruction
            self._latest_alert = alarm
            self._emit_event(
                "critical", {"title": alarm.title, "instruction": alarm.instruction}
            )
        return ok

    def _wait_blackbox_stop(self) -> None:
        if self._bb_stop_thread is not None and self._bb_stop_thread.is_alive():
            self._bb_stop_thread.join(timeout=5.0)
        self._bb_stop_thread = None

    def _stop_blackbox_async(self) -> None:
        if not self.blackbox.is_active:
            return
        self._wait_blackbox_stop()
        t = threading.Thread(
            target=self.blackbox.stop_session,
            name="BlackBoxStopThread",
            daemon=True,
        )
        self._bb_stop_thread = t
        t.start()

    def _ui_watchdog_loop(self) -> None:
        """PORT: MainWindow._ui_watchdog_loop"""
        while not self._watchdog_stop_event.wait(0.05):
            if not self._autonomy_active:
                continue
            elapsed = time.monotonic() - self._heartbeat_ts
            if elapsed > self.config.ui_watchdog_timeout_sec:
                was_rth = self._rth_active
                self._is_tracking = False
                self._rth_active = False
                ok = self.adb.release_touch(emergency=True)
                if was_rth:
                    title = (
                        "RTH Başarısız/İptal"
                        if ok
                        else "Sanal Joystick Bırakılamadı! Kontrolü Devralın"
                    )
                    instr = (
                        "RTH Başarısız/İptal — Dron Havada Sabit, Kontrolü Devralın"
                        if ok
                        else "Sanal joystick bırakma komutu başarısız oldu!"
                    )
                elif ok:
                    title = "UI Donması Algılandı (Watchdog)"
                    instr = f"Arayüz {elapsed:.2f} sn yanıt vermedi. Güvenlik için joystick bırakıldı."
                else:
                    title = "Sanal Joystick Bırakılamadı! Kontrolü Devralın"
                    instr = "UI donması sonrası sanal joystick bırakma komutu başarısız oldu!"
                self._critical_overlay = instr
                self._latest_alert = Alert("critical", title, instr)
                self._emit_event("critical", {"title": title, "instruction": instr})

    def _set_tracking(self, active: bool, emergency: bool = False) -> bool:
        """PORT: MainWindow._set_tracking"""
        if active:
            self._wait_blackbox_stop()
            self.adb.clear_estop_latch()
            self._heartbeat_ts = time.monotonic()
            self._last_track_seq = 0
            self._last_inf_frame_ts = 0.0
            self._ego_motion_ema_px = 0.0
            self._was_coasting = False
            self._yaw_search_active = False
            self.tracker.set_yaw_search_active(False)
            self.tracker.set_ego_motion_px(0.0)
            self._is_tracking = True
            self._touch_anchored = False
            self._touch_anchor_until = 0.0
            self._pretrack_pitch_active = False
            self.dualsense.set_autonomous_active(True)
            self.health.mark_frame_received()
            self.pd.reset()
            self._prev_cmd_tuple = (0.0, 0.0, 0.0)
            self._blackbox_bookmark_count = 0
            self.blackbox.start_session(
                {
                    "profile": self._flight_profile,
                    "flight_mode": self._flight_mode,
                    "demo_mode": self.demo_source.is_demo_mode,
                    "speed_limit_pct": self.pd.speed_limit_pct,
                    "orbit_speed_pct": self.pd.orbit_speed_pct,
                    "orbit_direction": self.pd.orbit_direction,
                    "pd_gains": {
                        "kp_roll": self.pd.kp_roll,
                        "kd_roll": self.pd.kd_roll,
                        "kp_pitch": self.pd.kp_pitch,
                        "kd_pitch": self.pd.kd_pitch,
                        "kp_yaw": self.pd.kp_yaw,
                        "kd_yaw": self.pd.kd_yaw,
                    },
                    "left_radius_px": self._left_radius_px,
                    "right_radius_px": self._right_radius_px,
                    "frame_w": self._last_frame_w,
                    "frame_h": self._last_frame_h,
                }
            )
            self._critical_overlay = ""
            self._emit_event("mode", {"tracking_active": True})
            return True

        # Disable command production before the potentially slow release attempt.
        self._is_tracking = False
        release_ok = self._release_touch_or_alarm(emergency=emergency)
        self._yaw_search_active = False
        self._was_coasting = False
        self.tracker.set_yaw_search_active(False)
        self.tracker.set_ego_motion_px(0.0)
        self.dualsense.set_autonomous_active(False)
        self._stop_blackbox_async()
        self._emit_event("mode", {"tracking_active": False})
        return release_ok

    def _on_dualsense_manual_sticks(
        self, lx: float, ly: float, rx: float, ry: float, is_active: bool
    ) -> None:
        """PORT: MainWindow._on_dualsense_manual_sticks"""
        if self.demo_source.is_demo_mode:
            return
        fw, fh = self._last_frame_w, self._last_frame_h
        if fw <= 0 or fh <= 0 or fh >= fw or self._joystick_center is None:
            if fh >= fw and fh > 0:
                self._release_touch_or_alarm()
            return
        if not is_active:
            self._release_touch_or_alarm()
            return

        rjx, rjy = self._joystick_center
        right_xy = self._clamp_frame_touch(
            rjx + rx * self._right_radius_px,
            rjy + ry * self._right_radius_px,
            fw,
            fh,
        )
        if self._left_joystick_center is not None:
            ljx, ljy = self._left_joystick_center
        else:
            ljx = fw * self.config.ghost_left_joystick_center_ratio[0]
            ljy = fh * self.config.ghost_left_joystick_center_ratio[1]
        left_xy = self._clamp_frame_touch(
            ljx + lx * self._left_radius_px,
            ljy + ly * self._left_radius_px,
            fw,
            fh,
        )
        if self.adb.supports_dual_touch:
            self.adb.send_dual_touch(left_xy, right_xy, fw, fh, autonomous=False)
        else:
            self.adb.send_touch_move(right_xy[0], right_xy[1], fw, fh, autonomous=False)

    def _on_dualsense_disconnected(self) -> None:
        """PORT: MainWindow._on_dualsense_disconnected"""
        rel_ok = self._set_tracking(False, emergency=True)
        if rel_ok:
            msg = "Uçuş sırasında DualSense bağlantısı kesildi! Otonomi durduruldu."
            self._critical_overlay = msg
            self._latest_alert = Alert("critical", "DualSense Bağlantısı Koptu!", msg)
            self._emit_event(
                "critical", {"title": "DualSense Bağlantısı Koptu!", "instruction": msg}
            )

    def _on_dualsense_override(self) -> None:
        """PORT: MainWindow._on_dualsense_override"""
        if self._is_tracking:
            if self.blackbox.is_active:
                self.blackbox.trigger_incident(
                    "PILOT_OVERRIDE", "DualSense sag cubuk mudahalesi"
                )
            rel_ok = self._set_tracking(False)
            self._flight_mode = "MANUAL"
            if rel_ok:
                alert = Alert(
                    severity="info",
                    title="MANUAL",
                    instruction="Sağ çubuk müdahalesi algılandı. Kontrol sizde.",
                )
                self._latest_alert = alert
                self._emit_event(
                    "mode",
                    {
                        "flight_mode": "MANUAL",
                        "title": alert.title,
                        "instruction": alert.instruction,
                    },
                )

    def _on_target_lost(self) -> None:
        """PORT: MainWindow._on_target_lost"""
        self._yaw_search_active = False
        self.tracker.set_yaw_search_active(False)
        rel_ok = self._set_tracking(False)
        self.pd.reset()
        self.tracker.clear_target()
        self._follow_distance_pct = 0
        self.tracker.set_relative_distance_offset(0)
        if rel_ok:
            alert = Alert(
                severity="warning",
                title="Hedef Kayboldu",
                instruction="Hedef 1.2 sn bulunamadı. Dron sabitlendi.",
            )
            self._latest_alert = alert
            self._emit_event(
                "alert", {"title": alert.title, "instruction": alert.instruction}
            )
        self._set_step(3)

    def _on_freeze_alert(self, alert: Alert) -> None:
        """PORT: MainWindow._on_freeze_alert"""
        rel_ok = self._set_tracking(False)
        if rel_ok:
            self._critical_overlay = alert.instruction
            self._latest_alert = alert
            self._emit_event(
                "critical", {"title": alert.title, "instruction": alert.instruction}
            )

    def emergency_stop(self) -> None:
        """PORT: MainWindow.emergency_stop"""
        if self._rth_active:
            self._stop_rth("USER_CANCEL", emergency=True)
            return
        self._pretrack_pitch_active = False
        self._yaw_search_active = False
        self.tracker.set_yaw_search_active(False)
        rel_ok = self._set_tracking(False, emergency=True)
        if rel_ok:
            alert = Alert(
                severity="warning",
                title="HOVER",
                instruction="Acil durdurma aktif. Dron havada sabit.",
            )
            self._latest_alert = alert
            self._emit_event(
                "alert", {"title": alert.title, "instruction": alert.instruction}
            )

    def _on_pilot_capture_mode_changed(self, active: bool) -> None:
        self._pilot_capture_mode = bool(active)
        self.tracker.set_pilot_capture_mode(self._pilot_capture_mode)
        if not self._pilot_capture_mode:
            self._pilot_candidate_bbox = None

    def _on_pilot_save_requested(self) -> Tuple[bool, Optional[str]]:
        prof, err_msg = self.tracker.capture_pilot_profile()
        if prof is None:
            msg = err_msg or "Uygun pilot adayı seçilemedi."
            alert = Alert(
                severity="warning",
                title="Pilot Kaydedilemedi",
                instruction=msg,
            )
            self._latest_alert = alert
            self._emit_event("alert", {"title": alert.title, "instruction": msg})
            return (False, msg)
        self._pilot_capture_mode = False
        self._pilot_candidate_bbox = None
        self.tracker.set_pilot_capture_mode(False)
        alert = Alert(
            severity="ok",
            title="HOME LOCKED",
            instruction="Pilot profili belleğe kaydedildi.",
        )
        self._latest_alert = alert
        self._emit_event("toast", {"title": alert.title, "instruction": alert.instruction})
        return (True, None)

    def _on_pilot_reset_requested(self) -> None:
        self.tracker.clear_pilot_profile()
        self._pilot_candidate_bbox = None

    def _try_start_rth(self, notify_if_blocked: bool = False) -> bool:
        """PORT: MainWindow._try_start_rth"""
        prof = self.tracker.pilot_profile
        missing_reason = ""
        if not self._rth_enabled:
            missing_reason = "Önce 'Hibrit RTH Aktif' anahtarını açın."
        elif not self.tracker.models_ready:
            missing_reason = "AI modelleri henüz yükleniyor, birkaç saniye bekleyin."
        elif not self.demo_source.is_demo_mode and self._joystick_center is None:
            missing_reason = "Sağ joystick merkezini kalibre edin."
        elif not self.demo_source.is_demo_mode and self._left_joystick_center is None:
            missing_reason = "Sol joystick merkezini kalibre edin."

        if missing_reason:
            if notify_if_blocked:
                alert = Alert(
                    severity="warning",
                    title="RTH Başlatılamadı",
                    instruction=missing_reason,
                )
                self._latest_alert = alert
                self._emit_event(
                    "alert", {"title": alert.title, "instruction": alert.instruction}
                )
            return False

        self._wait_blackbox_stop()
        self._is_tracking = False
        self._yaw_search_active = False
        self._was_coasting = False
        self.tracker.set_yaw_search_active(False)
        self.tracker.set_ego_motion_px(0.0)
        self.tracker.clear_target()
        self.adb.clear_estop_latch()
        self.tracker.set_active_model_mode("pose")
        self.inference_worker.clear_latest_result()
        self._heartbeat_ts = time.monotonic()
        self._rth_active = True
        self._touch_anchored = False
        self._touch_anchor_until = 0.0
        self._rth_last_inf_ts = 0.0
        self._rth_last_seq = 0
        self._rth_fps = 0.0
        self._rth_last_corr = 0.0
        self._rth_last_stop_reason = ""
        self._rth_last_output = None
        self.dualsense.set_autonomous_active(True)
        self.health.mark_frame_received()
        self.pd.reset()
        self._prev_cmd_tuple = (0.0, 0.0, 0.0)
        if not self.blackbox.is_active:
            self.blackbox.start_session(
                {
                    "profile": self._flight_profile,
                    "flight_mode": "RTH",
                    "demo_mode": self.demo_source.is_demo_mode,
                    "speed_limit_pct": self.pd.speed_limit_pct,
                }
            )
        safe_mode_active = self.pd.speed_limit_pct <= (
            self.config.safe_mode_speed_limit + 1e-6
        )
        self.rth.start(prof, safe_mode_active=safe_mode_active)
        self._critical_overlay = ""
        self._emit_event("mode", {"rth_active": True, "tracking_active": False})
        return True

    def _stop_rth(self, stop_reason: str, emergency: bool) -> bool:
        """PORT: MainWindow._stop_rth"""
        self._rth_last_stop_reason = stop_reason
        if self.rth.is_active:
            self.rth.cancel(stop_reason, is_emergency=emergency)
        rel_ok = self._release_touch_or_alarm(emergency=emergency)
        self._rth_active = False
        self._rth_last_output = None
        self.dualsense.set_autonomous_active(False)
        self.tracker.set_active_model_mode("det")
        self.inference_worker.clear_latest_result()
        self.tracker.clear_target()
        if self._step == 4:
            self._set_step(3)
        self._stop_blackbox_async()
        if stop_reason in ("PILOT_FOUND", "PILOT_REACHED"):
            if rel_ok:
                alert = Alert(
                    severity="ok",
                    title="Pilot Bulundu",
                    instruction="Pilot onaylandı; otonom kontrol komutları bırakıldı.",
                )
                self._latest_alert = alert
                self._emit_event(
                    "toast", {"title": alert.title, "instruction": alert.instruction}
                )
        elif rel_ok:
            reasons = {
                "COMMAND_FAILED": "Kontrol komutu iletilemedi.",
                "TARGET_LOST_DURING_APPROACH": "Yaklaşma sırasında pilot kayboldu veya eşleşme belirsizleşti.",
                "SCAN_NOT_FOUND": "Tarama tamamlandı, pilot bulunamadı.",
                "TIMEOUT": "RTH süresi doldu.",
                "FRAME_FREEZE": "Görüntü dondu.",
                "GAMEPAD_DISCONNECT": "Kumanda bağlantısı kesildi.",
                "STICK_OVERRIDE": "Kumanda müdahalesi algılandı.",
                "USER_CANCEL": "RTH iptal edildi.",
                "ORIENTATION_PORTRAIT": "Telefon ekranı dikey konumda.",
            }
            msg = reasons.get(stop_reason, "RTH durduruldu.") + " Kontrolü devralın."
            self._critical_overlay = msg
            alert = Alert(severity="critical", title="RTH durduruldu", instruction=msg)
            self._latest_alert = alert
            self._emit_event(
                "critical", {"title": alert.title, "instruction": alert.instruction}
            )
        self._emit_event("mode", {"rth_active": False})
        return rel_ok

    def _on_rth_stick_override(self) -> None:
        if self._rth_active:
            if self.blackbox.is_active:
                self.blackbox.trigger_incident(
                    "PILOT_OVERRIDE", "RTH sag cubuk mudahalesi"
                )
            self._stop_rth("STICK_OVERRIDE", emergency=True)
            self._flight_mode = "MANUAL"
            self._emit_event("mode", {"flight_mode": "MANUAL"})

    def _publish_snapshot(self) -> None:
        (phone_ok, ds_ok, is_demo, landscape_ok, compute_dev, dual_touch), _ = (
            self.health_worker.get_latest()
        )
        lx, ly, rx, ry, ds_active = self._last_ds_sticks
        fw = self._last_frame_w
        fh = self._last_frame_h
        ghost_r = (
            fw * self.config.ghost_joystick_center_ratio[0] if fw > 0 else 0.0,
            fh * self.config.ghost_joystick_center_ratio[1] if fh > 0 else 0.0,
        )
        ghost_l = (
            fw * self.config.ghost_left_joystick_center_ratio[0] if fw > 0 else 0.0,
            fh * self.config.ghost_left_joystick_center_ratio[1] if fh > 0 else 0.0,
        )
        active_src: FrameSource = (
            self.demo_source if is_demo else self.frame_source
        )
        frame_age_ms = (
            max(0.0, (time.monotonic() - active_src.last_fresh_frame_ts) * 1000.0)
            if active_src.last_fresh_frame_ts > 0.0
            else 0.0
        )
        coasting_point: Optional[Tuple[float, float]] = None
        if (
            self._last_track_res is not None
            and self._last_track_res.is_coasting
            and self._last_track_res.smooth_cx is not None
            and self._last_track_res.smooth_cy is not None
        ):
            coasting_point = (
                float(self._last_track_res.smooth_cx),
                float(self._last_track_res.smooth_cy),
            )

        with self._state_lock:
            self._state_seq += 1
            self._snapshot = build_state_snapshot(
                seq=self._state_seq,
                ts=time.time(),
                step=self._step,
                flight_mode=self._flight_mode,
                flight_profile=self._flight_profile,
                tracking_active=self._is_tracking,
                yaw_search_active=self._yaw_search_active,
                estop_latched=self.adb.is_estop_latched,
                follow_distance=self._follow_distance_pct,
                max_speed=self._max_speed_pct,
                safe_mode=self._safe_mode_enabled,
                orbit_direction=self.pd.orbit_direction,
                orbit_speed_pct=self.pd.orbit_speed_pct,
                orbit_min_pct=self.config.orbit_min_speed_pct,
                orbit_max_pct=self.config.orbit_max_speed_pct,
                calibrating_side=self._calibrating_side,
                right_center=self._joystick_center,
                left_center=self._left_joystick_center,
                right_radius_px=self._right_radius_px,
                left_radius_px=self._left_radius_px,
                ghost_right=ghost_r,
                ghost_left=ghost_l,
                min_radius_px=self.config.min_joystick_radius_px,
                max_radius_px=self.config.max_joystick_radius_px_limit,
                frame_w=fw,
                frame_h=fh,
                frame_seq=self._frame_seq,
                frame_age_ms=frame_age_ms,
                demo_mode=is_demo,
                phone_ok=phone_ok,
                ds_ok=ds_ok,
                landscape_ok=landscape_ok,
                compute_device=compute_dev,
                dual_touch=dual_touch,
                alert=self._latest_alert,
                critical_overlay=self._critical_overlay,
                models_ready=self.tracker.models_ready,
                model_load_error=self._model_load_error,
                fps=self._fps_smooth,
                inference_ms=self._last_inf_ms,
                dropped_frames=active_src.dropped_frames,
                track_res=self._last_track_res,
                coasting_point=coasting_point,
                pd_out=self._last_pd_out,
                adb_right_xy=self._last_adb_right_xy,
                adb_left_xy=self._last_adb_left_xy,
                ds_lx=lx,
                ds_ly=ly,
                ds_rx=rx,
                ds_ry=ry,
                ds_active=ds_active,
                manual_active=bool(ds_active and not self._autonomy_active),
                adb_packet_sent=self._last_adb_packet_sent,
                adb_write_ms=self._last_adb_write_ms,
                blackbox_active=self.blackbox.is_active,
                blackbox_bookmark_count=int(
                    getattr(self.blackbox, "bookmark_count", self._blackbox_bookmark_count)
                ),
                controller_connected=self._controller_connected,
                controller_active=self._controller_active,
                key_toggle_tracking=self.config.key_toggle_tracking,
                key_emergency_stop=self.config.key_emergency_stop,
                key_blackbox_bookmark=self.config.key_blackbox_bookmark,
                key_rth_toggle=self.config.key_rth_toggle,
                rth_enabled=self._rth_enabled,
                rth_active=self._rth_active,
                rth_ready=bool(
                    self._rth_active
                    or (
                        self._rth_enabled
                        and self.tracker.models_ready
                        and (is_demo or self._joystick_center is not None)
                    )
                ),
                rth_state=self.rth.state if self._rth_active else "",
                rth_scan_step=int(self.rth.scan_step) if self._rth_active else 0,
                rth_total_steps=max(1, int(self.config.rth_step_scan_steps)),
                rth_stop_reason=self._rth_last_stop_reason,
                rth_matched_corr=self._rth_last_corr,
                rth_matched_track_id=(
                    int(self._rth_last_output.matched_det.track_id)
                    if (
                        self._rth_last_output is not None
                        and self._rth_last_output.matched_det is not None
                    )
                    else None
                ),
                pilot_capture_mode=self._pilot_capture_mode,
                pilot_locked=getattr(self.tracker, "pilot_profile", None) is not None,
                pilot_colors=(
                    getattr(self.tracker, "pilot_profile").color_distribution
                    if getattr(self.tracker, "pilot_profile", None) is not None
                    else ()
                ),
                pilot_candidate_bbox=self._pilot_candidate_bbox,
            )

    def shutdown(self) -> None:
        """PORT: MainWindow.closeEvent teardown sequence."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        try:
            released = self.adb.release_touch(emergency=True)
            if self.ai_log is not None:
                self.ai_log.emit("shutdown_release", success=bool(released))
        except Exception:
            if self.ai_log is not None:
                self.ai_log.emit("shutdown_release", success=False)
        self._watchdog_stop_event.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=1.0)
        self._save_calibration_profile()
        self._wait_blackbox_stop()
        self.blackbox.stop_session()
        self.capture_worker.stop()
        self.inference_worker.stop()
        self.health_worker.stop()
        self.dualsense.stop()
        self.frame_source.close()
        self.adb.close()
