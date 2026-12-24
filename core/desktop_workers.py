"""Background workers used by the desktop application."""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import numpy as np

from config import AppConfig
from core.adb_bridge import ADBBridge
from core.dualsense_guard import DualSenseGuard
from core.health_guard import Alert, HealthGuard
from core.scrcpy_manager import ScrcpyManager
from core.vision_tracker import TrackResult, VisionTracker


class CaptureWorker:
    """Dedicated background thread for scrcpy frame capture."""

    def __init__(self, scrcpy: ScrcpyManager, target_fps: int = 60) -> None:
        self._scrcpy = scrcpy
        self._interval = 1.0 / max(10, target_fps)
        self._lock = threading.Lock()
        self._latest_ok: bool = False
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_ts: float = 0.0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="CaptureWorkerThread", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def get_latest_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            return (self._latest_ok, self._latest_frame)

    def get_latest_frame_with_ts(self) -> Tuple[bool, Optional[np.ndarray], float]:
        with self._lock:
            return (self._latest_ok, self._latest_frame, self._latest_frame_ts)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._scrcpy.is_running or self._scrcpy.is_demo_mode:
                with self._lock:
                    self._latest_ok = False
                    self._latest_frame = None
                    self._latest_frame_ts = 0.0
                self._stop_event.wait(0.03)
                continue

            t0 = time.perf_counter()
            ok, frame = self._scrcpy.read_frame()
            now_mono = time.monotonic()
            with self._lock:
                self._latest_ok = ok
                if ok and frame is not None:
                    self._latest_frame = frame
                    self._latest_frame_ts = now_mono
                elif not ok:
                    self._latest_frame = None
                    self._latest_frame_ts = 0.0
            elapsed = time.perf_counter() - t0
            wait_sec = self._interval - elapsed
            if wait_sec > 0.001:
                self._stop_event.wait(wait_sec)


class InferenceWorker:
    """Dedicated background thread for YOLO+ByteTrack using a single latest-frame slot."""

    def __init__(self, tracker: VisionTracker) -> None:
        self._tracker = tracker
        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_frame_ts: float = 0.0
        self._latest_result: TrackResult = TrackResult(
            detections=[], locked_target=None, target_lost=False, missing_duration_sec=0.0
        )
        self._latest_latency_ms: float = 0.0
        self._latest_result_ts: float = 0.0
        self._error_count: int = 0
        self._consecutive_errors: int = 0
        self._inference_failed: bool = False
        self._last_error: str = ""
        self._max_consecutive_errors: int = 5
        self._dropped_stale_frames: int = 0
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="InferenceWorkerThread", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def submit_frame(self, frame: np.ndarray, frame_ts: float = 0.0) -> None:
        with self._lock:
            self._pending_frame = frame
            self._pending_frame_ts = frame_ts if frame_ts > 0.0 else time.monotonic()
        self._wake_event.set()

    def get_latest_result(self) -> Tuple[TrackResult, float, float]:
        with self._lock:
            return (self._latest_result, self._latest_latency_ms, self._latest_result_ts)

    def clear_latest_result(self) -> None:
        """Drop any pending frame and stale cached detections (e.g. on det <-> pose switch)."""
        with self._lock:
            self._pending_frame = None
            self._pending_frame_ts = 0.0
            self._latest_result = TrackResult(
                detections=[], locked_target=None, target_lost=False, missing_duration_sec=0.0
            )
            self._latest_latency_ms = 0.0
            self._latest_result_ts = 0.0

    def get_error_stats(self) -> Tuple[int, int, bool, str]:
        with self._lock:
            return (
                self._error_count,
                self._consecutive_errors,
                self._inference_failed,
                self._last_error,
            )

    def clear_inference_failed(self) -> None:
        with self._lock:
            self._consecutive_errors = 0
            self._inference_failed = False
            self._last_error = ""

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=0.1)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break

            with self._lock:
                frame = self._pending_frame
                frame_ts = self._pending_frame_ts
                self._pending_frame = None

            if frame is None or not self._tracker.models_ready:
                continue

            stale_limit = float(
                getattr(
                    getattr(self._tracker, "config", None),
                    "inference_stale_timeout_sec",
                    0.65,
                )
            )
            if frame_ts > 0.0 and stale_limit > 0.0 and (time.monotonic() - frame_ts) > stale_limit:
                with self._lock:
                    self._dropped_stale_frames += 1
                continue

            t0 = time.perf_counter()
            try:
                res = self._tracker.update(frame, frame_ts=frame_ts)
            except Exception as exc:
                with self._lock:
                    self._error_count += 1
                    self._consecutive_errors += 1
                    self._last_error = str(exc)
                    if self._consecutive_errors >= self._max_consecutive_errors:
                        self._inference_failed = True
                    err_n = self._consecutive_errors
                print(f"[INFERENCE-ERR] ({err_n}/{self._max_consecutive_errors}) {exc}")
                continue
            latency_ms = (time.perf_counter() - t0) * 1000.0
            done_ts = time.monotonic()
            with self._lock:
                self._latest_result = res
                self._latest_latency_ms = latency_ms
                self._latest_result_ts = done_ts
                self._consecutive_errors = 0
                self._inference_failed = False
                self._last_error = ""


class HealthPollWorker:
    """Background 1 Hz hardware/ADB health poller."""

    def __init__(
        self,
        config: AppConfig,
        adb: ADBBridge,
        dualsense: DualSenseGuard,
        health: HealthGuard,
        tracker: VisionTracker,
    ) -> None:
        self._config = config
        self._adb = adb
        self._dualsense = dualsense
        self._health = health
        self._tracker = tracker
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._is_demo_mode = False
        self._is_flying = False
        self._is_streaming = False
        self._frame_w = 0
        self._frame_h = 0
        self._adb_probed = False
        self._rot_poll_counter = 0
        self._last_logged_dev_state: Optional[str] = None

        self._latest_status: Tuple[bool, bool, bool, bool, str, bool] = (
            False,
            False,
            False,
            False,
            tracker.device,
            False,
        )
        self._latest_alert: Alert = Alert("warning", "Görüntü Bekleniyor", "Akış henüz başlamadı.")

    def set_context(
        self,
        is_demo: bool,
        is_flying: bool,
        frame_w: int,
        frame_h: int,
        is_streaming: bool = False,
    ) -> None:
        with self._lock:
            self._is_demo_mode = is_demo
            self._is_flying = is_flying
            self._is_streaming = is_streaming
            self._frame_w = frame_w
            self._frame_h = frame_h

    def get_latest(self) -> Tuple[Tuple[bool, bool, bool, bool, str, bool], Alert]:
        with self._lock:
            return (self._latest_status, self._latest_alert)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="HealthPollThread", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                demo = self._is_demo_mode
                flying = self._is_flying
                streaming = self._is_streaming
                fw = self._frame_w
                fh = self._frame_h

            dev_state = self._adb.get_device_state()
            phone_ok = dev_state == "device"
            if dev_state != self._last_logged_dev_state:
                self._last_logged_dev_state = dev_state
                print(f"[ADB-DURUM] Cihaz durumu: {dev_state}")
            if phone_ok and not self._adb_probed:
                self._adb.reset_control_bridge_retry()
                with self._lock:
                    self._latest_status = (
                        True,
                        self._dualsense.is_connected(),
                        demo,
                        self._health.is_landscape(
                            fw, fh, device_serial=self._config.adb_device_serial
                        ),
                        self._tracker.device,
                        self._adb.supports_dual_touch,
                    )
                touch_dev = self._adb.query_touch_device()
                if touch_dev is None:
                    self._adb.start_scrcpy_control_bridge()
                self._adb.query_screen_size()
                self._adb.query_screen_rotation()
                self._adb_probed = True
            elif phone_ok:
                if not self._adb.supports_dual_touch:
                    self._adb.start_scrcpy_control_bridge()
                self._rot_poll_counter += 1
                if self._rot_poll_counter >= 2:
                    self._rot_poll_counter = 0
                    self._adb.query_screen_rotation()
            elif not phone_ok:
                if self._adb_probed:
                    self._adb.reset_control_bridge_retry()
                self._adb_probed = False
                self._rot_poll_counter = 0
            ds_ok = self._dualsense.is_connected()
            landscape_ok = self._health.is_landscape(
                fw, fh, device_serial=self._config.adb_device_serial
            )
            status = (
                phone_ok,
                ds_ok,
                demo,
                landscape_ok,
                self._tracker.device,
                self._adb.supports_dual_touch,
            )

            alert = self._health.evaluate_device_health(
                device_state=dev_state,
                is_demo_mode=demo,
                is_flying=flying,
                frame_w=fw,
                frame_h=fh,
                is_streaming=streaming,
            )
            with self._lock:
                self._latest_status = status
                self._latest_alert = alert

            self._stop_event.wait(self._config.health_poll_interval_sec)

