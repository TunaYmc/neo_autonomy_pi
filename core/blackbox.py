"""Low-power asynchronous forensic Black Box recorder for Neo Autonomy."""

from __future__ import annotations

import csv
import json
import os
import platform
import queue
import subprocess
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

import numpy as np

from config import AppConfig


def _format_bbox(bbox: Optional[Tuple[float, float, float, float]]) -> str:
    if bbox is None:
        return ""
    return f"{bbox[0]:.1f},{bbox[1]:.1f},{bbox[2]:.1f},{bbox[3]:.1f}"


def _format_pt(pt: Optional[Tuple[float, float]]) -> str:
    if pt is None:
        return ""
    return f"{pt[0]:.1f},{pt[1]:.1f}"


@dataclass
class BlackBoxSample:
    """Single 30 Hz telemetry snapshot pushed lock-free from the flight loop."""

    timestamp_ms: int
    dt_ms: float
    frame_age_ms: float
    yolo_inf_ms: float
    adb_write_ms: float
    dropped_frames: int

    # Detection & target kinematics
    track_state: str = "LOST"  # LOCKED | KALMAN_COAST | LOST
    target_class: str = ""
    yolo_conf: float = 0.0
    hsv_score: float = 0.0
    iou_score: float = 0.0
    raw_bbox: Optional[Tuple[float, float, float, float]] = None
    ema_bbox: Optional[Tuple[float, float, float, float]] = None
    kalman_pred: Optional[Tuple[float, float]] = None
    target_vel_x: float = 0.0
    target_vel_y: float = 0.0
    bbox_aspect_ratio: float = 0.0
    reject_reason: str = ""

    # Control math & mode
    flight_mode: str = "FOLLOW"
    orbit_dir: int = 1
    orbit_speed: float = 0.0
    dist_setpoint: float = 0.0
    err_x: float = 0.0
    err_dist: float = 0.0
    soft_deadzone_x: float = 0.0
    soft_deadzone_dist: float = 0.0
    p_roll: float = 0.0
    d_roll: float = 0.0
    p_pitch: float = 0.0
    d_pitch: float = 0.0
    p_yaw: float = 0.0
    d_yaw: float = 0.0
    yaw_pitch_suppress: float = 1.0
    pre_expo_roll: float = 0.0
    pre_expo_pitch: float = 0.0
    pre_expo_yaw: float = 0.0
    post_slew_roll: float = 0.0
    post_slew_pitch: float = 0.0
    post_slew_yaw: float = 0.0
    cmd_jerk: float = 0.0
    saturated_axes: str = ""

    # Hardware I/O
    adb_right_x: Optional[int] = None
    adb_right_y: Optional[int] = None
    adb_left_x: Optional[int] = None
    adb_left_y: Optional[int] = None
    adb_packet_sent: bool = False
    ds_lx: float = 0.0
    ds_ly: float = 0.0
    ds_rx: float = 0.0
    ds_ry: float = 0.0

    # Source frame dimensions for HUD scaling
    frame_w: int = 1280
    frame_h: int = 720

    # Computed / extended telemetry
    thermal_state: str = "NOMINAL"
    frame_luma: float = 0.0
    blur_score: float = 0.0
    ego_motion_px: float = 0.0
    dynamic_conf_thresh: float = 0.25
    coast_taper: float = 0.0
    search_yaw_active: bool = False
    rth_state: str = ""
    rth_stop_reason: str = ""
    rth_scan_step: int = 0
    rth_fps: float = 0.0
    pilot_hist_corr: float = 0.0
    proc_cpu_pct: float = 0.0
    proc_ram_mb: float = 0.0
    sys_ram_pct: float = 0.0


@dataclass
class _PendingIncident:
    event_type: str
    reason: str
    trigger_ts_ms: int
    post_deadline_mono: float
    pre_frames: List[Tuple[int, bytes]]
    post_frames: List[Tuple[int, bytes]] = field(default_factory=list)


class BlackBoxRecorder:
    """Asynchronous telemetry + RAM ring-buffer incident recorder."""

    CSV_HEADERS = [
        "timestamp_ms",
        "dt_ms",
        "frame_age_ms",
        "yolo_inf_ms",
        "adb_write_ms",
        "dropped_frames",
        "thermal_state",
        "frame_luma",
        "blur_score",
        "track_state",
        "target_class",
        "yolo_conf",
        "hsv_score",
        "iou_score",
        "raw_bbox",
        "ema_bbox",
        "kalman_pred",
        "target_vel_x",
        "target_vel_y",
        "bbox_aspect_ratio",
        "reject_reason",
        "flight_mode",
        "orbit_dir",
        "orbit_speed",
        "dist_setpoint",
        "err_x",
        "err_dist",
        "soft_deadzone_x",
        "soft_deadzone_dist",
        "p_roll",
        "d_roll",
        "p_pitch",
        "d_pitch",
        "p_yaw",
        "d_yaw",
        "yaw_pitch_suppress",
        "pre_expo_roll",
        "pre_expo_pitch",
        "pre_expo_yaw",
        "post_slew_roll",
        "post_slew_pitch",
        "post_slew_yaw",
        "cmd_jerk",
        "saturated_axes",
        "adb_right_x",
        "adb_right_y",
        "adb_left_x",
        "adb_left_y",
        "adb_packet_sent",
        "ds_lx",
        "ds_ly",
        "ds_rx",
        "ds_ry",
        "ego_motion_px",
        "dynamic_conf_thresh",
        "coast_taper",
        "search_yaw_active",
        "rth_state",
        "rth_stop_reason",
        "rth_scan_step",
        "rth_fps",
        "pilot_hist_corr",
        "proc_cpu_pct",
        "proc_ram_mb",
        "sys_ram_pct",
    ]

    def __init__(self, config: Optional[AppConfig] = None, base_dir: Optional[Path] = None) -> None:
        self.config = config or AppConfig()
        self._base_dir = Path(base_dir) if base_dir is not None else Path.cwd()
        max_q = max(1, int(getattr(self.config, "blackbox_max_queue_size", 180)))
        self._queue: queue.Queue = queue.Queue(maxsize=max_q)
        self._dropped_blackbox_samples: int = 0
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._active = False
        self._session_dir: Optional[Path] = None
        self._incidents_dir: Optional[Path] = None
        self._csv_path: Optional[Path] = None
        self._csv_file = None
        self._csv_writer = None

        pre_max = max(30, int(round(self.config.blackbox_ring_pre_sec * max(30, self.config.target_fps))))
        self._ring_buffer: Deque[Tuple[int, bytes]] = deque(maxlen=pre_max)
        self._pending_incidents: List[_PendingIncident] = []
        self._csv_batch: List[List[Any]] = []
        self._last_flush_mono: float = 0.0
        self._last_thermal_mono: float = 0.0
        self._thermal_state: str = "NOMINAL"
        self._session_start_mono: float = 0.0
        self._session_start_iso: str = ""
        self._session_meta: Dict[str, Any] = {}

        # Anomaly detector state (background thread only)
        self._prev_track_state: str = "LOST"
        self._low_conf_start_mono: Optional[float] = None
        self._saturation_start_mono: Optional[float] = None
        self._degraded_streak: int = 0
        self._yaw_signs: Deque[Tuple[float, int]] = deque(maxlen=64)
        self._pitch_signs: Deque[Tuple[float, int]] = deque(maxlen=64)
        self._incident_cooldowns: Dict[str, float] = {}

        # Summary stats for flight_report.md
        self._sample_count: int = 0
        self._dt_samples: List[float] = []
        self._inf_samples: List[float] = []
        self._adb_samples: List[float] = []
        self._age_samples: List[float] = []
        self._max_dropped: int = 0
        self._thermal_history: List[str] = []
        self._saturation_frames: int = 0
        self._coast_frames: int = 0
        self._lost_frames: int = 0
        self._jerk_samples: List[float] = []
        self._jerk_exceed_count: int = 0
        self._circle_err_dist_samples: List[float] = []
        self._visual_fallback_sec: float = 0.0
        self._rth_duration_sec: float = 0.0
        self._rth_states_seen: List[str] = []
        self._rth_max_scan_step: int = 0
        self._rth_fps_samples: List[float] = []
        self._rth_stop_reason: str = ""
        self._proc_cpu_samples: List[float] = []
        self._proc_ram_samples: List[float] = []
        self._sys_ram_samples: List[float] = []
        self._incident_log: List[Dict[str, Any]] = []

    @property
    def dropped_blackbox_samples(self) -> int:
        return self._dropped_blackbox_samples

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def session_dir(self) -> Optional[Path]:
        return self._session_dir

    def start_session(self, session_meta: Optional[Dict[str, Any]] = None) -> Optional[Path]:
        """Start a new forensic recording session and spawn the background writer."""
        if not self.config.blackbox_enabled or self._active:
            return self._session_dir

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        logs_root = self._base_dir / self.config.blackbox_logs_dir
        session_dir = logs_root / f"flight_{stamp}"
        # Avoid collision if two sessions start within the same second
        suffix = 1
        while session_dir.exists():
            session_dir = logs_root / f"flight_{stamp}_{suffix}"
            suffix += 1

        incidents_dir = session_dir / "incidents"
        incidents_dir.mkdir(parents=True, exist_ok=True)

        self._session_dir = session_dir
        self._incidents_dir = incidents_dir
        self._csv_path = session_dir / "telemetry.csv"
        self._csv_file = open(self._csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(self.CSV_HEADERS)
        self._csv_file.flush()

        self._session_start_mono = time.monotonic()
        self._session_start_iso = datetime.now().isoformat(timespec="seconds")
        self._session_meta = dict(session_meta or {})
        self._session_meta.setdefault("started_at", self._session_start_iso)
        self._session_meta.setdefault("platform", platform.system())

        meta_path = session_dir / "session_meta.json"
        meta_path.write_text(
            json.dumps(self._session_meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # Reset state
        max_q = max(1, int(getattr(self.config, "blackbox_max_queue_size", 180)))
        self._queue = queue.Queue(maxsize=max_q)
        self._dropped_blackbox_samples = 0
        self._ring_buffer.clear()
        self._pending_incidents.clear()
        self._csv_batch.clear()
        self._incident_cooldowns.clear()
        self._prev_track_state = "LOST"
        self._low_conf_start_mono = None
        self._saturation_start_mono = None
        self._degraded_streak = 0
        self._yaw_signs.clear()
        self._pitch_signs.clear()

        self._sample_count = 0
        self._dt_samples.clear()
        self._inf_samples.clear()
        self._adb_samples.clear()
        self._age_samples.clear()
        self._max_dropped = 0
        self._thermal_history.clear()
        self._saturation_frames = 0
        self._coast_frames = 0
        self._lost_frames = 0
        self._jerk_samples.clear()
        self._jerk_exceed_count = 0
        self._circle_err_dist_samples.clear()
        self._visual_fallback_sec = 0.0
        self._rth_duration_sec = 0.0
        self._rth_states_seen.clear()
        self._rth_max_scan_step = 0
        self._rth_fps_samples.clear()
        self._rth_stop_reason = ""
        self._proc_cpu_samples.clear()
        self._proc_ram_samples.clear()
        self._sys_ram_samples.clear()
        self._incident_log.clear()

        self._last_flush_mono = time.monotonic()
        self._last_thermal_mono = 0.0
        self._stop_event.clear()
        self._active = True
        self._thread = threading.Thread(
            target=self._worker_loop, name="BlackBoxWorker", daemon=True
        )
        self._thread.start()
        return self._session_dir

    def _enqueue_bounded(self, item: Tuple[Any, ...]) -> None:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._dropped_blackbox_samples += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                self._dropped_blackbox_samples += 1

    def submit_sample(
        self, sample: BlackBoxSample, small_frame: Optional[np.ndarray] = None
    ) -> None:
        """Non-blocking bounded enqueue from the flight loop (drops oldest when full)."""
        if not self._active:
            return
        self._enqueue_bounded(("sample", sample, small_frame))

    def trigger_incident(self, event_type: str, reason: str = "") -> None:
        """Non-blocking incident trigger (e.g., MANUAL_BOOKMARK, PILOT_OVERRIDE)."""
        if not self._active:
            return
        ts_ms = int(time.time() * 1000)
        self._enqueue_bounded(("incident", event_type, reason, ts_ms))

    def stop_session(self) -> Optional[Path]:
        """Flush all pending samples/incidents, close CSV, and write flight_report.md."""
        if not self._active:
            return self._session_dir

        self._active = False
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        self._thread = None

        # Finalize any remaining pending incidents with frames collected so far
        for pending in list(self._pending_incidents):
            self._write_incident_to_disk(pending)
        self._pending_incidents.clear()

        self._flush_csv_batch()
        if self._csv_file is not None:
            try:
                self._csv_file.close()
            except Exception:
                pass
            self._csv_file = None
            self._csv_writer = None

        report_path = self._write_flight_report()
        return report_path

    # ------------------------------------------------------------------
    # Background worker & processing
    # ------------------------------------------------------------------
    def _worker_loop(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            processed = False
            while not self._queue.empty():
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                processed = True
                kind = item[0]
                if kind == "sample":
                    self._process_sample(item[1], item[2])
                elif kind == "incident":
                    self._schedule_incident(item[1], item[2], item[3])

            now_mono = time.monotonic()
            if now_mono - self._last_flush_mono >= self.config.blackbox_flush_interval_sec:
                self._flush_csv_batch()
                self._last_flush_mono = now_mono

            self._finalize_ready_incidents(now_mono)

            if not processed:
                self._stop_event.wait(0.05)

    def _poll_thermal_1hz(self, now_mono: float) -> str:
        if now_mono - self._last_thermal_mono < 1.0:
            return self._thermal_state
        self._last_thermal_mono = now_mono
        state = "NOMINAL"
        try:
            if platform.system() == "Linux":
                temp = float(Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()) / 1000.0
                level = "CRITICAL" if temp >= 82 else "SERIOUS" if temp >= 75 else "FAIR" if temp >= 65 else "NOMINAL"
                state = f"{level}({temp:.0f}C)"
            elif platform.system() == "Darwin":
                proc = subprocess.run(
                    ["sysctl", "-n", "machdep.xcpm.cpu_thermal_level"],
                    capture_output=True,
                    text=True,
                    timeout=0.2,
                )
                if proc.returncode == 0 and proc.stdout.strip().isdigit():
                    lvl = int(proc.stdout.strip())
                    if lvl >= 75:
                        state = f"CRITICAL({lvl})"
                    elif lvl >= 45:
                        state = f"SERIOUS({lvl})"
                    elif lvl >= 15:
                        state = f"FAIR({lvl})"
                    else:
                        state = f"NOMINAL({lvl})"
                else:
                    # Apple Silicon does not expose machdep.xcpm.cpu_thermal_level
                    state = "UNKNOWN"
        except Exception:
            state = "UNKNOWN" if platform.system() in ("Darwin", "Linux") else "NOMINAL"
        self._thermal_state = state
        if state not in self._thermal_history:
            self._thermal_history.append(state)
        return state

    def _process_sample(
        self, sample: BlackBoxSample, small_frame: Optional[np.ndarray]
    ) -> None:
        now_mono = time.monotonic()
        sample.thermal_state = self._poll_thermal_1hz(now_mono)

        jpeg_bytes: Optional[bytes] = None
        if small_frame is not None and getattr(small_frame, "size", 1) > 0:
            if sample.frame_luma == 0.0 and sample.blur_score == 0.0:
                luma, blur = self._compute_image_quality(small_frame)
                sample.frame_luma = luma
                sample.blur_score = blur
            annotated = self._draw_hud_overlay(small_frame, sample)
            jpeg_bytes = self._encode_jpeg(annotated)
            if jpeg_bytes is not None:
                self._ring_buffer.append((sample.timestamp_ms, jpeg_bytes))
                for pending in self._pending_incidents:
                    pending.post_frames.append((sample.timestamp_ms, jpeg_bytes))

        # Update summary metrics
        self._sample_count += 1
        self._dt_samples.append(sample.dt_ms)
        self._inf_samples.append(sample.yolo_inf_ms)
        self._adb_samples.append(sample.adb_write_ms)
        self._age_samples.append(sample.frame_age_ms)
        self._jerk_samples.append(sample.cmd_jerk)
        if sample.proc_cpu_pct > 0.0 or sample.proc_ram_mb > 0.0 or sample.sys_ram_pct > 0.0:
            self._proc_cpu_samples.append(sample.proc_cpu_pct)
            self._proc_ram_samples.append(sample.proc_ram_mb)
            self._sys_ram_samples.append(sample.sys_ram_pct)
        profile = str(self._session_meta.get("profile", "BALANCED"))
        jerk_thresh = 45.0 * {"CINEMATIC": 0.70, "BALANCED": 1.00, "DYNAMIC": 1.60}.get(profile, 1.00)
        if sample.cmd_jerk > jerk_thresh:
            self._jerk_exceed_count += 1
        if sample.flight_mode == "CIRCLE":
            self._circle_err_dist_samples.append(abs(sample.err_dist))
        if sample.track_state == "VISUAL_FALLBACK":
            self._visual_fallback_sec += max(0.0, sample.dt_ms) / 1000.0
        if sample.rth_state:
            self._rth_duration_sec += max(0.0, sample.dt_ms) / 1000.0
            if sample.rth_state not in self._rth_states_seen:
                self._rth_states_seen.append(sample.rth_state)
            self._rth_max_scan_step = max(self._rth_max_scan_step, int(sample.rth_scan_step))
            if sample.rth_fps > 0.0:
                self._rth_fps_samples.append(sample.rth_fps)
        if sample.rth_stop_reason:
            self._rth_stop_reason = sample.rth_stop_reason
        self._max_dropped = max(self._max_dropped, sample.dropped_frames)
        if sample.saturated_axes:
            self._saturation_frames += 1
        if sample.track_state == "KALMAN_COAST":
            self._coast_frames += 1
        elif sample.track_state == "LOST":
            self._lost_frames += 1

        self._csv_batch.append(self._sample_to_row(sample))
        self._evaluate_auto_incidents(sample, now_mono)

    def _compute_image_quality(self, frame: Any) -> Tuple[float, float]:
        if cv2 is None or not hasattr(cv2, "Laplacian"):
            luma = float(np.mean(frame)) if hasattr(np, "mean") else 120.0
            return (luma, 50.0)
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            luma = float(np.mean(gray))
            blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            return (round(luma, 2), round(blur, 2))
        except Exception:
            return (0.0, 0.0)

    def _draw_hud_overlay(self, frame: np.ndarray, sample: BlackBoxSample) -> np.ndarray:
        if cv2 is None:
            return frame
        try:
            canvas = frame.copy()
            h, w = canvas.shape[:2]
            sx = w / max(1.0, float(sample.frame_w))
            sy = h / max(1.0, float(sample.frame_h))

            # Target bbox
            if sample.ema_bbox is not None:
                x1, y1, x2, y2 = sample.ema_bbox
                color = (0, 220, 120) if sample.track_state == "LOCKED" else (0, 180, 255)
                cv2.rectangle(
                    canvas,
                    (int(x1 * sx), int(y1 * sy)),
                    (int(x2 * sx), int(y2 * sy)),
                    color,
                    2,
                )
            elif sample.raw_bbox is not None:
                x1, y1, x2, y2 = sample.raw_bbox
                cv2.rectangle(
                    canvas,
                    (int(x1 * sx), int(y1 * sy)),
                    (int(x2 * sx), int(y2 * sy)),
                    (255, 200, 0),
                    1,
                )

            # Virtual stick gauges at bottom corners
            l_cx, l_cy, r_cx, r_cy, rad = 52, h - 42, w - 52, h - 42, 26
            cv2.circle(canvas, (l_cx, l_cy), rad, (180, 180, 180), 1)
            cv2.circle(canvas, (r_cx, r_cy), rad, (180, 180, 180), 1)
            # Normalized stick vectors from post_slew (assuming ~140px max radius)
            ly_dot = int(max(-rad, min(rad, sample.ds_ly * rad)))
            lx_dot = int(max(-rad, min(rad, (sample.post_slew_yaw / 140.0) * rad)))
            rx_dot = int(max(-rad, min(rad, (sample.post_slew_roll / 140.0) * rad)))
            ry_dot = int(max(-rad, min(rad, (-sample.post_slew_pitch / 140.0) * rad)))
            cv2.circle(canvas, (l_cx + lx_dot, l_cy + ly_dot), 4, (0, 220, 255), -1)
            cv2.circle(canvas, (r_cx + rx_dot, r_cy + ry_dot), 4, (0, 255, 140), -1)

            hud_txt = f"{sample.flight_mode} | {sample.track_state} | inf:{sample.yolo_inf_ms:.0f}ms"
            cv2.putText(
                canvas,
                hud_txt,
                (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            return canvas
        except Exception:
            return frame

    def _encode_jpeg(self, frame: np.ndarray) -> Optional[bytes]:
        if cv2 is None or not hasattr(cv2, "imencode"):
            return frame.tobytes() if hasattr(frame, "tobytes") else b"JPEG_STUB"
        try:
            ok, buf = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.blackbox_jpeg_quality)],
            )
            return buf.tobytes() if ok else None
        except Exception:
            return frame.tobytes() if hasattr(frame, "tobytes") else b"JPEG_STUB"

    def _evaluate_auto_incidents(self, sample: BlackBoxSample, now_mono: float) -> None:
        # 1. TRACK_LOST
        if sample.track_state == "LOST" and self._prev_track_state != "LOST":
            self._schedule_incident("TRACK_LOST", "Hedef kilidi koptu", sample.timestamp_ms, cooldown=3.0)
        self._prev_track_state = sample.track_state

        # 2. JUMP_REJECTED
        if sample.reject_reason:
            self._schedule_incident(
                "JUMP_REJECTED",
                f"Aday reddedildi: {sample.reject_reason}",
                sample.timestamp_ms,
                cooldown=3.0,
            )

        # 3. HIGH_JERK
        if sample.cmd_jerk >= 45.0:
            self._schedule_incident(
                "HIGH_JERK",
                f"Yuksek komut sicramasi: {sample.cmd_jerk:.1f}",
                sample.timestamp_ms,
                cooldown=3.0,
            )

        # 4. FRAME_FREEZE
        if sample.frame_age_ms >= 350.0:
            self._schedule_incident(
                "FRAME_FREEZE",
                f"Kare gecikmesi: {sample.frame_age_ms:.0f} ms",
                sample.timestamp_ms,
                cooldown=5.0,
            )

        # 5. LOW_CONF_STREAK (> 0.5s)
        is_low = sample.track_state == "KALMAN_COAST" or (
            sample.track_state == "LOCKED" and 0.0 < sample.yolo_conf < 0.35
        )
        if is_low:
            if self._low_conf_start_mono is None:
                self._low_conf_start_mono = now_mono
            elif now_mono - self._low_conf_start_mono >= 0.5:
                self._schedule_incident(
                    "LOW_CONF_STREAK",
                    f"0.5s+ dusuk guven/coast ({sample.track_state}, conf={sample.yolo_conf:.2f})",
                    sample.timestamp_ms,
                    cooldown=5.0,
                )
        else:
            self._low_conf_start_mono = None

        # 6. STICK_SATURATION (> 1.0s)
        if sample.saturated_axes:
            if self._saturation_start_mono is None:
                self._saturation_start_mono = now_mono
            elif now_mono - self._saturation_start_mono >= 1.0:
                self._schedule_incident(
                    "STICK_SATURATION",
                    f"1.0s+ cubuk doyumu: {sample.saturated_axes}",
                    sample.timestamp_ms,
                    cooldown=5.0,
                )
        else:
            self._saturation_start_mono = None

        # 7. IMAGE_DEGRADED (glare / darkness / severe motion blur for >= 3 frames)
        is_degraded = (
            sample.frame_luma >= 235.0
            or sample.frame_luma <= 18.0
            or (0.0 < sample.blur_score < 22.0)
        )
        if is_degraded:
            self._degraded_streak += 1
            if self._degraded_streak >= 3:
                self._schedule_incident(
                    "IMAGE_DEGRADED",
                    f"luma={sample.frame_luma:.1f}, blur={sample.blur_score:.1f}",
                    sample.timestamp_ms,
                    cooldown=6.0,
                )
        else:
            self._degraded_streak = 0

        # 8. OSCILLATION_DETECTED (>= 3 yaw or pitch sign reversals in 1.5s)
        if self._check_oscillation(self._yaw_signs, sample.post_slew_yaw, now_mono) or self._check_oscillation(
            self._pitch_signs, sample.post_slew_pitch, now_mono
        ):
            self._schedule_incident(
                "OSCILLATION_DETECTED",
                "1.5 sn icinde >= 3 yon degisimi (yalpalama)",
                sample.timestamp_ms,
                cooldown=5.0,
            )

    @staticmethod
    def _check_oscillation(
        history: Deque[Tuple[float, int]], value: float, now_mono: float
    ) -> bool:
        while history and (now_mono - history[0][0]) > 1.5:
            history.popleft()
        if abs(value) >= 4.0:
            sign = 1 if value > 0 else -1
            if not history or history[-1][1] != sign:
                history.append((now_mono, sign))
        # 4 alternating entries = 3 sign reversals
        return len(history) >= 4

    def _schedule_incident(
        self,
        event_type: str,
        reason: str,
        ts_ms: int,
        cooldown: float = 0.0,
    ) -> None:
        now_mono = time.monotonic()
        last_ts = self._incident_cooldowns.get(event_type, 0.0)
        if cooldown > 0.0 and (now_mono - last_ts) < cooldown:
            return
        self._incident_cooldowns[event_type] = now_mono

        pending = _PendingIncident(
            event_type=event_type,
            reason=reason,
            trigger_ts_ms=ts_ms,
            post_deadline_mono=now_mono + self.config.blackbox_ring_post_sec,
            pre_frames=list(self._ring_buffer),
        )
        self._pending_incidents.append(pending)
        self._incident_log.append(
            {
                "event_type": event_type,
                "reason": reason,
                "timestamp_ms": ts_ms,
                "pre_frames": len(pending.pre_frames),
            }
        )

    def _finalize_ready_incidents(self, now_mono: float) -> None:
        still_pending: List[_PendingIncident] = []
        for pending in self._pending_incidents:
            if now_mono >= pending.post_deadline_mono:
                self._write_incident_to_disk(pending)
            else:
                still_pending.append(pending)
        self._pending_incidents = still_pending

    def _write_incident_to_disk(self, pending: _PendingIncident) -> None:
        if self._incidents_dir is None:
            return
        dt_str = datetime.fromtimestamp(pending.trigger_ts_ms / 1000.0).strftime("%H%M%S_%f")[:-3]
        folder = self._incidents_dir / f"{dt_str}_{pending.event_type}"
        suffix = 1
        while folder.exists():
            folder = self._incidents_dir / f"{dt_str}_{pending.event_type}_{suffix}"
            suffix += 1
        folder.mkdir(parents=True, exist_ok=True)

        all_frames = pending.pre_frames + pending.post_frames
        for idx, (_fts, jpeg_bytes) in enumerate(all_frames):
            (folder / f"frame_{idx:04d}.jpg").write_bytes(jpeg_bytes)

        meta = {
            "event_type": pending.event_type,
            "reason": pending.reason,
            "trigger_timestamp_ms": pending.trigger_ts_ms,
            "pre_frame_count": len(pending.pre_frames),
            "post_frame_count": len(pending.post_frames),
            "total_frames": len(all_frames),
        }
        (folder / "incident.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _flush_csv_batch(self) -> None:
        if self._csv_writer is None or self._csv_file is None or not self._csv_batch:
            return
        self._csv_writer.writerows(self._csv_batch)
        self._csv_file.flush()
        self._csv_batch.clear()

    def _sample_to_row(self, s: BlackBoxSample) -> List[Any]:
        return [
            s.timestamp_ms,
            round(s.dt_ms, 2),
            round(s.frame_age_ms, 2),
            round(s.yolo_inf_ms, 2),
            round(s.adb_write_ms, 2),
            s.dropped_frames,
            s.thermal_state,
            round(s.frame_luma, 2),
            round(s.blur_score, 2),
            s.track_state,
            s.target_class,
            round(s.yolo_conf, 4),
            round(s.hsv_score, 4),
            round(s.iou_score, 4),
            _format_bbox(s.raw_bbox),
            _format_bbox(s.ema_bbox),
            _format_pt(s.kalman_pred),
            round(s.target_vel_x, 2),
            round(s.target_vel_y, 2),
            round(s.bbox_aspect_ratio, 3),
            s.reject_reason,
            s.flight_mode,
            s.orbit_dir,
            round(s.orbit_speed, 3),
            round(s.dist_setpoint, 2),
            round(s.err_x, 2),
            round(s.err_dist, 4),
            round(s.soft_deadzone_x, 2),
            round(s.soft_deadzone_dist, 4),
            round(s.p_roll, 2),
            round(s.d_roll, 2),
            round(s.p_pitch, 2),
            round(s.d_pitch, 2),
            round(s.p_yaw, 2),
            round(s.d_yaw, 2),
            round(s.yaw_pitch_suppress, 3),
            round(s.pre_expo_roll, 2),
            round(s.pre_expo_pitch, 2),
            round(s.pre_expo_yaw, 2),
            round(s.post_slew_roll, 2),
            round(s.post_slew_pitch, 2),
            round(s.post_slew_yaw, 2),
            round(s.cmd_jerk, 2),
            s.saturated_axes,
            "" if s.adb_right_x is None else s.adb_right_x,
            "" if s.adb_right_y is None else s.adb_right_y,
            "" if s.adb_left_x is None else s.adb_left_x,
            "" if s.adb_left_y is None else s.adb_left_y,
            int(s.adb_packet_sent),
            round(s.ds_lx, 3),
            round(s.ds_ly, 3),
            round(s.ds_rx, 3),
            round(s.ds_ry, 3),
            round(s.ego_motion_px, 3),
            round(s.dynamic_conf_thresh, 3),
            round(s.coast_taper, 3),
            int(s.search_yaw_active),
            s.rth_state,
            s.rth_stop_reason,
            int(s.rth_scan_step),
            round(s.rth_fps, 2),
            round(s.pilot_hist_corr, 4),
            round(s.proc_cpu_pct, 1),
            round(s.proc_ram_mb, 1),
            round(s.sys_ram_pct, 1),
        ]

    @staticmethod
    def _stats(values: List[float]) -> Tuple[float, float, float]:
        if not values:
            return (0.0, 0.0, 0.0)
        ordered = sorted(values)
        avg = sum(ordered) / len(ordered)
        p95_idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
        return (avg, ordered[p95_idx], ordered[-1])

    def _write_flight_report(self) -> Optional[Path]:
        if self._session_dir is None:
            return None
        duration_sec = max(0.0, time.monotonic() - self._session_start_mono)
        dt_avg, dt_p95, dt_max = self._stats(self._dt_samples)
        inf_avg, inf_p95, inf_max = self._stats(self._inf_samples)
        adb_avg, adb_p95, adb_max = self._stats(self._adb_samples)
        age_avg, age_p95, age_max = self._stats(self._age_samples)
        jerk_avg, jerk_p95, jerk_max = self._stats(self._jerk_samples)
        orb_avg, orb_p95, orb_max = self._stats(self._circle_err_dist_samples)

        lines = [
            f"# Uçuş Adli Raporu ({self._session_dir.name})",
            "",
            f"- **Başlangıç:** {self._session_start_iso}",
            f"- **Süre:** {duration_sec:.1f} sn ({self._sample_count} kare)",
            f"- **Profil:** {self._session_meta.get('profile', 'Bilinmiyor')}",
            f"- **Termal Durumlar:** {', '.join(self._thermal_history) if self._thermal_history else 'NOMINAL'}",
            "",
            "## Gecikme ve Zamanlama Özeti",
            "| Metrik | Ortalama | P95 | Maksimum |",
            "|---|---:|---:|---:|",
            f"| Döngü Süresi (`dt_ms`) | {dt_avg:.1f} ms | {dt_p95:.1f} ms | {dt_max:.1f} ms |",
            f"| YOLO Çıkarım (`yolo_inf_ms`) | {inf_avg:.1f} ms | {inf_p95:.1f} ms | {inf_max:.1f} ms |",
            f"| ADB Yazım (`adb_write_ms`) | {adb_avg:.1f} ms | {adb_p95:.1f} ms | {adb_max:.1f} ms |",
            f"| Kare Yaşı (`frame_age_ms`) | {age_avg:.1f} ms | {age_p95:.1f} ms | {age_max:.1f} ms |",
            f"| Komut Jerk (`cmd_jerk`) | {jerk_avg:.2f} | {jerk_p95:.2f} | {jerk_max:.2f} |",
            "",
            f"- **Jerk Profil Eşik Aşımı:** {self._jerk_exceed_count} kare",
            f"- **Orbit (`CIRCLE`) Yükseklik/Yarıçap Sapması:** ort={orb_avg:.3f}, P95={orb_p95:.3f}, maks={orb_max:.3f}",
            f"- **`VISUAL_FALLBACK` Toplam Süresi:** {self._visual_fallback_sec:.2f} sn",
            f"- **Düşen Kara Kutu Örneği (`dropped_blackbox_samples`):** {self._dropped_blackbox_samples}",
            f"- **Düşen Kare (`dropped_frames`):** {self._max_dropped}",
            f"- **Çubuk Doyumu (`saturated_axes`):** {self._saturation_frames} kare",
            f"- **Tahmin Modu (`KALMAN_COAST`):** {self._coast_frames} kare | **Kayıp (`LOST`):** {self._lost_frames} kare",
            "",
        ]
        if self._proc_cpu_samples or self._proc_ram_samples:
            cpu_avg, cpu_p95, cpu_max = self._stats(self._proc_cpu_samples)
            ram_avg, ram_p95, ram_max = self._stats(self._proc_ram_samples)
            sys_avg, sys_p95, sys_max = self._stats(self._sys_ram_samples)
            lines.extend(
                [
                    "## Sistem ve Kaynak Kullanımı",
                    f"- **Süreç CPU (`proc_cpu_pct`):** ort={cpu_avg:.1f}%, P95={cpu_p95:.1f}%, maks={cpu_max:.1f}%",
                    f"- **Süreç RAM (`proc_ram_mb`):** ort={ram_avg:.1f} MB, P95={ram_p95:.1f} MB, maks={ram_max:.1f} MB",
                    f"- **Sistem RAM (`sys_ram_pct`):** ort={sys_avg:.1f}%, P95={sys_p95:.1f}%, maks={sys_max:.1f}%",
                    "",
                ]
            )
        if self._rth_states_seen or self._rth_stop_reason:
            rth_fps_avg = (
                sum(self._rth_fps_samples) / len(self._rth_fps_samples)
                if self._rth_fps_samples
                else 0.0
            )
            lines.extend(
                [
                    "## Hibrit RTH Özeti",
                    f"- **Süre:** {self._rth_duration_sec:.2f} sn",
                    f"- **Durumlar:** {', '.join(self._rth_states_seen) if self._rth_states_seen else '-'}",
                    f"- **Sonlanma Nedeni (`rth_stop_reason`):** {self._rth_stop_reason or '-'}",
                    f"- **Taranan Adım Sayısı:** {self._rth_max_scan_step}",
                    f"- **Ortalama `rth_fps`:** {rth_fps_avg:.1f} FPS",
                    "- **Gizlilik Notu:** Kara kutu JPEG kareleri pilot görüntüsü içerebilir.",
                    "",
                ]
            )
        lines.append(f"## Tetiklenen Olaylar ({len(self._incident_log)})")
        if not self._incident_log:
            lines.append("- Herhangi bir anomali veya manuel yer imi kaydedilmedi.")
        else:
            for inc in self._incident_log:
                ts_fmt = datetime.fromtimestamp(inc["timestamp_ms"] / 1000.0).strftime("%H:%M:%S.%f")[:-3]
                lines.append(
                    f"- **{ts_fmt} — `{inc['event_type']}`**: {inc['reason']} (pre={inc['pre_frames']} kare)"
                )

        report_path = self._session_dir / "flight_report.md"
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return report_path
