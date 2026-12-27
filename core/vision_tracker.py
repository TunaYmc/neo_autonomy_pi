"""YOLOv8n (MPS / CUDA / CPU) + ByteTrack tracker with 1.2s Target Coasting and Auto Re-ID.

Note: On first run, `ultralytics` automatically downloads `yolov8n.pt` (~6 MB)
if it is not already cached locally.
"""

from __future__ import annotations

from contextlib import nullcontext
import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config import AppConfig
from engine.detector import (
    configure_cpu_threads,
    ensure_ncnn_model,
    resolve_model_path as _resolve_detector_model_path,
)



def compute_inference_scale(
    orig_w: int, orig_h: int, max_width: int = 640
) -> Tuple[int, int, float, float]:
    """Return (inf_w, inf_h, scale_x, scale_y) downscaling frames wider than `max_width`."""
    if orig_w <= max_width or orig_w <= 0 or orig_h <= 0:
        return (orig_w, orig_h, 1.0, 1.0)
    ratio = max_width / float(orig_w)
    inf_w = max_width
    inf_h = max(1, int(round(orig_h * ratio)))
    return (inf_w, inf_h, orig_w / float(inf_w), orig_h / float(inf_h))


@dataclass
class Detection:
    """Single tracked vehicle bounding box."""

    track_id: int
    cls_id: int
    label: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    keypoints: Optional[Any] = None

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class TrackResult:
    """Frame tracking output including locked/coasting target, EMA coords, and failsafe."""

    detections: List[Detection]
    locked_target: Optional[Detection]
    target_lost: bool
    missing_duration_sec: float
    smooth_cx: Optional[float] = None
    smooth_cy: Optional[float] = None
    smooth_area: Optional[float] = None
    smooth_height: Optional[float] = None
    is_coasting: bool = False
    reacquired: bool = False
    track_state: str = "LOST"  # LOCKED | KALMAN_COAST | LOST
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
    frame_luma: float = 0.0
    blur_score: float = 0.0
    dynamic_conf_thresh: float = 0.25
    frame_ts: float = 0.0
    seq: int = 0
    ego_motion_px: float = 0.0
    coast_taper: float = 0.0


class _Kalman2D:
    """Lightweight pure-Python 4-state [cx, cy, vx, vy] constant-velocity 2D Kalman filter."""

    def __init__(self) -> None:
        self.cx: float = 0.0
        self.cy: float = 0.0
        self.vx: float = 0.0
        self.vy: float = 0.0
        # Independent 2x2 covariance [p_pos, p_cov, p_vel] per axis
        self._px = [100.0, 0.0, 100.0]
        self._py = [100.0, 0.0, 100.0]
        self.initialized: bool = False

    def reset(self) -> None:
        self.cx = self.cy = self.vx = self.vy = 0.0
        self._px = [100.0, 0.0, 100.0]
        self._py = [100.0, 0.0, 100.0]
        self.initialized = False

    def init_state(self, cx: float, cy: float) -> None:
        self.cx = float(cx)
        self.cy = float(cy)
        self.vx = 0.0
        self.vy = 0.0
        self._px = [25.0, 0.0, 25.0]
        self._py = [25.0, 0.0, 25.0]
        self.initialized = True

    @staticmethod
    def _predict_1d(pos: float, vel: float, cov: list[float], dt: float) -> Tuple[float, float, list[float]]:
        d = 0.92 ** (dt / 0.033)
        new_pos = pos + vel * dt
        new_vel = vel * d
        p00, p01, p11 = cov
        q_pos = 4.0
        q_vel = 80.0 * dt
        np00 = p00 + 2.0 * dt * p01 + (dt * dt) * p11 + q_pos
        np01 = d * (p01 + dt * p11)
        np11 = (d * d) * p11 + q_vel
        return new_pos, new_vel, [np00, np01, np11]

    @staticmethod
    def _update_1d(pos: float, vel: float, cov: list[float], meas: float) -> Tuple[float, float, list[float]]:
        p00, p01, p11 = cov
        r_meas = 9.0
        s = p00 + r_meas
        k0 = p00 / s
        k1 = p01 / s
        innov = meas - pos
        new_pos = pos + k0 * innov
        new_vel = vel + k1 * innov
        np00 = (1.0 - k0) * p00
        np01 = (1.0 - k0) * p01
        np11 = p11 - k1 * p01
        return new_pos, new_vel, [np00, np01, np11]

    def predict(self, dt: float) -> Tuple[float, float]:
        if not self.initialized:
            return (0.0, 0.0)
        safe_dt = max(1e-3, min(0.5, float(dt)))
        self.cx, self.vx, self._px = self._predict_1d(self.cx, self.vx, self._px, safe_dt)
        self.cy, self.vy, self._py = self._predict_1d(self.cy, self.vy, self._py, safe_dt)
        return (self.cx, self.cy)

    def correct(self, cx: float, cy: float) -> Tuple[float, float]:
        """Apply a measurement without advancing the state a second time."""
        if not self.initialized:
            self.init_state(cx, cy)
            return (self.cx, self.cy)
        self.cx, self.vx, self._px = self._update_1d(self.cx, self.vx, self._px, float(cx))
        self.cy, self.vy, self._py = self._update_1d(self.cy, self.vy, self._py, float(cy))
        return (self.cx, self.cy)

    def update(self, cx: float, cy: float, dt: float = 0.033) -> Tuple[float, float]:
        if self.initialized:
            self.predict(dt)
        return self.correct(cx, cy)



class _TemplateROITracker:
    """Pure OpenCV fallback ROI tracker using local-window matchTemplate."""

    def __init__(self) -> None:
        self._tmpl: Optional[np.ndarray] = None
        self._bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)

    def init(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        x, y, w, h = [int(v) for v in bbox]
        fh, fw = frame.shape[:2]
        x = max(0, min(fw - 2, x))
        y = max(0, min(fh - 2, y))
        w = max(2, min(fw - x, w))
        h = max(2, min(fh - y, h))
        self._bbox = (x, y, w, h)
        self._tmpl = frame[y : y + h, x : x + w].copy()

    def update(self, frame: np.ndarray) -> Tuple[bool, Tuple[int, int, int, int]]:
        if self._tmpl is None:
            return (False, self._bbox)
        fh, fw = frame.shape[:2]
        x, y, w, h = self._bbox
        if w <= 1 or h <= 1 or w >= fw or h >= fh:
            return (False, self._bbox)

        pad_x = max(32, w)
        pad_y = max(32, h)
        sx1 = max(0, x - pad_x)
        sy1 = max(0, y - pad_y)
        sx2 = min(fw, x + w + pad_x)
        sy2 = min(fh, y + h + pad_y)
        search = frame[sy1:sy2, sx1:sx2]
        if search.shape[0] < h or search.shape[1] < w:
            return (False, self._bbox)

        res = cv2.matchTemplate(search, self._tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.45:
            return (False, self._bbox)

        nx = sx1 + int(max_loc[0])
        ny = sy1 + int(max_loc[1])
        self._bbox = (nx, ny, w, h)
        if max_val >= 0.75:
            patch = frame[ny : ny + h, nx : nx + w]
            if patch.shape == self._tmpl.shape:
                self._tmpl = cv2.addWeighted(self._tmpl, 0.85, patch, 0.15, 0.0)
        return (True, self._bbox)


class VisionTracker:
    """Thread-safe YOLOv8n + ByteTrack tracker with occlusion coasting, Re-ID, and CSRT ROI."""

    _CLASS_NAMES = {
        0: "Insan",
        1: "Bisiklet",
        2: "Arac",
        3: "Motorsiklet",
        5: "Otobus",
        7: "Kamyon",
        8: "Tekne",
        56: "Sandalye",
    }
    _ROI_TRACK_ID = 9999

    def __init__(self, config: Optional[AppConfig] = None, load_model: bool = True) -> None:
        self.config = config or AppConfig()
        self.config.enable_pose_model = False
        self.device = self._select_device()
        if self.device == "cpu":
            configure_cpu_threads(
                int(getattr(self.config, "ncnn_threads", 4)),
                torch_module=torch,
            )
        self._det_model: Optional[YOLO] = None
        self._active_model_mode: str = "det"
        self._models_warmed_up: bool = False
        self._warmup_thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._model_load_lock = threading.Lock()

        self.locked_track_id: Optional[int] = None
        self.target_area: Optional[float] = None
        self.base_target_area: Optional[float] = None
        self.target_height: Optional[float] = None
        self.base_target_height: Optional[float] = None
        self.target_class_id: Optional[int] = None
        self._locked_cls_id: Optional[int] = None
        self._last_seen_ts: Optional[float] = None
        self._last_detections: List[Detection] = []
        self._last_box_w: float = 80.0
        self._last_frame: Optional[np.ndarray] = None

        # Optional CSRT visual ROI tracker when user draws a box over non-YOLO objects
        self._roi_mode: bool = False
        self._csrt_tracker = None
        self._roi_size: Optional[Tuple[int, int]] = None
        self._pending_roi_init = None

        # Hybrid appearance lock (75% inner core HSV histogram + visual fallback + 2D Kalman)
        self._kalman = _Kalman2D()
        self._last_kalman_ts: Optional[float] = None
        self._target_hist: Optional[np.ndarray] = None
        self._hybrid_tracker = None
        self._hybrid_size: Optional[Tuple[int, int]] = None
        self._hybrid_generation = 0
        self._pending_hybrid_init = None
        self._last_locked_snapshot: Optional[Tuple[np.ndarray, Detection, float, int]] = None
        self._hybrid_op_lock = threading.Lock()
        self._visual_fallback_start_ts: Optional[float] = None
        self._last_vis_ts: Optional[float] = None
        self._last_hybrid_init_ts: float = 0.0
        self._yaw_search_active: bool = False
        self._in_kalman_coast: bool = False
        self._current_frame_luma: float = 120.0
        self._current_blur_score: float = 100.0
        self._current_conf_thresh: float = float(self.config.yolo_conf_threshold)
        self._seq_counter: int = 0
        self._current_frame_ts: float = 0.0
        self._ego_motion_px: float = 0.0

        # Two-stage EMA smoothing + velocity state for Target Coasting
        self.alpha_pos: float = self.config.ema_alpha_pos
        self.alpha_area: float = self.config.ema_alpha_area
        self._smooth_cx: Optional[float] = None
        self._smooth_cy: Optional[float] = None
        self._smooth_area: Optional[float] = None
        self._smooth_height: Optional[float] = None
        self._vel_x: float = 0.0
        self._vel_y: float = 0.0

        if load_model:
            self.load_model()

    @property
    def _model(self) -> Optional[YOLO]:
        return self._det_model

    @_model.setter
    def _model(self, value: Optional[YOLO]) -> None:
        self._det_model = value

    @property
    def active_model_mode(self) -> str:
        with self._lock:
            return self._active_model_mode

    @property
    def models_warmed_up(self) -> bool:
        return self._models_warmed_up

    @property
    def models_ready(self) -> bool:
        """Return True when required YOLO weights are loaded (pose optional on Pi)."""
        return self._det_model is not None

    @staticmethod
    def _select_device(torch_module=None) -> str:
        """Select compute device: mps (Apple Silicon) -> cuda (NVIDIA) -> cpu."""
        tm = torch if torch_module is None else torch_module
        if hasattr(tm.backends, "mps") and tm.backends.mps.is_available():
            return "mps"
        if hasattr(tm, "cuda") and tm.cuda.is_available():
            return "cuda"
        return "cpu"

    @staticmethod
    def resolve_model_path(pt_path: str, use_ncnn: bool = True) -> str:
        """Prefer `<stem>_ncnn_model/` directory when `use_ncnn` is True, else `.pt` path."""
        return _resolve_detector_model_path(pt_path, use_ncnn=use_ncnn, models_dir=None)

    def _load_single_yolo(self, model_path: str) -> YOLO:
        model_file = Path(str(model_path))
        if model_file.is_dir():
            model = YOLO(str(model_file), task="detect")
            return model
        model = YOLO(model_path)
        ckpt = getattr(model, "ckpt_path", None) or model_path
        ckpt_file = Path(str(ckpt))
        if not ckpt_file.is_file() or ckpt_file.stat().st_size <= 1_000_000:
            raise RuntimeError(
                f"YOLOv8 model dosyasi gecersiz veya bozuk: {ckpt_file}"
            )
        if hasattr(model, "to"):
            model.to(self.device)
        return model

    def load_model(self) -> None:
        """Load detection (and optional pose) models, auto-exporting NCNN if enabled."""
        use_ncnn = bool(getattr(self.config, "use_ncnn_models", True))
        auto_export = bool(getattr(self.config, "ncnn_auto_export", True))
        imgsz = int(getattr(self.config, "inference_imgsz", 320))
        models_dir = getattr(self.config, "models_dir", "models")
        self.config.enable_pose_model = False

        det_path = ensure_ncnn_model(
            self.config.yolo_model_path,
            use_ncnn=use_ncnn,
            imgsz=imgsz,
            models_dir=models_dir,
            auto_export=auto_export,
            yolo_cls=YOLO,
        )
        with self._model_load_lock:
            if self._det_model is None:
                self._det_model = self._load_single_yolo(det_path)
        print(f"[VISION] YOLOv8 cihazi: {self.device.upper()} (det={det_path})")

    def warmup_models_async(self) -> None:
        """Warm up both detection and pose models with dummy frames off the UI thread."""
        if self._warmup_thread is not None and self._warmup_thread.is_alive():
            return

        def _do_warmup() -> None:
            imgsz = int(getattr(self.config, "inference_imgsz", 320))
            dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
            inf_ctx = (
                torch.inference_mode()
                if hasattr(torch, "inference_mode")
                else nullcontext()
            )
            with inf_ctx:
                for model in (self._det_model,):
                    if model is None:
                        continue
                    try:
                        if hasattr(model, "predict"):
                            model.predict(dummy, imgsz=imgsz, device=self.device, verbose=False)
                        elif hasattr(model, "track"):
                            model.track(dummy, persist=False, imgsz=imgsz, device=self.device, verbose=False)
                    except Exception:
                        pass
            self._maybe_empty_device_cache(force=True)
            self._models_warmed_up = True

        self._warmup_thread = threading.Thread(
            target=_do_warmup, name="VisionWarmupThread", daemon=True
        )
        self._warmup_thread.start()

    def _maybe_empty_device_cache(self, force: bool = False) -> None:
        if self.device != "mps":
            return
        if not force and (self._seq_counter % 120) != 0:
            return
        mps_mod = getattr(torch, "mps", None)
        if mps_mod is not None and hasattr(mps_mod, "empty_cache"):
            try:
                mps_mod.empty_cache()
            except Exception:
                pass

    @staticmethod
    def _reset_model_bytetrack(model: Optional[YOLO]) -> None:
        if model is None:
            return
        predictor = getattr(model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            try:
                for trk in predictor.trackers:
                    if hasattr(trk, "reset"):
                        trk.reset()
            except Exception:
                pass

    def set_active_model_mode(self, mode: str) -> None:
        """Switch active model pointer ('det' <-> 'pose') and reset ByteTrack/target lock."""
        if mode != "det":
            raise ValueError(f"Unsupported model mode: {mode}")
        with self._lock:
            if self._active_model_mode != mode:
                self._active_model_mode = mode
                self.clear_target()
                self._bytetrack_reset_pending = True

    def set_ema_alphas(self, alpha_pos: float, alpha_area: float) -> None:
        with self._lock:
            self.alpha_pos = max(0.02, min(1.0, float(alpha_pos)))
            self.alpha_area = max(0.02, min(1.0, float(alpha_area)))

    def set_target_area_ratio(self, frame_w: int, frame_h: int, ratio_pct: int) -> None:
        """Update reference target_area as percentage (5..30%) of total frame area."""
        with self._lock:
            if frame_w > 0 and frame_h > 0 and self.locked_track_id is not None:
                clamped = max(5, min(30, int(ratio_pct)))
                old_area = self.target_area
                new_area = (frame_w * frame_h) * (clamped / 100.0)
                self.target_area = new_area
                if (
                    old_area is not None
                    and old_area > 0.0
                    and self.target_height is not None
                    and self.target_height > 0.0
                ):
                    self.target_height *= math.sqrt(new_area / old_area)

    def set_relative_distance_offset(self, offset: int) -> None:
        """Scale target_area & target_height relative to initial lock X (-50=0.5x .. +50=2.0x)."""
        with self._lock:
            if self.base_target_area is None or self.base_target_area <= 0.0:
                return
            clamped = max(-50, min(50, int(offset)))
            scale = 2.0 ** (clamped / 50.0)
            self.target_area = self.base_target_area * scale
            if self.base_target_height is not None and self.base_target_height > 0.0:
                self.target_height = self.base_target_height * math.sqrt(scale)

    def clear_target(self) -> None:
        """Reset locked target ID, CSRT ROI state, EMA state, velocity, and failsafe timer."""
        with self._lock:
            self.locked_track_id = None
            self.target_area = None
            self.base_target_area = None
            self.target_height = None
            self.base_target_height = None
            self.target_class_id = None
            self._locked_cls_id = None
            self._last_seen_ts = None
            self._smooth_cx = None
            self._smooth_cy = None
            self._smooth_area = None
            self._smooth_height = None
            self._vel_x = 0.0
            self._vel_y = 0.0
            self._roi_mode = False
            self._csrt_tracker = None
            self._roi_size = None
            self._pending_roi_init = None
            self._kalman.reset()
            self._last_kalman_ts = None
            self._target_hist = None
            self._hybrid_tracker = None
            self._hybrid_size = None
            self._hybrid_generation += 1
            self._pending_hybrid_init = None
            self._last_locked_snapshot = None
            self._visual_fallback_start_ts = None
            self._last_vis_ts = None
            self._last_hybrid_init_ts = 0.0
            self._in_kalman_coast = False
            self._yaw_search_active = False

    @staticmethod
    def _create_csrt_tracker():
        if hasattr(cv2, "TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()
        legacy = getattr(cv2, "legacy", None)
        if legacy is not None and hasattr(legacy, "TrackerCSRT_create"):
            return legacy.TrackerCSRT_create()
        if hasattr(cv2, "TrackerMIL_create"):
            return cv2.TrackerMIL_create()
        return _TemplateROITracker()

    def select_target_at(
        self, x: float, y: float, detections: Optional[List[Detection]] = None
    ) -> Optional[Detection]:
        """Lock onto the vehicle/object bounding box containing (x, y)."""
        with self._lock:
            candidates = detections if detections is not None else list(self._last_detections)
            hits = [
                det
                for det in candidates
                if det.track_id >= 0 and det.x1 <= x <= det.x2 and det.y1 <= y <= det.y2
            ]
            if not hits:
                return None

            chosen = min(hits, key=lambda d: d.area)
            self._hybrid_generation += 1
            self._hybrid_tracker = None
            self._hybrid_size = None
            self._pending_hybrid_init = None
            self._roi_mode = False
            self._csrt_tracker = None
            self._pending_roi_init = None
            self._roi_size = None
            self.locked_track_id = chosen.track_id
            self.base_target_area = chosen.area
            self.target_area = chosen.area
            self.base_target_height = chosen.height
            self.target_height = chosen.height
            self.target_class_id = chosen.cls_id
            self._locked_cls_id = chosen.cls_id
            self._last_box_w = max(20.0, chosen.width)
            self._smooth_cx = chosen.cx
            self._smooth_cy = chosen.cy
            self._smooth_area = chosen.area
            self._smooth_height = chosen.height
            self._vel_x = 0.0
            self._vel_y = 0.0
            self._last_seen_ts = time.monotonic()
            self._visual_fallback_start_ts = None
            self._last_vis_ts = None
            self._in_kalman_coast = False
            self._kalman.init_state(chosen.cx, chosen.cy)
            self._last_kalman_ts = self._last_seen_ts
            self._target_hist = self._extract_hsv_hist(
                self._last_frame, chosen.x1, chosen.y1, chosen.x2, chosen.y2
            )
            self._last_locked_snapshot = (
                (self._last_frame, chosen, self._last_seen_ts, self._hybrid_generation)
                if self._is_bgr_frame(self._last_frame)
                else None
            )
            return chosen

    def select_roi(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        detections: Optional[List[Detection]] = None,
        frame: Optional[np.ndarray] = None,
    ) -> Optional[Detection]:
        """Lock onto an overlapping (>50%) YOLO detection, or start CSRT ROI tracking."""
        rx1, rx2 = min(x1, x2), max(x1, x2)
        ry1, ry2 = min(y1, y2), max(y1, y2)
        rw, rh = rx2 - rx1, ry2 - ry1
        roi_area = rw * rh
        if rw < 20.0 or rh < 20.0 or roi_area <= 0.0:
            return None

        with self._lock:
            candidates = detections if detections is not None else list(self._last_detections)
            best_det: Optional[Detection] = None
            best_overlap = 0.50
            for det in candidates:
                if det.track_id < 0:
                    continue
                ix1 = max(rx1, det.x1)
                iy1 = max(ry1, det.y1)
                ix2 = min(rx2, det.x2)
                iy2 = min(ry2, det.y2)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                inter = (ix2 - ix1) * (iy2 - iy1)
                overlap = max(inter / roi_area, inter / max(1.0, det.area))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_det = det

            if best_det is not None:
                self._hybrid_generation += 1
                self._hybrid_tracker = None
                self._hybrid_size = None
                self._pending_hybrid_init = None
                self._roi_mode = False
                self._csrt_tracker = None
                self._pending_roi_init = None
                self._roi_size = None
                self.locked_track_id = best_det.track_id
                self.base_target_area = best_det.area
                self.target_area = best_det.area
                self.base_target_height = best_det.height
                self.target_height = best_det.height
                self.target_class_id = best_det.cls_id
                self._locked_cls_id = best_det.cls_id
                self._last_box_w = max(20.0, best_det.width)
                self._smooth_cx = best_det.cx
                self._smooth_cy = best_det.cy
                self._smooth_area = best_det.area
                self._smooth_height = best_det.height
                self._vel_x = 0.0
                self._vel_y = 0.0
                self._last_seen_ts = time.monotonic()
                self._visual_fallback_start_ts = None
                self._last_vis_ts = None
                self._in_kalman_coast = False
                self._kalman.init_state(best_det.cx, best_det.cy)
                self._last_kalman_ts = self._last_seen_ts
                src_frame = frame if frame is not None else self._last_frame
                self._target_hist = self._extract_hsv_hist(
                    src_frame, best_det.x1, best_det.y1, best_det.x2, best_det.y2
                )
                self._last_locked_snapshot = (
                    (src_frame, best_det, self._last_seen_ts, self._hybrid_generation)
                    if self._is_bgr_frame(src_frame)
                    else None
                )
                return best_det

            src_frame = frame if frame is not None else self._last_frame
            if src_frame is None:
                return None
            fh, fw = src_frame.shape[:2]
            bx = max(0, min(fw - 2, int(round(rx1))))
            by = max(0, min(fh - 2, int(round(ry1))))
            bw = max(2, min(fw - bx, int(round(rw))))
            bh = max(2, min(fh - by, int(round(rh))))

            self._hybrid_generation += 1
            self._hybrid_tracker = None
            self._hybrid_size = None
            self._pending_hybrid_init = None
            self._csrt_tracker = None
            self._roi_size = None
            self._pending_roi_init = (src_frame, (bx, by, bw, bh), self._hybrid_generation)
            self._roi_mode = True
            self.locked_track_id = self._ROI_TRACK_ID
            self.base_target_area = float(bw * bh)
            self.target_area = self.base_target_area
            self.base_target_height = float(bh)
            self.target_height = float(bh)
            self.target_class_id = None
            self._locked_cls_id = -1
            self._last_box_w = float(bw)
            self._smooth_cx = bx + bw * 0.5
            self._smooth_cy = by + bh * 0.5
            self._smooth_area = float(bw * bh)
            self._smooth_height = float(bh)
            self._vel_x = 0.0
            self._vel_y = 0.0
            self._last_seen_ts = time.monotonic()
            self._kalman.init_state(self._smooth_cx, self._smooth_cy)
            self._last_kalman_ts = self._last_seen_ts
            return Detection(
                track_id=self._ROI_TRACK_ID,
                cls_id=-1,
                label="ROI",
                conf=1.0,
                x1=float(bx),
                y1=float(by),
                x2=float(bx + bw),
                y2=float(by + bh),
            )

    def set_yaw_search_active(self, active: bool) -> None:
        with self._lock:
            self._yaw_search_active = bool(active)

    def set_ego_motion_px(self, px: float) -> None:
        """Feed yaw-induced horizontal pixel shift ONLY to Kalman search prediction."""
        self._ego_motion_px = float(px) if math.isfinite(float(px)) else 0.0

    def _get_reid_max_sec_locked(self) -> float:
        base = float(self.config.target_lost_timeout_sec)
        if self._yaw_search_active:
            return base + float(getattr(self.config, "yaw_search_duration_sec", 1.6))
        return base

    @staticmethod
    def _compute_luma_blur(frame: np.ndarray) -> Tuple[float, float]:
        """Compute mean luminance (0..255) and Laplacian variance blur score."""
        if not hasattr(cv2, "Laplacian"):
            return (120.0, 100.0)
        try:
            gray = (
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if getattr(frame, "ndim", 0) == 3
                else frame
            )
            luma = float(np.mean(gray))
            blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            return (luma, blur)
        except Exception:
            return (120.0, 100.0)

    @staticmethod
    def _apply_local_clahe_roi(
        bgr_frame: np.ndarray,
        cx: float,
        cy: float,
        box_w: float,
        box_h: float,
    ) -> None:
        """Apply in-place LAB L-channel CLAHE around predicted Kalman ROI on inference copy."""
        if not VisionTracker._is_bgr_frame(bgr_frame):
            return
        fh, fw = bgr_frame.shape[:2]
        rw = max(64.0, box_w * 1.8)
        rh = max(64.0, box_h * 1.8)
        x1 = max(0, int(round(cx - rw * 0.5)))
        y1 = max(0, int(round(cy - rh * 0.5)))
        x2 = min(fw, int(round(cx + rw * 0.5)))
        y2 = min(fh, int(round(cy + rh * 0.5)))
        if (x2 - x1) < 8 or (y2 - y1) < 8:
            return
        try:
            roi = bgr_frame[y1:y2, x1:x2]
            lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            l_eq = clahe.apply(l_ch)
            merged = cv2.merge((l_eq, a_ch, b_ch))
            bgr_frame[y1:y2, x1:x2] = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        except Exception:
            pass

    def _is_in_kalman_gate_locked(self, det: Detection, pred_cx: float, pred_cy: float) -> bool:
        box_w = max(40.0, self._last_box_w)
        box_h = max(40.0, self._smooth_height if self._smooth_height else self._last_box_w)
        return (
            abs(det.cx - pred_cx) <= (0.9 * box_w)
            and abs(det.cy - pred_cy) <= (0.9 * box_h)
        )

    def _passes_low_conf_triple_check_locked(self, det: Detection) -> bool:
        """Require class compatibility + size/aspect match + fail-closed HSV match for low-conf candidates."""
        if det.cls_id not in self.config.yolo_classes or not self._is_class_compatible(det.cls_id):
            return False
        if self._smooth_area is None or self._smooth_area <= 0.0:
            return False
        area_ratio = det.area / self._smooth_area
        if area_ratio < 0.45 or area_ratio > 1.85:
            return False
        if self._smooth_height is not None and self._smooth_height > 0.0 and self._last_box_w > 0.0:
            target_aspect = self._last_box_w / max(1.0, self._smooth_height)
            cand_aspect = det.width / max(1.0, det.height)
            if abs(cand_aspect - target_aspect) / max(1e-6, target_aspect) > 0.35:
                return False
        cand_hist = self._extract_hsv_hist(self._last_frame, det.x1, det.y1, det.x2, det.y2)
        return self._compare_hsv_hist(self._target_hist, cand_hist) >= 0.40

    def _run_pending_roi_init(self) -> None:
        with self._lock:
            pending = self._pending_roi_init
            self._pending_roi_init = None
        if pending is None:
            return
        frame, box, generation = pending
        fh, fw = frame.shape[:2]
        width = min(fw, max(1, min(640, int(self.config.inference_max_width_px))))
        height = max(1, round(fh * width / fw))
        sx, sy = width / float(fw), height / float(fh)
        scaled = cv2.resize(frame, (width, height)) if (width, height) != (fw, fh) else frame
        x, y, w, h = box
        bx = max(0, min(width - 2, round(x * sx)))
        by = max(0, min(height - 2, round(y * sy)))
        bw = max(2, min(width - bx, round(w * sx)))
        bh = max(2, min(height - by, round(h * sy)))
        scaled_box = (bx, by, bw, bh)
        try:
            tracker = self._create_csrt_tracker()
            ok = tracker is not None and tracker.init(scaled, scaled_box) is not False
        except Exception:
            tracker, ok = None, False
        with self._lock:
            if generation == self._hybrid_generation and self._roi_mode and self.locked_track_id == self._ROI_TRACK_ID:
                if ok:
                    self._csrt_tracker = tracker
                    self._roi_size = (width, height)
                else:
                    self.clear_target()

    def update(
        self, frame: np.ndarray, now: Optional[float] = None, frame_ts: Optional[float] = None
    ) -> TrackResult:
        """Run CSRT ROI tracker (if active) or YOLOv8n (imgsz=480) + ByteTrack."""
        self._run_pending_roi_init()
        with self._lock:
            self._last_frame = frame
            self._current_frame_ts = (
                float(frame_ts)
                if frame_ts is not None
                else (float(now) if now is not None else time.monotonic())
            )
            roi_active = self._roi_mode and self._csrt_tracker is not None
            csrt = self._csrt_tracker
            roi_size = self._roi_size
            roi_generation = self._hybrid_generation

        if roi_active and csrt is not None:
            luma, blur = self._compute_luma_blur(frame)
            with self._lock:
                self._current_frame_luma = luma
                self._current_blur_score = blur
                self._current_conf_thresh = float(self.config.yolo_conf_threshold)
            fh, fw = frame.shape[:2]
            width, height = roi_size if roi_size is not None else (fw, fh)
            roi_frame = cv2.resize(frame, (width, height)) if (width, height) != (fw, fh) else frame
            try:
                ok, bbox = csrt.update(roi_frame)
            except Exception:
                ok, bbox = False, (0, 0, 0, 0)
            with self._lock:
                still_current = (roi_generation == self._hybrid_generation and self._roi_mode and
                                 self._csrt_tracker is csrt and self.locked_track_id == self._ROI_TRACK_ID)
            detections_roi: List[Detection] = []
            if ok and still_current:
                bx, by, bw, bh = [float(v) for v in bbox]
                bx, bw = bx * fw / width, bw * fw / width
                by, bh = by * fh / height, bh * fh / height
                roi_area = max(0.0, bw * bh)
                roi_cx = bx + bw * 0.5
                roi_cy = by + bh * 0.5
                with self._lock:
                    area_bad = (
                        self._smooth_area is not None
                        and self._smooth_area > 0.0
                        and (
                            (roi_area / self._smooth_area) > 2.2
                            or (roi_area / self._smooth_area) < (1.0 / 2.2)
                        )
                    )
                    max_jump = max(self._last_box_w * 2.5, self.config.reid_min_distance_px)
                    center_bad = (
                        self._smooth_cx is not None
                        and self._smooth_cy is not None
                        and math.hypot(roi_cx - self._smooth_cx, roi_cy - self._smooth_cy) > max_jump
                    )
                if not area_bad and not center_bad:
                    detections_roi.append(
                        Detection(
                            track_id=self._ROI_TRACK_ID,
                            cls_id=-1,
                            label="ROI",
                            conf=1.0,
                            x1=bx,
                            y1=by,
                            x2=bx + bw,
                            y2=by + bh,
                        )
                    )
            return self.evaluate_detections(detections_roi, now=now)

        with self._lock:
            active_model = self._det_model
            active_mode = self._active_model_mode
        if active_model is None:
            self.load_model()
            with self._lock:
                active_model = self._det_model
                active_mode = self._active_model_mode
        assert active_model is not None

        with self._lock:
            reset_pending = getattr(self, "_bytetrack_reset_pending", False)
            self._bytetrack_reset_pending = False
        if reset_pending:
            self._reset_model_bytetrack(active_model)

        orig_h, orig_w = frame.shape[:2]
        inf_w, inf_h, scale_x, scale_y = compute_inference_scale(
            orig_w, orig_h, self.config.inference_max_width_px
        )
        if inf_w != orig_w or inf_h != orig_h:
            inf_frame = cv2.resize(frame, (inf_w, inf_h), interpolation=cv2.INTER_LINEAR)
        else:
            inf_frame = frame

        frame_luma, blur_score = self._compute_luma_blur(inf_frame)
        extreme_luma = (
            frame_luma > self.config.luma_glare_threshold
            or frame_luma < self.config.luma_shadow_threshold
        )

        with self._lock:
            self._current_frame_luma = frame_luma
            self._current_blur_score = blur_score
            has_locked = self.locked_track_id is not None
            in_coast = self._in_kalman_coast
            if has_locked and extreme_luma:
                eff_conf = float(self.config.yolo_min_conf_gated)
            else:
                eff_conf = float(self.config.yolo_conf_threshold)
            self._current_conf_thresh = eff_conf
            pred_cx = self._kalman.cx if self._kalman.initialized else (self._smooth_cx or 0.0)
            pred_cy = self._kalman.cy if self._kalman.initialized else (self._smooth_cy or 0.0)
            box_w = max(40.0, self._last_box_w)
            box_h = max(40.0, self._smooth_height if self._smooth_height else self._last_box_w)

        yolo_input = inf_frame
        if has_locked and in_coast and extreme_luma:
            # Apply local LAB L-channel CLAHE only to an inference copy; never mutate frame/_last_frame
            yolo_input = inf_frame.copy()
            self._apply_local_clahe_roi(
                yolo_input,
                pred_cx / max(1e-6, scale_x),
                pred_cy / max(1e-6, scale_y),
                box_w / max(1e-6, scale_x),
                box_h / max(1e-6, scale_y),
            )

        classes_arg = list(self.config.yolo_classes)
        # Run track() unlocked so model switches on UI thread are never blocked by inference
        inf_ctx = (
            torch.inference_mode()
            if hasattr(torch, "inference_mode")
            else nullcontext()
        )
        inf_imgsz = int(getattr(self.config, "inference_imgsz", self.config.yolo_imgsz))
        with inf_ctx:
            try:
                results = active_model.track(
                    yolo_input,
                    persist=True,
                    tracker=self.config.yolo_tracker,
                    classes=classes_arg,
                    conf=eff_conf,
                    imgsz=inf_imgsz,
                    device=self.device,
                    verbose=False,
                )
            except IndexError:
                self._reset_model_bytetrack(active_model)
                try:
                    results = active_model.track(
                        yolo_input,
                        persist=False,
                        tracker=self.config.yolo_tracker,
                        classes=classes_arg,
                        conf=eff_conf,
                        imgsz=inf_imgsz,
                        device=self.device,
                        verbose=False,
                    )
                except Exception:
                    return self.evaluate_detections([], now=now)

        detections: List[Detection] = []
        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_arr = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else []
            cls_arr = boxes.cls.cpu().numpy() if boxes.cls is not None else []
            conf_arr = boxes.conf.cpu().numpy() if boxes.conf is not None else []
            id_arr = boxes.id.cpu().numpy() if boxes.id is not None else None
            kpt_obj = getattr(results[0], "keypoints", None)
            kpt_data = None
            if kpt_obj is not None and getattr(kpt_obj, "data", None) is not None:
                kpt_data = kpt_obj.data.cpu().numpy()

            for i in range(len(xyxy_arr)):
                x1, y1, x2, y2 = [float(v) for v in xyxy_arr[i]]
                x1 *= scale_x
                x2 *= scale_x
                y1 *= scale_y
                y2 *= scale_y
                cls_id = int(cls_arr[i])
                conf = float(conf_arr[i])
                # Never fabricate fake sequential IDs if tracker didn't assign one
                track_id = int(id_arr[i]) if id_arr is not None else -1
                det_kpts = None
                if kpt_data is not None and i < len(kpt_data):
                    det_kpts = np.array(kpt_data[i], dtype=float, copy=True)
                    if det_kpts.ndim == 2 and det_kpts.shape[1] >= 2:
                        det_kpts[:, 0] *= scale_x
                        det_kpts[:, 1] *= scale_y
                det = Detection(
                    track_id=track_id,
                    cls_id=cls_id,
                    label=self._CLASS_NAMES.get(cls_id, "Arac"),
                    conf=conf,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    keypoints=det_kpts,
                )
                if conf < self.config.yolo_conf_threshold:
                    with self._lock:
                        if not (
                            self.locked_track_id is not None
                            and self._is_in_kalman_gate_locked(det, pred_cx, pred_cy)
                            and self._passes_low_conf_triple_check_locked(det)
                        ):
                            continue
                detections.append(det)

        del results
        self._maybe_empty_device_cache()
        return self.evaluate_detections(detections, now=now)

    _COMPAT_CLASS_GROUPS = (
        {2, 5, 7},  # car, bus, truck
        {1, 3},     # bicycle, motorcycle
    )

    def _is_class_compatible(self, cls_id: int) -> bool:
        """Accept only the locked class ID or its compatible vehicle group."""
        if self.target_class_id is None or self.target_class_id < 0:
            return True
        if cls_id == self.target_class_id:
            return True
        return any(
            self.target_class_id in grp and cls_id in grp
            for grp in self._COMPAT_CLASS_GROUPS
        )

    @staticmethod
    def _is_bgr_frame(frame: Optional[np.ndarray]) -> bool:
        shape = getattr(frame, "shape", None)
        return shape is not None and len(shape) == 3 and shape[0] >= 8 and shape[1] >= 8

    @staticmethod
    def _extract_hsv_hist(
        frame: Optional[np.ndarray], x1: float, y1: float, x2: float, y2: float
    ) -> Optional[np.ndarray]:
        """Extract normalized 2D Hue-Saturation histogram from the 75% inner core of a box."""
        if not VisionTracker._is_bgr_frame(frame):
            return None
        assert frame is not None
        fh, fw = frame.shape[:2]
        if fh < 8 or fw < 8:
            return None
        w = max(4.0, x2 - x1)
        h = max(4.0, y2 - y1)
        mx = w * 0.125
        my = h * 0.125
        cx1 = max(0, min(fw - 2, int(round(x1 + mx))))
        cy1 = max(0, min(fh - 2, int(round(y1 + my))))
        cx2 = max(cx1 + 2, min(fw, int(round(x2 - mx))))
        cy2 = max(cy1 + 2, min(fh, int(round(y2 - my))))
        try:
            patch = frame[cy1:cy2, cx1:cx2]
            if getattr(patch, "size", 0) == 0:
                return None
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist, 0.0, 1.0, cv2.NORM_MINMAX)
            return hist
        except Exception:
            return None

    @staticmethod
    def _compare_hsv_hist(
        h1: Optional[np.ndarray], h2: Optional[np.ndarray]
    ) -> float:
        """Return fail-closed HSV histogram correlation in [-1, 1] (0.0 when unavailable)."""
        if h1 is None or h2 is None:
            return 0.0
        try:
            return float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
        except Exception:
            return 0.0

    def _init_hybrid_tracker(
        self, frame: Optional[np.ndarray], det: Detection, now: Optional[float] = None,
        generation: Optional[int] = None,
    ) -> None:
        """Create the visual fallback on a bounded frame without holding the state lock."""
        if not self._is_bgr_frame(frame):
            return
        assert frame is not None
        with self._lock:
            gen = self._hybrid_generation if generation is None else generation
            if gen != self._hybrid_generation or self.locked_track_id != det.track_id:
                return
        fh, fw = frame.shape[:2]
        max_width = max(1, min(640, int(self.config.inference_max_width_px)))
        width = min(fw, max_width)
        height = max(1, round(fh * width / fw))
        sx, sy = width / float(fw), height / float(fh)
        scaled = cv2.resize(frame, (width, height)) if (width, height) != (fw, fh) else frame
        w, h = max(8.0, det.width) * sx, max(8.0, det.height) * sy
        bx = max(0, min(width - 4, int(round(det.x1 * sx + w * 0.125))))
        by = max(0, min(height - 4, int(round(det.y1 * sy + h * 0.125))))
        bw = max(4, min(width - bx, int(round(w * 0.75))))
        bh = max(4, min(height - by, int(round(h * 0.75))))
        tracker = self._create_csrt_tracker()
        try:
            with self._hybrid_op_lock:
                ok = tracker is not None and tracker.init(scaled, (bx, by, bw, bh)) is not False
        except Exception:
            ok = False
        with self._lock:
            if gen == self._hybrid_generation and self.locked_track_id == det.track_id:
                self._hybrid_tracker = tracker if ok else None
                self._hybrid_size = (width, height) if ok else None
                self._last_hybrid_init_ts = time.monotonic() if now is None else now

    def _run_pending_hybrid_init(self) -> None:
        with self._lock:
            pending = self._pending_hybrid_init
            self._pending_hybrid_init = None
        if pending is not None:
            frame, det, ts, gen = pending
            self._init_hybrid_tracker(frame, det, now=ts, generation=gen)

    def _snapshot_hybrid_update(self, detections: List[Detection], current_ts: float):
        with self._lock:
            target_id = self.locked_track_id
            tracker = self._hybrid_tracker
            frame = self._last_frame
            generation = self._hybrid_generation
            size = self._hybrid_size
            snap = self._last_locked_snapshot
            if (target_id is None or self._roi_mode or
                    not self._is_bgr_frame(frame) or
                    any(d.track_id >= 0 and d.track_id == target_id and self._is_class_compatible(d.cls_id)
                        for d in detections)):
                return None
            if tracker is None and snap is None:
                return None
            start = self._visual_fallback_start_ts
            limit = min(
                float(getattr(self.config, "visual_fallback_max_sec", 0.60)),
                float(self.config.target_lost_timeout_sec) * 0.5,
            )
            if start is not None and current_ts - start >= limit:
                return None
        if tracker is None and snap is not None:
            s_frame, s_det, s_ts, s_gen = snap
            with self._lock:
                self._last_locked_snapshot = None
            self._init_hybrid_tracker(s_frame, s_det, now=s_ts, generation=s_gen)
            with self._lock:
                tracker = self._hybrid_tracker
                size = self._hybrid_size
                generation = self._hybrid_generation
                if tracker is None or target_id != self.locked_track_id:
                    return None
        assert frame is not None
        fh, fw = frame.shape[:2]
        width, height = size if size is not None else (fw, fh)
        scaled = cv2.resize(frame, (width, height)) if (width, height) != (fw, fh) else frame
        try:
            with self._hybrid_op_lock:
                ok, bbox = tracker.update(scaled)
        except Exception:
            return (generation, target_id, tracker, False, (0, 0, 0, 0))
        if ok:
            x, y, w, h = bbox
            bbox = (x * fw / width, y * fh / height, w * fw / width, h * fh / height)
        return (generation, target_id, tracker, ok, bbox)

    @staticmethod
    def _compute_iou(
        box_a: Tuple[float, float, float, float],
        box_b: Tuple[float, float, float, float],
    ) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
        return inter / (area_a + area_b - inter)

    def _current_ema_bbox(self) -> Optional[Tuple[float, float, float, float]]:
        if (
            self._smooth_cx is None
            or self._smooth_cy is None
            or self._last_box_w <= 0.0
            or self._smooth_height is None
            or self._smooth_height <= 0.0
        ):
            return None
        hw = self._last_box_w * 0.5
        hh = self._smooth_height * 0.5
        return (self._smooth_cx - hw, self._smooth_cy - hh, self._smooth_cx + hw, self._smooth_cy + hh)

    def _try_reid_locked(
        self,
        detections: List[Detection],
        pred_cx: float,
        pred_cy: float,
    ) -> Tuple[Optional[Detection], str, float]:
        """Match occluded target to a new ByteTrack ID near predicted position, area, aspect, direction, and HSV."""
        if self._smooth_area is None or self._smooth_area <= 0.0:
            return (None, "", 0.0)

        max_dist = max(self._last_box_w * 1.8, self.config.reid_min_distance_px)
        target_aspect = (
            self._last_box_w / max(1.0, self._smooth_height)
            if (self._smooth_height is not None and self._smooth_height > 0.0 and self._last_box_w > 0.0)
            else None
        )
        vx = self._kalman.vx if self._kalman.initialized and abs(self._kalman.vx) > 1e-3 else self._vel_x
        vy = self._kalman.vy if self._kalman.initialized and abs(self._kalman.vy) > 1e-3 else self._vel_y
        vel_mag = math.hypot(vx, vy)
        is_blur_or_fast = (
            self._current_blur_score < self.config.blur_low_threshold
            or vel_mag >= 220.0
        )
        prev_box = self._current_ema_bbox()
        iou_weight = 0.05 if is_blur_or_fast else 0.25

        scored_candidates: List[Tuple[float, Detection, float]] = []
        nearest_reject_reason = ""
        nearest_reject_dist = float("inf")

        for det in detections:
            if det.track_id < 0:
                continue
            dx_p = det.cx - pred_cx
            dy_p = det.cy - pred_cy
            dist = math.hypot(dx_p, dy_p)
            if det.cls_id not in self.config.yolo_classes or not self._is_class_compatible(det.cls_id):
                if dist < max_dist and dist < nearest_reject_dist:
                    nearest_reject_dist = dist
                    nearest_reject_reason = "CLASS_MISMATCH"
                continue
            area_ratio = det.area / self._smooth_area
            if area_ratio < 0.45 or area_ratio > 1.85:
                if dist < max_dist and dist < nearest_reject_dist:
                    nearest_reject_dist = dist
                    nearest_reject_reason = "AREA_JUMP"
                continue
            aspect_diff = 0.0
            if target_aspect is not None:
                cand_aspect = det.width / max(1.0, det.height)
                aspect_diff = abs(cand_aspect - target_aspect) / max(1e-6, target_aspect)
                if aspect_diff > 0.35:
                    if dist < max_dist and dist < nearest_reject_dist:
                        nearest_reject_dist = dist
                        nearest_reject_reason = "ASPECT_MISMATCH"
                    continue

            # Distance gate: widen horizontally during YAW_SEARCH, or 1.4x ellipse along velocity under blur/fast motion
            in_window = dist <= max_dist
            if self._yaw_search_active:
                max_dist_x = max(max_dist * 2.5, 320.0)
                in_window = (abs(dx_p) <= max_dist_x) and (abs(dy_p) <= max_dist * 1.25)
            elif is_blur_or_fast and vel_mag >= 20.0:
                ux, uy = vx / vel_mag, vy / vel_mag
                proj = dx_p * ux + dy_p * uy
                perp = abs(-dx_p * uy + dy_p * ux)
                ell_r = (proj / (max_dist * 1.4)) ** 2 + (perp / max_dist) ** 2
                in_window = ell_r <= 1.0

            if not in_window:
                if dist < nearest_reject_dist:
                    nearest_reject_dist = dist
                    nearest_reject_reason = "DIST_JUMP"
                continue

            if vel_mag >= 30.0 and self._smooth_cx is not None and self._smooth_cy is not None:
                dx = det.cx - self._smooth_cx
                dy = det.cy - self._smooth_cy
                disp = math.hypot(dx, dy)
                if disp >= 15.0:
                    cos_sim = (dx * vx + dy * vy) / (disp * vel_mag)
                    if cos_sim < -0.25:
                        if dist < nearest_reject_dist:
                            nearest_reject_dist = dist
                            nearest_reject_reason = "DIR_MISMATCH"
                        continue

            corr = 0.0
            if self._target_hist is not None and self._last_frame is not None:
                cand_hist = self._extract_hsv_hist(
                    self._last_frame, det.x1, det.y1, det.x2, det.y2
                )
                corr = self._compare_hsv_hist(self._target_hist, cand_hist)
                if corr < 0.40:
                    if dist < nearest_reject_dist:
                        nearest_reject_dist = dist
                        nearest_reject_reason = "HSV_MISMATCH"
                    continue
                hsv_factor = 1.5 - 0.5 * corr
            else:
                hsv_factor = 1.0

            norm_dist = dist / max(1.0, max_dist)
            iou_val = (
                self._compute_iou(prev_box, (det.x1, det.y1, det.x2, det.y2))
                if prev_box is not None
                else 0.0
            )
            if is_blur_or_fast:
                score = ((norm_dist * 100.0) + (aspect_diff * 40.0) - (iou_weight * iou_val * 50.0)) * hsv_factor
            else:
                score = (dist - (iou_weight * iou_val * 40.0)) * hsv_factor
            scored_candidates.append((score, det, corr))

        if not scored_candidates:
            return (None, nearest_reject_reason, 0.0)
        scored_candidates.sort(key=lambda item: item[0])
        if len(scored_candidates) >= 2:
            best_score = scored_candidates[0][0]
            second_score = scored_candidates[1][0]
            if second_score <= max(best_score * 1.25, best_score + 20.0):
                return (None, "AMBIGUOUS_CANDIDATE", 0.0)
        return (scored_candidates[0][1], "", scored_candidates[0][2])

    def _update_visible_locked(
        self,
        target: Detection,
        current_ts: float,
        force_hybrid_init: bool = False,
        is_reid: bool = False,
    ) -> None:
        self._last_kalman_ts = current_ts
        if self._smooth_cx is None or self._smooth_cy is None or self._smooth_area is None:
            self._smooth_cx = target.cx
            self._smooth_cy = target.cy
            self._smooth_area = target.area
            self._smooth_height = target.height
            self._vel_x = 0.0
            self._vel_y = 0.0
            self._kalman.init_state(target.cx, target.cy)
        else:
            prev_cx, prev_cy = self._smooth_cx, self._smooth_cy
            dt = (
                max(1e-3, current_ts - self._last_seen_ts)
                if self._last_seen_ts is not None
                else 0.033
            )
            if is_reid:
                k_cx, k_cy = self._kalman.correct(target.cx, target.cy)
                ap = max(self.alpha_pos, 0.75)
                aa = max(
                    self.alpha_area * 0.5
                    if self._current_blur_score < self.config.blur_low_threshold
                    else self.alpha_area,
                    0.50,
                )
            else:
                k_cx, k_cy = self._kalman.update(target.cx, target.cy, dt=dt)
                ap = self.alpha_pos
                aa = (
                    self.alpha_area * 0.5
                    if self._current_blur_score < self.config.blur_low_threshold
                    else self.alpha_area
                )
            self._smooth_cx = ap * k_cx + (1.0 - ap) * prev_cx
            self._smooth_cy = ap * k_cy + (1.0 - ap) * prev_cy
            self._smooth_area = aa * target.area + (1.0 - aa) * self._smooth_area
            prev_h = self._smooth_height if self._smooth_height is not None else target.height
            self._smooth_height = aa * target.height + (1.0 - aa) * prev_h

            if self._last_seen_ts is not None and 0.005 <= dt <= 1.0:
                inst_vx = max(-1200.0, min(1200.0, (self._smooth_cx - prev_cx) / dt))
                inst_vy = max(-1200.0, min(1200.0, (self._smooth_cy - prev_cy) / dt))
                self._vel_x = 0.35 * inst_vx + 0.65 * self._vel_x
                self._vel_y = 0.35 * inst_vy + 0.65 * self._vel_y

        self._last_box_w = max(20.0, target.width)
        self._locked_cls_id = target.cls_id
        self._last_seen_ts = current_ts
        self._visual_fallback_start_ts = None
        self._last_vis_ts = None
        self._in_kalman_coast = False

        if (
            target.conf >= 0.55
            and self._current_blur_score >= self.config.blur_low_threshold
            and 45.0 <= self._current_frame_luma <= 210.0
            and target.track_id != self._ROI_TRACK_ID
        ):
            new_hist = self._extract_hsv_hist(
                self._last_frame, target.x1, target.y1, target.x2, target.y2
            )
            if new_hist is not None:
                if self._target_hist is None:
                    self._target_hist = new_hist
                else:
                    blended = 0.95 * self._target_hist + 0.05 * new_hist
                    cv2.normalize(blended, blended, 0.0, 1.0, cv2.NORM_MINMAX)
                    self._target_hist = blended

        if not self._roi_mode and target.track_id != self._ROI_TRACK_ID:
            if self._is_bgr_frame(self._last_frame):
                self._last_locked_snapshot = (self._last_frame, target, current_ts, self._hybrid_generation)
            if force_hybrid_init:
                self._hybrid_tracker = None
                self._hybrid_size = None

    def evaluate_detections(
        self,
        detections: List[Detection],
        now: Optional[float] = None,
        frame_ts: Optional[float] = None,
    ) -> TrackResult:
        """Evaluate detections while keeping expensive visual tracker work outside the lock."""
        current_ts = time.monotonic() if now is None else now
        visual = self._snapshot_hybrid_update(detections, current_ts)
        result = self._evaluate_detections_locked(detections, current_ts, frame_ts, visual)
        self._run_pending_hybrid_init()
        return result

    def _evaluate_detections_locked(self, detections, current_ts, frame_ts, visual) -> TrackResult:
        with self._lock:
            self._last_detections = detections
            self._seq_counter += 1
            seq_now = self._seq_counter
            fts = (
                float(frame_ts)
                if frame_ts is not None
                else (self._current_frame_ts if self._current_frame_ts > 0.0 else current_ts)
            )
            ego_px = self._ego_motion_px

            if self.locked_track_id is None:
                self._in_kalman_coast = False
                return TrackResult(
                    detections=detections,
                    locked_target=None,
                    target_lost=False,
                    missing_duration_sec=0.0,
                    frame_luma=self._current_frame_luma,
                    blur_score=self._current_blur_score,
                    dynamic_conf_thresh=self._current_conf_thresh,
                    frame_ts=fts,
                    seq=seq_now,
                    ego_motion_px=ego_px,
                )

            locked_target = next(
                (
                    d
                    for d in detections
                    if d.track_id >= 0
                    and d.track_id == self.locked_track_id
                    and self._is_class_compatible(d.cls_id)
                ),
                None,
            )

            if locked_target is not None:
                prev_box = self._current_ema_bbox()
                raw_box = (locked_target.x1, locked_target.y1, locked_target.x2, locked_target.y2)
                iou_val = self._compute_iou(prev_box, raw_box) if prev_box is not None else 1.0
                self._update_visible_locked(locked_target, current_ts)
                aspect = locked_target.width / max(1.0, locked_target.height)
                return TrackResult(
                    detections=detections,
                    locked_target=locked_target,
                    target_lost=False,
                    missing_duration_sec=0.0,
                    smooth_cx=self._smooth_cx,
                    smooth_cy=self._smooth_cy,
                    smooth_area=self._smooth_area,
                    smooth_height=self._smooth_height,
                    track_state="LOCKED",
                    yolo_conf=locked_target.conf,
                    hsv_score=1.0,
                    iou_score=iou_val,
                    raw_bbox=raw_box,
                    ema_bbox=self._current_ema_bbox(),
                    kalman_pred=(self._kalman.cx, self._kalman.cy) if self._kalman.initialized else None,
                    target_vel_x=self._vel_x,
                    target_vel_y=self._vel_y,
                    bbox_aspect_ratio=aspect,
                    frame_luma=self._current_frame_luma,
                    blur_score=self._current_blur_score,
                    dynamic_conf_thresh=self._current_conf_thresh,
                    frame_ts=fts,
                    seq=seq_now,
                    ego_motion_px=ego_px,
                )

            if self._last_seen_ts is None:
                self._last_seen_ts = current_ts

            missing_sec = max(0.0, current_ts - self._last_seen_ts)

            # 2D Kalman + exponential velocity coasting prediction (+ ego-motion shift ONLY to search window)
            base_cx = self._smooth_cx if self._smooth_cx is not None else 0.0
            base_cy = self._smooth_cy if self._smooth_cy is not None else 0.0
            decay_k = max(1e-3, float(self.config.coasting_velocity_decay))
            eff_t = (1.0 - math.exp(-decay_k * missing_sec)) / decay_k
            lin_cx = base_cx + (self._vel_x * eff_t)
            lin_cy = base_cy + (self._vel_y * eff_t)
            if self._kalman.initialized:
                prev_ts = self._last_kalman_ts if self._last_kalman_ts is not None else self._last_seen_ts
                step_dt = max(0.005, min(0.1, current_ts - prev_ts)) if prev_ts is not None else 0.033
                self._last_kalman_ts = current_ts
                k_cx, k_cy = self._kalman.predict(step_dt)
                pred_cx = 0.5 * k_cx + 0.5 * lin_cx + ego_px
                pred_cy = 0.5 * k_cy + 0.5 * lin_cy
            else:
                pred_cx, pred_cy = lin_cx + ego_px, lin_cy

            reject_reason = ""
            reid_max_sec = self._get_reid_max_sec_locked()
            # Try YOLO Re-ID first (same class + HSV signature + predicted window)
            if missing_sec < reid_max_sec:
                reid_match, reject_reason, reid_hsv = self._try_reid_locked(
                    detections, pred_cx, pred_cy
                )
                if reid_match is not None:
                    prev_box = self._current_ema_bbox()
                    raw_box = (reid_match.x1, reid_match.y1, reid_match.x2, reid_match.y2)
                    iou_val = self._compute_iou(prev_box, raw_box) if prev_box is not None else 0.0
                    self.locked_track_id = reid_match.track_id
                    self._update_visible_locked(
                        reid_match, current_ts, force_hybrid_init=True, is_reid=True
                    )
                    return TrackResult(
                        detections=detections,
                        locked_target=reid_match,
                        target_lost=False,
                        missing_duration_sec=0.0,
                        smooth_cx=self._smooth_cx,
                        smooth_cy=self._smooth_cy,
                        smooth_area=self._smooth_area,
                        smooth_height=self._smooth_height,
                        is_coasting=False,
                        reacquired=True,
                        track_state="LOCKED",
                        yolo_conf=reid_match.conf,
                        hsv_score=reid_hsv,
                        iou_score=iou_val,
                        raw_bbox=raw_box,
                        ema_bbox=self._current_ema_bbox(),
                        kalman_pred=(pred_cx, pred_cy),
                        target_vel_x=self._vel_x,
                        target_vel_y=self._vel_y,
                        bbox_aspect_ratio=reid_match.width / max(1.0, reid_match.height),
                        frame_luma=self._current_frame_luma,
                        blur_score=self._current_blur_score,
                        dynamic_conf_thresh=self._current_conf_thresh,
                        frame_ts=fts,
                        seq=seq_now,
                        ego_motion_px=ego_px,
                    )

            # Hybrid visual appearance lock (75% core tracker + HSV check) when YOLO confidence drops
            vis_limit = min(
                float(getattr(self.config, "visual_fallback_max_sec", 0.60)),
                float(self.config.target_lost_timeout_sec) * 0.5,
            )
            if (
                self._hybrid_tracker is not None
                and self._is_bgr_frame(self._last_frame)
                and not self._roi_mode
            ):
                if self._visual_fallback_start_ts is None:
                    self._visual_fallback_start_ts = current_ts
                vis_elapsed = max(0.0, current_ts - self._visual_fallback_start_ts)
                if vis_elapsed < vis_limit:
                    if (visual is not None and visual[0] == self._hybrid_generation
                            and visual[1] == self.locked_track_id and visual[2] is self._hybrid_tracker):
                        ok_vis, bbox_vis = visual[3], visual[4]
                    else:
                        ok_vis, bbox_vis = False, (0, 0, 0, 0)
                    if ok_vis:
                        bx, by, bw, bh = [float(v) for v in bbox_vis]
                        fw_f = bw / 0.75
                        fh_f = bh / 0.75
                        vx1 = bx - bw * (0.125 / 0.75)
                        vy1 = by - bh * (0.125 / 0.75)
                        vx2 = vx1 + fw_f
                        vy2 = vy1 + fh_f
                        vis_area = max(1.0, fw_f * fh_f)
                        vis_cx = (vx1 + vx2) * 0.5
                        vis_cy = (vy1 + vy2) * 0.5
                        area_jump = (
                            self._smooth_area is not None
                            and self._smooth_area > 0.0
                            and (
                                (vis_area / self._smooth_area) > 1.6
                                or (vis_area / self._smooth_area) < (1.0 / 1.6)
                            )
                        )
                        max_vis_dist = max(self._last_box_w * 1.8, self.config.reid_min_distance_px)
                        center_jump = math.hypot(vis_cx - pred_cx, vis_cy - pred_cy) > max_vis_dist
                        if area_jump or center_jump:
                            # Immediately drop unstable visual fallback and transition to KALMAN_COAST
                            self._hybrid_tracker = None
                            reject_reason = "VISUAL_JUMP"
                        else:
                            cand_hist = self._extract_hsv_hist(
                                self._last_frame, vx1, vy1, vx2, vy2
                            )
                            hsv_val = self._compare_hsv_hist(self._target_hist, cand_hist)
                            if hsv_val >= 0.45:
                                cls_id_now = (
                                    self.target_class_id
                                    if self.target_class_id is not None
                                    else -1
                                )
                                base_lbl = self._CLASS_NAMES.get(cls_id_now, "Hedef")
                                vis_det = Detection(
                                    track_id=self.locked_track_id,
                                    cls_id=cls_id_now,
                                    label=f"{base_lbl} (Gorsel)",
                                    conf=0.50,
                                    x1=vx1,
                                    y1=vy1,
                                    x2=vx2,
                                    y2=vy2,
                                )
                                self._kalman.correct(vis_det.cx, vis_det.cy)
                                prev_cx = self._smooth_cx if self._smooth_cx is not None else vis_det.cx
                                prev_cy = self._smooth_cy if self._smooth_cy is not None else vis_det.cy
                                prev_area = self._smooth_area if self._smooth_area is not None else vis_det.area
                                prev_h = self._smooth_height if self._smooth_height is not None else vis_det.height
                                ap = self.alpha_pos
                                aa = self.alpha_area
                                self._smooth_cx = ap * vis_det.cx + (1.0 - ap) * prev_cx
                                self._smooth_cy = ap * vis_det.cy + (1.0 - ap) * prev_cy
                                self._smooth_area = aa * vis_det.area + (1.0 - aa) * prev_area
                                self._smooth_height = aa * vis_det.height + (1.0 - aa) * prev_h
                                ref_ts = self._last_vis_ts if self._last_vis_ts is not None else self._last_seen_ts
                                if ref_ts is not None:
                                    vis_dt = current_ts - ref_ts
                                    if 0.005 <= vis_dt <= 1.0:
                                        inst_vx = max(-1200.0, min(1200.0, (self._smooth_cx - prev_cx) / vis_dt))
                                        inst_vy = max(-1200.0, min(1200.0, (self._smooth_cy - prev_cy) / vis_dt))
                                        self._vel_x = 0.35 * inst_vx + 0.65 * self._vel_x
                                        self._vel_y = 0.35 * inst_vy + 0.65 * self._vel_y
                                self._last_vis_ts = current_ts
                                self._last_box_w = max(20.0, vis_det.width)
                                self._in_kalman_coast = False
                                return TrackResult(
                                    detections=detections,
                                    locked_target=vis_det,
                                    target_lost=False,
                                    missing_duration_sec=0.0,
                                    smooth_cx=self._smooth_cx,
                                    smooth_cy=self._smooth_cy,
                                    smooth_area=self._smooth_area,
                                    smooth_height=self._smooth_height,
                                    is_coasting=False,
                                    track_state="VISUAL_FALLBACK",
                                    hsv_score=hsv_val,
                                    raw_bbox=(vx1, vy1, vx2, vy2),
                                    ema_bbox=self._current_ema_bbox(),
                                    kalman_pred=(pred_cx, pred_cy),
                                    target_vel_x=self._vel_x,
                                    target_vel_y=self._vel_y,
                                    frame_luma=self._current_frame_luma,
                                    blur_score=self._current_blur_score,
                                    dynamic_conf_thresh=self._current_conf_thresh,
                                    frame_ts=fts,
                                    seq=seq_now,
                                    ego_motion_px=ego_px,
                                )

            if missing_sec >= reid_max_sec:
                self._in_kalman_coast = False
                return TrackResult(
                    detections=detections,
                    locked_target=None,
                    target_lost=True,
                    missing_duration_sec=missing_sec,
                    track_state="LOST",
                    kalman_pred=(pred_cx, pred_cy),
                    target_vel_x=self._vel_x,
                    target_vel_y=self._vel_y,
                    reject_reason=reject_reason,
                    frame_luma=self._current_frame_luma,
                    blur_score=self._current_blur_score,
                    dynamic_conf_thresh=self._current_conf_thresh,
                    frame_ts=fts,
                    seq=seq_now,
                    ego_motion_px=ego_px,
                )

            self._in_kalman_coast = True
            coast_taper = (
                0.5 * (1.0 + math.cos(math.pi * (missing_sec / 0.5)))
                if missing_sec <= 0.5
                else 0.0
            )
            return TrackResult(
                detections=detections,
                locked_target=None,
                target_lost=False,
                missing_duration_sec=missing_sec,
                smooth_cx=pred_cx,
                smooth_cy=pred_cy,
                smooth_area=self._smooth_area,
                smooth_height=self._smooth_height,
                is_coasting=True,
                track_state="KALMAN_COAST",
                ema_bbox=self._current_ema_bbox(),
                kalman_pred=(pred_cx, pred_cy),
                target_vel_x=self._vel_x,
                target_vel_y=self._vel_y,
                reject_reason=reject_reason,
                frame_luma=self._current_frame_luma,
                blur_score=self._current_blur_score,
                dynamic_conf_thresh=self._current_conf_thresh,
                frame_ts=fts,
                seq=seq_now,
                ego_motion_px=ego_px,
                coast_taper=coast_taper,
            )
