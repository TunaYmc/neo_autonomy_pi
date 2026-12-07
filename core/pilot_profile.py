"""Pure-vision pilot profile helpers, HSV matching, and COCO-17 wrist-raise check."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class PilotProfile:
    """In-memory only pilot appearance profile (never persisted to disk)."""

    hsv_hist: np.ndarray
    aspect_ratio: float
    ref_height_px: float
    ref_height_ratio: float
    captured_ts: float = 0.0
    color_distribution: Tuple[Tuple[str, float], ...] = ()


def pilot_color_distribution(frame: Optional[np.ndarray], x1: float, y1: float, x2: float, y2: float) -> Tuple[Tuple[str, float], ...]:
    """Summarize colors in the same inner crop used by the pilot profile."""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 8:
        return ()
    fh, fw = frame.shape[:2]
    w, h = float(x2 - x1), float(y2 - y1)
    if w <= 0 or h <= 0:
        return ()
    left = max(0, min(fw, int(round(x1 + w * 0.125))))
    right = max(0, min(fw, int(round(x2 - w * 0.125))))
    top = max(0, min(fh, int(round(y1 + h * 0.125))))
    bottom = max(0, min(fh, int(round(y2 - h * 0.125))))
    if right <= left or bottom <= top:
        return ()
    hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    dark = val < 50
    neutral = (sat < 45) & ~dark
    chromatic = ~(dark | neutral)
    masks = {
        "Siyah": dark, "Beyaz": neutral & (val >= 200), "Gri": neutral & (val < 200),
        "Kırmızı": chromatic & ((hue < 10) | (hue >= 170)),
        "Turuncu": chromatic & (hue >= 10) & (hue < 20),
        "Sarı": chromatic & (hue >= 20) & (hue < 35),
        "Yeşil": chromatic & (hue >= 35) & (hue < 85),
        "Camgöbeği": chromatic & (hue >= 85) & (hue < 100),
        "Mavi": chromatic & (hue >= 100) & (hue < 130),
        "Mor": chromatic & (hue >= 130) & (hue < 155),
        "Pembe": chromatic & (hue >= 155) & (hue < 170),
    }
    counts = sorted(((name, int(np.count_nonzero(mask))) for name, mask in masks.items()), key=lambda item: -item[1])
    counts = [(name, count) for name, count in counts if count]
    total = float(hue.size)
    result = [(name, count * 100.0 / total) for name, count in counts[:4]]
    remaining = sum(count for _, count in counts[4:])
    if remaining:
        result.append(("Diğer", remaining * 100.0 / total))
    return tuple(result)


def extract_core_hsv_hist(
    frame: Optional[np.ndarray],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> Optional[np.ndarray]:
    """Extract normalized 16x16 H+S histogram from the 75% inner core of a box."""
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return None
    fh, fw = frame.shape[:2]
    if fh < 8 or fw < 8:
        return None
    w = max(4.0, float(x2 - x1))
    h = max(4.0, float(y2 - y1))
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


def wrists_raised(keypoints: Any, conf_thr: float = 0.32) -> bool:
    """Return True if both COCO wrists (9, 10) are confident and above shoulders (5, 6)."""
    if keypoints is None:
        return False
    try:
        pts = np.asarray(keypoints, dtype=float)
    except Exception:
        return False
    if pts.ndim != 2 or pts.shape[0] < 11 or pts.shape[1] < 3:
        return False

    l_sh, r_sh = pts[5], pts[6]
    l_wr, r_wr = pts[9], pts[10]
    for p in (l_sh, r_sh, l_wr, r_wr):
        if not (np.isfinite(p[0]) and np.isfinite(p[1]) and np.isfinite(p[2])):
            return False
        if float(p[2]) < conf_thr:
            return False

    return float(l_wr[1]) < float(l_sh[1]) and float(r_wr[1]) < float(r_sh[1])


def pilot_match_score(
    candidate_crop: Optional[np.ndarray],
    profile: Optional[PilotProfile],
    min_corr: float = 0.45,
    aspect_tol: float = 0.35,
    cand_aspect: Optional[float] = None,
) -> Tuple[bool, float]:
    """Check fail-closed HSV correlation and aspect ratio against locked PilotProfile."""
    if candidate_crop is None or profile is None or profile.hsv_hist is None:
        return (False, 0.0)
    if getattr(candidate_crop, "ndim", 0) != 3:
        return (False, 0.0)
    ch, cw = candidate_crop.shape[:2]
    if ch < 8 or cw < 8:
        return (False, 0.0)

    aspect_now = float(cand_aspect) if cand_aspect is not None else (cw / max(1.0, float(ch)))
    if profile.aspect_ratio <= 0.0:
        return (False, 0.0)
    aspect_diff = abs(aspect_now - profile.aspect_ratio) / profile.aspect_ratio
    if aspect_diff > aspect_tol:
        return (False, 0.0)

    cand_hist = extract_core_hsv_hist(candidate_crop, 0.0, 0.0, float(cw), float(ch))
    if cand_hist is None:
        return (False, 0.0)
    try:
        corr = float(cv2.compareHist(profile.hsv_hist, cand_hist, cv2.HISTCMP_CORREL))
    except Exception:
        return (False, 0.0)
    return (corr >= min_corr, corr)


def pilot_matches(
    candidate_crop: Optional[np.ndarray],
    profile: Optional[PilotProfile],
    min_corr: float = 0.45,
    aspect_tol: float = 0.35,
    cand_aspect: Optional[float] = None,
) -> bool:
    """Return True if candidate crop matches PilotProfile (fail-closed if hist missing)."""
    matched, _ = pilot_match_score(
        candidate_crop,
        profile,
        min_corr=min_corr,
        aspect_tol=aspect_tol,
        cand_aspect=cand_aspect,
    )
    return matched


def diagnose_pilot_candidates(
    detections: Sequence[Any],
    frame_w: int,
    frame_h: int,
    blur_score: float,
    frame_luma: float,
    blur_low_threshold: float = 35.0,
    max_capture_height_ratio: float = 0.65,
) -> Tuple[List[Any], List[Tuple[Any, str]]]:
    """Evaluate person detections for pilot capture, returning (valid, [(rejected, reason)]).

    Indoor mode (max_capture_height_ratio >= 0.75) relaxes edge/luma/blur thresholds and
    allows half-body/seated poses; outdoor mode (< 0.75) enforces stricter framing/lighting.
    """
    if frame_w <= 0 or frame_h <= 0:
        return ([], [])

    is_indoor = float(max_capture_height_ratio) >= 0.75
    edge_margin = 0.01 if is_indoor else 0.03
    luma_min, luma_max = (25.0, 235.0) if is_indoor else (45.0, 210.0)
    eff_blur = (float(blur_low_threshold) * 0.5) if is_indoor else float(blur_low_threshold)
    min_h = float(frame_h) * 0.15
    max_h = float(frame_h) * float(max_capture_height_ratio)
    top_min = float(frame_h) * edge_margin
    bot_max = float(frame_h) * (1.0 - edge_margin)
    light_or_blur_bad = (
        blur_score < eff_blur or frame_luma < luma_min or frame_luma > luma_max
    )

    valid: List[Any] = []
    rejected: List[Tuple[Any, str]] = []
    for d in detections:
        if int(getattr(d, "cls_id", -1)) != 0:
            continue
        y1 = float(getattr(d, "y1", 0.0))
        y2 = float(getattr(d, "y2", frame_h))
        box_h = float(getattr(d, "height", max(0.0, y2 - y1)))
        if box_h > max_h:
            rejected.append((d, "ÇOK YAKIN: Uzaklaşın"))
            continue
        if box_h < min_h:
            rejected.append((d, "ÇOK UZAK: Yaklaşın"))
            continue
        if y1 <= top_min or y2 >= bot_max:
            rejected.append((d, "KADRAJ KENARI: Ortaya geçin"))
            continue
        if light_or_blur_bad:
            rejected.append((d, "IŞIK/NETLİK DÜŞÜK"))
            continue
        valid.append(d)
    return (valid, rejected)


def filter_pilot_candidates(
    detections: Sequence[Any],
    frame_w: int,
    frame_h: int,
    blur_score: float,
    frame_luma: float,
    blur_low_threshold: float = 35.0,
    max_capture_height_ratio: float = 0.65,
) -> List[Any]:
    """Filter person detections (cls 0) under indoor/outdoor edge, size, and blur/luma rules."""
    valid, _ = diagnose_pilot_candidates(
        detections,
        frame_w,
        frame_h,
        blur_score,
        frame_luma,
        blur_low_threshold=blur_low_threshold,
        max_capture_height_ratio=max_capture_height_ratio,
    )
    return valid


def select_default_pilot_candidate(
    candidates: Sequence[Any], frame_w: int
) -> Optional[Any]:
    """Pick the pilot candidate closest to horizontal frame center (tie-break: largest area)."""
    if not candidates or frame_w <= 0:
        return None
    center_x = frame_w * 0.5
    return min(
        candidates,
        key=lambda d: (
            abs(float(getattr(d, "cx", 0.0)) - center_x),
            -float(getattr(d, "area", 0.0)),
        ),
    )


def build_pilot_profile(
    frame: np.ndarray,
    det: Any,
    frame_h: int,
    now: Optional[float] = None,
) -> Optional[PilotProfile]:
    """Build an in-memory PilotProfile from a validated person detection."""
    hist = extract_core_hsv_hist(frame, det.x1, det.y1, det.x2, det.y2)
    if hist is None or det.height <= 0.0 or frame_h <= 0:
        return None
    return PilotProfile(
        hsv_hist=hist,
        aspect_ratio=det.width / max(1.0, det.height),
        ref_height_px=float(det.height),
        ref_height_ratio=float(det.height) / float(frame_h),
        captured_ts=time.monotonic() if now is None else now,
        color_distribution=pilot_color_distribution(frame, det.x1, det.y1, det.x2, det.y2),
    )
