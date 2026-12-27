"""OpenCV-based automatic virtual joystick detector for DJI Fly HUD."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

import numpy as np


@dataclass(frozen=True)
class DetectedJoystick:
    cx: float
    cy: float
    radius_px: int
    inner_radius_px: float
    center_diff_px: float


@dataclass(frozen=True)
class JoystickDetectionResult:
    ok: bool
    left: Optional[DetectedJoystick]
    right: Optional[DetectedJoystick]
    message: str


def _is_inside_frame(
    cx_full: float, cy_full: float, outer_r: float, fw: int, fh: int
) -> bool:
    """Reject candidate rings that extend outside the frame boundaries."""
    return (
        (cx_full - outer_r) > 0.0
        and (cx_full + outer_r) < float(fw)
        and (cy_full - outer_r) > 0.0
        and (cy_full + outer_r) < float(fh)
    )


def _detect_dji_knob_fallback(
    blurred: np.ndarray,
    x_offset: int,
    y_offset: int,
    min_outer_r: int,
    max_outer_r: int,
    fw: int,
    fh: int,
) -> Optional[Tuple[float, float, float, float, float]]:
    """Fallback for low-contrast DJI Fly joysticks: find center thumb knob + 4-way arrow edges."""
    if cv2 is None:
        return None
    rh, rw = blurred.shape[:2]
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)
    min_knob = max(6, int(round(rh * 0.035)))
    max_knob = max(min_knob + 4, int(round(rh * 0.16)))

    knobs = None
    for p2 in (16, 12):
        kc = cv2.HoughCircles(
            enhanced,
            cv2.HOUGH_GRADIENT,
            dp=1.1,
            minDist=max(24, min_knob * 2),
            param1=65,
            param2=p2,
            minRadius=min_knob,
            maxRadius=max_knob,
        )
        if kc is not None and len(kc[0]) > 0:
            knobs = kc[0]
            break
    if knobs is None:
        return None

    edges = cv2.Canny(enhanced, 25, 75)
    best_score = -1.0
    best_match: Optional[Tuple[float, float, float, float, float]] = None

    yy, xx = np.ogrid[:rh, :rw]
    for kx_f, ky_f, kr_f in knobs[:12]:
        kx, ky, kr = float(kx_f), float(ky_f), float(kr_f)
        est_outer = max(float(min_outer_r), min(float(max_outer_r), kr * 2.85))
        if not _is_inside_frame(x_offset + kx, y_offset + ky, est_outer, fw, fh):
            continue
        if (kx - est_outer * 0.65) < 0 or (kx + est_outer * 0.65) > rw:
            continue
        if (ky - est_outer * 0.65) < 0 or (ky + est_outer * 0.65) > rh:
            continue

        dx = xx - kx
        dy = yy - ky
        dist2 = dx * dx + dy * dy
        r_lo2 = (kr * 1.45) ** 2
        r_hi2 = (est_outer * 1.15) ** 2
        annulus = (dist2 >= r_lo2) & (dist2 <= r_hi2)
        if not np.any(annulus):
            continue

        # DJI Fly outer ring has 4 directional icons/arrows in N/S/E/W quadrants
        q_up = int(np.count_nonzero(edges[annulus & (dy < -abs(dx))]))
        q_dn = int(np.count_nonzero(edges[annulus & (dy > abs(dx))]))
        q_lt = int(np.count_nonzero(edges[annulus & (dx < -abs(dy))]))
        q_rt = int(np.count_nonzero(edges[annulus & (dx > abs(dy))]))
        active_quads = sum(1 for q in (q_up, q_dn, q_lt, q_rt) if q >= 4)
        if active_quads < 3:
            continue

        # Center knob should have local brightness/contrast difference vs inner gap
        inner_mask = dist2 <= (kr * 0.8) ** 2
        gap_mask = (dist2 >= (kr * 1.15) ** 2) & (dist2 <= (kr * 1.75) ** 2)
        contrast_bonus = 0.0
        if np.any(inner_mask) and np.any(gap_mask):
            contrast_bonus = abs(float(np.mean(enhanced[inner_mask])) - float(np.mean(enhanced[gap_mask])))

        score = float(active_quads * 20) + min(40.0, contrast_bonus) + min(30.0, (q_up + q_dn + q_lt + q_rt) * 0.1)
        if score > best_score:
            best_score = score
            best_match = (x_offset + kx, y_offset + ky, est_outer, kr, 0.0)

    return best_match


def _detect_concentric_in_roi(
    roi_bgr: np.ndarray,
    x_offset: int,
    y_offset: int,
    min_outer_r: int,
    max_outer_r: int,
    fw: int,
    fh: int,
) -> Optional[Tuple[float, float, float, float, float]]:
    """Find best (cx, cy, outer_r, inner_r, center_diff) inside a BGR/gray ROI."""
    if cv2 is None or roi_bgr is None or roi_bgr.size == 0:
        return None
    rh, rw = roi_bgr.shape[:2]
    if rh < 32 or rw < 32 or max_outer_r <= min_outer_r:
        return None

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr.copy()
    if float(np.std(gray)) < 3.0:
        return None

    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    outer_candidates = None
    for p2 in (32, 22):
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.0,
            minDist=max(40, min_outer_r),
            param1=80,
            param2=p2,
            minRadius=min_outer_r,
            maxRadius=max_outer_r,
        )
        if circles is not None and len(circles[0]) > 0:
            outer_candidates = circles[0]
            break

    if outer_candidates is None:
        return _detect_dji_knob_fallback(
            blurred, x_offset, y_offset, min_outer_r, max_outer_r, fw, fh
        )

    best_score: Optional[float] = None
    best_match: Optional[Tuple[float, float, float, float, float]] = None

    for ox_f, oy_f, or_f in outer_candidates[:12]:
        ox, oy, orad = float(ox_f), float(oy_f), float(or_f)
        if orad < min_outer_r or orad > max_outer_r:
            continue
        if not _is_inside_frame(x_offset + ox, y_offset + oy, orad, fw, fh):
            continue
        half = int(round(orad * 0.65))
        px1 = max(0, int(round(ox)) - half)
        py1 = max(0, int(round(oy)) - half)
        px2 = min(rw, int(round(ox)) + half)
        py2 = min(rh, int(round(oy)) + half)
        if (px2 - px1) < 16 or (py2 - py1) < 16:
            continue

        patch = blurred[py1:py2, px1:px2]
        min_in = max(4, int(math.floor(orad * 0.20)))
        max_in = max(min_in + 2, int(math.ceil(orad * 0.50)))
        inner_candidates = None
        for p2_in in (16, 12):
            ic = cv2.HoughCircles(
                patch,
                cv2.HOUGH_GRADIENT,
                dp=1.1,
                minDist=max(8, min_in),
                param1=70,
                param2=p2_in,
                minRadius=min_in,
                maxRadius=max_in,
            )
            if ic is not None and len(ic[0]) > 0:
                inner_candidates = ic[0]
                break

        if inner_candidates is None:
            continue

        for ix_f, iy_f, ir_f in inner_candidates[:8]:
            ix = float(px1) + float(ix_f)
            iy = float(py1) + float(iy_f)
            irad = float(ir_f)
            diff = math.hypot(ix - ox, iy - oy)
            ratio = irad / max(1.0, orad)
            if diff <= 8.0 and 0.20 <= ratio <= 0.50:
                score = diff + abs(ratio - 0.34) * 12.0
                if best_score is None or score < best_score:
                    best_score = score
                    best_match = (
                        x_offset + ox,
                        y_offset + oy,
                        orad,
                        irad,
                        diff,
                    )

    if best_match is not None:
        return best_match

    return _detect_dji_knob_fallback(
        blurred, x_offset, y_offset, min_outer_r, max_outer_r, fw, fh
    )


def detect_virtual_joysticks(
    frame: Optional[np.ndarray],
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
) -> JoystickDetectionResult:
    """Detect concentric left/right virtual joysticks in BGR frame and scale to target resolution."""
    if cv2 is None:
        return JoystickDetectionResult(
            ok=False,
            left=None,
            right=None,
            message="OpenCV (cv2) bulunamadığı için otomatik joystick algılama çalışmıyor.",
        )
    if frame is None or getattr(frame, "ndim", 0) < 2:
        return JoystickDetectionResult(
            ok=False,
            left=None,
            right=None,
            message="Canlı video karesi henüz alınamadı.",
        )

    fh, fw = frame.shape[:2]
    if fw < 64 or fh < 64:
        return JoystickDetectionResult(
            ok=False,
            left=None,
            right=None,
            message="Video karesi çözünürlüğü otomatik algılama için çok düşük.",
        )

    tw = int(target_width) if target_width and target_width > 0 else fw
    th = int(target_height) if target_height and target_height > 0 else fh
    sx = tw / float(fw)
    sy = th / float(fh)
    scale_r = 0.5 * (sx + sy)

    # Left ROI: x 10%..44%, y 44%..89% (excludes left sidebar & bottom telemetry bar)
    # Right ROI: x 56%..90%, y 44%..89%
    lx1, lx2 = max(0, int(round(fw * 0.10))), min(fw, int(round(fw * 0.44)))
    rx1, rx2 = max(0, int(round(fw * 0.56))), min(fw, int(round(fw * 0.90)))
    y1, y2 = max(0, int(round(fh * 0.44))), min(fh, int(round(fh * 0.89)))

    roi_h = max(1, y2 - y1)
    left_w = max(1, lx2 - lx1)
    right_w = max(1, rx2 - rx1)

    min_outer_frame = max(28, int(round(fh * 0.06)))
    max_outer_left = min(int(min(left_w, roi_h) * 0.49), int(round(400.0 / max(0.1, scale_r))))
    max_outer_right = min(int(min(right_w, roi_h) * 0.49), int(round(400.0 / max(0.1, scale_r))))

    left_raw = _detect_concentric_in_roi(
        frame[y1:y2, lx1:lx2], lx1, y1, min_outer_frame, max_outer_left, fw, fh
    )
    right_raw = _detect_concentric_in_roi(
        frame[y1:y2, rx1:rx2], rx1, y1, min_outer_frame, max_outer_right, fw, fh
    )

    def _to_target(raw: Optional[Tuple[float, float, float, float, float]]) -> Optional[DetectedJoystick]:
        if raw is None:
            return None
        cx_f, cy_f, or_f, ir_f, diff_f = raw
        rad_scaled = max(10, min(400, int(round(or_f * sy))))
        return DetectedJoystick(
            cx=round(cx_f * sx, 2),
            cy=round(cy_f * sy, 2),
            radius_px=rad_scaled,
            inner_radius_px=round(ir_f * sy, 2),
            center_diff_px=round(diff_f, 2),
        )

    left_det = _to_target(left_raw)
    right_det = _to_target(right_raw)

    if left_det is None and right_det is None:
        return JoystickDetectionResult(
            ok=False,
            left=None,
            right=None,
            message=(
                "Sanal joystickler algılanamadı. DJI Fly uçuş ekranının açık olduğundan emin olun "
                "ve kamerayı koyu bir yüzeye çevirip tekrar deneyin."
            ),
        )
    if left_det is None or right_det is None:
        missing = "Sol" if left_det is None else "Sağ"
        return JoystickDetectionResult(
            ok=False,
            left=left_det,
            right=right_det,
            message=(
                f"{missing} sanal joystick algılanamadı. Arka planı koyu bir yüzeye çevirip "
                "tekrar deneyin veya halkayı elle yerleştirin."
            ),
        )

    assert left_raw is not None and right_raw is not None
    if abs(left_raw[1] - right_raw[1]) > (0.08 * float(fh)):
        return JoystickDetectionResult(
            ok=False,
            left=None,
            right=None,
            message=(
                "Sol ve sağ sanal joysticklerin dikey hizası tutarsız bulundu. "
                "Arka planı koyu bir yüzeye çevirip tekrar deneyin."
            ),
        )
    r_lo = min(left_raw[2], right_raw[2])
    r_hi = max(left_raw[2], right_raw[2])
    if r_lo <= 0.0 or (r_hi / r_lo) > 1.65:
        return JoystickDetectionResult(
            ok=False,
            left=None,
            right=None,
            message=(
                "Sol ve sağ joystick yarıçapları tutarsız bulundu. "
                "Arka planı koyu bir yüzeye çevirip tekrar deneyin."
            ),
        )

    return JoystickDetectionResult(
        ok=True,
        left=left_det,
        right=right_det,
        message="Sol ve sağ sanal joystickler otomatik olarak kalibre edildi.",
    )
