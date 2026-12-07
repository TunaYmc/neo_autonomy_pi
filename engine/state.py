"""Immutable state snapshot schema and Turkish UI step/profile constants."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from core.health_guard import Alert
from core.pd_controller import PDOutput
from core.vision_tracker import TrackResult

SCHEMA_VERSION: int = 1

STEP_TEXT: Dict[int, str] = {
    1: "Nothing Phone 3'ü bağlayın (DualSense opsiyonel).",
    2: "Video üzerinde çubuk merkezine tıklayın ve tekerlekle çapı eşleyin.",
    3: "Dronu 3-4 m kaldırın ve ekrandaki aracın üzerine tıklayın.",
    4: "Takibi başlatmak için SPACE, devralmak için çubuğa dokunun.",
}

PROFILE_DESC: Dict[str, str] = {
    "CINEMATIC": "Akıcı, sarsıntısız ve yumuşak kamera takibi.",
    "BALANCED": "Günlük takip ve sabit hızlı araçlar için dengeli tepki.",
    "DYNAMIC": "Keskin viraj ve ani manevralar için hızlı tepki.",
}


def build_state_snapshot(
    *,
    seq: int,
    ts: float,
    step: int,
    flight_mode: str,
    flight_profile: str,
    tracking_active: bool,
    yaw_search_active: bool,
    estop_latched: bool,
    follow_distance: int,
    max_speed: int,
    safe_mode: bool,
    orbit_direction: int,
    orbit_speed_pct: float,
    orbit_min_pct: float,
    orbit_max_pct: float,
    calibrating_side: Optional[str],
    right_center: Optional[Tuple[float, float]],
    left_center: Optional[Tuple[float, float]],
    right_radius_px: int,
    left_radius_px: int,
    ghost_right: Tuple[float, float],
    ghost_left: Tuple[float, float],
    min_radius_px: int,
    max_radius_px: int,
    frame_w: int,
    frame_h: int,
    frame_seq: int,
    frame_age_ms: float,
    demo_mode: bool,
    phone_ok: bool,
    ds_ok: bool,
    landscape_ok: bool,
    compute_device: str,
    dual_touch: bool,
    alert: Alert,
    critical_overlay: str,
    models_ready: bool,
    model_load_error: Optional[str],
    fps: float,
    inference_ms: float,
    dropped_frames: int,
    track_res: Optional[TrackResult],
    coasting_point: Optional[Tuple[float, float]],
    pd_out: Optional[PDOutput],
    adb_right_xy: Optional[Tuple[int, int]],
    adb_left_xy: Optional[Tuple[int, int]],
    ds_lx: float,
    ds_ly: float,
    ds_rx: float,
    ds_ry: float,
    ds_active: bool,
    manual_active: bool,
    adb_packet_sent: bool,
    adb_write_ms: float,
    blackbox_active: bool,
    blackbox_bookmark_count: int,
    controller_connected: bool,
    controller_active: bool,
    key_toggle_tracking: str,
    key_emergency_stop: str,
    key_blackbox_bookmark: str,
    key_rth_toggle: str = "R",
    rth_enabled: bool = False,
    rth_active: bool = False,
    rth_ready: bool = False,
    rth_state: str = "IDLE",
    rth_scan_step: int = 0,
    rth_total_steps: int = 10,
    rth_stop_reason: str = "",
    rth_matched_corr: float = 0.0,
    rth_matched_track_id: Optional[int] = None,
    pilot_capture_mode: bool = False,
    pilot_locked: bool = False,
    pilot_colors: Tuple[Tuple[str, float], ...] = (),
    pilot_candidate_bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, Any]:
    """Build a JSON-serializable state snapshot dict."""
    detections: List[Dict[str, Any]] = []
    locked_target_id: Optional[int] = None
    track_state = "STANDBY"
    blur_score = 0.0
    if track_res is not None:
        track_state = str(track_res.track_state)
        blur_score = float(track_res.blur_score)
        if track_res.locked_target is not None:
            locked_target_id = int(track_res.locked_target.track_id)
        for det in track_res.detections:
            detections.append(
                {
                    "track_id": int(det.track_id),
                    "cls_id": int(det.cls_id),
                    "label": str(det.label),
                    "conf": round(float(det.conf), 3),
                    "bbox": [int(det.x1), int(det.y1), int(det.x2), int(det.y2)],
                }
            )

    pd_dict: Dict[str, Any] = {
        "right_xy": list(adb_right_xy) if adb_right_xy is not None else None,
        "left_xy": list(adb_left_xy) if adb_left_xy is not None else None,
        "err_x": round(float(pd_out.err_x), 4) if pd_out is not None else 0.0,
        "saturated_axes": list(pd_out.saturated_axes) if pd_out is not None else [],
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "seq": int(seq),
        "ts": float(ts),
        "step": int(step),
        "step_text": STEP_TEXT.get(step, ""),
        "flight_mode": str(flight_mode),
        "flight_profile": str(flight_profile),
        "flight_profile_desc": PROFILE_DESC.get(flight_profile, ""),
        "tracking_active": bool(tracking_active),
        "yaw_search_active": bool(yaw_search_active),
        "estop_latched": bool(estop_latched),
        "follow_distance": int(follow_distance),
        "max_speed": int(max_speed),
        "safe_mode": bool(safe_mode),
        "orbit": {
            "direction": int(orbit_direction),
            "speed_pct": round(float(orbit_speed_pct), 3),
            "min_pct": float(orbit_min_pct),
            "max_pct": float(orbit_max_pct),
        },
        "calibrating_side": calibrating_side,
        "joystick": {
            "right": {
                "center": list(right_center) if right_center is not None else None,
                "radius_px": int(right_radius_px),
                "calibrated": right_center is not None,
            },
            "left": {
                "center": list(left_center) if left_center is not None else None,
                "radius_px": int(left_radius_px),
                "calibrated": left_center is not None,
                "enabled": bool(demo_mode or dual_touch),
            },
            "ghost_right": [round(float(ghost_right[0]), 2), round(float(ghost_right[1]), 2)],
            "ghost_left": [round(float(ghost_left[0]), 2), round(float(ghost_left[1]), 2)],
            "min_radius_px": int(min_radius_px),
            "max_radius_px": int(max_radius_px),
        },
        "frame_w": int(frame_w),
        "frame_h": int(frame_h),
        "frame_seq": int(frame_seq),
        "frame_age_ms": round(float(frame_age_ms), 1),
        "demo_mode": bool(demo_mode),
        "status": {
            "phone_ok": bool(phone_ok),
            "ds_ok": bool(ds_ok),
            "landscape_ok": bool(landscape_ok),
            "compute_device": str(compute_device),
            "dual_touch": bool(dual_touch),
        },
        "alert": {
            "severity": str(alert.severity),
            "title": str(alert.title),
            "instruction": str(alert.instruction),
        },
        "critical_overlay": str(critical_overlay),
        "models_ready": bool(models_ready),
        "model_load_error": model_load_error,
        "fps": round(float(fps), 1),
        "inference_ms": round(float(inference_ms), 1),
        "dropped_frames": int(dropped_frames),
        "track_state": track_state,
        "detections": detections,
        "locked_target_id": locked_target_id,
        "coasting_point": list(coasting_point) if coasting_point is not None else None,
        "blur_score": round(blur_score, 1),
        "pd": pd_dict,
        "dualsense": {
            "lx": round(float(ds_lx), 3),
            "ly": round(float(ds_ly), 3),
            "rx": round(float(ds_rx), 3),
            "ry": round(float(ds_ry), 3),
            "active": bool(ds_active),
            "connected": bool(ds_ok),
        },
        "manual_active": bool(manual_active),
        "adb": {
            "packet_sent": bool(adb_packet_sent),
            "write_ms": round(float(adb_write_ms), 2),
        },
        "blackbox": {
            "active": bool(blackbox_active),
            "bookmark_count": int(blackbox_bookmark_count),
        },
        "link": {
            "controller_connected": bool(controller_connected),
            "controller_active": bool(controller_active),
        },
        "keys": {
            "toggle_tracking": str(key_toggle_tracking),
            "emergency_stop": str(key_emergency_stop),
            "blackbox_bookmark": str(key_blackbox_bookmark),
            "rth_toggle": str(key_rth_toggle),
        },
        "rth": {
            "enabled": bool(rth_enabled),
            "active": bool(rth_active),
            "ready": bool(rth_ready),
            "state": str(rth_state),
            "scan_step": int(rth_scan_step),
            "total_steps": int(rth_total_steps),
            "stop_reason": str(rth_stop_reason),
            "matched_corr": round(float(rth_matched_corr), 3),
            "matched_track_id": rth_matched_track_id,
            "pilot_capture_mode": bool(pilot_capture_mode),
            "pilot_locked": bool(pilot_locked),
            "pilot_colors": [[str(c), round(float(w), 3)] for c, w in pilot_colors],
            "pilot_candidate_bbox": list(pilot_candidate_bbox) if pilot_candidate_bbox is not None else None,
        },
    }
