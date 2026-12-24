"""Global configuration constants and tunable parameters for neo_autonomy."""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class AppConfig:
    """Centralized configuration for flight control, vision, safety, and UI."""

    # --- scrcpy & Window Capture ---
    scrcpy_window_title: str = "DJI_NEO_FEED"
    scrcpy_max_size: int = 1280
    scrcpy_bitrate: str = "4M"
    scrcpy_max_fps: int = 60
    scrcpy_bounds_cache_sec: float = 0.5

    # --- Vision / YOLOv8n + ByteTrack & EMA Filtering ---
    yolo_model_path: str = "yolov8n.pt"
    yolo_pose_model_path: str = "yolov8n-pose.pt"
    enable_pose_model: bool = False
    yolo_tracker: str = "bytetrack.yaml"
    # COCO classes: 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck, 8=boat, 56=chair
    yolo_classes: Tuple[int, ...] = (0, 1, 2, 3, 5, 7, 8, 56)
    yolo_conf_threshold: float = 0.25
    luma_glare_threshold: float = 215.0
    luma_shadow_threshold: float = 40.0
    yolo_min_conf_gated: float = 0.16
    blur_low_threshold: float = 35.0
    target_lost_timeout_sec: float = 1.20
    hybrid_reinit_interval_sec: float = 3.0
    coasting_velocity_decay: float = 2.0
    reid_min_distance_px: float = 140.0
    inference_stale_timeout_sec: float = 0.65
    ema_alpha_pos: float = 0.25
    ema_alpha_area: float = 0.12

    # --- PD Controller & Cinematic Smoothing Defaults (Balanced / Dengeli) ---
    kp_roll: float = 1.25
    kd_roll: float = 0.28
    kp_pitch: float = 220.0
    kd_pitch: float = 48.0
    kp_yaw: float = 1.20
    kd_yaw: float = 0.28
    deadzone_x_px: float = 6.0
    deadzone_area_ratio: float = 0.15
    backward_pitch_gain_scale: float = 0.65
    expo_factor: float = 0.55
    max_stick_speed_pct_per_sec: float = 0.80
    max_stick_jerk_pct_per_sec2: float = 2.50
    framing_offset_x_ratio: float = 0.0
    framing_offset_y_ratio: float = 0.0
    orbit_auto_lead_framing: bool = False
    follow_distance_pct_default: int = 14
    joystick_max_radius_px: int = 140
    min_joystick_radius_px: int = 10
    max_joystick_radius_px_limit: int = 500
    calibration_profile_path: str = "calibration_profile.json"

    # --- Ego-Motion, Soft-Coast & Yaw-Only Search ---
    ego_comp_enabled: bool = False
    # SAHA TESTİNDE KALİBRE EDİLECEK
    ego_yaw_px_per_unit: float = 280.0
    coast_soft_taper_enabled: bool = False
    yaw_search_enabled: bool = True
    yaw_search_duration_sec: float = 1.6
    yaw_search_speed_pct: float = 0.18

    # --- Circle (Orbit) Mode Defaults ---
    orbit_speed_pct_default: float = 0.25
    orbit_min_speed_pct: float = 0.15
    orbit_max_speed_pct: float = 0.60
    circle_ramp_up_sec: float = 2.0
    circle_ramp_down_sec: float = 0.8
    circle_feedforward_yaw_gain: float = 0.22
    min_effective_stick: float = 0.15

    # --- Beginner Safe Mode ---
    safe_mode_enabled_default: bool = True
    safe_mode_speed_limit: float = 0.50
    min_speed_limit: float = 0.20
    max_speed_limit: float = 1.00

    # --- DualSense Emergency Override ---
    dualsense_poll_hz: int = 100
    dualsense_deadzone: float = 0.12
    dualsense_estop_button: int = 1
    dualsense_pilot_save_button: int = 2
    dualsense_rth_button: int = 9
    dualsense_rth_hold_sec: float = 0.80

    # --- Hybrid RTH ("Find Pilot & Hover") ---
    rth_enabled: bool = False
    rth_approach_enabled: bool = False
    pilot_max_capture_height_ratio: float = 0.65
    pilot_home_hsv_min_corr: float = 0.45
    pilot_aspect_tolerance: float = 0.35
    rth_climb_enabled: bool = False
    rth_climb_duration_sec: float = 1.20
    rth_climb_throttle_pct: float = 0.22
    rth_step_scan_yaw_pct: float = 0.25
    rth_step_scan_turn_sec: float = 0.85
    rth_step_scan_dwell_sec: float = 1.00
    rth_step_scan_steps: int = 10
    rth_scan_skip_first_sec: float = 0.25
    rth_scan_direction: int = 1
    rth_max_total_duration_sec: float = 30.0
    rth_wrist_hold_sec: float = 0.60
    phone_battery_critical_pct: int = 12
    rth_approach_speed_pct: float = 0.18
    rth_stop_height_ratio: float = 0.85
    rth_max_person_height_frame_ratio: float = 0.55
    rth_approach_lost_max_frames: int = 12

    # --- ADB & UI Watchdog ---
    adb_device_serial: Optional[str] = None
    ui_watchdog_timeout_sec: float = 0.30
    health_screen_lock_fail_limit: int = 3

    # --- HealthGuard Thresholds ---
    frame_freeze_timeout_sec: float = 0.50
    low_battery_pct: int = 15
    joystick_min_x_ratio: float = 0.50
    joystick_edge_margin_px: int = 24
    health_poll_interval_sec: float = 1.0

    # --- UI & Loop Timing ---
    target_fps: int = 30
    ui_timer_interval_ms: int = 16
    key_toggle_tracking: str = "Space"
    key_emergency_stop: str = "Escape"
    key_blackbox_bookmark: str = "G"
    key_rth_toggle: str = "R"
    inference_max_width_px: int = 640
    yolo_imgsz: int = 320
    inference_imgsz: int = 320
    use_ncnn_models: bool = True
    ncnn_threads: int = 4
    ncnn_auto_export: bool = True
    models_dir: str = "models"
    ghost_joystick_center_ratio: Tuple[float, float] = field(
        default_factory=lambda: (0.786, 0.750)
    )
    ghost_left_joystick_center_ratio: Tuple[float, float] = field(
        default_factory=lambda: (0.264, 0.750)
    )
    joystick_outer_ring_height_ratio: float = 0.185
    joystick_max_drag_height_ratio: float = 0.165

    # Forensic Black Box & DualSense Bookmark
    blackbox_enabled: bool = True
    blackbox_logs_dir: str = "logs"
    blackbox_max_queue_size: int = 90
    blackbox_flush_interval_sec: float = 2.0
    blackbox_ring_pre_sec: float = 10.0
    blackbox_ring_post_sec: float = 2.0
    blackbox_frame_width: int = 480
    blackbox_frame_height: int = 270
    blackbox_jpeg_quality: int = 75
    dualsense_triangle_button: int = 3
    dualsense_bookmark_debounce_sec: float = 0.5
