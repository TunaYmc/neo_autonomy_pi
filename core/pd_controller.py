"""Cinematic PD controller with Cubic Expo, Slew-Rate Limiter, and Circle Soft Ramp."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from config import AppConfig


@dataclass(frozen=True)
class PDOutput:
    """Computed virtual joystick coordinates and diagnostic control offsets."""

    touch_x: int
    touch_y: int
    roll_offset: float
    pitch_offset: float
    err_x: float
    norm_area_err: float
    err_y: float = 0.0
    left_touch_x: Optional[int] = None
    left_touch_y: Optional[int] = None
    yaw_offset: float = 0.0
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
    saturated_axes: str = ""


class PDController:
    """Smooth human-like closed-loop controller for FOLLOW and CIRCLE modes."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()

        self.mode: str = "FOLLOW"  # "FOLLOW" or "CIRCLE"
        self.orbit_direction: int = 1  # +1 = Clockwise, -1 = Counter-Clockwise
        self.orbit_speed_pct: float = self.config.orbit_speed_pct_default

        self.kp_roll: float = self.config.kp_roll
        self.kd_roll: float = self.config.kd_roll
        self.kp_pitch: float = self.config.kp_pitch
        self.kd_pitch: float = self.config.kd_pitch
        self.kp_yaw: float = self.config.kp_yaw
        self.kd_yaw: float = self.config.kd_yaw

        self.deadzone_x_px: float = self.config.deadzone_x_px
        self.deadzone_area_ratio: float = self.config.deadzone_area_ratio
        self.backward_pitch_gain_scale: float = self.config.backward_pitch_gain_scale
        self.expo_factor: float = self.config.expo_factor
        self.min_effective_stick: float = float(
            getattr(self.config, "min_effective_stick", 0.0)
        )
        self.max_stick_speed_pct_per_sec: float = self.config.max_stick_speed_pct_per_sec
        self.max_stick_jerk_pct_per_sec2: float = self.config.max_stick_jerk_pct_per_sec2
        self._jerk_profile_scale: float = 1.0
        self.max_radius: int = self.config.joystick_max_radius_px
        self.left_max_radius: int = self.config.joystick_max_radius_px
        self.right_max_radius: int = self.config.joystick_max_radius_px

        default_limit = (
            self.config.safe_mode_speed_limit
            if self.config.safe_mode_enabled_default
            else self.config.max_speed_limit
        )
        self.speed_limit_pct: float = default_limit

        self._prev_err_x: Optional[float] = None
        self._prev_err_y: Optional[float] = None
        self._prev_norm_area_err: Optional[float] = None

        # Slew-rate / jerk limiter & derivative low-pass filter state
        self._prev_roll_offset: float = 0.0
        self._prev_pitch_offset: float = 0.0
        self._prev_yaw_offset: float = 0.0
        self._prev_throttle_offset: float = 0.0
        self._vel_roll: float = 0.0
        self._vel_pitch: float = 0.0
        self._vel_yaw: float = 0.0
        self._vel_throttle: float = 0.0
        self._filt_d_err_x: float = 0.0
        self._filt_d_err_y: float = 0.0
        self._filt_d_area_err: float = 0.0

        # Reacquire soft-ramp (0.45s) and framing lead offset
        self._reacquire_ramp_elapsed_sec: float = 0.0
        self._reacquire_ramp_duration_sec: float = 0.0
        self._lead_offset_x: float = float(self.config.framing_offset_x_ratio)
        self._last_target_roll: float = 0.0
        self._last_target_pitch: float = 0.0
        self._last_target_yaw: float = 0.0
        self._last_throttle_pd: float = 0.0
        self._last_pd_out: Optional[PDOutput] = None

        # Circle soft-ramp state (2.0s ramp-up, 0.8s ramp-down)
        self._circle_elapsed_sec: float = 0.0
        self._ramping_down: bool = False
        self._ramp_down_elapsed_sec: float = 0.0

    def reset(self) -> None:
        """Reset derivative, slew-rate, jerk, and soft-ramp state."""
        self._prev_err_x = None
        self._prev_err_y = None
        self._prev_norm_area_err = None
        self._prev_roll_offset = 0.0
        self._prev_pitch_offset = 0.0
        self._prev_yaw_offset = 0.0
        self._prev_throttle_offset = 0.0
        self._vel_roll = 0.0
        self._vel_pitch = 0.0
        self._vel_yaw = 0.0
        self._vel_throttle = 0.0
        self._filt_d_err_x = 0.0
        self._filt_d_err_y = 0.0
        self._filt_d_area_err = 0.0
        self._reacquire_ramp_elapsed_sec = 0.0
        self._reacquire_ramp_duration_sec = 0.0
        self._lead_offset_x = float(self.config.framing_offset_x_ratio)
        self._last_target_roll = 0.0
        self._last_target_pitch = 0.0
        self._last_target_yaw = 0.0
        self._last_throttle_pd = 0.0
        self._last_pd_out = None
        self._circle_elapsed_sec = 0.0
        self._ramping_down = False
        self._ramp_down_elapsed_sec = 0.0

    def sync_slew_to_zero(self) -> None:
        """Align slew/derivative state to center (0) when entering coasting."""
        self._prev_err_x = None
        self._prev_err_y = None
        self._prev_norm_area_err = None
        self._prev_roll_offset = 0.0
        self._prev_pitch_offset = 0.0
        self._prev_yaw_offset = 0.0
        self._prev_throttle_offset = 0.0
        self._vel_roll = 0.0
        self._vel_pitch = 0.0
        self._vel_yaw = 0.0
        self._vel_throttle = 0.0
        self._filt_d_err_x = 0.0
        self._filt_d_err_y = 0.0
        self._filt_d_area_err = 0.0
        self._last_target_roll = 0.0
        self._last_target_pitch = 0.0
        self._last_target_yaw = 0.0
        self._last_throttle_pd = 0.0

    def begin_reacquire_ramp(self, duration_sec: float = 0.45) -> None:
        """Start a smooth 0.45s ramp after reacquiring target from coast."""
        self._reacquire_ramp_elapsed_sec = 0.0
        self._reacquire_ramp_duration_sec = max(0.05, float(duration_sec))

    def set_jerk_scale(self, scale: float) -> None:
        self._jerk_profile_scale = max(0.2, min(3.0, float(scale)))

    def set_mode(self, mode: str) -> None:
        if mode in ("FOLLOW", "CIRCLE"):
            self.mode = mode
            self.reset()

    def set_orbit_direction(self, direction: int) -> None:
        self.orbit_direction = 1 if direction >= 0 else -1

    def set_orbit_speed(self, pct: float) -> None:
        self.orbit_speed_pct = max(
            self.config.orbit_min_speed_pct,
            min(self.config.orbit_max_speed_pct, float(pct)),
        )

    def set_speed_limit(self, pct: float) -> None:
        self.speed_limit_pct = max(
            self.config.min_speed_limit,
            min(self.config.max_speed_limit, float(pct)),
        )

    def set_expo_factor(self, expo: float) -> None:
        self.expo_factor = max(0.0, min(0.95, float(expo)))

    def set_min_effective_stick(self, pct: float) -> None:
        """Set DJI Fly inner virtual-stick deadzone compensation floor (0.0..0.45)."""
        self.min_effective_stick = max(0.0, min(0.45, float(pct)))

    def _compensate_deadzone(
        self, offset: float, max_radius: float, max_offset: float
    ) -> float:
        """Apply input noise deadband (0.035) then smooth deadzone compensation."""
        if (
            self.min_effective_stick <= 1e-6
            or abs(offset) <= 1e-3
            or max_radius <= 0.0
            or max_offset <= 0.0
        ):
            return offset
        norm_cmd = abs(offset) / max_radius
        noise_band = 0.035
        if norm_cmd < noise_band:
            return 0.0
        max_norm = min(1.0, max_offset / max_radius)
        if max_norm <= noise_band:
            return 0.0
        t = min(1.0, (norm_cmd - noise_band) / (max_norm - noise_band))
        min_eff = min(0.45, self.min_effective_stick)
        u = min(1.0, t / 0.25)
        smooth_u = 1.0 - ((1.0 - u) ** 2)
        eff_norm = (min_eff * smooth_u) + (max(0.0, max_norm - min_eff) * t)
        eff_norm = min(max_norm, eff_norm)
        return math.copysign(eff_norm * max_radius, offset)

    def set_slew_rate(self, pct_per_sec: float) -> None:
        self.max_stick_speed_pct_per_sec = max(0.10, min(3.0, float(pct_per_sec)))

    def set_joystick_radii(self, left_radius: int, right_radius: int) -> None:
        """Update calibrated pixel radii (10..500 px) for left and right sticks."""
        lo = self.config.min_joystick_radius_px
        hi = self.config.max_joystick_radius_px_limit
        self.left_max_radius = max(lo, min(hi, int(left_radius)))
        self.right_max_radius = max(lo, min(hi, int(right_radius)))
        self.max_radius = self.right_max_radius

    def begin_circle_soft_stop(self) -> None:
        """Trigger 0.8s smooth deceleration to center in Circle mode."""
        if self.mode == "CIRCLE":
            self._ramping_down = True
            self._ramp_down_elapsed_sec = 0.0

    @staticmethod
    def _clamp(value: float, limit: float) -> float:
        return max(-limit, min(limit, value))

    @staticmethod
    def _clamp_circle(x: float, y: float, max_lim: float) -> Tuple[float, float]:
        if max_lim <= 0.0:
            return (0.0, 0.0)
        mag = math.hypot(x, y)
        if mag > max_lim:
            scale = max_lim / mag
            return (x * scale, y * scale)
        return (x, y)

    @staticmethod
    def _deriv_lpf_alpha(dt: float) -> float:
        return 1.0 - math.exp(-max(1e-3, float(dt)) / 0.077)

    def _apply_expo(
        self,
        raw_offset: float,
        max_offset: float,
        expo_override: Optional[float] = None,
    ) -> float:
        """Apply cubic cinematic expo curve on normalized [-1, 1] stick output."""
        if max_offset <= 0.0:
            return 0.0
        norm = max(-1.0, min(1.0, raw_offset / max_offset))
        e = self.expo_factor if expo_override is None else max(0.0, min(0.95, float(expo_override)))
        expo_norm = ((1.0 - e) * norm) + (e * (norm ** 3))
        return expo_norm * max_offset

    def _apply_slew_limit(
        self,
        target: float,
        prev: float,
        dt: float,
        radius: Optional[int] = None,
        axis: Optional[str] = None,
    ) -> float:
        """Asymmetric slew-rate + jerk limiter (S-curve): smooth accel, 3.5x faster braking."""
        eff_radius = self.right_max_radius if radius is None else radius
        max_speed = eff_radius * self.max_stick_speed_pct_per_sec
        is_braking_or_reversing = (abs(target) < abs(prev)) or ((target * prev) < 0.0)
        if is_braking_or_reversing:
            max_speed *= 6.0

        if axis is None:
            max_delta = max_speed * dt
            delta = target - prev
            if abs(delta) <= max_delta:
                return target
            return prev + math.copysign(max_delta, delta)

        vel_attr = f"_vel_{axis}"
        prev_vel = getattr(self, vel_attr, 0.0)
        desired_vel = max(-max_speed, min(max_speed, (target - prev) / max(1e-4, dt)))
        # Eliminate S-curve coasting lag when reversing or returning toward neutral
        if is_braking_or_reversing and (prev_vel * desired_vel) < 0.0:
            prev_vel = 0.0
        max_dv = (
            eff_radius
            * self.max_stick_jerk_pct_per_sec2
            * self._jerk_profile_scale
            * dt
        )
        if is_braking_or_reversing:
            max_dv *= 25.0
        dv = desired_vel - prev_vel
        if abs(dv) <= max_dv:
            new_vel = desired_vel
        else:
            new_vel = prev_vel + math.copysign(max_dv, dv)
        new_val = prev + (new_vel * dt)
        # Never overshoot target
        lo, hi = (prev, target) if prev <= target else (target, prev)
        clamped = max(lo, min(hi, new_val))
        setattr(self, vel_attr, (clamped - prev) / max(1e-4, dt))
        return clamped

    def _circle_ramp_factor(self, dt: float) -> float:
        """Compute smooth sinusoidal ramp factor (2.0s up, 0.8s down)."""
        if self._ramping_down:
            self._ramp_down_elapsed_sec += dt
            dur = max(0.05, self.config.circle_ramp_down_sec)
            p = min(1.0, self._ramp_down_elapsed_sec / dur)
            return 0.5 * (1.0 + math.cos(math.pi * p))

        self._circle_elapsed_sec += dt
        dur = max(0.05, self.config.circle_ramp_up_sec)
        p = min(1.0, self._circle_elapsed_sec / dur)
        return 0.5 * (1.0 - math.cos(math.pi * p))

    @staticmethod
    def _soft_deadzone(value: float, deadzone: float) -> float:
        """Continuous deadzone without step-jump discontinuity at the threshold."""
        if abs(value) <= deadzone:
            return 0.0
        return math.copysign(abs(value) - deadzone, value)

    def compute(
        self,
        target_cx: float,
        current_area: float,
        target_area: float,
        frame_width: int,
        joy_cx: float,
        joy_cy: float,
        dt: float,
        left_joy_cx: Optional[float] = None,
        left_joy_cy: Optional[float] = None,
        user_lx: float = 0.0,
        user_ly: float = 0.0,
        current_height: Optional[float] = None,
        target_height: Optional[float] = None,
        speed_scale: float = 1.0,
        target_cy: Optional[float] = None,
        frame_height: Optional[int] = None,
    ) -> PDOutput:
        """Compute coordinated AI Roll+Yaw, Pitch, and cooperative Left-Stick Trim/Throttle."""
        inputs_finite = all(
            math.isfinite(float(v))
            for v in (target_cx, current_area, target_area, dt, joy_cx, joy_cy)
        )
        if current_height is not None:
            inputs_finite = inputs_finite and math.isfinite(float(current_height))
        if target_height is not None:
            inputs_finite = inputs_finite and math.isfinite(float(target_height))
        if target_cy is not None:
            inputs_finite = inputs_finite and math.isfinite(float(target_cy))
        if not inputs_finite:
            self.reset()
            cx_safe = int(round(joy_cx)) if math.isfinite(float(joy_cx)) else 0
            cy_safe = int(round(joy_cy)) if math.isfinite(float(joy_cy)) else 0
            return PDOutput(
                touch_x=cx_safe,
                touch_y=cy_safe,
                roll_offset=0.0,
                pitch_offset=0.0,
                err_x=0.0,
                norm_area_err=0.0,
                left_touch_x=int(round(left_joy_cx)) if left_joy_cx is not None else None,
                left_touch_y=int(round(left_joy_cy)) if left_joy_cy is not None else None,
                yaw_offset=0.0,
            )

        safe_dt = max(1e-3, min(0.20, float(dt)))
        eff_scale = max(0.0, min(1.0, float(speed_scale)))
        if self._reacquire_ramp_duration_sec > 0.0:
            self._reacquire_ramp_elapsed_sec += safe_dt
            p = min(1.0, self._reacquire_ramp_elapsed_sec / self._reacquire_ramp_duration_sec)
            ramp_gain = 0.5 * (1.0 - math.cos(math.pi * p))
            eff_scale *= ramp_gain
            if p >= 1.0:
                self._reacquire_ramp_duration_sec = 0.0

        right_max_offset = self.right_max_radius * self.speed_limit_pct * eff_scale
        left_max_offset = self.left_max_radius * self.speed_limit_pct * eff_scale

        # --- Framing offset / Rule-of-thirds lead ---
        desired_lead_x = float(self.config.framing_offset_x_ratio)
        if self.mode == "CIRCLE" and self.config.orbit_auto_lead_framing:
            desired_lead_x = -0.16 * float(self.orbit_direction)
        self._lead_offset_x = (0.12 * desired_lead_x) + (0.88 * self._lead_offset_x)

        # --- Horizontal Error (normalized [-1.0, 1.0] relative to half frame width) ---
        d_alpha = self._deriv_lpf_alpha(safe_dt)
        half_w = max(1.0, float(frame_width) * 0.5)
        ref_cx = half_w * (1.0 + self._lead_offset_x)
        raw_err_x_norm = max(-1.0, min(1.0, (target_cx - ref_cx) / half_w))
        deadzone_x_norm = self.deadzone_x_px / half_w
        err_x = self._soft_deadzone(raw_err_x_norm, deadzone_x_norm)
        raw_d_err_x = 0.0 if self._prev_err_x is None else (err_x - self._prev_err_x) / safe_dt
        self._filt_d_err_x = (d_alpha * raw_d_err_x) + ((1.0 - d_alpha) * self._filt_d_err_x)
        d_err_x = self._filt_d_err_x
        self._prev_err_x = err_x

        # --- Vertical Error (normalized [-1.0, 1.0] relative to half frame height) ---
        err_y = 0.0
        d_err_y = 0.0
        if target_cy is not None and frame_height is not None and frame_height > 0:
            half_h = max(1.0, float(frame_height) * 0.5)
            ref_cy = half_h * (1.0 + float(self.config.framing_offset_y_ratio))
            raw_err_y_norm = max(-1.0, min(1.0, (target_cy - ref_cy) / half_h))
            deadzone_y_norm = self.deadzone_x_px / half_h
            err_y = self._soft_deadzone(raw_err_y_norm, deadzone_y_norm)
            raw_d_err_y = 0.0 if self._prev_err_y is None else (err_y - self._prev_err_y) / safe_dt
            self._filt_d_err_y = (d_alpha * raw_d_err_y) + ((1.0 - d_alpha) * self._filt_d_err_y)
            d_err_y = self._filt_d_err_y
            self._prev_err_y = err_y
        else:
            self._prev_err_y = None
            self._filt_d_err_y = 0.0

        throttle_raw = 0.0
        throttle_lim = 0.30 * left_max_offset
        if left_joy_cy is not None and err_y != 0.0 and throttle_lim > 0.0:
            throttle_raw = self._clamp(
                ((0.35 * err_y) + (0.08 * d_err_y)) * left_max_offset,
                throttle_lim,
            )
        throttle_expo = (
            self._apply_expo(throttle_raw, throttle_lim, expo_override=min(0.25, self.expo_factor))
            if throttle_lim > 0.0
            else 0.0
        )
        self._last_throttle_pd = throttle_expo
        throttle_pd = self._apply_slew_limit(
            throttle_expo, self._prev_throttle_offset, safe_dt, self.left_max_radius, axis="throttle"
        )
        self._prev_throttle_offset = throttle_pd

        # --- Distance Error: CIRCLE uses 100% height; FOLLOW uses 75% height + 25% area ---
        raw_area_err = (
            (target_area - current_area) / target_area if target_area > 0.0 else 0.0
        )
        if (
            current_height is not None
            and target_height is not None
            and target_height > 0.0
        ):
            raw_height_err = (target_height - current_height) / target_height
            if self.mode == "CIRCLE":
                raw_dist_err = raw_height_err
            else:
                raw_dist_err = (0.75 * raw_height_err) + (0.25 * raw_area_err)
        else:
            raw_dist_err = 0.0 if self.mode == "CIRCLE" else raw_area_err

        eff_dist_dz = (
            max(self.deadzone_area_ratio, 0.08)
            if (self.mode == "CIRCLE" and self.min_effective_stick > 1e-6)
            else self.deadzone_area_ratio
        )
        norm_area_err = self._soft_deadzone(raw_dist_err, eff_dist_dz)
        raw_d_area = (
            0.0
            if self._prev_norm_area_err is None
            else (norm_area_err - self._prev_norm_area_err) / safe_dt
        )
        self._filt_d_area_err = (d_alpha * raw_d_area) + ((1.0 - d_alpha) * self._filt_d_area_err)
        d_norm_area_err = self._filt_d_area_err
        self._prev_norm_area_err = norm_area_err

        yaw_activity_ratio = 0.0
        p_roll = 0.0
        d_roll = 0.0
        p_yaw = 0.0
        d_yaw = 0.0
        pre_expo_roll = 0.0
        pre_expo_yaw = 0.0
        yaw_ai = 0.0
        if self.mode == "CIRCLE" and left_joy_cx is not None and left_joy_cy is not None:
            ramp = self._circle_ramp_factor(safe_dt)
            roll_target = (
                self.orbit_direction * (self.right_max_radius * self.orbit_speed_pct) * ramp
            )
            pre_expo_roll = roll_target
            roll_clamped = self._clamp(roll_target, right_max_offset)
            self._last_target_roll = roll_clamped
            roll_offset = self._apply_slew_limit(
                roll_clamped, self._prev_roll_offset, safe_dt, self.right_max_radius, axis="roll"
            )
            self._prev_roll_offset = roll_offset

            # Feedforward Yaw proportional to omega = v / r, attenuated when |err_x| > 0.08
            # so PD centering feedback retains priority and pulls target back to (0.50, 0.50).
            omega_scale = 1.0
            if target_height is not None and target_height > 0.0 and frame_width > 0:
                ref_h = max(40.0, float(frame_width) * 0.18)
                omega_scale = max(0.65, min(1.50, float(target_height) / ref_h))
                if self.min_effective_stick > 1e-6:
                    omega_scale = min(1.15, omega_scale)
            ff_atten = max(0.0, 1.0 - max(0.0, abs(err_x) - 0.08) / 0.22)
            yaw_ff = (
                -self.config.circle_feedforward_yaw_gain
                * omega_scale
                * ff_atten
                * (roll_clamped / max(1.0, float(self.right_max_radius)))
                * float(self.left_max_radius)
            )
            if self.min_effective_stick > 1e-6:
                ff_cap = min(0.08, 0.55 * self.orbit_speed_pct) * float(self.left_max_radius)
                yaw_ff = self._clamp(yaw_ff, ff_cap)
            p_yaw = self.kp_yaw * err_x * left_max_offset
            d_yaw = self.kd_yaw * d_err_x * left_max_offset
            pre_expo_yaw = yaw_ff + p_yaw + d_yaw
            yaw_pd = self._apply_expo(p_yaw + d_yaw, left_max_offset)
            yaw_target = self._clamp(yaw_ff + yaw_pd, left_max_offset)
            self._last_target_yaw = yaw_target
            yaw_ai = self._apply_slew_limit(
                yaw_target, self._prev_yaw_offset, safe_dt, self.left_max_radius, axis="yaw"
            )
            self._prev_yaw_offset = yaw_ai
            yaw_activity_ratio = min(1.0, abs(yaw_ai) / max(1.0, left_max_offset))

            # Cooperative user Left-Stick Yaw trim + gentle vertical center trim
            has_user_left = abs(user_lx) > 1e-3 or abs(user_ly) > 1e-3
            left_lim_eff = float(self.left_max_radius) if has_user_left else left_max_offset
            yaw_offset = self._clamp(
                yaw_ai + (user_lx * self.left_max_radius), left_lim_eff
            )
            throttle_offset = self._clamp(
                throttle_pd + (user_ly * self.left_max_radius), left_lim_eff
            )
            eff_yaw = self._compensate_deadzone(
                yaw_offset, float(self.left_max_radius), left_lim_eff
            )
            eff_thr = self._compensate_deadzone(
                throttle_offset, float(self.left_max_radius), left_lim_eff
            )
            eff_yaw, eff_thr = self._clamp_circle(eff_yaw, eff_thr, left_lim_eff)
            left_touch_x = int(round(left_joy_cx + eff_yaw))
            left_touch_y = int(round(left_joy_cy + eff_thr))
        else:
            p_roll = self.kp_roll * err_x * right_max_offset
            d_roll = self.kd_roll * d_err_x * right_max_offset
            roll_raw = p_roll + d_roll
            pre_expo_roll = roll_raw
            roll_expo = self._apply_expo(roll_raw, right_max_offset)
            self._last_target_roll = roll_expo
            roll_offset = self._apply_slew_limit(
                roll_expo, self._prev_roll_offset, safe_dt, self.right_max_radius, axis="roll"
            )
            self._prev_roll_offset = roll_offset

            if left_joy_cx is not None and left_joy_cy is not None:
                p_yaw = self.kp_yaw * err_x * left_max_offset
                d_yaw = self.kd_yaw * d_err_x * left_max_offset
                yaw_raw = p_yaw + d_yaw
                pre_expo_yaw = yaw_raw
                yaw_expo = self._apply_expo(yaw_raw, left_max_offset)
                self._last_target_yaw = yaw_expo
                yaw_ai = self._apply_slew_limit(
                    yaw_expo, self._prev_yaw_offset, safe_dt, self.left_max_radius, axis="yaw"
                )
                self._prev_yaw_offset = yaw_ai
                yaw_activity_ratio = min(1.0, abs(yaw_ai) / max(1.0, left_max_offset))

                has_user_left = abs(user_lx) > 1e-3 or abs(user_ly) > 1e-3
                left_lim_eff = float(self.left_max_radius) if has_user_left else left_max_offset
                yaw_offset = self._clamp(
                    yaw_ai + (user_lx * self.left_max_radius),
                    left_lim_eff,
                )
                throttle_offset = self._clamp(
                    throttle_pd + (user_ly * self.left_max_radius), left_lim_eff
                )
                eff_yaw = self._compensate_deadzone(
                    yaw_offset,
                    float(self.left_max_radius),
                    left_lim_eff,
                )
                eff_thr = self._compensate_deadzone(
                    throttle_offset, float(self.left_max_radius), left_lim_eff
                )
                eff_yaw, eff_thr = self._clamp_circle(eff_yaw, eff_thr, left_lim_eff)
                left_touch_x = int(round(left_joy_cx + eff_yaw))
                left_touch_y = int(round(left_joy_cy + eff_thr))
            else:
                yaw_offset = 0.0
                self._prev_yaw_offset = 0.0
                left_touch_x = None
                left_touch_y = None

        # Yaw-Pitch decoupling: suppress pitch surge while actively yawing
        pitch_decouple = 1.0 - (0.65 * yaw_activity_ratio)
        pitch_radius_scale = float(self.right_max_radius) / 140.0
        kp_pitch_eff = (
            self.kp_pitch * self.backward_pitch_gain_scale
            if norm_area_err < 0.0
            else self.kp_pitch
        ) * pitch_radius_scale
        p_pitch = kp_pitch_eff * norm_area_err * pitch_decouple
        d_pitch = self.kd_pitch * pitch_radius_scale * d_norm_area_err * pitch_decouple
        pitch_raw = p_pitch + d_pitch
        pitch_expo = self._apply_expo(pitch_raw, right_max_offset)
        self._last_target_pitch = pitch_expo
        pitch_offset = self._apply_slew_limit(
            pitch_expo, self._prev_pitch_offset, safe_dt, self.right_max_radius, axis="pitch"
        )
        self._prev_pitch_offset = pitch_offset

        sat_axes: list[str] = []
        if right_max_offset > 0.0 and abs(roll_offset) >= (right_max_offset * 0.98):
            sat_axes.append("ROLL")
        if right_max_offset > 0.0 and abs(pitch_offset) >= (right_max_offset * 0.98):
            sat_axes.append("PITCH")
        if left_max_offset > 0.0 and abs(yaw_ai) >= (left_max_offset * 0.98):
            sat_axes.append("YAW")

        eff_roll = self._compensate_deadzone(
            roll_offset, float(self.right_max_radius), right_max_offset
        )
        eff_pitch = self._compensate_deadzone(
            pitch_offset, float(self.right_max_radius), right_max_offset
        )
        eff_roll, eff_pitch = self._clamp_circle(eff_roll, eff_pitch, right_max_offset)
        touch_x = int(round(joy_cx + eff_roll))
        touch_y = int(round(joy_cy - eff_pitch))

        out = PDOutput(
            touch_x=touch_x,
            touch_y=touch_y,
            roll_offset=roll_offset,
            pitch_offset=pitch_offset,
            err_x=err_x,
            norm_area_err=norm_area_err,
            err_y=err_y,
            left_touch_x=left_touch_x,
            left_touch_y=left_touch_y,
            yaw_offset=yaw_offset,
            soft_deadzone_x=err_x,
            soft_deadzone_dist=norm_area_err,
            p_roll=p_roll,
            d_roll=d_roll,
            p_pitch=p_pitch,
            d_pitch=d_pitch,
            p_yaw=p_yaw,
            d_yaw=d_yaw,
            yaw_pitch_suppress=pitch_decouple,
            pre_expo_roll=pre_expo_roll,
            pre_expo_pitch=pitch_raw,
            pre_expo_yaw=pre_expo_yaw,
            post_slew_roll=roll_offset,
            post_slew_pitch=pitch_offset,
            post_slew_yaw=yaw_ai,
            saturated_axes="|".join(sat_axes),
        )
        self._last_pd_out = out
        return out

    def step_slew_only(
        self,
        dt: float,
        joy_cx: float,
        joy_cy: float,
        left_joy_cx: Optional[float] = None,
        left_joy_cy: Optional[float] = None,
        user_lx: float = 0.0,
        user_ly: float = 0.0,
        speed_scale: float = 1.0,
    ) -> PDOutput:
        """Advance slew/jerk limiter on intermediate 16ms ticks without re-deriving D-term."""
        inputs_finite = all(
            math.isfinite(float(v))
            for v in (dt, joy_cx, joy_cy, user_lx, user_ly, speed_scale)
        )
        if left_joy_cx is not None:
            inputs_finite = inputs_finite and math.isfinite(float(left_joy_cx))
        if left_joy_cy is not None:
            inputs_finite = inputs_finite and math.isfinite(float(left_joy_cy))
        if not inputs_finite:
            self.reset()
            cx_safe = int(round(joy_cx)) if math.isfinite(float(joy_cx)) else 0
            cy_safe = int(round(joy_cy)) if math.isfinite(float(joy_cy)) else 0
            lx_safe = int(round(left_joy_cx)) if (left_joy_cx is not None and math.isfinite(float(left_joy_cx))) else None
            ly_safe = int(round(left_joy_cy)) if (left_joy_cy is not None and math.isfinite(float(left_joy_cy))) else None
            return PDOutput(
                touch_x=cx_safe,
                touch_y=cy_safe,
                roll_offset=0.0,
                pitch_offset=0.0,
                err_x=0.0,
                norm_area_err=0.0,
                left_touch_x=lx_safe,
                left_touch_y=ly_safe,
                yaw_offset=0.0,
            )

        safe_dt = max(1e-3, min(0.05, float(dt)))
        eff_scale = max(0.0, min(1.0, float(speed_scale)))
        right_lim = self.right_max_radius * self.speed_limit_pct * eff_scale
        left_lim = self.left_max_radius * self.speed_limit_pct * eff_scale
        roll_target = self._clamp(self._last_target_roll, right_lim)
        pitch_target = self._clamp(self._last_target_pitch, right_lim)
        roll_offset = self._apply_slew_limit(
            roll_target, self._prev_roll_offset, safe_dt, self.right_max_radius, axis="roll"
        )
        self._prev_roll_offset = roll_offset
        pitch_offset = self._apply_slew_limit(
            pitch_target, self._prev_pitch_offset, safe_dt, self.right_max_radius, axis="pitch"
        )
        self._prev_pitch_offset = pitch_offset
        if left_joy_cx is not None and left_joy_cy is not None:
            yaw_target = self._clamp(self._last_target_yaw, left_lim)
            yaw_ai = self._apply_slew_limit(
                yaw_target, self._prev_yaw_offset, safe_dt, self.left_max_radius, axis="yaw"
            )
            self._prev_yaw_offset = yaw_ai
            throttle_target = self._clamp(self._last_throttle_pd, 0.30 * left_lim)
            throttle_pd = self._apply_slew_limit(
                throttle_target, self._prev_throttle_offset, safe_dt, self.left_max_radius, axis="throttle"
            )
            self._prev_throttle_offset = throttle_pd
            has_user_left = abs(user_lx) > 1e-3 or abs(user_ly) > 1e-3
            left_lim_eff = float(self.left_max_radius) if has_user_left else left_lim
            yaw_offset = self._clamp(yaw_ai + (user_lx * self.left_max_radius), left_lim_eff)
            throttle_offset = self._clamp(throttle_pd + (user_ly * self.left_max_radius), left_lim_eff)
            eff_yaw = self._compensate_deadzone(
                yaw_offset,
                float(self.left_max_radius),
                left_lim_eff,
            )
            eff_thr = self._compensate_deadzone(
                throttle_offset, float(self.left_max_radius), left_lim_eff
            )
            eff_yaw, eff_thr = self._clamp_circle(eff_yaw, eff_thr, left_lim_eff)
            left_touch_x = int(round(left_joy_cx + eff_yaw))
            left_touch_y = int(round(left_joy_cy + eff_thr))
        else:
            yaw_ai = 0.0
            yaw_offset = 0.0
            left_touch_x = None
            left_touch_y = None

        base = self._last_pd_out
        eff_roll = self._compensate_deadzone(
            roll_offset, float(self.right_max_radius), right_lim
        )
        eff_pitch = self._compensate_deadzone(
            pitch_offset, float(self.right_max_radius), right_lim
        )
        eff_roll, eff_pitch = self._clamp_circle(eff_roll, eff_pitch, right_lim)
        out = PDOutput(
            touch_x=int(round(joy_cx + eff_roll)),
            touch_y=int(round(joy_cy - eff_pitch)),
            roll_offset=roll_offset,
            pitch_offset=pitch_offset,
            err_x=base.err_x if base is not None else 0.0,
            norm_area_err=base.norm_area_err if base is not None else 0.0,
            err_y=base.err_y if base is not None else 0.0,
            left_touch_x=left_touch_x,
            left_touch_y=left_touch_y,
            yaw_offset=yaw_offset,
            soft_deadzone_x=base.soft_deadzone_x if base is not None else 0.0,
            soft_deadzone_dist=base.soft_deadzone_dist if base is not None else 0.0,
            p_roll=base.p_roll if base is not None else 0.0,
            d_roll=base.d_roll if base is not None else 0.0,
            p_pitch=base.p_pitch if base is not None else 0.0,
            d_pitch=base.d_pitch if base is not None else 0.0,
            p_yaw=base.p_yaw if base is not None else 0.0,
            d_yaw=base.d_yaw if base is not None else 0.0,
            yaw_pitch_suppress=base.yaw_pitch_suppress if base is not None else 1.0,
            pre_expo_roll=base.pre_expo_roll if base is not None else 0.0,
            pre_expo_pitch=base.pre_expo_pitch if base is not None else 0.0,
            pre_expo_yaw=base.pre_expo_yaw if base is not None else 0.0,
            post_slew_roll=roll_offset,
            post_slew_pitch=pitch_offset,
            post_slew_yaw=yaw_ai,
            saturated_axes=base.saturated_axes if base is not None else "",
        )
        self._last_pd_out = out
        return out

    def compute_yaw_search(
        self,
        direction: int,
        speed_pct: float,
        dt: float,
        joy_cx: float,
        joy_cy: float,
        left_joy_cx: float,
        left_joy_cy: float,
    ) -> PDOutput:
        """Rotate camera in-place (roll=0, pitch=0) during YAW_SEARCH."""
        if not all(
            math.isfinite(float(v))
            for v in (speed_pct, dt, joy_cx, joy_cy, left_joy_cx, left_joy_cy)
        ):
            self.reset()
            cx_safe = int(round(joy_cx)) if math.isfinite(float(joy_cx)) else 0
            cy_safe = int(round(joy_cy)) if math.isfinite(float(joy_cy)) else 0
            lx_safe = int(round(left_joy_cx)) if math.isfinite(float(left_joy_cx)) else 0
            ly_safe = int(round(left_joy_cy)) if math.isfinite(float(left_joy_cy)) else 0
            return PDOutput(
                touch_x=cx_safe,
                touch_y=cy_safe,
                roll_offset=0.0,
                pitch_offset=0.0,
                err_x=0.0,
                norm_area_err=0.0,
                left_touch_x=lx_safe,
                left_touch_y=ly_safe,
                yaw_offset=0.0,
            )

        safe_dt = max(1e-3, min(0.05, float(dt)))
        dir_sign = 1.0 if direction >= 0 else -1.0
        yaw_target = dir_sign * self.left_max_radius * max(0.0, min(self.speed_limit_pct, float(speed_pct)))
        roll_offset = self._apply_slew_limit(0.0, self._prev_roll_offset, safe_dt, self.right_max_radius, axis="roll")
        pitch_offset = self._apply_slew_limit(0.0, self._prev_pitch_offset, safe_dt, self.right_max_radius, axis="pitch")
        yaw_ai = self._apply_slew_limit(yaw_target, self._prev_yaw_offset, safe_dt, self.left_max_radius, axis="yaw")
        self._prev_roll_offset = roll_offset
        self._prev_pitch_offset = pitch_offset
        self._prev_yaw_offset = yaw_ai
        right_lim = self.right_max_radius * self.speed_limit_pct
        eff_roll = self._compensate_deadzone(roll_offset, float(self.right_max_radius), right_lim)
        eff_pitch = self._compensate_deadzone(pitch_offset, float(self.right_max_radius), right_lim)
        eff_roll, eff_pitch = self._clamp_circle(eff_roll, eff_pitch, right_lim)
        left_lim = self.left_max_radius * self.speed_limit_pct
        eff_yaw = self._compensate_deadzone(yaw_ai, float(self.left_max_radius), left_lim)
        return PDOutput(
            touch_x=int(round(joy_cx + eff_roll)),
            touch_y=int(round(joy_cy - eff_pitch)),
            roll_offset=roll_offset,
            pitch_offset=pitch_offset,
            err_x=0.0,
            norm_area_err=0.0,
            left_touch_x=int(round(left_joy_cx + eff_yaw)),
            left_touch_y=int(round(left_joy_cy)),
            yaw_offset=yaw_ai,
            post_slew_roll=roll_offset,
            post_slew_pitch=pitch_offset,
            post_slew_yaw=yaw_ai,
        )
