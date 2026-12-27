"""Phase 2 regression tests: PDController math, VisionTracker fallback/Re-ID, joystick detector, settings schema."""

from __future__ import annotations

import math
import unittest
from unittest import mock

import numpy as np

from config import AppConfig
from core.pd_controller import PDController
from core.vision_tracker import Detection, VisionTracker, _Kalman2D
from engine.joystick_detector import _detect_concentric_in_roi
from engine.settings_schema import validate_settings_dict


class Phase2PDControllerTests(unittest.TestCase):
    def _make_pd(self) -> PDController:
        cfg = AppConfig()
        pd = PDController(cfg)
        pd.set_joystick_radii(140, 140)
        pd.set_speed_limit(0.50)
        return pd

    def test_circular_vector_clamp_right_and_left_sticks(self) -> None:
        pd = self._make_pd()
        pd.mode = "FOLLOW"
        pd.min_effective_stick = 0.0
        joy_cx, joy_cy = 500.0, 500.0
        left_cx, left_cy = 200.0, 500.0
        right_lim = pd.right_max_radius * pd.speed_limit_pct
        left_lim = pd.left_max_radius * pd.speed_limit_pct

        # Drive extreme diagonal error on both axes for several ticks
        out = None
        for _ in range(80):
            out = pd.compute(
                target_cx=1280.0,
                current_area=1000.0,
                target_area=50000.0,
                frame_width=1280,
                joy_cx=joy_cx,
                joy_cy=joy_cy,
                dt=0.05,
                left_joy_cx=left_cx,
                left_joy_cy=left_cy,
                target_cy=720.0,
                frame_height=720,
            )
        assert out is not None
        r_mag = math.hypot(out.touch_x - joy_cx, out.touch_y - joy_cy)
        l_mag = math.hypot(out.left_touch_x - left_cx, out.left_touch_y - left_cy)
        # Allow 1.5px integer rounding margin
        self.assertLessEqual(r_mag, right_lim + 1.5)
        self.assertLessEqual(l_mag, left_lim + 1.5)

    def test_throttle_pd_slew_and_reset_clearing(self) -> None:
        pd = self._make_pd()
        pd.min_effective_stick = 0.0
        out1 = pd.compute(
            target_cx=640.0,
            current_area=10000.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=500.0,
            joy_cy=500.0,
            dt=0.016,
            left_joy_cx=200.0,
            left_joy_cy=500.0,
            target_cy=700.0,
            frame_height=720,
        )
        # With slew/jerk limiting active, first 16ms tick should move much less than full 0.30*left_lim
        self.assertLess(abs(pd._prev_throttle_offset), 0.30 * 70.0 * 0.5)
        self.assertGreater(abs(pd._prev_throttle_offset), 0.0)
        self.assertIsNotNone(out1.left_touch_y)

        pd.sync_slew_to_zero()
        self.assertEqual(pd._prev_throttle_offset, 0.0)
        self.assertEqual(pd._vel_throttle, 0.0)
        self.assertEqual(pd._filt_d_err_y, 0.0)

        pd._prev_throttle_offset = 12.0
        pd._vel_throttle = 3.0
        pd._filt_d_err_y = 1.5
        pd.reset()
        self.assertEqual(pd._prev_throttle_offset, 0.0)
        self.assertEqual(pd._vel_throttle, 0.0)
        self.assertEqual(pd._filt_d_err_y, 0.0)

    def test_nan_inf_guards_in_step_slew_only_and_yaw_search(self) -> None:
        pd = self._make_pd()
        pd._prev_roll_offset = 25.0
        out_slew = pd.step_slew_only(
            dt=float("nan"),
            joy_cx=500.0,
            joy_cy=500.0,
            left_joy_cx=200.0,
            left_joy_cy=500.0,
        )
        self.assertEqual((out_slew.touch_x, out_slew.touch_y), (500, 500))
        self.assertEqual((out_slew.left_touch_x, out_slew.left_touch_y), (200, 500))
        self.assertEqual(pd._prev_roll_offset, 0.0)

        pd._prev_yaw_offset = 15.0
        out_yaw = pd.compute_yaw_search(
            direction=1,
            speed_pct=float("inf"),
            dt=0.02,
            joy_cx=500.0,
            joy_cy=500.0,
            left_joy_cx=200.0,
            left_joy_cy=500.0,
        )
        self.assertEqual((out_yaw.touch_x, out_yaw.touch_y), (500, 500))
        self.assertEqual((out_yaw.left_touch_x, out_yaw.left_touch_y), (200, 500))
        self.assertEqual(pd._prev_yaw_offset, 0.0)

    def test_radius_scaled_pitch_and_dt_aware_lpf(self) -> None:
        pd_ref = self._make_pd()
        pd_ref.set_joystick_radii(140, 140)
        pd_small = self._make_pd()
        pd_small.set_joystick_radii(40, 40)

        out_ref = pd_ref.compute(
            target_cx=640.0,
            current_area=8000.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=500.0,
            joy_cy=500.0,
            dt=0.033,
        )
        out_small = pd_small.compute(
            target_cx=640.0,
            current_area=8000.0,
            target_area=10000.0,
            frame_width=1280,
            joy_cx=500.0,
            joy_cy=500.0,
            dt=0.033,
        )
        self.assertAlmostEqual(
            out_small.p_pitch / out_ref.p_pitch,
            40.0 / 140.0,
            places=5,
        )
        # dt-aware LPF alpha should be ~0.35 at 30 Hz and larger at 10 Hz (0.1s)
        a_30hz = PDController._deriv_lpf_alpha(0.033)
        a_10hz = PDController._deriv_lpf_alpha(0.100)
        self.assertAlmostEqual(a_30hz, 0.35, delta=0.03)
        self.assertGreater(a_10hz, a_30hz)

    def test_compensate_deadzone_max_norm_below_noise_band_returns_zero(self) -> None:
        pd = self._make_pd()
        pd.set_min_effective_stick(0.15)
        # max_offset / max_radius = 4 / 140 = 0.0285 < 0.035 noise band
        res = pd._compensate_deadzone(offset=4.0, max_radius=140.0, max_offset=4.0)
        self.assertEqual(res, 0.0)


class Phase2VisionTrackerTests(unittest.TestCase):
    def test_visual_fallback_ema_and_transition_to_coast_then_lost(self) -> None:
        class _FakeVis:
            def init(self, _f, _b) -> None:
                pass

            def update(self, _f):
                # Slight shift from initial 75% core (132.5, 95, 75, 90)
                return (True, (140.0, 95.0, 75.0, 90.0))

        frame = np.full((300, 400, 3), (80, 140, 200), dtype=np.uint8)
        vt = VisionTracker(load_model=False)
        chair = Detection(5, 56, "Sandalye", 0.8, 120.0, 80.0, 220.0, 200.0)
        vt._last_frame = frame
        vt.evaluate_detections([chair], now=1.0)
        vt.select_target_at(170.0, 140.0)
        vt._last_seen_ts = 1.0
        vt._hybrid_tracker = _FakeVis()

        res_vis = vt.evaluate_detections([], now=1.2)
        self.assertEqual(res_vis.track_state, "VISUAL_FALLBACK")
        # Must be EMA-smoothed (between initial 170.0 and raw vis_cx 177.5), not raw overwrite
        self.assertGreater(res_vis.smooth_cx, 170.0)
        self.assertLess(res_vis.smooth_cx, 177.5)

        # Past visual_fallback_max_sec (0.60s), must transition to KALMAN_COAST keeping smooth_height
        res_coast = vt.evaluate_detections([], now=1.85)
        self.assertEqual(res_coast.track_state, "KALMAN_COAST")
        self.assertIsNotNone(res_coast.smooth_height)

        # Past target_lost_timeout_sec (1.20s), must transition to LOST
        res_lost = vt.evaluate_detections([], now=2.30)
        self.assertEqual(res_lost.track_state, "LOST")
        self.assertTrue(res_lost.target_lost)

    def test_reid_uses_correct_and_does_not_pull_75pct_back(self) -> None:
        frame = np.full((300, 400, 3), (80, 140, 200), dtype=np.uint8)
        vt = VisionTracker(load_model=False)
        vt.set_ema_alphas(0.25, 0.12)
        car = Detection(1, 2, "Arac", 0.8, 100.0, 100.0, 200.0, 180.0)
        vt._last_frame = frame
        vt.evaluate_detections([car], now=1.0)
        vt.select_target_at(150.0, 140.0)
        vt._last_seen_ts = 1.0

        # New track ID shifted +40 px right
        car_reid = Detection(2, 2, "Arac", 0.8, 140.0, 100.0, 240.0, 180.0)
        with mock.patch.object(vt._kalman, "correct", wraps=vt._kalman.correct) as k_corr:
            res = vt.evaluate_detections([car_reid], now=1.3)
        self.assertTrue(res.reacquired)
        self.assertEqual(res.track_state, "LOCKED")
        k_corr.assert_called()
        # With Re-ID ap >= 0.75, smooth_cx should move much closer to 190 than 25% of the jump (~158)
        self.assertGreater(res.smooth_cx, 170.0)

    def test_kalman_predict_dt_dependent_damping(self) -> None:
        kf_fast = _Kalman2D()
        kf_fast.init_state(0.0, 0.0)
        kf_fast.vx = 100.0
        for _ in range(3):
            kf_fast.predict(0.033)

        kf_slow = _Kalman2D()
        kf_slow.init_state(0.0, 0.0)
        kf_slow.vx = 100.0
        kf_slow.predict(0.099)

        # Equal total elapsed time (0.099s) should produce matching velocity damping
        self.assertAlmostEqual(kf_fast.vx, kf_slow.vx, delta=0.5)

    def test_set_target_area_ratio_scales_target_height(self) -> None:
        vt = VisionTracker(load_model=False)
        vt.locked_track_id = 1
        vt.target_area = 10000.0
        vt.target_height = 100.0
        vt.set_target_area_ratio(1000, 1000, 4)  # clamps to 5% = 50000 (5x area)
        self.assertAlmostEqual(vt.target_area, 50000.0, places=3)
        self.assertAlmostEqual(vt.target_height, 100.0 * math.sqrt(5.0), places=3)

    def test_roi_jump_gate_rejects_sudden_jump(self) -> None:
        class _JumpingTracker:
            def update(self, _f):
                return (True, (320, 220, 80, 80))

        frame = np.full((300, 400, 3), (50, 60, 70), dtype=np.uint8)
        vt = VisionTracker(load_model=False)
        vt._roi_mode = True
        vt.locked_track_id = vt._ROI_TRACK_ID
        vt._csrt_tracker = _JumpingTracker()
        vt._roi_size = (400, 300)
        vt._smooth_cx = 60.0
        vt._smooth_cy = 60.0
        vt._smooth_area = 6400.0
        vt._last_box_w = 80.0
        vt._last_seen_ts = 1.0

        res = vt.update(frame, now=1.1)
        self.assertEqual(res.detections, [])
        self.assertNotEqual(res.track_state, "LOCKED")


class Phase2JoystickAndSchemaTests(unittest.TestCase):
    def test_detect_concentric_in_roi_calls_knob_fallback_when_outer_none(self) -> None:
        roi = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3) % 200
        sentinel = (50.0, 50.0, 35.0, 12.0, 0.0)
        with (
            mock.patch("engine.joystick_detector.cv2.HoughCircles", return_value=None),
            mock.patch(
                "engine.joystick_detector._detect_dji_knob_fallback",
                return_value=sentinel,
            ) as fallback,
        ):
            out = _detect_concentric_in_roi(roi, 0, 0, 20, 45, 200, 200)
        fallback.assert_called_once()
        self.assertEqual(out, sentinel)

    def test_validate_settings_dict_rejects_nan_and_inf(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            ok_d, _cl_d, errs_d = validate_settings_dict({"deadzone_x_px": bad})
            self.assertFalse(ok_d)
            self.assertIn("deadzone_x_px", errs_d)

            ok_i, _cl_i, errs_i = validate_settings_dict({"low_battery_pct": bad})
            self.assertFalse(ok_i)
            self.assertIn("low_battery_pct", errs_i)


if __name__ == "__main__":
    unittest.main()
