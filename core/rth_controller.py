"""Hybrid RTH ("Find Pilot & Hover") state machine controller."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from config import AppConfig
from core.pilot_profile import PilotProfile, pilot_match_score, wrists_raised


@dataclass(frozen=True)
class RTHStepOutput:
    """Single tick output from RTHController."""

    state: str  # IDLE | CLIMB_SAFE | STEP_SCAN | PILOT_FOUND_HOVER | VISUAL_APPROACH | ABORTED
    roll_pct: float = 0.0
    pitch_pct: float = 0.0
    yaw_pct: float = 0.0
    throttle_pct: float = 0.0
    scan_step: int = 0
    total_steps: int = 0
    finished: bool = False
    stop_reason: str = ""
    is_emergency: bool = False
    matched_det: Optional[Any] = None
    matched_corr: float = 0.0
    reject_reason: str = ""
    selection_reason: str = ""
    pilot_confirmed: bool = False


class RTHController:
    """Step-scan + wrist-raise confirmation state machine for DJI Neo Hybrid RTH."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self.state: str = "IDLE"
        self.stop_reason: str = ""
        self.scan_step: int = 0
        self._scan_phase: str = "TURN"  # TURN | DWELL
        self._profile: Optional[PilotProfile] = None
        self._safe_mode_active: bool = True

        self._total_start_ts: float = 0.0
        self._phase_start_ts: float = 0.0
        self._sim_ts: float = 0.0
        self._wrist_hold_start_ts: Optional[float] = None
        self._wrist_last_seen_ts: Optional[float] = None
        self._wrist_track_id: Optional[int] = None
        self._last_corr: float = 0.0
        self._approach_lost_frames: int = 0
        self._last_approach_cx: Optional[float] = None

    @property
    def is_active(self) -> bool:
        return self.state in ("CLIMB_SAFE", "STEP_SCAN", "VISUAL_APPROACH")

    def start(
        self,
        profile: Optional[PilotProfile],
        safe_mode_active: bool,
        now: Optional[float] = None,
    ) -> None:
        ts = time.monotonic() if now is None else float(now)
        self._profile = profile
        self._safe_mode_active = bool(safe_mode_active)
        self._total_start_ts = ts
        self._phase_start_ts = ts
        self._sim_ts = ts
        self._wrist_hold_start_ts = None
        self._wrist_last_seen_ts = None
        self._wrist_track_id = None
        self._last_corr = 0.0
        self._approach_lost_frames = 0
        self._last_approach_cx = None
        self.stop_reason = ""

        if self.config.rth_climb_enabled and not self._safe_mode_active:
            self.state = "CLIMB_SAFE"
            self.scan_step = 0
        else:
            self.state = "STEP_SCAN"
            self.scan_step = 1
            self._scan_phase = "TURN"

    def cancel(self, stop_reason: str, is_emergency: bool = True) -> RTHStepOutput:
        self.state = "ABORTED"
        self.stop_reason = stop_reason
        return RTHStepOutput(
            state=self.state,
            scan_step=self.scan_step,
            total_steps=int(self.config.rth_step_scan_steps),
            finished=True,
            stop_reason=stop_reason,
            is_emergency=is_emergency,
            matched_corr=self._last_corr,
        )

    @staticmethod
    def _crop_candidate(frame: Optional[np.ndarray], det: Any) -> Optional[np.ndarray]:
        if frame is None or getattr(frame, "ndim", 0) != 3:
            return None
        fh, fw = frame.shape[:2]
        x1 = max(0, min(fw - 1, int(round(det.x1))))
        y1 = max(0, min(fh - 1, int(round(det.y1))))
        x2 = max(x1 + 1, min(fw, int(round(det.x2))))
        y2 = max(y1 + 1, min(fh, int(round(det.y2))))
        if (x2 - x1) < 8 or (y2 - y1) < 8:
            return None
        return frame[y1:y2, x1:x2]

    def _evaluate_dwell_candidates(
        self,
        frame: Optional[np.ndarray],
        detections: Sequence[Any],
        require_wrists_if_no_profile: bool = False,
    ) -> tuple[Optional[Any], float, str]:
        if self._profile is None:
            persons = [d for d in detections if int(getattr(d, "cls_id", -1)) == 0]
            if not persons:
                return (None, 0.0, "")
            if require_wrists_if_no_profile:
                raised = [
                    d for d in persons if wrists_raised(getattr(d, "keypoints", None))
                ]
                if len(raised) > 1:
                    return (None, 0.0, "AMBIGUOUS_CANDIDATE")
                if len(raised) == 1:
                    return (raised[0], 1.0, "")
                return (None, 0.0, "")
            if self._wrist_track_id is not None:
                for d in persons:
                    if int(getattr(d, "track_id", -1)) == self._wrist_track_id:
                        return (d, 1.0, "")
            raised = [d for d in persons if wrists_raised(getattr(d, "keypoints", None))]
            if len(raised) == 1:
                return (raised[0], 1.0, "")
            if len(persons) == 1:
                return (persons[0], 1.0, "")
            return (None, 0.0, "AMBIGUOUS_CANDIDATE")
        matches: list[tuple[Any, float]] = []
        for det in detections:
            if int(getattr(det, "cls_id", -1)) != 0:
                continue
            crop = self._crop_candidate(frame, det)
            cand_aspect = det.width / max(1.0, det.height)
            eff_aspect_tol = (
                max(float(self.config.pilot_aspect_tolerance), 0.65)
                if wrists_raised(getattr(det, "keypoints", None))
                else float(self.config.pilot_aspect_tolerance)
            )
            ok, corr = pilot_match_score(
                crop,
                self._profile,
                min_corr=self.config.pilot_home_hsv_min_corr,
                aspect_tol=eff_aspect_tol,
                cand_aspect=cand_aspect,
            )
            if ok:
                matches.append((det, corr))

        if len(matches) > 1:
            return (None, 0.0, "AMBIGUOUS_CANDIDATE")
        if len(matches) == 1:
            return (matches[0][0], matches[0][1], "")
        return (None, 0.0, "")

    def _scan_candidates(
        self, frame: Optional[np.ndarray], detections: Sequence[Any]
    ) -> tuple[Optional[Any], float, str]:
        """Evaluate candidate detections during CLIMB_SAFE or STEP_SCAN."""
        return self._evaluate_dwell_candidates(
            frame, detections, require_wrists_if_no_profile=True
        )

    def _selection_reason(self) -> str:
        return "Pilot profili + el hareketi" if self._profile is not None else "El hareketi"

    def step(
        self,
        frame: Optional[np.ndarray],
        detections: Sequence[Any],
        now: Optional[float] = None,
        dt: Optional[float] = None,
    ) -> RTHStepOutput:
        if now is not None:
            ts = float(now)
            self._sim_ts = ts
        elif dt is not None:
            self._sim_ts += max(0.0, float(dt))
            ts = self._sim_ts
        else:
            ts = time.monotonic()
            self._sim_ts = ts
        total_steps = max(1, int(self.config.rth_step_scan_steps))
        if not self.is_active:
            return RTHStepOutput(
                state=self.state,
                scan_step=self.scan_step,
                total_steps=total_steps,
                finished=True,
                stop_reason=self.stop_reason,
            )

        if (ts - self._total_start_ts) >= self.config.rth_max_total_duration_sec:
            return self.cancel("TIMEOUT", is_emergency=True)

        if self.state == "CLIMB_SAFE":
            if detections:
                climb_det, climb_corr, climb_reject = self._scan_candidates(frame, detections)
                if (
                    climb_det is not None
                    and not climb_reject
                    and wrists_raised(getattr(climb_det, "keypoints", None))
                ):
                    self._last_corr = climb_corr
                    if self.config.rth_approach_enabled and not self._safe_mode_active:
                        self.state = "VISUAL_APPROACH"
                        self._approach_lost_frames = 0
                        self._last_approach_cx = float(climb_det.cx)
                        return RTHStepOutput(
                            state="VISUAL_APPROACH",
                            pitch_pct=float(self.config.rth_approach_speed_pct),
                            scan_step=0,
                            total_steps=total_steps,
                            matched_det=climb_det,
                            selection_reason=self._selection_reason(),
                            pilot_confirmed=True,
                            matched_corr=climb_corr,
                        )
                    self.state = "PILOT_FOUND_HOVER"
                    self.stop_reason = "PILOT_FOUND"
                    return RTHStepOutput(
                        state="PILOT_FOUND_HOVER",
                        scan_step=0,
                        total_steps=total_steps,
                        finished=True,
                        stop_reason="PILOT_FOUND",
                        is_emergency=False,
                        matched_det=climb_det,
                        selection_reason=self._selection_reason(),
                        pilot_confirmed=True,
                        matched_corr=climb_corr,
                    )
            if (ts - self._phase_start_ts) < self.config.rth_climb_duration_sec:
                return RTHStepOutput(
                    state="CLIMB_SAFE",
                    throttle_pct=float(self.config.rth_climb_throttle_pct),
                    scan_step=0,
                    total_steps=total_steps,
                )
            self.state = "STEP_SCAN"
            self.scan_step = 1
            self._scan_phase = "TURN"
            self._phase_start_ts = ts

        if self.state == "STEP_SCAN":
            # SAHA TESTİNDE KALİBRE EDİLECEK (slew limiter darbeyi kısaltır)
            if self._scan_phase == "TURN":
                if (ts - self._phase_start_ts) < self.config.rth_step_scan_turn_sec:
                    if detections:
                        hit_det, _, hit_reject = self._evaluate_dwell_candidates(
                            frame, detections, require_wrists_if_no_profile=True
                        )
                        if hit_det is not None and not hit_reject:
                            # Idea C: Instant brake on candidate detection mid-turn
                            self._scan_phase = "DWELL"
                            self._phase_start_ts = ts - float(self.config.rth_scan_skip_first_sec)
                            self._wrist_hold_start_ts = None
                            self._wrist_last_seen_ts = None
                            self._wrist_track_id = None
                    if self._scan_phase == "TURN":
                        yaw_dir = 1 if self.config.rth_scan_direction >= 0 else -1
                        return RTHStepOutput(
                            state="STEP_SCAN",
                            yaw_pct=float(yaw_dir * self.config.rth_step_scan_yaw_pct),
                            scan_step=self.scan_step,
                            total_steps=total_steps,
                        )
                else:
                    self._scan_phase = "DWELL"
                    self._phase_start_ts = ts
                    self._wrist_hold_start_ts = None
                    self._wrist_last_seen_ts = None
                    self._wrist_track_id = None

            # DWELL phase: zero stick outputs (stationary hover)
            dwell_elapsed = ts - self._phase_start_ts
            reject_reason = ""
            matched_det = None
            if dwell_elapsed >= self.config.rth_scan_skip_first_sec:
                matched_det, corr, reject_reason = self._evaluate_dwell_candidates(
                    frame, detections, require_wrists_if_no_profile=True
                )
                if matched_det is not None and wrists_raised(getattr(matched_det, "keypoints", None)):
                    self._last_corr = corr
                    self._wrist_last_seen_ts = ts
                    tid = int(getattr(matched_det, "track_id", -1))
                    if self._wrist_hold_start_ts is None or (
                        tid >= 0 and self._wrist_track_id is not None and tid != self._wrist_track_id
                    ):
                        self._wrist_hold_start_ts = ts
                        self._wrist_track_id = tid if tid >= 0 else None
                    elif (ts - self._wrist_hold_start_ts) >= self.config.rth_wrist_hold_sec:
                        if self.config.rth_approach_enabled and not self._safe_mode_active:
                            self.state = "VISUAL_APPROACH"
                            self._approach_lost_frames = 0
                            return RTHStepOutput(
                                state="VISUAL_APPROACH",
                                pitch_pct=float(self.config.rth_approach_speed_pct),
                                scan_step=self.scan_step,
                                total_steps=total_steps,
                                matched_det=matched_det,
                                selection_reason=self._selection_reason(),
                                pilot_confirmed=True,
                                matched_corr=corr,
                            )
                        self.state = "PILOT_FOUND_HOVER"
                        self.stop_reason = "PILOT_FOUND"
                        return RTHStepOutput(
                            state="PILOT_FOUND_HOVER",
                            scan_step=self.scan_step,
                            total_steps=total_steps,
                            finished=True,
                            stop_reason="PILOT_FOUND",
                            is_emergency=False,
                            matched_det=matched_det,
                            selection_reason=self._selection_reason(),
                            pilot_confirmed=True,
                            matched_corr=corr,
                        )
                else:
                    # 0.25s grace window so single-frame keypoint flicker doesn't reset hold timer
                    if (
                        reject_reason == "AMBIGUOUS_CANDIDATE"
                        or self._wrist_last_seen_ts is None
                        or (ts - self._wrist_last_seen_ts) > 0.25
                    ):
                        self._wrist_hold_start_ts = None
                        self._wrist_last_seen_ts = None
                        self._wrist_track_id = None

            # Dwell window lock: do NOT advance to next TURN while wrist-raise confirmation is counting
            wrist_counting = self._wrist_hold_start_ts is not None
            if self.state == "STEP_SCAN" and self.scan_step > total_steps:
                return self.cancel("SCAN_NOT_FOUND", is_emergency=True)
            if not wrist_counting and dwell_elapsed >= self.config.rth_step_scan_dwell_sec:
                self.scan_step += 1
                if self.scan_step > total_steps:
                    return self.cancel("SCAN_NOT_FOUND", is_emergency=True)
                self._scan_phase = "TURN"
                self._phase_start_ts = ts
                self._wrist_hold_start_ts = None
                self._wrist_track_id = None

            return RTHStepOutput(
                state="STEP_SCAN",
                scan_step=self.scan_step,
                total_steps=total_steps,
                matched_corr=self._last_corr,
                reject_reason=reject_reason,
                matched_det=matched_det,
                selection_reason=(
                    self._selection_reason() if wrists_raised(getattr(matched_det, "keypoints", None))
                    else "Pilot profili" if self._profile is not None else ""
                ) if matched_det is not None else "",
            )

        if self.state == "VISUAL_APPROACH":
            # Target Coasting / Kalman prediction is strictly DISABLED during VISUAL_APPROACH
            matched_det, corr, reject_reason = self._evaluate_dwell_candidates(frame, detections)
            if matched_det is None:
                self._approach_lost_frames += 1
                if self._approach_lost_frames >= max(1, int(self.config.rth_approach_lost_max_frames)):
                    return self.cancel("TARGET_LOST_DURING_APPROACH", is_emergency=True)
                return RTHStepOutput(
                    state="VISUAL_APPROACH",
                    scan_step=self.scan_step,
                    total_steps=total_steps,
                    matched_corr=self._last_corr,
                    reject_reason=reject_reason,
                )

            self._approach_lost_frames = 0
            self._last_corr = corr
            self._last_approach_cx = float(matched_det.cx)
            frame_h = frame.shape[0] if (frame is not None and getattr(frame, "ndim", 0) >= 2) else 720
            stop_h = float(frame_h) * float(self.config.rth_max_person_height_frame_ratio)
            if self._profile is not None and self._profile.ref_height_px > 0.0:
                stop_h = min(
                    self._profile.ref_height_px * float(self.config.rth_stop_height_ratio),
                    stop_h,
                )
            if float(matched_det.height) >= stop_h:
                self.state = "PILOT_FOUND_HOVER"
                self.stop_reason = "PILOT_REACHED"
                return RTHStepOutput(
                    state="PILOT_FOUND_HOVER",
                    scan_step=self.scan_step,
                    total_steps=total_steps,
                    finished=True,
                    stop_reason="PILOT_REACHED",
                    is_emergency=False,
                    matched_det=matched_det,
                    selection_reason=self._selection_reason(),
                    pilot_confirmed=True,
                    matched_corr=corr,
                )

            return RTHStepOutput(
                state="VISUAL_APPROACH",
                pitch_pct=float(self.config.rth_approach_speed_pct),
                scan_step=self.scan_step,
                total_steps=total_steps,
                matched_det=matched_det,
                selection_reason=self._selection_reason(),
                pilot_confirmed=True,
                matched_corr=corr,
            )

        return RTHStepOutput(
            state=self.state,
            scan_step=self.scan_step,
            total_steps=total_steps,
        )
