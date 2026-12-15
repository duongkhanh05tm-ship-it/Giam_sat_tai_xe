"""Time-based decoupled temporal detector with 3-level escalation and stable-open recovery.

Origin: NEW (incorporates hysteresis decay concept from A4 esraaH2/DrowSim-FYP
converted from frame counting to continuous seconds, plus mandatory R01-R05 rules
and DMS-BASE-03 escalation/recovery semantics).

Mandatory architectural rules enforced here:
- R01 (Decoupled states): tracking_status, eye_state, drowsiness_state, and head_state
  are maintained independently; no single string overwrites other branches.
- R02 (Scientific terminology): PROLONGED_EYE_CLOSURE, DROWSINESS_WARNING,
  DISTRACTION_WARNING, TRACKING_LOST, CAMERA_BLACK_FRAME.
- R03 (Tracking gap safety): tracking gaps and black frames never increment
  observed_closed_sec or closure_evidence_sec; UNKNOWN is never treated as CLOSED or OPEN.
- DMS-BASE-03 Recovery & Episodes:
  * Valid eye-open observation immediately halts new eye-closure alert scheduling (alert_level=0).
  * Stable open eyes for >= recovery_open_sec (default 0.5s) confirm eye-state recovery,
    resetting observed_closed_sec and closure_evidence_sec cleanly while preserving
    historical counters (episode_count, blink_count).
  * closure_evidence_sec is hard-capped at evidence_cap_sec so evidence never grows unboundedly.
  * One continuous eye-closure alert episode increments episode_count exactly once across
    Level 1 -> Level 2 -> Level 3 escalations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

from src.config import BaselineConfig
from src.eye_fusion import HybridEyeStateFusion, HybridFusionConfig


@dataclass
class FrameMetricsInput:
    """Per-frame observation fed into DriverTemporalAnalyzer."""

    timestamp_sec: float
    has_face: bool
    ear_left: Optional[float] = None
    ear_right: Optional[float] = None
    mar: Optional[float] = None
    pitch_deg: Optional[float] = None
    yaw_deg: Optional[float] = None
    roll_deg: Optional[float] = None
    is_black_frame: bool = False
    # Extension hooks for ML integration (DMS-ML-03; remain default/None in EAR mode):
    svm_decision_score: Optional[float] = None
    svm_eye_label: Optional[int] = None
    active_mode: str = "ear"                     # "ear" | "svm" | "hybrid"
    external_eye_state: Optional[str] = None     # "OPEN" | "CLOSED" | "UNKNOWN" (when active_mode="svm")
    svm_left_label: str = ""
    svm_right_label: str = ""
    svm_left_margin: Optional[float] = None
    svm_right_margin: Optional[float] = None
    svm_agg_label: str = ""
    svm_agg_margin: Optional[float] = None
    svm_agg_reason: str = ""
    roi_quality_left: str = ""
    roi_quality_right: str = ""
    roi_reason_left: str = ""
    roi_reason_right: str = ""
    svm_infer_ms: Optional[float] = None
    # DMS-HYBRID-01 diagnostic fields (default empty in ear/svm modes for full backward compatibility)
    hybrid_reason: str = ""
    hybrid_ear_zone: str = ""
    hybrid_disagreement: bool = False
    ear_open_threshold: float = 0.0


@dataclass
class DriverStateSnapshot:
    """Decoupled per-frame state output (R01, R02, R03, DMS-BASE-03)."""

    timestamp_sec: float
    dt_sec: float
    tracking_status: str          # TRACKING_OK | TRACKING_LOST | CAMERA_BLACK_FRAME
    eye_state: str                # OPEN | CLOSED | UNKNOWN
    drowsiness_state: str         # NORMAL | PROLONGED_EYE_CLOSURE | DROWSINESS_WARNING | RECOVERING
    head_state: str               # NORMAL | DISTRACTION_WARNING | EXPERIMENTAL_DISABLED | UNKNOWN
    alert_level: int              # 0=None, 1=L1 (>=1.2s), 2=L2 (>=2.0s), 3=L3 (>=4.0s)
    ear_left: Optional[float]
    ear_right: Optional[float]
    ear_avg: Optional[float]
    ear_threshold: float
    mar: Optional[float]
    rel_pitch_deg: Optional[float]
    rel_yaw_deg: Optional[float]
    rel_roll_deg: Optional[float]
    observed_closed_sec: float    # Continuous observed CLOSED duration in current episode
    closure_evidence_sec: float   # Bounded hysteresis evidence (capped, resets on recovery)
    head_deviation_sec: float
    tracking_lost_sec: float
    blink_count: int
    event: str = ""
    stable_open_sec: float = 0.0
    episode_count: int = 0
    # DMS-ML-03 diagnostic & comparison fields (default values preserve backward compatibility)
    active_mode: str = "ear"
    ear_eye_state: str = "UNKNOWN"
    svm_left_label: str = ""
    svm_right_label: str = ""
    svm_left_margin: Optional[float] = None
    svm_right_margin: Optional[float] = None
    svm_agg_label: str = ""
    svm_agg_margin: Optional[float] = None
    svm_agg_reason: str = ""
    roi_quality_left: str = ""
    roi_quality_right: str = ""
    roi_reason_left: str = ""
    roi_reason_right: str = ""
    svm_infer_ms: Optional[float] = None
    # DMS-HYBRID-01 diagnostic fields (default empty in ear/svm modes for full backward compatibility)
    hybrid_reason: str = ""
    hybrid_ear_zone: str = ""
    hybrid_disagreement: bool = False
    ear_open_threshold: float = 0.0


class DriverTemporalAnalyzer:
    """Stateful, deterministic, timestamp-driven baseline analyzer."""

    def __init__(
        self,
        config: BaselineConfig,
        ear_threshold: float | None = None,
        neutral_head_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        hybrid_fusion: HybridEyeStateFusion | None = None,
        hybrid_use_ear_blink: bool = True,
    ) -> None:
        self.config = config
        self.ear_threshold = (
            float(ear_threshold) if ear_threshold is not None else float(config.ear_threshold_default)
        )
        self.neutral_pitch, self.neutral_yaw, self.neutral_roll = neutral_head_pose
        self._hybrid_fusion: HybridEyeStateFusion = (
            hybrid_fusion if hybrid_fusion is not None else HybridEyeStateFusion(HybridFusionConfig())
        )
        self._hybrid_use_ear_blink: bool = bool(hybrid_use_ear_blink)

        self._last_timestamp_sec: float | None = None
        self._last_eye_state: str = "UNKNOWN"
        self._last_ear_eye_state: str = "UNKNOWN"
        self._ear_observed_closed_sec: float = 0.0
        self._observed_closed_sec: float = 0.0
        self._closure_evidence_sec: float = 0.0
        self._stable_open_sec: float = 0.0
        self._in_alert_episode: bool = False
        self._head_deviation_sec: float = 0.0
        self._tracking_lost_sec: float = 0.0
        self._unknown_eye_sec: float = 0.0
        self._black_frame_sec: float = 0.0
        # Historical statistics (preserved across recoveries; cleared only on explicit reset())
        self._blink_count: int = 0
        self._episode_count: int = 0

    def reset(self, clear_history: bool = True) -> None:
        """Reset active temporal accumulators (and optionally historical counters)."""
        self._last_timestamp_sec = None
        self._last_eye_state = "UNKNOWN"
        self._last_ear_eye_state = "UNKNOWN"
        self._ear_observed_closed_sec = 0.0
        self._observed_closed_sec = 0.0
        self._closure_evidence_sec = 0.0
        self._stable_open_sec = 0.0
        self._in_alert_episode = False
        self._head_deviation_sec = 0.0
        self._tracking_lost_sec = 0.0
        self._unknown_eye_sec = 0.0
        self._black_frame_sec = 0.0
        self._hybrid_fusion.reset()
        if clear_history:
            self._blink_count = 0
            self._episode_count = 0

    def set_calibration(
        self,
        ear_threshold: float,
        neutral_head_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.ear_threshold = float(ear_threshold)
        self.neutral_pitch, self.neutral_yaw, self.neutral_roll = neutral_head_pose

    def _compute_dt(self, timestamp_sec: float) -> float:
        """Validate timestamp and return bounded elapsed seconds since previous frame."""
        if not math.isfinite(timestamp_sec) or timestamp_sec < 0.0:
            raise ValueError(f"Invalid timestamp_sec: {timestamp_sec}")

        if self._last_timestamp_sec is None:
            self._last_timestamp_sec = timestamp_sec
            return 0.0

        raw_dt = timestamp_sec - self._last_timestamp_sec
        if raw_dt < 0.0:
            raise ValueError(
                f"Non-monotonic timestamp_sec: {timestamp_sec} < previous {self._last_timestamp_sec}"
            )
        self._last_timestamp_sec = timestamp_sec
        if raw_dt == 0.0:
            return 0.0
        return min(raw_dt, self.config.max_dt_sec)

    def _classify_eye_ear(self, ear_avg: float | None) -> str:
        """Classify instantaneous eye state with EAR hysteresis margin."""
        if ear_avg is None or not math.isfinite(ear_avg):
            return "UNKNOWN"

        close_thresh = self.ear_threshold
        open_thresh = self.ear_threshold + self.config.ear_hysteresis_margin

        if self._last_ear_eye_state == "CLOSED":
            return "OPEN" if ear_avg >= open_thresh else "CLOSED"
        return "CLOSED" if ear_avg < close_thresh else "OPEN"

    def _eye_alert_level_from_evidence(self) -> int:
        if self._closure_evidence_sec >= self.config.severe_drowsiness_sec:
            return 3
        if self._closure_evidence_sec >= self.config.drowsiness_warning_sec:
            return 2
        if self._closure_evidence_sec >= self.config.prolonged_closure_sec:
            return 1
        return 0

    def update(self, obs: FrameMetricsInput) -> DriverStateSnapshot:
        """Advance temporal state by one frame observation."""
        dt = self._compute_dt(obs.timestamp_sec)
        event = ""

        if obs.is_black_frame:
            self._black_frame_sec += dt
        else:
            self._black_frame_sec = 0.0

        # --- Branch 1: Tracking & Eye State (R01, R03) ---
        ear_avg: float | None = None
        if obs.has_face and not obs.is_black_frame:
            valid_ears = [
                v for v in (obs.ear_left, obs.ear_right)
                if v is not None and math.isfinite(v)
            ]
            if valid_ears:
                ear_avg = float(sum(valid_ears) / len(valid_ears))

        eye_alert_level = 0
        mode = obs.active_mode if obs.active_mode in ("ear", "svm", "hybrid") else "ear"
        ear_eye_state = (
            self._classify_eye_ear(ear_avg)
            if (obs.has_face and not obs.is_black_frame and ear_avg is not None)
            else "UNKNOWN"
        )
        hybrid_reason = ""
        hybrid_ear_zone = ""
        hybrid_disagreement = False

        # In EAR/hybrid modes, missing face/black frame/invalid EAR is TRACKING_LOST.
        # In SVM mode, missing face or black frame is TRACKING_LOST; invalid ROI with a tracked
        # face keeps TRACKING_OK with eye_state=UNKNOWN (never silently falls back to EAR).
        tracking_lost = (
            (not obs.has_face)
            or obs.is_black_frame
            or (mode in ("ear", "hybrid") and ear_avg is None)
        )

        if tracking_lost:
            if (
                obs.is_black_frame
                and self._black_frame_sec >= self.config.black_frame_duration_sec
            ):
                tracking_status = "CAMERA_BLACK_FRAME"
                event = "camera_black_frame"
            else:
                tracking_status = "TRACKING_LOST"
                event = "tracking_lost"

            eye_state = "UNKNOWN"
            self._tracking_lost_sec += dt
            self._unknown_eye_sec += dt
            # UNKNOWN is NEVER treated as OPEN recovery or CLOSED closure (R03)
            self._stable_open_sec = 0.0
            self._observed_closed_sec = 0.0
            self._ear_observed_closed_sec = 0.0
            if self._tracking_lost_sec > self.config.tracking_lost_grace_sec:
                self._closure_evidence_sec = max(
                    0.0,
                    self._closure_evidence_sec - self.config.evidence_decay_lost_rate * dt,
                )
                if self._closure_evidence_sec == 0.0:
                    self._in_alert_episode = False
            self._head_deviation_sec = max(0.0, self._head_deviation_sec - dt)
            self._last_eye_state = "UNKNOWN"
            self._last_ear_eye_state = "UNKNOWN"
            self._hybrid_fusion.reset()
            drowsiness_state = "NORMAL"
            eye_alert_level = 0
        else:
            tracking_status = "TRACKING_OK"
            self._tracking_lost_sec = 0.0
            if mode == "svm":
                ext_state = obs.external_eye_state
                eye_state = ext_state if ext_state in ("OPEN", "CLOSED", "UNKNOWN") else "UNKNOWN"
            elif mode == "hybrid":
                svm_lbl = obs.svm_agg_label or (obs.external_eye_state or "UNKNOWN")
                svm_m = (
                    obs.svm_agg_margin
                    if obs.svm_agg_margin is not None
                    else obs.svm_decision_score
                )
                decision = self._hybrid_fusion.fuse_signals(
                    ear_eye_state=ear_eye_state,
                    ear_avg=ear_avg,
                    ear_threshold=self.ear_threshold,
                    svm_agg_label=svm_lbl,
                    svm_agg_margin=svm_m,
                )
                eye_state = decision.eye_state
                hybrid_reason = decision.reason_code
                hybrid_ear_zone = decision.ear_zone
                hybrid_disagreement = decision.disagreement
            else:
                eye_state = ear_eye_state

            # Canonical fast-blink tracking via EAR in hybrid mode (when enabled and not in alert episode)
            ear_blink_triggered = False
            if mode == "hybrid" and self._hybrid_use_ear_blink:
                if ear_eye_state == "CLOSED":
                    self._ear_observed_closed_sec += dt
                elif ear_eye_state == "OPEN":
                    if (
                        not self._in_alert_episode
                        and self._last_ear_eye_state == "CLOSED"
                        and self.config.blink_min_duration_sec
                        <= self._ear_observed_closed_sec
                        <= self.config.blink_max_duration_sec
                    ):
                        self._blink_count += 1
                        ear_blink_triggered = True
                    self._ear_observed_closed_sec = 0.0
                else:
                    self._ear_observed_closed_sec = 0.0

            if eye_state == "UNKNOWN":
                # R03: UNKNOWN eye state (e.g. invalid ROI or strong eye disagreement)
                # NEVER increments closure duration and NEVER acts as OPEN recovery.
                self._unknown_eye_sec += dt
                self._stable_open_sec = 0.0
                self._observed_closed_sec = 0.0
                if self._unknown_eye_sec > self.config.tracking_lost_grace_sec:
                    self._closure_evidence_sec = max(
                        0.0,
                        self._closure_evidence_sec - self.config.evidence_decay_lost_rate * dt,
                    )
                    if self._closure_evidence_sec == 0.0:
                        self._in_alert_episode = False
                drowsiness_state = "NORMAL"
                eye_alert_level = 0
                event = "blink_detected" if ear_blink_triggered else "eye_state_unknown"
            elif eye_state == "CLOSED":
                self._unknown_eye_sec = 0.0
                self._stable_open_sec = 0.0
                self._observed_closed_sec += dt
                self._closure_evidence_sec = min(
                    self.config.evidence_cap_sec,
                    self._closure_evidence_sec + dt,
                )
                eye_alert_level = self._eye_alert_level_from_evidence()

                if eye_alert_level >= 1 and not self._in_alert_episode:
                    self._in_alert_episode = True
                    self._episode_count += 1
                    event = "episode_started"

                if eye_alert_level >= 2:
                    drowsiness_state = "DROWSINESS_WARNING"
                elif eye_alert_level == 1:
                    drowsiness_state = "PROLONGED_EYE_CLOSURE"
                else:
                    drowsiness_state = "NORMAL"

            else:  # eye_state == "OPEN"
                self._unknown_eye_sec = 0.0
                # Valid open-eye evidence immediately stops scheduling new eye-closure alerts
                eye_alert_level = 0
                self._stable_open_sec += dt
                self._closure_evidence_sec = max(
                    0.0,
                    self._closure_evidence_sec - self.config.evidence_decay_open_rate * dt,
                )

                if self._in_alert_episode:
                    if self._stable_open_sec >= self.config.recovery_open_sec:
                        # Confirmed stable eye-open recovery: reset active closure & evidence cleanly
                        self._observed_closed_sec = 0.0
                        self._closure_evidence_sec = 0.0
                        self._in_alert_episode = False
                        drowsiness_state = "NORMAL"
                        event = "eye_recovery_confirmed"
                    else:
                        drowsiness_state = "RECOVERING"
                else:
                    if mode == "hybrid" and self._hybrid_use_ear_blink:
                        if ear_blink_triggered:
                            event = "blink_detected"
                    elif (
                        self._last_eye_state == "CLOSED"
                        and self.config.blink_min_duration_sec
                        <= self._observed_closed_sec
                        <= self.config.blink_max_duration_sec
                    ):
                        self._blink_count += 1
                        event = "blink_detected"
                    self._observed_closed_sec = 0.0
                    if self._stable_open_sec >= self.config.recovery_open_sec:
                        self._closure_evidence_sec = 0.0
                    drowsiness_state = "NORMAL"

            self._last_eye_state = eye_state
            self._last_ear_eye_state = ear_eye_state

        # --- Branch 3: Relative Head Pose State (R01, R05) ---
        rel_pitch = None if obs.pitch_deg is None else (obs.pitch_deg - self.neutral_pitch)
        rel_yaw = None if obs.yaw_deg is None else (obs.yaw_deg - self.neutral_yaw)
        rel_roll = None if obs.roll_deg is None else (obs.roll_deg - self.neutral_roll)

        if not obs.has_face or rel_pitch is None or rel_yaw is None:
            head_state = "UNKNOWN"
        elif not self.config.enable_head_pose_warning:
            head_state = "EXPERIMENTAL_DISABLED"
            self._head_deviation_sec = 0.0
        else:
            deviated = (
                abs(rel_yaw) > self.config.head_yaw_threshold_deg
                or abs(rel_pitch) > self.config.head_pitch_threshold_deg
            )
            if deviated:
                self._head_deviation_sec += dt
            else:
                self._head_deviation_sec = max(0.0, self._head_deviation_sec - 2.0 * dt)

            if self._head_deviation_sec >= self.config.head_distraction_sec:
                head_state = "DISTRACTION_WARNING"
            else:
                head_state = "NORMAL"

        # --- Priority Alert Aggregation (higher level wins) ---
        head_alert_level = 1 if head_state == "DISTRACTION_WARNING" else 0
        alert_level = max(eye_alert_level, head_alert_level)
        if not event:
            if eye_alert_level == 3:
                event = "drowsiness_warning_l3"
            elif eye_alert_level == 2:
                event = "drowsiness_warning_l2"
            elif eye_alert_level == 1:
                event = "prolonged_eye_closure_l1"
            elif head_alert_level == 1:
                event = "distraction_warning"

        return DriverStateSnapshot(
            timestamp_sec=obs.timestamp_sec,
            dt_sec=dt,
            tracking_status=tracking_status,
            eye_state=eye_state,
            drowsiness_state=drowsiness_state,
            head_state=head_state,
            alert_level=alert_level,
            ear_left=obs.ear_left,
            ear_right=obs.ear_right,
            ear_avg=ear_avg,
            ear_threshold=self.ear_threshold,
            mar=obs.mar,
            rel_pitch_deg=rel_pitch,
            rel_yaw_deg=rel_yaw,
            rel_roll_deg=rel_roll,
            observed_closed_sec=self._observed_closed_sec,
            closure_evidence_sec=self._closure_evidence_sec,
            head_deviation_sec=self._head_deviation_sec,
            tracking_lost_sec=self._tracking_lost_sec,
            blink_count=self._blink_count,
            event=event,
            stable_open_sec=self._stable_open_sec,
            episode_count=self._episode_count,
            active_mode=mode,
            ear_eye_state=ear_eye_state,
            svm_left_label=obs.svm_left_label,
            svm_right_label=obs.svm_right_label,
            svm_left_margin=obs.svm_left_margin,
            svm_right_margin=obs.svm_right_margin,
            svm_agg_label=obs.svm_agg_label,
            svm_agg_margin=obs.svm_agg_margin,
            svm_agg_reason=obs.svm_agg_reason,
            roi_quality_left=obs.roi_quality_left,
            roi_quality_right=obs.roi_quality_right,
            roi_reason_left=obs.roi_reason_left,
            roi_reason_right=obs.roi_reason_right,
            svm_infer_ms=obs.svm_infer_ms,
            hybrid_reason=hybrid_reason,
            hybrid_ear_zone=hybrid_ear_zone,
            hybrid_disagreement=hybrid_disagreement,
            ear_open_threshold=self.ear_threshold + self.config.ear_hysteresis_margin,
        )
