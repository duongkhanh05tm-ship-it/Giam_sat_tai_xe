"""Canonical Hybrid EAR + Frozen HOG/LinearSVC eye-state fusion (DMS-HYBRID-01).

Single canonical owner used identically by:
- Real-time runtime pipeline (src/pipeline.py + src/temporal_detector.py).
- Offline RGB Dev/Test evaluation (src/evaluation/run_hybrid_dev_experiments.py).

Design & safety invariants (R01-R08, DMS-HYBRID-01):
- Frozen LinearSVC decision_margin is treated strictly as a raw signed margin
  (positive -> CLOSED, negative -> OPEN), NEVER as a probability.
- Deep EAR closure (ear_avg < deep_ear_ratio * close_threshold) is NEVER silently
  overridden by an SVM OPEN prediction, protecting prolonged-closure safety.
- SVM UNKNOWN (invalid ROI or strong left/right eye conflict/asymmetry) is NEVER
  converted into OPEN. In borderline EAR closure, SVM UNKNOWN yields UNKNOWN
  so ambiguous frames do not accumulate false closure evidence.
- EAR OPEN is preserved (never hard-OR'd with SVM CLOSED, which adds false alarms
  on RGB video).
- Optional temporal consistency confirmation (H4) maintains strictly bounded
  O(1) counter state and resets cleanly via reset().
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from src.svm_eye_classifier import DualEyeSVMOutput


VALID_HYBRID_POLICIES: frozenset[str] = frozenset(
    {
        "agreement_aware",               # H2: categorical EAR + SVM agreement
        "borderline_margin_aware",       # H3: deep EAR safety + borderline SVM margin moderation
        "temporal_consistency_aware",    # H4: H3 + k-frame consecutive SVM OPEN confirmation
    }
)


@dataclass(frozen=True)
class HybridFusionConfig:
    """Configurable, auditable parameters for EAR + Frozen SVM fusion."""

    policy: str = "borderline_margin_aware"
    # Deep EAR closure boundary as a ratio of calibrated EAR close_threshold:
    # ear_avg < deep_ear_ratio * ear_threshold => deep closure (SVM OPEN cannot veto).
    deep_ear_ratio: float = 0.75
    # Minimum negative SVM aggregate margin magnitude required to moderate a
    # borderline EAR=CLOSED frame to OPEN (raw signed margin <= -svm_open_veto_margin).
    svm_open_veto_margin: float = 0.25
    # Only used by policy="temporal_consistency_aware" (H4): number of consecutive
    # strong SVM OPEN frames required before moderating borderline EAR=CLOSED -> OPEN.
    temporal_open_confirm_frames: int = 3

    def __post_init__(self) -> None:
        if self.policy not in VALID_HYBRID_POLICIES:
            raise ValueError(
                f"Invalid hybrid fusion policy={self.policy!r}. "
                f"Valid: {sorted(VALID_HYBRID_POLICIES)}"
            )
        if not (0.30 <= float(self.deep_ear_ratio) <= 1.0):
            raise ValueError("deep_ear_ratio must be in [0.30, 1.0]")
        if not (0.0 <= float(self.svm_open_veto_margin) <= 5.0):
            raise ValueError("svm_open_veto_margin must be in [0.0, 5.0]")
        if int(self.temporal_open_confirm_frames) < 1 or int(self.temporal_open_confirm_frames) > 30:
            raise ValueError("temporal_open_confirm_frames must be in [1, 30]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HybridFusionDecision:
    """Explicit, inspectable per-frame Hybrid fusion output."""

    eye_state: str          # "OPEN" | "CLOSED" | "UNKNOWN"
    reason_code: str        # Machine-readable decision reason
    ear_zone: str           # "OPEN" | "BORDERLINE_CLOSED" | "DEEP_CLOSED" | "UNKNOWN"
    svm_label: str          # "OPEN" | "CLOSED" | "UNKNOWN"
    svm_margin: float | None
    disagreement: bool      # True when EAR and SVM disagree or SVM is UNKNOWN during EAR CLOSED


class HybridEyeStateFusion:
    """Deterministic canonical Hybrid EAR + SVM eye-state fusion engine."""

    def __init__(self, config: HybridFusionConfig | None = None) -> None:
        self.config = config if config is not None else HybridFusionConfig()
        # O(1) bounded streak counter for H4 (temporal_consistency_aware)
        self._consecutive_strong_svm_open: int = 0

    def reset(self) -> None:
        """Reset bounded temporal confirmation state (e.g. on calibration or session reset)."""
        self._consecutive_strong_svm_open = 0

    def _classify_ear_zone(
        self,
        ear_eye_state: str,
        ear_avg: float | None,
        ear_threshold: float,
    ) -> str:
        if ear_eye_state not in ("OPEN", "CLOSED") or ear_avg is None or not math.isfinite(ear_avg):
            return "UNKNOWN"
        if ear_eye_state == "OPEN":
            return "OPEN"
        deep_cutoff = float(self.config.deep_ear_ratio) * float(ear_threshold)
        if ear_avg < deep_cutoff:
            return "DEEP_CLOSED"
        return "BORDERLINE_CLOSED"

    def fuse_signals(
        self,
        *,
        ear_eye_state: str,
        ear_avg: float | None,
        ear_threshold: float,
        svm_agg_label: str,
        svm_agg_margin: float | None,
    ) -> HybridFusionDecision:
        """Fuse EAR state/value and aggregated SVM label/margin into a single eye state.

        Used directly by both offline evaluation and runtime so fusion logic is never duplicated.
        """
        svm_lbl = svm_agg_label if svm_agg_label in ("OPEN", "CLOSED", "UNKNOWN") else "UNKNOWN"
        svm_m = (
            float(svm_agg_margin)
            if (svm_agg_margin is not None and math.isfinite(svm_agg_margin))
            else None
        )
        ear_zone = self._classify_ear_zone(ear_eye_state, ear_avg, ear_threshold)

        strong_svm_open = (
            svm_lbl == "OPEN"
            and svm_m is not None
            and svm_m <= -float(self.config.svm_open_veto_margin)
        )
        if strong_svm_open:
            self._consecutive_strong_svm_open = min(self._consecutive_strong_svm_open + 1, 1000)
        else:
            self._consecutive_strong_svm_open = 0

        if ear_zone == "UNKNOWN":
            return HybridFusionDecision(
                eye_state="UNKNOWN",
                reason_code="EAR_UNKNOWN",
                ear_zone=ear_zone,
                svm_label=svm_lbl,
                svm_margin=svm_m,
                disagreement=False,
            )

        if ear_zone == "OPEN":
            if svm_lbl == "OPEN":
                return HybridFusionDecision("OPEN", "AGREE_OPEN", ear_zone, svm_lbl, svm_m, False)
            if svm_lbl == "CLOSED":
                return HybridFusionDecision(
                    "OPEN", "DISAGREE_EAR_OPEN_SVM_CLOSED", ear_zone, svm_lbl, svm_m, True
                )
            return HybridFusionDecision("OPEN", "EAR_OPEN_SVM_UNKNOWN", ear_zone, svm_lbl, svm_m, False)

        # From here: EAR is CLOSED (either DEEP_CLOSED or BORDERLINE_CLOSED)
        policy = self.config.policy

        if policy == "agreement_aware":
            # H2: Pure categorical agreement between EAR=CLOSED and SVM
            if svm_lbl == "CLOSED":
                return HybridFusionDecision("CLOSED", "AGREE_CLOSED", ear_zone, svm_lbl, svm_m, False)
            if svm_lbl == "OPEN":
                return HybridFusionDecision(
                    "UNKNOWN", "DISAGREE_EAR_CLOSED_SVM_OPEN", ear_zone, svm_lbl, svm_m, True
                )
            return HybridFusionDecision(
                "UNKNOWN", "EAR_CLOSED_SVM_UNKNOWN", ear_zone, svm_lbl, svm_m, True
            )

        # H3 (borderline_margin_aware) and H4 (temporal_consistency_aware)
        if ear_zone == "DEEP_CLOSED":
            # Safety invariant: deep geometric EAR closure is NEVER vetoed by SVM OPEN or UNKNOWN
            if svm_lbl == "CLOSED":
                return HybridFusionDecision("CLOSED", "AGREE_CLOSED_DEEP", ear_zone, svm_lbl, svm_m, False)
            if svm_lbl == "OPEN":
                return HybridFusionDecision(
                    "CLOSED", "DEEP_EAR_OVERRIDES_SVM_OPEN", ear_zone, svm_lbl, svm_m, True
                )
            return HybridFusionDecision(
                "CLOSED", "DEEP_EAR_CLOSED_SVM_UNKNOWN", ear_zone, svm_lbl, svm_m, True
            )

        # Borderline EAR closure (deep_ear_ratio * close_thr <= ear_avg < open_thr)
        if svm_lbl == "CLOSED":
            return HybridFusionDecision(
                "CLOSED", "AGREE_CLOSED_BORDERLINE", ear_zone, svm_lbl, svm_m, False
            )

        if svm_lbl == "UNKNOWN":
            # Never convert SVM UNKNOWN into OPEN; mark ambiguous borderline frame as UNKNOWN
            return HybridFusionDecision(
                "UNKNOWN", "BORDERLINE_EAR_SVM_UNKNOWN", ear_zone, svm_lbl, svm_m, True
            )

        # Borderline EAR=CLOSED + SVM=OPEN
        if strong_svm_open:
            if policy == "temporal_consistency_aware":
                if self._consecutive_strong_svm_open >= int(self.config.temporal_open_confirm_frames):
                    return HybridFusionDecision(
                        "OPEN",
                        "BORDERLINE_EAR_MODERATED_SVM_OPEN_STABLE",
                        ear_zone,
                        svm_lbl,
                        svm_m,
                        True,
                    )
                return HybridFusionDecision(
                    "UNKNOWN",
                    "BORDERLINE_EAR_SVM_OPEN_PENDING",
                    ear_zone,
                    svm_lbl,
                    svm_m,
                    True,
                )
            return HybridFusionDecision(
                "OPEN",
                "BORDERLINE_EAR_MODERATED_SVM_OPEN",
                ear_zone,
                svm_lbl,
                svm_m,
                True,
            )

        # Weak SVM OPEN margin near decision boundary (0 > margin > -svm_open_veto_margin)
        return HybridFusionDecision(
            "UNKNOWN",
            "BORDERLINE_EAR_WEAK_SVM_OPEN",
            ear_zone,
            svm_lbl,
            svm_m,
            True,
        )

    def fuse(
        self,
        ear_eye_state: str,
        ear_avg: float | None,
        ear_threshold: float,
        svm_output: DualEyeSVMOutput | None,
    ) -> tuple[str, str]:
        """Protocol-compatible adapter matching EyeStateFusionAdapter."""
        decision = self.fuse_signals(
            ear_eye_state=ear_eye_state,
            ear_avg=ear_avg,
            ear_threshold=ear_threshold,
            svm_agg_label=svm_output.aggregate_label if svm_output is not None else "UNKNOWN",
            svm_agg_margin=svm_output.aggregate_margin if svm_output is not None else None,
        )
        return decision.eye_state, decision.reason_code
