"""Real-time HOG + LinearSVC eye-state inference wrapper and two-eye aggregation (DMS-ML-03).

Design principles (Sections 2, 6, 7):
- Reuses src.eye_preprocessing and src.ml.model_bundle.EyeStateModelBundle directly
  (ZERO duplicated preprocessing logic).
- Loads the frozen local model artifact ONCE at initialization with mandatory SHA-256,
  metadata schema, feature_dim (800), and classes_ ([0, 1]) verification.
- Never silently falls back to EAR in pure SVM mode.
- Never reuses stale predictions from previous frames when current ROI is invalid.
- Never converts invalid ROI, NaN/Inf, or model errors into fake OPEN/CLOSED labels.
- LinearSVC decision_margin is a raw signed margin (positive -> CLOSED), NOT a probability.
- Includes a clean interface stub (EyeStateFusionAdapter) for future DMS-ML-04 Hybrid Fusion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any, Protocol

import numpy as np

from src.eye_preprocessing import InvalidEyeImageError, preprocess_eye_image
from src.eye_roi import DualEyeROIResult, EyeROIConfig, EyeROIResult, extract_dual_eye_rois
from src.ml.model_bundle import EyeStateModelBundle, LABEL_CLOSED, LABEL_OPEN, LABEL_TO_NAME


VALID_AGGREGATION_POLICIES: frozenset[str] = frozenset(
    {"mean_margin_conflict_guard", "mean_margin", "unknown_on_any_disagreement"}
)
VALID_SINGLE_EYE_POLICIES: frozenset[str] = frozenset({"unknown", "allow_single_eye"})


@dataclass(frozen=True)
class SVMEyeClassifierConfig:
    """Configuration for real-time frozen HOG + LinearSVC inference and two-eye aggregation."""

    model_path: str = "models/eye_state_svm.joblib"
    metadata_path: str = "models/eye_state_svm.metadata.json"
    verify_sha256: bool = True
    expected_feature_dim: int = 800
    batch_two_eyes: bool = True
    # Experimental two-eye aggregation policy
    aggregation_policy: str = "mean_margin_conflict_guard"
    single_eye_policy: str = "unknown"
    conflict_abs_margin: float = 0.25       # Experimental: opposite predictions both >= 0.25 -> UNKNOWN
    extreme_asymmetry_gap: float = 2.0      # Experimental: opposite predictions with gap >= 2.0 -> UNKNOWN

    def __post_init__(self) -> None:
        if self.aggregation_policy not in VALID_AGGREGATION_POLICIES:
            raise ValueError(
                f"Invalid aggregation_policy={self.aggregation_policy!r}. "
                f"Valid: {sorted(VALID_AGGREGATION_POLICIES)}"
            )
        if self.single_eye_policy not in VALID_SINGLE_EYE_POLICIES:
            raise ValueError(
                f"Invalid single_eye_policy={self.single_eye_policy!r}. "
                f"Valid: {sorted(VALID_SINGLE_EYE_POLICIES)}"
            )
        if self.expected_feature_dim <= 0:
            raise ValueError("expected_feature_dim must be > 0")
        if self.conflict_abs_margin < 0.0:
            raise ValueError("conflict_abs_margin must be >= 0")
        if self.extreme_asymmetry_gap <= 0.0:
            raise ValueError("extreme_asymmetry_gap must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EyeSVMOutput:
    """Per-eye real-time SVM classification output (margin is NOT a probability)."""

    side: str                       # "left" | "right"
    label: str                      # "OPEN" | "CLOSED" | "UNKNOWN"
    decision_margin: float | None   # Signed margin (>= threshold -> CLOSED)
    roi_valid: bool
    quality_status: str
    reason_code: str
    inference_latency_ms: float
    preprocess_ms: float = 0.0
    hog_ms: float = 0.0
    svm_ms: float = 0.0


@dataclass(frozen=True)
class DualEyeSVMOutput:
    """Frame-level two-eye SVM inference and aggregation result."""

    left: EyeSVMOutput
    right: EyeSVMOutput
    aggregate_label: str            # "OPEN" | "CLOSED" | "UNKNOWN"
    aggregate_margin: float | None  # Mean signed margin when computable, else None
    aggregation_reason: str
    total_inference_ms: float       # Preprocess + HOG + SVM (excluding ROI extraction)
    roi_extract_ms: float = 0.0
    preprocess_ms: float = 0.0
    hog_ms: float = 0.0
    svm_ms: float = 0.0


def aggregate_two_eye_svm(
    left: EyeSVMOutput,
    right: EyeSVMOutput,
    threshold: float = 0.0,
    config: SVMEyeClassifierConfig | None = None,
) -> tuple[str, float | None, str]:
    """Deterministic, documented two-eye aggregation policy (experimental).

    Returns (aggregate_label, aggregate_margin, reason_code).
    - Never uses naive hard AND between eyes.
    - Guards against single extreme margin dominating strong opposite-eye disagreement.
    - Respects explicit single_eye_policy ('unknown' by default vs 'allow_single_eye').
    """
    cfg = config if config is not None else SVMEyeClassifierConfig()
    l_ok = (
        left.roi_valid
        and left.label in ("OPEN", "CLOSED")
        and left.decision_margin is not None
        and math.isfinite(left.decision_margin)
    )
    r_ok = (
        right.roi_valid
        and right.label in ("OPEN", "CLOSED")
        and right.decision_margin is not None
        and math.isfinite(right.decision_margin)
    )

    if not l_ok and not r_ok:
        return "UNKNOWN", None, "BOTH_EYES_INVALID"

    if l_ok != r_ok:
        valid_eye = left if l_ok else right
        if cfg.single_eye_policy == "allow_single_eye":
            return valid_eye.label, valid_eye.decision_margin, f"SINGLE_EYE_ONLY_{valid_eye.side.upper()}"
        return "UNKNOWN", None, f"SINGLE_EYE_MISSING_{'RIGHT' if l_ok else 'LEFT'}"

    assert left.decision_margin is not None and right.decision_margin is not None
    lm = float(left.decision_margin)
    rm = float(right.decision_margin)
    mean_margin = 0.5 * (lm + rm)

    if left.label == right.label:
        return left.label, mean_margin, "BOTH_EYES_AGREE"

    # Eyes disagree (one OPEN, one CLOSED)
    policy = cfg.aggregation_policy
    if policy == "unknown_on_any_disagreement":
        return "UNKNOWN", mean_margin, "EYES_DISAGREE_UNKNOWN"

    if policy == "mean_margin_conflict_guard":
        gap = abs(lm - rm)
        if abs(lm - threshold) >= cfg.conflict_abs_margin and abs(rm - threshold) >= cfg.conflict_abs_margin:
            return "UNKNOWN", mean_margin, "EYES_DISAGREE_CONFLICT"
        if gap >= cfg.extreme_asymmetry_gap:
            return "UNKNOWN", mean_margin, "EYES_DISAGREE_ASYMMETRY"

    # Mild boundary disagreement or pure mean_margin policy
    agg_label = "CLOSED" if mean_margin >= float(threshold) else "OPEN"
    return agg_label, mean_margin, "MEAN_MARGIN_RESOLVED"


class EyeStateFusionAdapter(Protocol):
    """Interface stub for future DMS-ML-04 Hybrid EAR + SVM fusion (not implemented in ML-03)."""

    def fuse(
        self,
        ear_eye_state: str,
        ear_avg: float | None,
        ear_threshold: float,
        svm_output: DualEyeSVMOutput | None,
    ) -> tuple[str, str]:
        """Return (fused_eye_state, fusion_reason)."""
        ...


class RealTimeSVMEyeClassifier:
    """Single-load wrapper around the frozen EyeStateModelBundle for real-time frame inference."""

    def __init__(
        self,
        svm_config: SVMEyeClassifierConfig | None = None,
        roi_config: EyeROIConfig | None = None,
    ) -> None:
        self.svm_config = svm_config or SVMEyeClassifierConfig()
        self.roi_config = roi_config or EyeROIConfig()

        model_p = Path(self.svm_config.model_path)
        meta_p = Path(self.svm_config.metadata_path)
        self.bundle = EyeStateModelBundle.load(
            model_path=model_p,
            metadata_path=meta_p,
            verify_sha256=self.svm_config.verify_sha256,
        )
        if self.bundle.extractor.expected_feature_dim != int(self.svm_config.expected_feature_dim):
            raise ValueError(
                f"Frozen model feature_dim={self.bundle.extractor.expected_feature_dim} "
                f"!= expected {self.svm_config.expected_feature_dim}"
            )
        self._load_count: int = 1

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def model_sha256(self) -> str:
        return str(self.bundle.metadata.get("model_sha256", ""))

    @property
    def config_fingerprint(self) -> str:
        return self.bundle.extractor.config_fingerprint()

    @property
    def model_id(self) -> str:
        return str(self.bundle.metadata.get("model_id", "unknown"))

    @property
    def decision_threshold(self) -> float:
        return float(self.bundle.decision_threshold)

    def _invalid_eye_output(self, roi: EyeROIResult, reason_override: str | None = None) -> EyeSVMOutput:
        return EyeSVMOutput(
            side=roi.side,
            label="UNKNOWN",
            decision_margin=None,
            roi_valid=False,
            quality_status=roi.quality_status if reason_override is None else "ERROR",
            reason_code=reason_override if reason_override is not None else roi.reason_code,
            inference_latency_ms=0.0,
        )

    def _extract_feature_timed(self, roi: EyeROIResult) -> tuple[np.ndarray | None, float, float, str | None]:
        """Run shared preprocessing + HOG extraction on a single valid BGR eye ROI."""
        if not roi.roi_valid or roi.roi_bgr is None:
            return None, 0.0, 0.0, roi.reason_code
        try:
            t0 = time.perf_counter()
            pre = preprocess_eye_image(
                roi.roi_bgr,
                color_space="BGR",
                config=self.bundle.preprocessing_config,
            )
            t1 = time.perf_counter()
            feat = self.bundle.extractor.extract_from_preprocessed(pre)
            t2 = time.perf_counter()
            return feat, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, None
        except (InvalidEyeImageError, ValueError) as exc:
            return None, 0.0, 0.0, f"PREPROCESS_ERROR:{type(exc).__name__}"
        except Exception as exc:
            return None, 0.0, 0.0, f"FEATURE_ERROR:{type(exc).__name__}"

    def _score_to_eye_output(
        self,
        roi: EyeROIResult,
        score: float,
        pre_ms: float,
        hog_ms: float,
        svm_ms: float,
    ) -> EyeSVMOutput:
        if not math.isfinite(score):
            return self._invalid_eye_output(roi, reason_override="NON_FINITE_MARGIN")
        label_int = LABEL_CLOSED if score >= self.decision_threshold else LABEL_OPEN
        return EyeSVMOutput(
            side=roi.side,
            label=LABEL_TO_NAME[label_int],
            decision_margin=float(score),
            roi_valid=True,
            quality_status=roi.quality_status,
            reason_code=roi.reason_code,
            inference_latency_ms=round(pre_ms + hog_ms + svm_ms, 4),
            preprocess_ms=round(pre_ms, 4),
            hog_ms=round(hog_ms, 4),
            svm_ms=round(svm_ms, 4),
        )

    def predict_from_rois(self, dual_roi: DualEyeROIResult) -> DualEyeSVMOutput:
        """Classify left and right eye ROIs and apply deterministic two-eye aggregation."""
        t_start = time.perf_counter()

        feat_l, pre_l, hog_l, err_l = self._extract_feature_timed(dual_roi.left)
        feat_r, pre_r, hog_r, err_r = self._extract_feature_timed(dual_roi.right)

        svm_l_ms = 0.0
        svm_r_ms = 0.0
        out_l: EyeSVMOutput
        out_r: EyeSVMOutput

        if self.svm_config.batch_two_eyes and feat_l is not None and feat_r is not None:
            try:
                t_svm0 = time.perf_counter()
                batch = np.vstack((feat_l, feat_r))
                scores = self.bundle.decision_function_from_features(batch)
                t_svm_total = (time.perf_counter() - t_svm0) * 1000.0
                svm_l_ms = 0.5 * t_svm_total
                svm_r_ms = 0.5 * t_svm_total
                out_l = self._score_to_eye_output(dual_roi.left, float(scores[0]), pre_l, hog_l, svm_l_ms)
                out_r = self._score_to_eye_output(dual_roi.right, float(scores[1]), pre_r, hog_r, svm_r_ms)
            except Exception as exc:
                err_code = f"MODEL_ERROR:{type(exc).__name__}"
                out_l = self._invalid_eye_output(dual_roi.left, reason_override=err_code)
                out_r = self._invalid_eye_output(dual_roi.right, reason_override=err_code)
        else:
            # Independent single-eye predictions (when one eye invalid or batch_two_eyes=False)
            if feat_l is None:
                out_l = self._invalid_eye_output(dual_roi.left, reason_override=err_l)
            else:
                try:
                    t_s0 = time.perf_counter()
                    sc_l = float(self.bundle.decision_function_from_features(feat_l.reshape(1, -1))[0])
                    svm_l_ms = (time.perf_counter() - t_s0) * 1000.0
                    out_l = self._score_to_eye_output(dual_roi.left, sc_l, pre_l, hog_l, svm_l_ms)
                except Exception as exc:
                    out_l = self._invalid_eye_output(dual_roi.left, reason_override=f"MODEL_ERROR:{type(exc).__name__}")

            if feat_r is None:
                out_r = self._invalid_eye_output(dual_roi.right, reason_override=err_r)
            else:
                try:
                    t_s0 = time.perf_counter()
                    sc_r = float(self.bundle.decision_function_from_features(feat_r.reshape(1, -1))[0])
                    svm_r_ms = (time.perf_counter() - t_s0) * 1000.0
                    out_r = self._score_to_eye_output(dual_roi.right, sc_r, pre_r, hog_r, svm_r_ms)
                except Exception as exc:
                    out_r = self._invalid_eye_output(dual_roi.right, reason_override=f"MODEL_ERROR:{type(exc).__name__}")

        agg_label, agg_margin, agg_reason = aggregate_two_eye_svm(
            left=out_l,
            right=out_r,
            threshold=self.decision_threshold,
            config=self.svm_config,
        )
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 4)

        return DualEyeSVMOutput(
            left=out_l,
            right=out_r,
            aggregate_label=agg_label,
            aggregate_margin=round(agg_margin, 6) if agg_margin is not None else None,
            aggregation_reason=agg_reason,
            total_inference_ms=total_ms,
            roi_extract_ms=dual_roi.extraction_latency_ms,
            preprocess_ms=round(pre_l + pre_r, 4),
            hog_ms=round(hog_l + hog_r, 4),
            svm_ms=round(svm_l_ms + svm_r_ms, 4),
        )

    def predict_frame(
        self,
        raw_bgr_frame: np.ndarray,
        landmarks: list[Any] | None,
    ) -> tuple[DualEyeROIResult, DualEyeSVMOutput]:
        """Convenience method: extract anatomical Eye ROIs from raw BGR frame and classify."""
        dual_roi = extract_dual_eye_rois(raw_bgr_frame, landmarks, config=self.roi_config)
        svm_out = self.predict_from_rois(dual_roi)
        return dual_roi, svm_out
