"""Serializable EyeStateModelBundle for HOG + LinearSVC with strict integrity checks.

Policy (DMS-ML-02 Sections 10 & 15):
- Label convention: OPEN = 0, CLOSED = 1 (CLOSED is positive class).
- LinearSVC.decision_function returns a signed margin, NEVER a probability.
- Verifies estimator.classes_ == [0, 1] so positive decision score always favors CLOSED (1).
- Validates metadata schema, feature_dim, label_mapping, and optional SHA-256 on load.
- Never silently returns OPEN/CLOSED on invalid image input (propagates InvalidEyeImageError).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.eye_preprocessing import EyePreprocessingConfig
from src.ml.feature_extractor import EyeFeatureExtractor, HOGConfig


BUNDLE_SCHEMA_VERSION = "dms_ml_02_svm_bundle_v1"
LABEL_OPEN = 0
LABEL_CLOSED = 1
LABEL_TO_NAME: dict[int, str] = {LABEL_OPEN: "OPEN", LABEL_CLOSED: "CLOSED"}
EXPECTED_LABEL_MAPPING: dict[str, int] = {"OPEN": LABEL_OPEN, "CLOSED": LABEL_CLOSED}


@dataclass(frozen=True)
class EyeStatePrediction:
    """Single eye-region prediction with raw signed LinearSVC margin (not a probability)."""

    label: int
    eye_state: str
    decision_score: float
    decision_threshold: float


def compute_artifact_sha256(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def extract_linear_svc(estimator: Any) -> LinearSVC:
    """Return the underlying LinearSVC from either a Pipeline or bare LinearSVC."""
    if isinstance(estimator, LinearSVC):
        return estimator
    if isinstance(estimator, Pipeline):
        last_step = estimator.steps[-1][1]
        if isinstance(last_step, LinearSVC):
            return last_step
    raise TypeError(f"Expected LinearSVC or Pipeline ending in LinearSVC, got {type(estimator).__name__}")


def verify_svm_classes_and_dim(estimator: Any, expected_feature_dim: int) -> None:
    """Verify binary class ordering [0, 1] and coefficient feature dimension."""
    svm = extract_linear_svc(estimator)
    if not hasattr(svm, "classes_") or not hasattr(svm, "coef_"):
        raise ValueError("LinearSVC estimator is not fitted (missing classes_ or coef_).")
    classes_list = [int(c) for c in svm.classes_]
    if classes_list != [LABEL_OPEN, LABEL_CLOSED]:
        raise ValueError(
            f"LinearSVC classes_ must be [0, 1] (OPEN=0, CLOSED=1) so positive margin favors CLOSED; "
            f"got {classes_list}"
        )
    coef_dim = int(svm.coef_.shape[1])
    if coef_dim != int(expected_feature_dim):
        raise ValueError(
            f"Feature dimension mismatch between extractor ({expected_feature_dim}) and "
            f"LinearSVC coef_ ({coef_dim})."
        )


class EyeStateModelBundle:
    """Self-validating bundle combining shared preprocessing, HOG config, and fitted LinearSVC."""

    def __init__(
        self,
        preprocessing_config: EyePreprocessingConfig,
        hog_config: HOGConfig,
        estimator: Pipeline | LinearSVC,
        decision_threshold: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.preprocessing_config = preprocessing_config
        self.hog_config = hog_config
        self.extractor = EyeFeatureExtractor(preprocessing_config, hog_config)
        self.estimator = estimator
        self.decision_threshold = float(decision_threshold)
        verify_svm_classes_and_dim(self.estimator, self.extractor.expected_feature_dim)

        base_meta: dict[str, Any] = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "label_mapping": dict(EXPECTED_LABEL_MAPPING),
            "positive_class": "CLOSED",
            "positive_label": LABEL_CLOSED,
            "classes": [LABEL_OPEN, LABEL_CLOSED],
            "decision_score_semantics": (
                "Signed LinearSVC margin (NOT a calibrated probability). "
                "Values >= decision_threshold predict CLOSED (1); values < decision_threshold predict OPEN (0)."
            ),
            "decision_threshold": self.decision_threshold,
            "feature_dim": self.extractor.expected_feature_dim,
            "preprocessing_config": self.preprocessing_config.to_dict(),
            "hog_config": self.hog_config.to_dict(),
            "config_fingerprint": self.extractor.config_fingerprint(),
        }
        if metadata:
            base_meta.update(metadata)
            # Enforce critical invariants after merge
            base_meta["schema_version"] = BUNDLE_SCHEMA_VERSION
            base_meta["label_mapping"] = dict(EXPECTED_LABEL_MAPPING)
            base_meta["classes"] = [LABEL_OPEN, LABEL_CLOSED]
            base_meta["feature_dim"] = self.extractor.expected_feature_dim
            base_meta["decision_threshold"] = self.decision_threshold
        self.metadata = base_meta

    def decision_function_from_features(self, X: np.ndarray) -> np.ndarray:
        """Compute signed LinearSVC decision margins (positive -> CLOSED=1) from 2D feature matrix."""
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != self.extractor.expected_feature_dim:
            raise ValueError(
                f"Expected feature dim {self.extractor.expected_feature_dim}, got {arr.shape[1]}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature matrix contains NaN or Inf values.")
        scores = np.asarray(self.estimator.decision_function(arr), dtype=np.float64).reshape(-1)
        return scores

    def predict_from_features(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (predicted_labels_int32, decision_scores_float64) using decision_threshold."""
        scores = self.decision_function_from_features(X)
        preds = (scores >= self.decision_threshold).astype(np.int32)
        return preds, scores

    def predict_eye_image(self, image: np.ndarray, color_space: str) -> EyeStatePrediction:
        """Classify a single eye image (GRAY/BGR/RGB) via shared preprocessing + HOG + LinearSVC."""
        feat = self.extractor.extract_from_image(image, color_space=color_space)
        preds, scores = self.predict_from_features(feat.reshape(1, -1))
        label = int(preds[0])
        score = float(scores[0])
        return EyeStatePrediction(
            label=label,
            eye_state=LABEL_TO_NAME[label],
            decision_score=score,
            decision_threshold=self.decision_threshold,
        )

    def save(
        self,
        model_path: str | Path,
        metadata_path: str | Path,
    ) -> dict[str, Any]:
        """Persist joblib payload and JSON metadata (including computed model SHA-256)."""
        m_path = Path(model_path)
        meta_path = Path(metadata_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "preprocessing_config": self.preprocessing_config.to_dict(),
            "hog_config": self.hog_config.to_dict(),
            "decision_threshold": self.decision_threshold,
            "label_mapping": dict(EXPECTED_LABEL_MAPPING),
            "feature_dim": self.extractor.expected_feature_dim,
            "estimator": self.estimator,
        }
        joblib.dump(payload, m_path, compress=3)
        model_sha256 = compute_artifact_sha256(m_path)

        meta_out = dict(self.metadata)
        meta_out["model_filename"] = m_path.name
        meta_out["model_size_bytes"] = m_path.stat().st_size
        meta_out["model_sha256"] = model_sha256
        self.metadata = meta_out

        meta_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
        return meta_out

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        metadata_path: str | Path,
        verify_sha256: bool = True,
    ) -> "EyeStateModelBundle":
        """Load and validate a serialized EyeStateModelBundle from trusted local artifacts."""
        m_path = Path(model_path)
        meta_path = Path(metadata_path)
        if not m_path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {m_path}")
        if not meta_path.is_file():
            raise FileNotFoundError(f"Model metadata not found: {meta_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("schema_version") != BUNDLE_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible metadata schema_version: expected {BUNDLE_SCHEMA_VERSION!r}, "
                f"got {meta.get('schema_version')!r}"
            )
        if meta.get("label_mapping") != EXPECTED_LABEL_MAPPING:
            raise ValueError(
                f"Invalid label_mapping in metadata: expected {EXPECTED_LABEL_MAPPING}, "
                f"got {meta.get('label_mapping')}"
            )

        if verify_sha256:
            expected_sha = meta.get("model_sha256")
            if not expected_sha:
                raise ValueError("Metadata missing required 'model_sha256' for integrity verification.")
            actual_sha = compute_artifact_sha256(m_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Model SHA-256 integrity mismatch: expected {expected_sha}, got {actual_sha}"
                )

        payload = joblib.load(m_path)
        if not isinstance(payload, dict) or payload.get("schema_version") != BUNDLE_SCHEMA_VERSION:
            raise ValueError("Loaded joblib payload has invalid or incompatible schema_version.")
        if payload.get("label_mapping") != EXPECTED_LABEL_MAPPING:
            raise ValueError("Loaded joblib payload has invalid label_mapping.")

        pre_cfg = EyePreprocessingConfig.from_dict(payload["preprocessing_config"])
        hog_cfg = HOGConfig.from_dict(payload["hog_config"])
        threshold = float(payload["decision_threshold"])
        estimator = payload["estimator"]

        # Cross-check metadata vs payload consistency
        if pre_cfg.to_dict() != meta.get("preprocessing_config"):
            raise ValueError("Preprocessing config mismatch between metadata JSON and joblib payload.")
        if hog_cfg.to_dict() != meta.get("hog_config"):
            raise ValueError("HOG config mismatch between metadata JSON and joblib payload.")
        if int(payload.get("feature_dim", -1)) != int(meta.get("feature_dim", -2)):
            raise ValueError("feature_dim mismatch between metadata JSON and joblib payload.")

        bundle = cls(
            preprocessing_config=pre_cfg,
            hog_config=hog_cfg,
            estimator=estimator,
            decision_threshold=threshold,
            metadata=meta,
        )
        if bundle.extractor.expected_feature_dim != int(meta["feature_dim"]):
            raise ValueError(
                f"Computed feature_dim {bundle.extractor.expected_feature_dim} != metadata {meta['feature_dim']}"
            )
        return bundle
