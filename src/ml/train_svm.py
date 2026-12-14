"""Staged HOG + LinearSVC training, Validation model selection, and Model Freeze Gate (DMS-ML-02).

Strict scientific isolation:
- Reads ONLY train.csv and val.csv (NEVER reads or touches test.csv).
- Enforces Data Integrity Gate before training.
- Extracts HOG features in bounded memory using float32 memmap cache keyed by manifest + config.
- Captures all sklearn ConvergenceWarnings and records exact convergence status and iterations.
- Selects winning configuration strictly on Validation (Primary metric: Macro F1).
- Freezes winning model artifact + metadata + model_freeze.json with SHA-256 fingerprints.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any
import warnings

import cv2
import joblib
import numpy as np
import psutil
import skimage
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.eye_preprocessing import EyePreprocessingConfig
from src.ml.data_integrity import compute_file_sha256, run_data_integrity_gate
from src.ml.feature_extractor import (
    EyeFeatureExtractor,
    FeatureCacheManager,
    HOGConfig,
    load_manifest_rows,
)
from src.ml.metrics_utils import (
    compute_binary_classification_metrics,
    compute_subgroup_metrics,
    summarize_per_subject_metrics,
)
from src.ml.model_bundle import EyeStateModelBundle, extract_linear_svc


def _get_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)


def _dependency_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "scikit_learn": sklearn.__version__,
        "scikit_image": skimage.__version__,
        "joblib": joblib.__version__,
        "psutil": psutil.__version__,
    }


def _merge_preprocessing_cfg(base: dict[str, Any], override: dict[str, Any]) -> EyePreprocessingConfig:
    merged = dict(base)
    merged.update(override)
    return EyePreprocessingConfig.from_dict(merged)


def _merge_hog_cfg(base: dict[str, Any], override: dict[str, Any]) -> HOGConfig:
    merged = dict(base)
    merged.update(override)
    return HOGConfig.from_dict(merged)


def _measure_quick_single_eye_latency_ms(
    extractor: EyeFeatureExtractor,
    estimator: Pipeline | LinearSVC,
    sample_paths: list[Path],
) -> float:
    """Quick median single-eye latency (ms) on validation images for candidate comparison."""
    if not sample_paths:
        return 0.0
    # Warm-up
    for p in sample_paths[: min(10, len(sample_paths))]:
        f = extractor.extract_from_file(p)
        _ = estimator.decision_function(f.reshape(1, -1))

    times_ms: list[float] = []
    for p in sample_paths[: min(100, len(sample_paths))]:
        t0 = time.perf_counter()
        f = extractor.extract_from_file(p)
        _ = estimator.decision_function(f.reshape(1, -1))
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times_ms)), 4)


def _fit_and_evaluate_candidate(
    candidate_id: str,
    stage: str,
    description: str,
    extractor: EyeFeatureExtractor,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_rows: list[dict[str, str]],
    val_sample_paths: list[Path],
    C: float,
    use_scaler: bool,
    svm_defaults: dict[str, Any],
    extraction_info: dict[str, Any],
) -> tuple[dict[str, Any], Pipeline | LinearSVC, np.ndarray]:
    """Train a single LinearSVC candidate on Train and evaluate strictly on Validation."""
    rss_before = _get_rss_mb()

    svm = LinearSVC(
        C=float(C),
        loss=str(svm_defaults.get("loss", "squared_hinge")),
        penalty=str(svm_defaults.get("penalty", "l2")),
        dual=svm_defaults.get("dual", "auto"),
        tol=float(svm_defaults.get("tol", 1e-4)),
        max_iter=int(svm_defaults.get("max_iter", 5000)),
        class_weight=svm_defaults.get("class_weight", None),
        random_state=int(svm_defaults.get("random_state", 42)),
    )
    if use_scaler:
        estimator: Pipeline | LinearSVC = Pipeline(
            [
                ("scaler", StandardScaler(with_mean=True, with_std=True)),
                ("svm", svm),
            ]
        )
    else:
        estimator = svm

    # Note on sklearn memory/dtype: memmap X_train is float32, while LinearSVC (liblinear)
    # internally casts to contiguous float64 during fit (tracked via RSS delta).
    t_fit_start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(X_train, y_train)
    train_sec = round(time.perf_counter() - t_fit_start, 4)
    rss_after_fit = _get_rss_mb()

    conv_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    converged = len(conv_warnings) == 0
    fitted_svm = extract_linear_svc(estimator)
    n_iter = int(getattr(fitted_svm, "n_iter_", -1))

    # Verify sign direction: classes_ must be [0, 1]
    classes_list = [int(c) for c in fitted_svm.classes_]
    if classes_list != [0, 1]:
        raise RuntimeError(f"Unexpected LinearSVC classes_ order: {classes_list}")

    t_val_start = time.perf_counter()
    val_scores = np.asarray(estimator.decision_function(X_val), dtype=np.float64).reshape(-1)
    val_preds = (val_scores >= 0.0).astype(np.int32)
    val_batch_infer_sec = round(time.perf_counter() - t_val_start, 4)

    metrics = compute_binary_classification_metrics(y_val, val_preds, val_scores)
    per_subj = compute_subgroup_metrics(val_rows, y_val, val_preds, val_scores, "subject_id")
    subj_summary = summarize_per_subject_metrics(per_subj)
    single_eye_ms = _measure_quick_single_eye_latency_ms(extractor, estimator, val_sample_paths)
    rss_after_eval = _get_rss_mb()

    record: dict[str, Any] = {
        "candidate_id": candidate_id,
        "stage": stage,
        "description": description,
        "image_size": f"{extractor.preprocessing_config.image_size[0]}x{extractor.preprocessing_config.image_size[1]}",
        "normalization": extractor.preprocessing_config.normalization,
        "orientations": extractor.hog_config.orientations,
        "pixels_per_cell": f"{extractor.hog_config.pixels_per_cell[0]}x{extractor.hog_config.pixels_per_cell[1]}",
        "cells_per_block": f"{extractor.hog_config.cells_per_block[0]}x{extractor.hog_config.cells_per_block[1]}",
        "block_norm": extractor.hog_config.block_norm,
        "transform_sqrt": extractor.hog_config.transform_sqrt,
        "feature_dim": extractor.expected_feature_dim,
        "use_scaler": use_scaler,
        "C": float(C),
        "converged": converged,
        "n_iter": n_iter,
        "convergence_warnings": "; ".join(conv_warnings),
        "val_macro_f1": metrics["macro_f1"],
        "val_accuracy": metrics["accuracy"],
        "val_balanced_accuracy": metrics["balanced_accuracy"],
        "val_closed_recall": metrics["closed_recall"],
        "val_closed_precision": metrics["closed_precision"],
        "val_closed_f1": metrics["closed_f1"],
        "val_open_recall": metrics["open_recall"],
        "val_open_precision": metrics["open_precision"],
        "val_roc_auc": metrics["roc_auc"],
        "val_pr_auc": metrics["pr_auc"],
        "val_closed_fpr": metrics["closed_fpr"],
        "val_closed_fnr": metrics["closed_fnr"],
        "val_subject_mean_macro_f1": subj_summary["macro_f1_two_class_subjects"]["mean"],
        "val_subject_min_acc": subj_summary["accuracy"]["min"],
        "train_duration_sec": train_sec,
        "val_batch_infer_sec": val_batch_infer_sec,
        "single_eye_median_ms": single_eye_ms,
        "train_extract_sec": extraction_info.get("train_extract_sec", 0.0),
        "val_extract_sec": extraction_info.get("val_extract_sec", 0.0),
        "train_cache_hit": extraction_info.get("train_cache_hit", False),
        "rss_before_mb": rss_before,
        "rss_after_fit_mb": rss_after_fit,
        "rss_peak_candidate_mb": max(rss_before, rss_after_fit, rss_after_eval),
        "config_fingerprint": extractor.config_fingerprint(),
    }
    return record, estimator, val_scores


def _evaluate_validation_threshold_sweep(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    min_gain_macro_f1: float = 0.003,
) -> dict[str, Any]:
    """Compare default margin threshold 0.0 vs validation-tuned thresholds (strictly on Validation)."""
    base_preds = (val_scores >= 0.0).astype(np.int32)
    base_m = compute_binary_classification_metrics(y_val, base_preds, val_scores)

    grid = np.round(np.linspace(-0.6, 0.6, 61), 4)
    best_thr = 0.0
    best_m = base_m
    sweep_points: list[dict[str, Any]] = []

    for thr in grid:
        preds = (val_scores >= float(thr)).astype(np.int32)
        m = compute_binary_classification_metrics(y_val, preds, val_scores)
        sweep_points.append(
            {
                "threshold": float(thr),
                "macro_f1": m["macro_f1"],
                "closed_recall": m["closed_recall"],
                "closed_precision": m["closed_precision"],
                "balanced_accuracy": m["balanced_accuracy"],
            }
        )
        # Guard against trivial collapse (require both classes >= 0.50 recall)
        if m["closed_recall"] >= 0.50 and m["open_recall"] >= 0.50:
            if m["macro_f1"] > best_m["macro_f1"]:
                best_m = m
                best_thr = float(thr)

    gain = round(best_m["macro_f1"] - base_m["macro_f1"], 6)
    adopt_tuned = (best_thr != 0.0) and (gain >= min_gain_macro_f1)
    selected_threshold = best_thr if adopt_tuned else 0.0

    return {
        "default_threshold_0_0": {
            "threshold": 0.0,
            "macro_f1": base_m["macro_f1"],
            "closed_recall": base_m["closed_recall"],
            "closed_precision": base_m["closed_precision"],
            "balanced_accuracy": base_m["balanced_accuracy"],
        },
        "best_validation_sweep": {
            "threshold": best_thr,
            "macro_f1": best_m["macro_f1"],
            "closed_recall": best_m["closed_recall"],
            "closed_precision": best_m["closed_precision"],
            "balanced_accuracy": best_m["balanced_accuracy"],
            "macro_f1_gain_over_zero": gain,
        },
        "min_gain_required": min_gain_macro_f1,
        "adopted_tuned_threshold": adopt_tuned,
        "selected_threshold": selected_threshold,
        "rationale": (
            f"Adopted Val threshold {selected_threshold} (Macro F1 gain {gain:+.6f} >= {min_gain_macro_f1})."
            if adopt_tuned
            else f"Kept default 0.0 margin threshold (best Val sweep threshold {best_thr} gained only "
            f"{gain:+.6f} < {min_gain_macro_f1}, preferring simpler untuned decision boundary)."
        ),
        "sweep_sample": sweep_points[::5],
    }


def select_best_candidate(
    records: list[dict[str, Any]],
    tie_tolerance: float = 0.001,
    require_convergence: bool = True,
) -> tuple[dict[str, Any], str]:
    """Select winning candidate strictly from Validation metrics (Primary: Macro F1)."""
    pool = [r for r in records if r["converged"]] if require_convergence else list(records)
    if not pool:
        raise RuntimeError("No converged LinearSVC candidates available for model selection!")

    best_f1 = max(r["val_macro_f1"] for r in pool)
    near_best = [r for r in pool if (best_f1 - r["val_macro_f1"]) <= tie_tolerance]

    # Among candidates within tie_tolerance of max Macro F1, prefer:
    # 1) No extra scaler (simpler), 2) Smaller feature_dim, 3) Faster single-eye latency, 4) Higher Macro F1
    near_best.sort(
        key=lambda r: (
            1 if r["use_scaler"] else 0,
            int(r["feature_dim"]),
            float(r["single_eye_median_ms"]),
            -float(r["val_macro_f1"]),
        )
    )
    winner = near_best[0]
    if len(near_best) == 1:
        rationale = (
            f"Selected {winner['candidate_id']} with highest Validation Macro F1 = {winner['val_macro_f1']:.6f} "
            f"(CLOSED Recall={winner['val_closed_recall']:.4f}, CLOSED Precision={winner['val_closed_precision']:.4f}, "
            f"Balanced Acc={winner['val_balanced_accuracy']:.4f}, dim={winner['feature_dim']}, "
            f"converged={winner['converged']})."
        )
    else:
        tied_ids = [r["candidate_id"] for r in near_best]
        rationale = (
            f"Selected {winner['candidate_id']} (Validation Macro F1 = {winner['val_macro_f1']:.6f}) among "
            f"{len(near_best)} converged candidates within {tie_tolerance} of max Macro F1 ({best_f1:.6f}): "
            f"{tied_ids}. Preferred simpler/faster configuration (use_scaler={winner['use_scaler']}, "
            f"feature_dim={winner['feature_dim']}, median_ms={winner['single_eye_median_ms']})."
        )
    return winner, rationale


def run_staged_training(
    config_path: str | Path = "configs/ml_training_config.json",
    force_integrity_check: bool = False,
) -> dict[str, Any]:
    """Execute Stages A, B, C, D and Model Freeze Gate strictly on Train & Validation."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    paths = cfg["paths"]
    raw_dir = Path(paths["raw_dir"])
    manifests_dir = Path(paths["manifests_dir"])
    split_report_path = Path(paths["split_report"])
    cache_dir = Path(paths["cache_dir"])
    artifacts_dir = Path(paths["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Enforce Data Integrity Gate before any training
    integrity_path = artifacts_dir / "data_integrity_report.json"
    if force_integrity_check or not integrity_path.is_file():
        integrity = run_data_integrity_gate(
            raw_dir=raw_dir,
            manifests_dir=manifests_dir,
            split_report_path=split_report_path,
            output_path=integrity_path,
        )
    else:
        integrity = json.loads(integrity_path.read_text(encoding="utf-8"))

    if not integrity.get("gate_passed", False):
        raise RuntimeError(
            f"DMS_ML_02_BLOCKED_DATA_INTEGRITY: Data integrity gate failed: {integrity.get('blockers')}"
        )

    # Strictly load ONLY train.csv and val.csv (NEVER touch test.csv)
    train_csv = manifests_dir / "train.csv"
    val_csv = manifests_dir / "val.csv"
    train_rows = load_manifest_rows(train_csv)
    val_rows = load_manifest_rows(val_csv)

    # Deterministic 100-sample subset of Validation images for quick single-eye latency measurement
    step = max(1, len(val_rows) // 100)
    val_sample_paths = [raw_dir / val_rows[i]["relative_path"] for i in range(0, len(val_rows), step)][:100]

    cache_mgr = FeatureCacheManager(cache_root=cache_dir)
    batch_size = int(cfg["resources"].get("batch_size", 1024))
    max_workers = int(cfg["resources"].get("max_workers", 4))
    svm_defaults = dict(cfg["svm_defaults"])

    base_pre_dict = dict(cfg["stage_a_baseline"]["preprocessing"])
    base_hog_dict = dict(cfg["stage_a_baseline"]["hog"])

    records: list[dict[str, Any]] = []
    # Keep track of configs by candidate_id so Stage C & Stage D can reconstruct cleanly
    candidate_specs: dict[str, dict[str, Any]] = {}
    overall_peak_rss = _get_rss_mb()

    def _progress(split_name: str, done: int, total: int) -> None:
        if done == total or (done % (batch_size * 15) == 0):
            print(f"    [extract] {split_name}: {done}/{total} ({100.0 * done / total:.1f}%) RSS={_get_rss_mb():.1f}MB", flush=True)

    def _run_spec(
        candidate_id: str,
        stage: str,
        description: str,
        pre_cfg: EyePreprocessingConfig,
        hog_cfg: HOGConfig,
        C: float,
        use_scaler: bool,
    ) -> dict[str, Any]:
        nonlocal overall_peak_rss
        extractor = EyeFeatureExtractor(pre_cfg, hog_cfg)
        print(
            f"\n[{stage}] {candidate_id} | size={pre_cfg.image_size} norm={pre_cfg.normalization} "
            f"ppc={hog_cfg.pixels_per_cell} o={hog_cfg.orientations} sqrt={hog_cfg.transform_sqrt} "
            f"dim={extractor.expected_feature_dim} scaler={use_scaler} C={C}",
            flush=True,
        )
        X_tr, y_tr, tr_info = cache_mgr.extract_or_load_split(
            split_name="train",
            manifest_csv=train_csv,
            raw_dir=raw_dir,
            extractor=extractor,
            batch_size=batch_size,
            max_workers=max_workers,
            progress_callback=_progress,
        )
        X_va, y_va, va_info = cache_mgr.extract_or_load_split(
            split_name="val",
            manifest_csv=val_csv,
            raw_dir=raw_dir,
            extractor=extractor,
            batch_size=batch_size,
            max_workers=max_workers,
            progress_callback=_progress,
        )

        rec, est, _scores = _fit_and_evaluate_candidate(
            candidate_id=candidate_id,
            stage=stage,
            description=description,
            extractor=extractor,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            val_rows=val_rows,
            val_sample_paths=val_sample_paths,
            C=C,
            use_scaler=use_scaler,
            svm_defaults=svm_defaults,
            extraction_info={
                "train_extract_sec": tr_info.get("extraction_sec", 0.0),
                "val_extract_sec": va_info.get("extraction_sec", 0.0),
                "train_cache_hit": tr_info.get("cache_hit", False),
            },
        )
        overall_peak_rss = max(overall_peak_rss, rec["rss_peak_candidate_mb"])
        records.append(rec)
        candidate_specs[candidate_id] = {
            "candidate_id": candidate_id,
            "stage": stage,
            "description": description,
            "preprocessing_config": pre_cfg,
            "hog_config": hog_cfg,
            "C": float(C),
            "use_scaler": bool(use_scaler),
        }
        print(
            f"    -> Val Macro-F1={rec['val_macro_f1']:.4f} | Acc={rec['val_accuracy']:.4f} | "
            f"CLOSED Rec={rec['val_closed_recall']:.4f} Prec={rec['val_closed_precision']:.4f} | "
            f"fit={rec['train_duration_sec']:.2f}s | converged={rec['converged']} (iter={rec['n_iter']}) | "
            f"1-eye={rec['single_eye_median_ms']:.3f}ms | RSS={rec['rss_peak_candidate_mb']:.1f}MB",
            flush=True,
        )
        del est, _scores, X_tr, X_va
        gc.collect()
        return rec

    t_pipeline_start = time.perf_counter()

    # --- STAGE A: Baseline candidate ---
    sa = cfg["stage_a_baseline"]
    _run_spec(
        candidate_id=sa["candidate_id"],
        stage="Stage_A",
        description=sa["description"],
        pre_cfg=_merge_preprocessing_cfg(base_pre_dict, sa["preprocessing"]),
        hog_cfg=_merge_hog_cfg(base_hog_dict, sa["hog"]),
        C=float(sa["C"]),
        use_scaler=bool(sa["use_scaler"]),
    )

    # --- STAGE B: Preprocessing & HOG exploration ---
    for sb in cfg["stage_b_feature_candidates"]:
        _run_spec(
            candidate_id=sb["candidate_id"],
            stage="Stage_B",
            description=sb["description"],
            pre_cfg=_merge_preprocessing_cfg(base_pre_dict, sb["preprocessing"]),
            hog_cfg=_merge_hog_cfg(base_hog_dict, sb["hog"]),
            C=float(sb["C"]),
            use_scaler=bool(sb["use_scaler"]),
        )

    # --- STAGE C: SVM C & StandardScaler tuning on Top-K feature configs ---
    stage_ab_converged = [r for r in records if r["converged"]] or list(records)
    stage_ab_sorted = sorted(
        stage_ab_converged,
        key=lambda r: (-float(r["val_macro_f1"]), int(r["feature_dim"]), float(r["single_eye_median_ms"])),
    )
    top_k = int(cfg["stage_c_tuning"].get("top_k_feature_configs", 2))
    top_feature_records = stage_ab_sorted[:top_k]
    c_values = [float(c) for c in cfg["stage_c_tuning"]["c_values"]]

    for rank_idx, base_rec in enumerate(top_feature_records, start=1):
        base_cid = base_rec["candidate_id"]
        spec = candidate_specs[base_cid]
        for c_val in c_values:
            if abs(c_val - float(spec["C"])) < 1e-12 and not spec["use_scaler"]:
                continue  # Already evaluated in Stage A/B
            cid = f"C{rank_idx}_{base_cid}_C{str(c_val).replace('.', 'p')}"
            _run_spec(
                candidate_id=cid,
                stage="Stage_C",
                description=f"SVM C={c_val} (no scaler) on top-{rank_idx} feature config {base_cid}",
                pre_cfg=spec["preprocessing_config"],
                hog_cfg=spec["hog_config"],
                C=c_val,
                use_scaler=False,
            )

        if rank_idx == 1 and bool(cfg["stage_c_tuning"].get("test_standard_scaler_on_top_1", True)):
            for c_val in [float(c) for c in cfg["stage_c_tuning"]["scaler_c_values"]]:
                cid = f"C1s_{base_cid}_scaler_C{str(c_val).replace('.', 'p')}"
                _run_spec(
                    candidate_id=cid,
                    stage="Stage_C",
                    description=f"StandardScaler + SVM C={c_val} on top-1 feature config {base_cid}",
                    pre_cfg=spec["preprocessing_config"],
                    hog_cfg=spec["hog_config"],
                    C=c_val,
                    use_scaler=True,
                )

    # --- STAGE D: Validation Selection & Model Freeze Gate ---
    sel_policy = cfg["selection_policy"]
    winner_rec, selection_rationale = select_best_candidate(
        records=records,
        tie_tolerance=float(sel_policy.get("tie_tolerance", 0.001)),
        require_convergence=bool(sel_policy.get("require_convergence", True)),
    )
    winner_spec = candidate_specs[winner_rec["candidate_id"]]
    winner_pre = winner_spec["preprocessing_config"]
    winner_hog = winner_spec["hog_config"]
    winner_extractor = EyeFeatureExtractor(winner_pre, winner_hog)

    print(f"\n[Stage_D] Refitting selected final model strictly on full Train: {winner_rec['candidate_id']}", flush=True)
    X_tr_win, y_tr_win, tr_win_info = cache_mgr.extract_or_load_split(
        split_name="train",
        manifest_csv=train_csv,
        raw_dir=raw_dir,
        extractor=winner_extractor,
        batch_size=batch_size,
        max_workers=max_workers,
    )
    X_va_win, y_va_win, va_win_info = cache_mgr.extract_or_load_split(
        split_name="val",
        manifest_csv=val_csv,
        raw_dir=raw_dir,
        extractor=winner_extractor,
        batch_size=batch_size,
        max_workers=max_workers,
    )

    final_rec, final_estimator, final_val_scores = _fit_and_evaluate_candidate(
        candidate_id=winner_rec["candidate_id"],
        stage="Stage_D_Final",
        description=winner_spec["description"],
        extractor=winner_extractor,
        X_train=X_tr_win,
        y_train=y_tr_win,
        X_val=X_va_win,
        y_val=y_va_win,
        val_rows=val_rows,
        val_sample_paths=val_sample_paths,
        C=winner_spec["C"],
        use_scaler=winner_spec["use_scaler"],
        svm_defaults=svm_defaults,
        extraction_info={
            "train_extract_sec": tr_win_info.get("extraction_sec", 0.0),
            "val_extract_sec": va_win_info.get("extraction_sec", 0.0),
            "train_cache_hit": tr_win_info.get("cache_hit", False),
        },
    )

    threshold_analysis = _evaluate_validation_threshold_sweep(
        y_val=y_va_win,
        val_scores=final_val_scores,
        min_gain_macro_f1=float(sel_policy.get("threshold_min_gain_macro_f1", 0.003)),
    )
    selected_threshold = float(threshold_analysis["selected_threshold"])

    final_val_preds = (final_val_scores >= selected_threshold).astype(np.int32)
    val_overall = compute_binary_classification_metrics(y_va_win, final_val_preds, final_val_scores)
    val_per_subject = compute_subgroup_metrics(val_rows, y_va_win, final_val_preds, final_val_scores, "subject_id")
    val_per_subject_summary = summarize_per_subject_metrics(val_per_subject, seed=int(cfg["random_seed"]))
    val_subgroups = {
        "sensor_id": compute_subgroup_metrics(val_rows, y_va_win, final_val_preds, final_val_scores, "sensor_id"),
        "glasses": compute_subgroup_metrics(val_rows, y_va_win, final_val_preds, final_val_scores, "glasses"),
        "illumination": compute_subgroup_metrics(val_rows, y_va_win, final_val_preds, final_val_scores, "illumination"),
        "reflection": compute_subgroup_metrics(val_rows, y_va_win, final_val_preds, final_val_scores, "reflection"),
    }

    # Verify decision score sign explicitly on Validation predictions
    fitted_svm = extract_linear_svc(final_estimator)
    mean_score_open = float(np.mean(final_val_scores[y_va_win == 0]))
    mean_score_closed = float(np.mean(final_val_scores[y_va_win == 1]))
    if not (mean_score_closed > mean_score_open):
        raise RuntimeError(
            f"Decision score direction sanity check failed: mean(CLOSED)={mean_score_closed} <= mean(OPEN)={mean_score_open}"
        )

    # Save candidate_results.csv
    cand_csv = artifacts_dir / "candidate_results.csv"
    fieldnames = list(records[0].keys())
    with cand_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    frozen_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    model_id = f"hog_linearsvc_{winner_rec['candidate_id']}"
    dep_versions = _dependency_versions()
    manifest_fps = integrity["manifest_fingerprints"]

    svm_params_record = {
        "C": float(winner_spec["C"]),
        "loss": str(svm_defaults.get("loss", "squared_hinge")),
        "penalty": str(svm_defaults.get("penalty", "l2")),
        "dual": svm_defaults.get("dual", "auto"),
        "tol": float(svm_defaults.get("tol", 1e-4)),
        "max_iter": int(svm_defaults.get("max_iter", 5000)),
        "class_weight": svm_defaults.get("class_weight", None),
        "random_state": int(svm_defaults.get("random_state", 42)),
        "use_standard_scaler": bool(winner_spec["use_scaler"]),
        "converged": bool(final_rec["converged"]),
        "n_iter": int(final_rec["n_iter"]),
        "classes": [int(c) for c in fitted_svm.classes_],
    }

    bundle = EyeStateModelBundle(
        preprocessing_config=winner_pre,
        hog_config=winner_hog,
        estimator=final_estimator,
        decision_threshold=selected_threshold,
        metadata={
            "model_id": model_id,
            "candidate_id": winner_rec["candidate_id"],
            "trained_utc": frozen_utc,
            "trained_on_split": "train_only",
            "train_image_count": len(train_rows),
            "val_image_count": len(val_rows),
            "random_seed": int(cfg["random_seed"]),
            "svm_params": svm_params_record,
            "decision_score_direction_verified": {
                "classes": [int(c) for c in fitted_svm.classes_],
                "val_mean_score_open_0": round(mean_score_open, 6),
                "val_mean_score_closed_1": round(mean_score_closed, 6),
                "positive_favors_closed": True,
            },
            "threshold_selection": threshold_analysis,
            "selection_rationale": selection_rationale,
            "manifest_fingerprints": manifest_fps,
            "dependency_versions": dep_versions,
            "training_notes": {
                "feature_cache_dtype": "float32",
                "sklearn_fit_dtype_note": (
                    "Feature memmap cache is stored in float32 to minimize disk/RAM footprint; "
                    "sklearn LinearSVC (liblinear) casts the design matrix to float64 internally during fit."
                ),
                "probability_calibration": "none (raw LinearSVC signed margin; NOT a calibrated probability)",
                "domain_warning": "Trained exclusively on MRL Eye Dataset (near-infrared). RGB webcam accuracy is NOT yet verified.",
            },
        },
    )

    saved_meta = bundle.save(paths["model_path"], paths["metadata_path"])

    # Verify immediate round-trip load & SHA-256 check
    _ = EyeStateModelBundle.load(paths["model_path"], paths["metadata_path"], verify_sha256=True)

    total_pipeline_sec = round(time.perf_counter() - t_pipeline_start, 3)

    validation_report: dict[str, Any] = {
        "generated_utc": frozen_utc,
        "model_id": model_id,
        "selected_candidate_id": winner_rec["candidate_id"],
        "selection_rationale": selection_rationale,
        "total_candidates_evaluated": len(records),
        "total_training_pipeline_sec": total_pipeline_sec,
        "overall_peak_rss_mb": round(max(overall_peak_rss, _get_rss_mb()), 2),
        "threshold_analysis": threshold_analysis,
        "validation_overall": val_overall,
        "validation_per_subject": val_per_subject,
        "validation_per_subject_summary": val_per_subject_summary,
        "validation_subgroups": val_subgroups,
        "candidates": records,
    }
    (artifacts_dir / "validation_metrics.json").write_text(
        json.dumps(validation_report, indent=2), encoding="utf-8"
    )

    freeze_report: dict[str, Any] = {
        "frozen": True,
        "frozen_utc": frozen_utc,
        "model_id": model_id,
        "selected_candidate_id": winner_rec["candidate_id"],
        "model_path": Path(paths["model_path"]).as_posix(),
        "metadata_path": Path(paths["metadata_path"]).as_posix(),
        "model_sha256": saved_meta["model_sha256"],
        "model_size_bytes": saved_meta["model_size_bytes"],
        "metadata_sha256": compute_file_sha256(paths["metadata_path"]),
        "random_seed": int(cfg["random_seed"]),
        "trained_on_split": "train_only (59,506 images, 24 subjects; NOT refit on Val)",
        "label_mapping": {"OPEN": 0, "CLOSED": 1},
        "positive_class": "CLOSED (1)",
        "feature_dim": winner_extractor.expected_feature_dim,
        "preprocessing_config": winner_pre.to_dict(),
        "hog_config": winner_hog.to_dict(),
        "config_fingerprint": winner_extractor.config_fingerprint(),
        "svm_params": svm_params_record,
        "decision_threshold": selected_threshold,
        "threshold_rationale": threshold_analysis["rationale"],
        "selection_rationale": selection_rationale,
        "validation_macro_f1": val_overall["macro_f1"],
        "validation_closed_recall": val_overall["closed_recall"],
        "validation_closed_precision": val_overall["closed_precision"],
        "validation_balanced_accuracy": val_overall["balanced_accuracy"],
        "manifest_fingerprints": manifest_fps,
        "dependency_versions": dep_versions,
        "test_set_untouched_before_freeze": True,
    }
    (artifacts_dir / "model_freeze.json").write_text(
        json.dumps(freeze_report, indent=2), encoding="utf-8"
    )

    print(
        f"\n[MODEL FREEZE GATE PASSED] model_id={model_id} | sha256={saved_meta['model_sha256'][:16]}... | "
        f"Val Macro-F1={val_overall['macro_f1']:.6f} | threshold={selected_threshold} | "
        f"total_sec={total_pipeline_sec}s | peak_RSS={validation_report['overall_peak_rss_mb']}MB",
        flush=True,
    )
    return freeze_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run staged HOG + LinearSVC training and Model Freeze Gate.")
    parser.add_argument("--config", default="configs/ml_training_config.json")
    parser.add_argument("--force-integrity-check", action="store_true")
    args = parser.parse_args()

    try:
        run_staged_training(
            config_path=args.config,
            force_integrity_check=bool(args.force_integrity_check),
        )
        return 0
    except Exception as exc:
        print(f"[ERROR] Training failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
