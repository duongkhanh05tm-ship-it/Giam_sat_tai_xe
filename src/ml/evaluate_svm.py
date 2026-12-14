"""Locked Test evaluation, offline inference benchmark, and chart generator (DMS-ML-02).

Strict scientific isolation:
- Refuses to execute unless artifacts/ml/model_freeze.json exists with frozen=True.
- Verifies SHA-256 of models/eye_state_svm.joblib against BOTH model_freeze.json and metadata JSON.
- Verifies test.csv SHA-256 against the frozen manifest fingerprint.
- Evaluates ONLY the single frozen model on the locked Test set (12,667 images, 5 subjects).
- Runs offline single-eye and two-eye latency benchmarks (preprocessing, HOG, SVM, end-to-end).
- Generates data-backed evaluation charts in artifacts/ml/charts/ (never commits raw eye images).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import skimage
import sklearn
from sklearn.metrics import precision_recall_curve, roc_curve

from src.eye_preprocessing import load_eye_image_file, preprocess_eye_image
from src.ml.data_integrity import compute_file_sha256
from src.ml.feature_extractor import FeatureCacheManager, load_manifest_rows
from src.ml.metrics_utils import (
    compute_binary_classification_metrics,
    compute_subgroup_metrics,
    summarize_per_subject_metrics,
)
from src.ml.model_bundle import EyeStateModelBundle


def run_offline_inference_benchmark(
    bundle: EyeStateModelBundle,
    raw_dir: Path,
    test_rows: list[dict[str, str]],
    warmup_iterations: int = 50,
    num_samples: int = 500,
) -> dict[str, Any]:
    """Benchmark offline eye-patch classification latency (single-eye & two-eye)."""
    n_total = len(test_rows)
    n_bench = min(int(num_samples), n_total)
    step = max(1, n_total // max(n_bench, 1))
    selected_paths = [raw_dir / test_rows[i]["relative_path"] for i in range(0, n_total, step)][:n_bench]

    # Pre-load only the small benchmark subset into memory to measure pure compute latency
    # separately from disk I/O (representing an already-cropped eye ROI from a live frame).
    loaded_images = [load_eye_image_file(p) for p in selected_paths]

    # Warm-up iterations
    n_warm = min(int(warmup_iterations), len(loaded_images))
    for i in range(n_warm):
        img, cs = loaded_images[i % len(loaded_images)]
        _ = bundle.predict_eye_image(img, color_space=cs)

    pre_ms: list[float] = []
    hog_ms: list[float] = []
    svm_ms: list[float] = []
    e2e_single_ms: list[float] = []

    for img, cs in loaded_images:
        t0 = time.perf_counter()
        pre = preprocess_eye_image(img, color_space=cs, config=bundle.preprocessing_config)
        t1 = time.perf_counter()
        feat = bundle.extractor.extract_from_preprocessed(pre)
        t2 = time.perf_counter()
        _preds, _scores = bundle.predict_from_features(feat.reshape(1, -1))
        t3 = time.perf_counter()

        pre_ms.append((t1 - t0) * 1000.0)
        hog_ms.append((t2 - t1) * 1000.0)
        svm_ms.append((t3 - t2) * 1000.0)
        e2e_single_ms.append((t3 - t0) * 1000.0)

    # Two-eye sequential latency (left + right eye ROI per frame)
    two_eye_ms: list[float] = []
    n_pairs = len(loaded_images) // 2
    for i in range(n_pairs):
        img_l, cs_l = loaded_images[2 * i]
        img_r, cs_r = loaded_images[2 * i + 1]
        t0 = time.perf_counter()
        _ = bundle.predict_eye_image(img_l, color_space=cs_l)
        _ = bundle.predict_eye_image(img_r, color_space=cs_r)
        t1 = time.perf_counter()
        two_eye_ms.append((t1 - t0) * 1000.0)

    def _summarize(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean_ms": round(float(np.mean(a)), 4),
            "median_ms": round(float(np.median(a)), 4),
            "p95_ms": round(float(np.percentile(a, 95)), 4),
            "min_ms": round(float(np.min(a)), 4),
            "max_ms": round(float(np.max(a)), 4),
        }

    return {
        "benchmarked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": bundle.metadata.get("model_id", "unknown"),
        "scope_note": (
            "Offline eye-patch classification benchmark ONLY (pre-decoded eye crops in RAM). "
            "Does NOT include camera capture, MediaPipe FaceLandmarker inference, Eye ROI cropping, "
            "HUD rendering, or audio scheduling; do NOT convert directly to full webcam pipeline FPS."
        ),
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "scikit_image": skimage.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "warmup_iterations": n_warm,
        "single_eye_samples": len(loaded_images),
        "two_eye_pair_samples": n_pairs,
        "single_eye_latency": {
            "preprocessing": _summarize(pre_ms),
            "hog_extraction": _summarize(hog_ms),
            "svm_prediction": _summarize(svm_ms),
            "end_to_end_single_eye": _summarize(e2e_single_ms),
        },
        "two_eye_sequential_latency": _summarize(two_eye_ms),
    }


def generate_evaluation_charts(
    validation_metrics_path: Path,
    candidate_csv_path: Path,
    test_report: dict[str, Any],
    y_test: np.ndarray,
    test_scores: np.ndarray,
    charts_dir: Path,
) -> list[Path]:
    """Generate real data-backed evaluation charts with full titles, units, split & model ID."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    model_id = str(test_report["model_id"])
    created: list[Path] = []

    cand_df = pd.read_csv(candidate_csv_path)

    # 1. Validation Candidate Comparison (Macro F1 & CLOSED Recall)
    fig, ax = plt.subplots(figsize=(12, 6))
    df_sorted = cand_df.sort_values("val_macro_f1", ascending=True)
    y_pos = np.arange(len(df_sorted))
    ax.barh(y_pos - 0.18, df_sorted["val_macro_f1"], height=0.35, label="Macro F1", color="#264653")
    ax.barh(y_pos + 0.18, df_sorted["val_closed_recall"], height=0.35, label="CLOSED Recall", color="#e76f51")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted["candidate_id"], fontsize=8)
    ax.set_xlabel("Score (0.0 - 1.0)")
    ax.set_ylabel("Candidate Configuration")
    ax.set_xlim(max(0.0, float(df_sorted[["val_macro_f1", "val_closed_recall"]].min().min()) - 0.05), 1.01)
    ax.set_title(f"Validation Candidate Comparison (Split: Validation, 12,654 images)\nSelected Model: {model_id}")
    ax.legend(loc="lower right")
    plt.tight_layout()
    p1 = charts_dir / "01_validation_candidate_comparison.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    created.append(p1)

    # 2. Precision / Recall / F1 Comparison of Top-6 Validation Candidates
    fig, ax = plt.subplots(figsize=(11, 5.5))
    top6 = cand_df.sort_values("val_macro_f1", ascending=False).head(6)
    x = np.arange(len(top6))
    w = 0.24
    ax.bar(x - w, top6["val_closed_precision"], width=w, label="CLOSED Precision", color="#2a9d8f")
    ax.bar(x, top6["val_closed_recall"], width=w, label="CLOSED Recall", color="#e76f51")
    ax.bar(x + w, top6["val_macro_f1"], width=w, label="Macro F1", color="#264653")
    ax.set_xticks(x)
    ax.set_xticklabels(top6["candidate_id"], rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_xlabel("Top-6 Validation Candidates")
    ax.set_ylim(max(0.0, float(top6[["val_closed_precision", "val_closed_recall", "val_macro_f1"]].min().min()) - 0.05), 1.02)
    ax.set_title(f"Precision / Recall / Macro F1 Comparison (Split: Validation)\nSelected Model: {model_id}")
    ax.legend()
    plt.tight_layout()
    p2 = charts_dir / "02_validation_prf_comparison.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    created.append(p2)

    # 3. Training Duration & Single-Eye Inference Latency Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    df_time = cand_df.sort_values("train_duration_sec", ascending=True)
    y_t = np.arange(len(df_time))
    axes[0].barh(y_t, df_time["train_duration_sec"], color="#457b9d")
    axes[0].set_yticks(y_t)
    axes[0].set_yticklabels(df_time["candidate_id"], fontsize=7.5)
    axes[0].set_xlabel("LinearSVC Fit Duration (seconds)")
    axes[0].set_title("Training Duration on Full Train (59,506 imgs)")

    df_lat = cand_df.sort_values("single_eye_median_ms", ascending=True)
    y_l = np.arange(len(df_lat))
    axes[1].barh(y_l, df_lat["single_eye_median_ms"], color="#f4a261")
    axes[1].set_yticks(y_l)
    axes[1].set_yticklabels(df_lat["candidate_id"], fontsize=7.5)
    axes[1].set_xlabel("Median Single-Eye Latency (ms)")
    axes[1].set_title("Offline Single-Eye Latency (Preprocess + HOG + SVM)")

    fig.suptitle(f"Efficiency Comparison Across Candidates (Split: Train/Validation | Model: {model_id})", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = charts_dir / "03_training_and_latency_comparison.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    created.append(p3)

    # 4. Locked Test Confusion Matrix
    cm_info = test_report["test_overall"]["confusion_matrix"]
    cm = np.array(cm_info["matrix"], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, label="Image Count")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted OPEN (0)", "Predicted CLOSED (1)"])
    ax.set_yticklabels(["Actual OPEN (0)", "Actual CLOSED (1)"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    total_cm = int(np.sum(cm))
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = 100.0 * cm[i, j] / max(total_cm, 1)
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({pct:.2f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
                fontsize=11,
            )
    ax.set_title(
        f"Confusion Matrix — Locked Test Set (12,667 images, 5 subjects)\n"
        f"Model: {model_id} | Macro F1={test_report['test_overall']['macro_f1']:.4f}"
    )
    plt.tight_layout()
    p4 = charts_dir / "04_test_confusion_matrix.png"
    fig.savefig(p4, dpi=140)
    plt.close(fig)
    created.append(p4)

    # 5. Locked Test ROC & Precision-Recall Curves
    fpr, tpr, _ = roc_curve(y_test, test_scores)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, test_scores)
    roc_auc = test_report["test_overall"]["roc_auc"]
    pr_auc = test_report["test_overall"]["pr_auc"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, color="#264653", lw=2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="#999999", linestyle="--", lw=1, label="Random Classifier")
    axes[0].set_xlabel("False Positive Rate (OPEN predicted CLOSED)")
    axes[0].set_ylabel("True Positive Rate (CLOSED Recall)")
    axes[0].set_title("ROC Curve (Positive Class: CLOSED=1)")
    axes[0].legend(loc="lower right")

    axes[1].plot(rec_curve, prec_curve, color="#e76f51", lw=2, label=f"PR Curve (AP = {pr_auc:.4f})")
    axes[1].set_xlabel("Recall (CLOSED=1)")
    axes[1].set_ylabel("Precision (CLOSED=1)")
    axes[1].set_title("Precision-Recall Curve (Positive Class: CLOSED=1)")
    axes[1].legend(loc="lower left")

    fig.suptitle(f"Threshold-Independent Ranking Curves — Locked Test Set\nModel: {model_id}", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    p5 = charts_dir / "05_test_roc_pr_curves.png"
    fig.savefig(p5, dpi=140)
    plt.close(fig)
    created.append(p5)

    # 6. Locked Test Per-Subject Performance
    per_subj = test_report["test_per_subject"]
    subjs = sorted(per_subj.keys())
    x_s = np.arange(len(subjs))
    s_acc = [per_subj[s]["accuracy"] for s in subjs]
    s_f1 = [per_subj[s]["macro_f1"] for s in subjs]
    s_rec = [per_subj[s]["closed_recall"] for s in subjs]
    s_lbls = [f"{s}\n(n={per_subj[s]['support_total']:,})" for s in subjs]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    w = 0.25
    ax.bar(x_s - w, s_acc, width=w, label="Accuracy", color="#457b9d")
    ax.bar(x_s, s_f1, width=w, label="Macro F1", color="#264653")
    ax.bar(x_s + w, s_rec, width=w, label="CLOSED Recall", color="#e76f51")
    for idx_i in range(len(subjs)):
        ax.text(x_s[idx_i], s_f1[idx_i] + 0.012, f"{s_f1[idx_i]:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x_s)
    ax.set_xticklabels(s_lbls)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Test Subject ID (with Image Support)")
    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_title(f"Per-Subject Performance — Locked Test Set (5 Independent Subjects)\nModel: {model_id}")
    ax.legend(loc="lower right")
    plt.tight_layout()
    p6 = charts_dir / "06_test_per_subject_performance.png"
    fig.savefig(p6, dpi=140)
    plt.close(fig)
    created.append(p6)

    # 7. Locked Test Subgroup Performance (Sensor, Glasses, Illumination)
    subgroups = test_report["test_subgroups"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    sg_specs = [
        ("sensor_id", {"01": "RealSense (01)", "02": "IDS (02)", "03": "Aptina (03)"}, "By Sensor"),
        ("glasses", {"0": "No Glasses (0)", "1": "Glasses (1)"}, "By Glasses"),
        ("illumination", {"0": "Bad Light (0)", "1": "Good Light (1)"}, "By Illumination"),
    ]
    for ax, (field, mapping, title) in zip(axes, sg_specs):
        grp_data = subgroups.get(field, {})
        keys = [k for k in mapping.keys() if k in grp_data]
        xs = np.arange(len(keys))
        f1s = [grp_data[k]["macro_f1"] for k in keys]
        recs = [grp_data[k]["closed_recall"] for k in keys]
        lbls = [f"{mapping[k]}\n(n={grp_data[k]['support_total']:,})" for k in keys]
        ax.bar(xs - 0.18, f1s, width=0.34, label="Macro F1", color="#264653")
        ax.bar(xs + 0.18, recs, width=0.34, label="CLOSED Recall", color="#e76f51")
        for idx_k in range(len(keys)):
            ax.text(xs[idx_k] - 0.18, f1s[idx_k] + 0.012, f"{f1s[idx_k]:.3f}", ha="center", fontsize=8)
            ax.text(xs[idx_k] + 0.18, recs[idx_k] + 0.012, f"{recs[idx_k]:.3f}", ha="center", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels(lbls, fontsize=8.5)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Score (0.0 - 1.0)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(f"Subgroup Performance — Locked Test Set (12,667 images, 5 subjects)\nModel: {model_id}", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    p7 = charts_dir / "07_test_subgroup_performance.png"
    fig.savefig(p7, dpi=140)
    plt.close(fig)
    created.append(p7)

    return created


def run_locked_test_evaluation(config_path: str | Path = "configs/ml_training_config.json") -> dict[str, Any]:
    """Verify Model Freeze Gate, evaluate frozen model ONCE on locked Test, benchmark, and plot."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    paths = cfg["paths"]
    raw_dir = Path(paths["raw_dir"])
    manifests_dir = Path(paths["manifests_dir"])
    artifacts_dir = Path(paths["artifacts_dir"])
    cache_dir = Path(paths["cache_dir"])

    freeze_path = artifacts_dir / "model_freeze.json"
    if not freeze_path.is_file():
        raise FileNotFoundError(
            f"Model Freeze Gate report not found at {freeze_path}. Run train_svm.py first."
        )
    freeze_report = json.loads(freeze_path.read_text(encoding="utf-8"))
    if not freeze_report.get("frozen", False):
        raise RuntimeError("Model Freeze Gate is not locked (`frozen != True`). Aborting Test evaluation.")

    # Verify model artifact integrity against both metadata.json and model_freeze.json
    model_path = Path(paths["model_path"])
    metadata_path = Path(paths["metadata_path"])
    bundle = EyeStateModelBundle.load(model_path, metadata_path, verify_sha256=True)

    actual_model_sha = compute_file_sha256(model_path)
    if actual_model_sha != freeze_report.get("model_sha256"):
        raise RuntimeError(
            f"Frozen model SHA-256 mismatch: freeze={freeze_report.get('model_sha256')} vs actual={actual_model_sha}"
        )

    # Verify locked test.csv fingerprint matches freeze report
    test_csv = manifests_dir / "test.csv"
    actual_test_sha = compute_file_sha256(test_csv)
    expected_test_sha = freeze_report["manifest_fingerprints"]["test.csv"]["sha256"]
    if actual_test_sha != expected_test_sha:
        raise RuntimeError(
            f"Locked test.csv SHA-256 mismatch: freeze={expected_test_sha} vs actual={actual_test_sha}"
        )

    test_rows = load_manifest_rows(test_csv)
    cache_mgr = FeatureCacheManager(cache_root=cache_dir)
    batch_size = int(cfg["resources"].get("batch_size", 1024))
    max_workers = int(cfg["resources"].get("max_workers", 4))

    print(f"[Locked Test Evaluation] Extracting/loading features for frozen model {freeze_report['model_id']}...", flush=True)
    X_test, y_test, test_cache_info = cache_mgr.extract_or_load_split(
        split_name="test",
        manifest_csv=test_csv,
        raw_dir=raw_dir,
        extractor=bundle.extractor,
        batch_size=batch_size,
        max_workers=max_workers,
    )

    t0 = time.perf_counter()
    y_pred, test_scores = bundle.predict_from_features(X_test)
    batch_infer_sec = round(time.perf_counter() - t0, 4)

    test_overall = compute_binary_classification_metrics(y_test, y_pred, test_scores)
    test_per_subject = compute_subgroup_metrics(test_rows, y_test, y_pred, test_scores, "subject_id")
    test_per_subject_summary = summarize_per_subject_metrics(
        test_per_subject, seed=int(cfg["random_seed"])
    )
    test_subgroups = {
        "sensor_id": compute_subgroup_metrics(test_rows, y_test, y_pred, test_scores, "sensor_id"),
        "glasses": compute_subgroup_metrics(test_rows, y_test, y_pred, test_scores, "glasses"),
        "illumination": compute_subgroup_metrics(test_rows, y_test, y_pred, test_scores, "illumination"),
        "reflection": compute_subgroup_metrics(test_rows, y_test, y_pred, test_scores, "reflection"),
        "gender_code": compute_subgroup_metrics(test_rows, y_test, y_pred, test_scores, "gender_code"),
    }

    eval_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    test_report: dict[str, Any] = {
        "evaluated_utc": eval_utc,
        "model_id": freeze_report["model_id"],
        "selected_candidate_id": freeze_report["selected_candidate_id"],
        "model_sha256": actual_model_sha,
        "test_csv_sha256": actual_test_sha,
        "decision_threshold": bundle.decision_threshold,
        "label_convention": {"OPEN": 0, "CLOSED": 1, "positive_class": "CLOSED"},
        "test_batch_infer_sec": batch_infer_sec,
        "test_feature_extract_sec": test_cache_info.get("extraction_sec", 0.0),
        "test_overall": test_overall,
        "test_per_subject": test_per_subject,
        "test_per_subject_summary": test_per_subject_summary,
        "test_subgroups": test_subgroups,
        "statistical_limitations": [
            "Locked Test set contains 12,667 images from ONLY 5 independent subjects (s0012, s0017, s0022, s0026, s0027).",
            "12,667 frames are strongly correlated within subjects and MUST NOT be interpreted as 12,667 independent drivers.",
            "MRL Eye Dataset is predominantly near-infrared (IR); Test metrics do NOT prove real-world RGB webcam generalization.",
        ],
    }

    (artifacts_dir / "test_metrics.json").write_text(
        json.dumps(test_report, indent=2), encoding="utf-8"
    )
    (artifacts_dir / "confusion_matrix.json").write_text(
        json.dumps(
            {
                "evaluated_utc": eval_utc,
                "model_id": freeze_report["model_id"],
                "split": "locked_test",
                "total_images": int(y_test.shape[0]),
                "num_subjects": len(test_per_subject),
                **test_overall["confusion_matrix"],
                "closed_fpr": test_overall["closed_fpr"],
                "closed_fnr": test_overall["closed_fnr"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Offline Inference Benchmark (Section 14)
    bench_cfg = cfg.get("benchmark", {})
    benchmark = run_offline_inference_benchmark(
        bundle=bundle,
        raw_dir=raw_dir,
        test_rows=test_rows,
        warmup_iterations=int(bench_cfg.get("warmup_iterations", 50)),
        num_samples=int(bench_cfg.get("num_samples", 500)),
    )
    (artifacts_dir / "benchmark.json").write_text(
        json.dumps(benchmark, indent=2), encoding="utf-8"
    )

    # Evaluation Visualizations (Section 13)
    charts = generate_evaluation_charts(
        validation_metrics_path=artifacts_dir / "validation_metrics.json",
        candidate_csv_path=artifacts_dir / "candidate_results.csv",
        test_report=test_report,
        y_test=y_test,
        test_scores=test_scores,
        charts_dir=artifacts_dir / "charts",
    )

    print(
        f"[Locked Test Complete] model={freeze_report['model_id']} | "
        f"Acc={test_overall['accuracy']:.4f} | BalAcc={test_overall['balanced_accuracy']:.4f} | "
        f"Macro-F1={test_overall['macro_f1']:.4f} | CLOSED Rec={test_overall['closed_recall']:.4f} "
        f"Prec={test_overall['closed_precision']:.4f} | ROC-AUC={test_overall['roc_auc']:.4f} | "
        f"PR-AUC={test_overall['pr_auc']:.4f} | 1-eye med={benchmark['single_eye_latency']['end_to_end_single_eye']['median_ms']:.3f}ms | "
        f"charts={len(charts)}",
        flush=True,
    )
    return test_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate frozen HOG + LinearSVC model on locked Test set.")
    parser.add_argument("--config", default="configs/ml_training_config.json")
    args = parser.parse_args()

    try:
        run_locked_test_evaluation(config_path=args.config)
        return 0
    except Exception as exc:
        print(f"[ERROR] Locked Test evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
