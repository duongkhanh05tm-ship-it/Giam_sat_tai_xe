"""Standardized binary classification metrics, confusion matrix, and subgroup analysis (DMS-ML-02).

Label convention enforced everywhere:
    0 = OPEN   (negative class)
    1 = CLOSED (positive class)
Confusion matrix orientation:
    rows    = Actual label    [OPEN (0), CLOSED (1)]
    columns = Predicted label [OPEN (0), CLOSED (1)]
    matrix  = [[TN, FP], [FN, TP]]
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


CLASS_ORDER: list[int] = [0, 1]
CLASS_LABELS: list[str] = ["OPEN", "CLOSED"]


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    decision_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute comprehensive binary metrics with CLOSED (1) as positive class."""
    yt = np.asarray(y_true, dtype=np.int32).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int32).reshape(-1)
    if yt.shape[0] != yp.shape[0] or yt.shape[0] == 0:
        raise ValueError(f"Invalid label arrays: y_true={yt.shape}, y_pred={yp.shape}")

    cm = confusion_matrix(yt, yp, labels=CLASS_ORDER)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    acc = float(accuracy_score(yt, yp))
    present_classes = set(np.unique(yt).tolist())
    if len(present_classes) == 2:
        bal_acc = float(balanced_accuracy_score(yt, yp))
    else:
        # Single-class subgroup (e.g., subject with only CLOSED images): recall on present class
        bal_acc = acc

    prec, rec, f1, sup = precision_recall_fscore_support(
        yt, yp, labels=CLASS_ORDER, average=None, zero_division=0.0
    )
    macro_f1 = float(f1_score(yt, yp, labels=CLASS_ORDER, average="macro", zero_division=0.0))
    weighted_f1 = float(f1_score(yt, yp, labels=CLASS_ORDER, average="weighted", zero_division=0.0))

    closed_fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else None
    closed_fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else None

    roc_auc: float | None = None
    pr_auc: float | None = None
    if decision_scores is not None and len(present_classes) == 2:
        sc = np.asarray(decision_scores, dtype=np.float64).reshape(-1)
        roc_auc = float(roc_auc_score(yt, sc))
        pr_auc = float(average_precision_score(yt, sc))

    return {
        "support_total": int(yt.shape[0]),
        "support_open": int(sup[0]),
        "support_closed": int(sup[1]),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "per_class": {
            "OPEN": {
                "label": 0,
                "precision": round(float(prec[0]), 6),
                "recall": round(float(rec[0]), 6),
                "f1": round(float(f1[0]), 6),
                "support": int(sup[0]),
            },
            "CLOSED": {
                "label": 1,
                "precision": round(float(prec[1]), 6),
                "recall": round(float(rec[1]), 6),
                "f1": round(float(f1[1]), 6),
                "support": int(sup[1]),
            },
        },
        "closed_precision": round(float(prec[1]), 6),
        "closed_recall": round(float(rec[1]), 6),
        "closed_f1": round(float(f1[1]), 6),
        "open_precision": round(float(prec[0]), 6),
        "open_recall": round(float(rec[0]), 6),
        "open_f1": round(float(f1[0]), 6),
        "closed_fpr": round(closed_fpr, 6) if closed_fpr is not None else None,
        "closed_fnr": round(closed_fnr, 6) if closed_fnr is not None else None,
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "confusion_matrix": {
            "orientation": "rows=actual, cols=predicted",
            "order": CLASS_LABELS,
            "matrix": [[tn, fp], [fn, tp]],
            "tn_open_as_open": tn,
            "fp_open_as_closed": fp,
            "fn_closed_as_open": fn,
            "tp_closed_as_closed": tp,
        },
    }


def compute_subgroup_metrics(
    rows: Sequence[dict[str, str]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    decision_scores: np.ndarray | None,
    group_field: str,
) -> dict[str, dict[str, Any]]:
    """Compute binary classification metrics grouped by a manifest column (e.g. subject_id, sensor_id)."""
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        key = str(row.get(group_field, "UNKNOWN"))
        buckets[key].append(idx)

    results: dict[str, dict[str, Any]] = {}
    for key in sorted(buckets.keys()):
        idxs = np.array(buckets[key], dtype=np.int64)
        sc = decision_scores[idxs] if decision_scores is not None else None
        results[key] = compute_binary_classification_metrics(y_true[idxs], y_pred[idxs], sc)
    return results


def summarize_per_subject_metrics(
    per_subject: dict[str, dict[str, Any]],
    seed: int = 42,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Summarize subject-level performance with cluster-aware (subject-level) bootstrap intervals.

    Explicitly notes statistical limitations when the number of subjects is small (e.g., 5 in Test).
    """
    subjects = sorted(per_subject.keys())
    n_subj = len(subjects)
    accs = np.array([per_subject[s]["accuracy"] for s in subjects], dtype=np.float64)
    bal_accs = np.array([per_subject[s]["balanced_accuracy"] for s in subjects], dtype=np.float64)
    closed_recs = np.array([per_subject[s]["closed_recall"] for s in subjects], dtype=np.float64)
    # Only include two-class subjects in mean_macro_f1_two_class
    two_class_f1s = np.array(
        [
            per_subject[s]["macro_f1"]
            for s in subjects
            if per_subject[s]["support_open"] > 0 and per_subject[s]["support_closed"] > 0
        ],
        dtype=np.float64,
    )

    def _stats(arr: np.ndarray) -> dict[str, Any]:
        if arr.size == 0:
            return {"count": 0, "mean": None, "std": None, "min": None, "median": None, "max": None}
        return {
            "count": int(arr.size),
            "mean": round(float(np.mean(arr)), 6),
            "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 6),
            "min": round(float(np.min(arr)), 6),
            "median": round(float(np.median(arr)), 6),
            "max": round(float(np.max(arr)), 6),
        }

    # Subject-level cluster bootstrap for Macro F1 across two-class subjects (acknowledges within-subject correlation)
    cluster_boot_ci: dict[str, Any] = {}
    if two_class_f1s.size >= 2:
        rng = np.random.default_rng(seed)
        boots = rng.choice(two_class_f1s, size=(n_bootstrap, two_class_f1s.size), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        cluster_boot_ci = {
            "metric": "subject_mean_macro_f1",
            "n_subjects_used": int(two_class_f1s.size),
            "n_bootstrap": int(n_bootstrap),
            "ci95_low": round(float(lo), 6),
            "ci95_high": round(float(hi), 6),
            "limitation_note": (
                f"Computed via subject-level cluster bootstrap over only {two_class_f1s.size} subjects; "
                "interval is wide/approximate and does NOT equate to independent i.i.d. frames."
            ),
        }

    return {
        "num_subjects": n_subj,
        "accuracy": _stats(accs),
        "balanced_accuracy": _stats(bal_accs),
        "macro_f1_two_class_subjects": _stats(two_class_f1s),
        "closed_recall": _stats(closed_recs),
        "subject_cluster_bootstrap": cluster_boot_ci,
    }
