"""Section 3: ROC data on MRL Locked Test.

NEW COMPUTATION (re-inference, not re-selection): per-image decision scores m were NOT stored
in artifacts/ (test_metrics.json keeps only aggregates; evaluate_svm.py computes the ROC curve
in memory for the chart and discards it). This script:
  1. verifies the frozen model SHA-256 and the locked test.csv SHA-256,
  2. re-extracts HOG features in memory from the raw images with the frozen bundle's extractor
     (same pipeline as src/ml/evaluate_svm.py; nothing is written to artifacts/ml/cache),
  3. cross-checks them against the stored Locked Test feature cache (read-only memmap),
  4. computes m, verifies AUC 0.933435 and CM (TN 5663, FP 561, FN 1335, TP 5108); aborts if not,
  5. writes roc_mrl_test.csv (overall + glasses=0/1) and test_scores_mrl.csv.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from _common import FROZEN_MODEL_SHA256, OUT, REPO, git_head, sha256_file, write_csv

from src.ml.feature_extractor import load_manifest_rows
from src.ml.model_bundle import EyeStateModelBundle

MODEL = REPO / "models/eye_state_svm.joblib"
META = REPO / "models/eye_state_svm.metadata.json"
TEST_CSV = REPO / "data/manifests/test.csv"
RAW = REPO / "data/raw/mrl_eye"
CACHE = REPO / "artifacts/ml/cache/test_93ae8723cf3271e5bed4"
EXPECT_TEST_SHA = "f6c7562119b7b853ea3ab9c622dc77b5dad0d08afa77023f7a146c23babfc0c0"


def fail(msg: str) -> None:
    print("STOP:", msg)
    sys.exit(2)


def main() -> None:
    sha = sha256_file(MODEL)
    if sha != FROZEN_MODEL_SHA256:
        fail(f"model sha mismatch {sha}")
    if sha256_file(TEST_CSV) != EXPECT_TEST_SHA:
        fail("test.csv sha mismatch")
    bundle = EyeStateModelBundle.load(MODEL, META, verify_sha256=True)
    rows = load_manifest_rows(TEST_CSV)
    if len(rows) != 12667:
        fail(f"expected 12667 rows, got {len(rows)}")
    y = np.array([int(r["label"]) for r in rows], dtype=np.int32)

    ext = bundle.extractor
    with ThreadPoolExecutor(max_workers=4) as pool:
        feats = list(pool.map(lambda r: ext.extract_from_file(RAW / r["relative_path"]), rows))
    X = np.vstack(feats).astype(np.float32)

    # Cross-check with stored cache (read-only).
    meta = json.loads((CACHE / "cache_meta.json").read_text(encoding="utf-8"))
    cache_check = {"cache_dir": CACHE.relative_to(REPO).as_posix(),
                   "fingerprint_match": meta["config_fingerprint"] == ext.config_fingerprint()}
    Xc = np.memmap(CACHE / "features.dat", dtype=np.float32, mode="r",
                   shape=(meta["row_count"], meta["feature_dim"]))
    yc = np.load(CACHE / "labels.npy")
    cache_check["labels_equal"] = bool(np.array_equal(yc, y))
    cache_check["max_abs_feature_diff"] = float(np.max(np.abs(np.asarray(Xc) - X)))

    pred, m = bundle.predict_from_features(X)
    auc = roc_auc_score(y, m)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    checks = {
        "auc_recomputed": round(float(auc), 6),
        "auc_expected": 0.933435,
        "cm_recomputed": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "cm_expected": {"TN": 5663, "FP": 561, "FN": 1335, "TP": 5108},
        "threshold": bundle.decision_threshold,
    }
    ok = (round(float(auc), 6) == 0.933435 and (tn, fp, fn, tp) == (5663, 561, 1335, 5108))
    checks["passed"] = ok
    print(json.dumps({"cache_check": cache_check, "checks": checks}, indent=2))
    if not ok:
        fail("verification failed; nothing exported")

    glasses = np.array([int(r["glasses"]) for r in rows])
    roc_rows = []
    groups = {"all": np.ones_like(y, bool), "glasses_0": glasses == 0, "glasses_1": glasses == 1}
    group_stats = {}
    for g, mask in groups.items():
        fpr, tpr, thr = roc_curve(y[mask], m[mask])  # sklearn default drop_intermediate=True
        g_auc = roc_auc_score(y[mask], m[mask])
        group_stats[g] = {"n": int(mask.sum()), "n_closed": int(y[mask].sum()),
                          "n_open": int((y[mask] == 0).sum()), "auc": round(float(g_auc), 6),
                          "roc_points": int(len(fpr))}
        for a, b, t in zip(fpr, tpr, thr):
            roc_rows.append([g, f"{a:.6f}", f"{b:.6f}", "inf" if np.isinf(t) else f"{t:.6f}"])
    write_csv(OUT / "roc_mrl_test.csv", ["group", "fpr", "tpr", "threshold"], roc_rows)

    write_csv(OUT / "test_scores_mrl.csv",
              ["image_id", "subject_id", "glasses", "label", "m", "pred"],
              [[r["image_id"], r["subject_id"], r["glasses"], r["label"], f"{s:.6f}", int(p)]
               for r, s, p in zip(rows, m, pred)])

    summary = {"head_commit": git_head(), "model_sha256": sha, "cache_check": cache_check,
               "checks": checks, "groups": group_stats,
               "label": "DERIVED (re-inference with frozen model; verified against MEASURED aggregates)"}
    (OUT / "s3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(group_stats, indent=2))


if __name__ == "__main__":
    main()
