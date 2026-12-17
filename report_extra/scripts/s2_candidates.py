"""Section 2: export the 17 Validation candidates and the threshold scan (no new computation
except re-applying select_best_candidate's documented sort to mark the winner)."""
from __future__ import annotations

import csv
import json

from _common import OUT, REPO, git_head, git_last_commit, write_csv

from src.ml.train_svm import select_best_candidate  # read-only reuse of the selection rule

CAND_CSV = "artifacts/ml/candidate_results.csv"
VAL_JSON = "artifacts/ml/validation_metrics.json"


def as_bool(v: str) -> bool:
    return str(v).strip().lower() == "true"


def main() -> None:
    rows = list(csv.DictReader(open(REPO / CAND_CSV, encoding="utf-8")))
    records = []
    for r in rows:
        rec = dict(r)
        rec["converged"] = as_bool(r["converged"])
        rec["use_scaler"] = as_bool(r["use_scaler"])
        for k in ("val_macro_f1", "val_closed_recall", "val_closed_precision",
                  "val_balanced_accuracy", "single_eye_median_ms"):
            rec[k] = float(r[k])
        records.append(rec)

    # Re-run the repository's own selection function on the stored Validation numbers.
    winner, rationale = select_best_candidate(records, tie_tolerance=0.001, require_convergence=True)
    val = json.load(open(REPO / VAL_JSON, encoding="utf-8"))
    assert winner["candidate_id"] == val["selected_candidate_id"], "selection mismatch"
    best = max(r["val_macro_f1"] for r in records if r["converged"])

    header = [
        "rank_by_val_macro_f1", "candidate_id", "stage", "image_size", "normalization",
        "clahe", "orientations", "pixels_per_cell", "cells_per_block", "block_norm",
        "transform_sqrt", "use_scaler", "C", "feature_dim", "converged", "n_iter",
        "val_macro_f1", "gap_to_best", "within_tie_tolerance_0.001", "val_accuracy",
        "val_closed_recall", "val_closed_precision", "val_roc_auc",
        "single_eye_median_ms", "train_duration_sec", "selected",
        "source_file", "source_commit",
    ]
    ranked = sorted(records, key=lambda r: -r["val_macro_f1"])
    out = []
    commit = git_last_commit(CAND_CSV)
    for i, r in enumerate(ranked, 1):
        gap = round(best - r["val_macro_f1"], 6)
        out.append([
            i, r["candidate_id"], r["stage"], r["image_size"], r["normalization"],
            "yes" if "clahe" in r["normalization"] else "no",
            r["orientations"], r["pixels_per_cell"], r["cells_per_block"], r["block_norm"],
            r["transform_sqrt"], r["use_scaler"], r["C"], r["feature_dim"], r["converged"],
            r["n_iter"], f"{r['val_macro_f1']:.6f}", f"{gap:.6f}",
            gap <= 0.001 and r["converged"], r["val_accuracy"], r["val_closed_recall"],
            r["val_closed_precision"], r["val_roc_auc"], r["single_eye_median_ms"],
            r["train_duration_sec"], r["candidate_id"] == winner["candidate_id"],
            CAND_CSV, commit,
        ])
    write_csv(OUT / "candidates.csv", header, out)

    ta = val["threshold_analysis"]
    vcommit = git_last_commit(VAL_JSON)
    scan = []
    for s in ta["sweep_sample"]:
        scan.append([
            s["threshold"], s["macro_f1"], s["closed_recall"], s["closed_precision"],
            s["balanced_accuracy"], s["threshold"] == ta["selected_threshold"],
            s["threshold"] == ta["best_validation_sweep"]["threshold"],
            "MRL Validation (8 subjects, 12654 images)", VAL_JSON + " -> threshold_analysis.sweep_sample",
            vcommit,
        ])
    write_csv(OUT / "threshold_scan.csv",
              ["threshold", "val_macro_f1", "val_closed_recall", "val_closed_precision",
               "val_balanced_accuracy", "selected_threshold", "best_in_sweep",
               "dataset", "source", "source_commit"], scan)

    summary = {
        "head_commit": git_head(),
        "winner": winner["candidate_id"],
        "best_val_macro_f1": best,
        "near_best_within_0.001": [r["candidate_id"] for r in records
                                   if r["converged"] and best - r["val_macro_f1"] <= 0.001],
        "runner_up": ranked[1]["candidate_id"],
        "runner_up_gap": round(best - ranked[1]["val_macro_f1"], 6),
        "rationale_recomputed": rationale,
        "rationale_stored": val["selection_rationale"],
        "n_converged": sum(r["converged"] for r in records),
        "threshold_analysis": {k: v for k, v in ta.items() if k != "sweep_sample"},
    }
    (OUT / "s2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
