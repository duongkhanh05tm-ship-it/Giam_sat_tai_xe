"""Section 4: per-subject results (read stored files only; divisions noted as DERIVED)."""
from __future__ import annotations

import csv
import json
from collections import Counter

from _common import OUT, REPO, git_last_commit, write_csv

MRL_JSON = "artifacts/ml/test_metrics.json"
RGB_JSON = "artifacts/evaluation/locked_rgb_evaluation.json"
RGB_CSV = "artifacts/evaluation/locked_rgb_per_subject.csv"


def mrl() -> None:
    d = json.load(open(REPO / MRL_JSON, encoding="utf-8"))
    commit = git_last_commit(MRL_JSON)
    test_rows = list(csv.DictReader(open(REPO / "data/manifests/test.csv", encoding="utf-8")))
    glasses = {}
    for r in test_rows:
        glasses.setdefault(r["subject_id"], Counter())[r["glasses"]] += 1
    rows = []
    for sid, m in sorted(d["test_per_subject"].items()):
        cm = m["confusion_matrix"]
        g = glasses[sid]
        rows.append([
            sid, m["support_total"], m["support_open"], m["support_closed"],
            f"{m['support_closed'] / m['support_total']:.6f}",
            g.get("1", 0), f"{g.get('1', 0) / m['support_total']:.6f}",
            m["accuracy"], m["balanced_accuracy"], m["macro_f1"], m["closed_recall"],
            m["closed_precision"], m["closed_fpr"], m["roc_auc"],
            cm["tn_open_as_open"], cm["fp_open_as_closed"], cm["fn_closed_as_open"],
            cm["tp_closed_as_closed"], MRL_JSON + " -> test_per_subject.<sid>", commit,
        ])
    write_csv(OUT / "per_subject_mrl.csv", [
        "subject_id", "n_images", "n_open", "n_closed", "closed_ratio_DERIVED",
        "n_glasses_images_DERIVED", "glasses_ratio_DERIVED", "accuracy", "balanced_accuracy",
        "macro_f1", "closed_recall", "closed_precision", "closed_fpr", "roc_auc",
        "TN", "FP", "FN", "TP", "source", "source_commit"], rows)
    print(json.dumps(d["test_per_subject_summary"], indent=1))


def rgb() -> None:
    d = json.load(open(REPO / RGB_JSON, encoding="utf-8"))
    commit = git_last_commit(RGB_JSON)
    csv_rows = {(r["dataset"], r["method"], r["subject_id"]): r
                for r in csv.DictReader(open(REPO / RGB_CSV, encoding="utf-8"))}
    for key, fname, ds_csv in (("nitymed_fl3d_heldout_test", "per_subject_nit.csv", "NITYMED_FL3D_Heldout_Test"),
                               ("eyeblink8_locked_test", "per_subject_eb8.csv", "Eyeblink8_Locked_Test")):
        out = []
        mismatches = 0
        for meth in d[key]["methods"]:
            vids = Counter(v["subject_id"] for v in meth["per_video"])
            gt_frames = {}
            for v in meth["per_video"]:
                gt_frames.setdefault(v["subject_id"], []).append(v["session_id"])
            for ps in meth["per_subject"]:
                sid = ps["subject_id"]
                fm = ps["frame_metrics"]
                cm = fm["confusion_matrix"]
                c = csv_rows.get((ds_csv, meth["method"], sid))
                # Cross-check against the summary CSV where columns overlap.
                if c and abs(float(c["accuracy_on_covered"]) - fm["accuracy_on_covered"]) > 1e-9:
                    mismatches += 1
                row = [
                    meth["method"], sid, ps.get("glasses", ""), vids[sid],
                    ";".join(gt_frames[sid]),
                    fm["gt_known_frames"], fm["covered_frames"],
                    cm["TP_closed_as_closed"], cm["FP_open_as_closed"], cm["TN_open_as_open"],
                    cm["FN_closed_as_open"], cm["UNKNOWN_on_GT_CLOSED"], cm["UNKNOWN_on_GT_OPEN"],
                    fm["valid_coverage"], fm["accuracy_on_covered"], fm["accuracy_penalizing_unknown"],
                    fm["macro_f1_on_covered"], fm["closed_recall_including_unknown"],
                    fm["open_fpr_on_covered"],
                ]
                if key.startswith("nitymed"):
                    row += [ps["prolonged_gt"], ps["prolonged_tp"], ps["prolonged_missed"],
                            ps["prolonged_recall"], ps["confirmed_open_fa"],
                            ps["confirmed_open_fa_per_min"], ps["yawning_context_alerts"],
                            ps["unlabeled_unknown_alerts"]]
                else:
                    row += [ps["blink_precision"], ps["blink_recall_all"], ps["blink_f1_all"],
                            ps["false_l1_alerts"], ps["fa_per_min"]]
                row += [f"{RGB_JSON} -> {key}.methods[{meth['method']}].per_subject", commit]
                out.append(row)
        head = ["method", "subject_id", "glasses", "n_videos_DERIVED", "session_ids",
                "G_gt_known_frames", "B_covered_frames", "TP", "FP", "TN", "FN", "Uc", "Uo",
                "coverage", "acc_B", "acc_G", "macro_f1_B", "closed_recall_G", "open_fpr_B"]
        if key.startswith("nitymed"):
            head += ["gt_closure_ge_1p2s", "detected_tp", "missed", "recall",
                     "confirmed_false_on_open", "confirmed_false_on_open_per_min",
                     "yawning_context_alerts", "unlabeled_unknown_alerts"]
        else:
            head += ["blink_precision", "blink_recall_all", "blink_f1_all",
                     "false_l1_alerts", "false_l1_per_min"]
        head += ["source", "source_commit"]
        write_csv(OUT / fname, head, out)
        print(fname, "cross-check mismatches vs", RGB_CSV, "=", mismatches)


if __name__ == "__main__":
    mrl()
    rgb()
