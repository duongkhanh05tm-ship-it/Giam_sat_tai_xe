"""Section 5: sample eye images (Train) + typical errors (Validation), with frozen-model margin m.

NEW COMPUTATION: m is computed with the frozen model on the selected images only (Train
samples) and on all Validation images (to list errors). Selection is deterministic
(numpy seed 42), random within each stratum, NOT picked by hand for looks. No Test image is used.
Output: samples.csv, eye_samples_grid.png (internal use; see license warning in REPORT_EXTRA.md).
"""
from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import FROZEN_MODEL_SHA256, OUT, REPO, sha256_file, write_csv

from src.ml.model_bundle import EyeStateModelBundle

RAW = REPO / "data/raw/mrl_eye"
SEED = 42


def load(split: str) -> list[dict]:
    return list(csv.DictReader(open(REPO / f"data/manifests/{split}.csv", encoding="utf-8")))


def pick(rng, pool: list[dict], k: int) -> list[dict]:
    """Random pick, at most one image per subject while possible."""
    order = rng.permutation(len(pool))
    chosen, subjects = [], set()
    for i in order:
        r = pool[i]
        if r["subject_id"] in subjects:
            continue
        chosen.append(r)
        subjects.add(r["subject_id"])
        if len(chosen) == k:
            break
    return chosen


def main() -> None:
    assert sha256_file(REPO / "models/eye_state_svm.joblib") == FROZEN_MODEL_SHA256
    bundle = EyeStateModelBundle.load(REPO / "models/eye_state_svm.joblib",
                                      REPO / "models/eye_state_svm.metadata.json", verify_sha256=True)
    ext = bundle.extractor

    def score(rows):
        with ThreadPoolExecutor(max_workers=4) as pool:
            X = np.vstack(list(pool.map(lambda r: ext.extract_from_file(RAW / r["relative_path"]), rows)))
        return bundle.predict_from_features(X)

    rng = np.random.default_rng(SEED)
    train = load("train")
    selected = []
    for label_name in ("OPEN", "CLOSED"):
        for g in ("0", "1"):
            pool = [r for r in train if r["eye_state"] == label_name and r["glasses"] == g]
            for r in pick(rng, pool, 2):
                selected.append(("train_sample", f"{label_name} / glasses={g}", r))

    val = load("val")
    vpred, vm = score(val)
    vy = np.array([int(r["label"]) for r in val])
    fn_g = [val[i] | {"_m": vm[i]} for i in np.where((vy == 1) & (vpred == 0))[0] if val[i]["glasses"] == "1"]
    fp = [val[i] | {"_m": vm[i]} for i in np.where((vy == 0) & (vpred == 1))[0]]
    n_err = {"val_n": len(val), "val_FN_glasses1": len(fn_g), "val_FP_all": len(fp),
             "val_FN_all": int(((vy == 1) & (vpred == 0)).sum())}
    print(n_err)
    for r in pick(rng, fn_g, 2):
        selected.append(("val_error", "FN: CLOSED predicted OPEN, glasses=1", r))
    for r in pick(rng, fp, 2):
        selected.append(("val_error", "FP: OPEN predicted CLOSED", r))

    rows_only = [r for _, _, r in selected]
    pred, m = score(rows_only)
    out = []
    for (kind, stratum, r), p, s in zip(selected, pred, m):
        out.append([
            kind, stratum, r["split"], r["relative_path"].split("/")[-1], r["image_id"],
            r["subject_id"], r["eye_state"], r["label"], r["glasses"], r["reflection"],
            r["illumination"], r["sensor_id"], f"{s:.4f}", "CLOSED" if p == 1 else "OPEN",
            "yes" if int(p) == int(r["label"]) else "no",
        ])
    write_csv(OUT / "samples.csv", [
        "kind", "stratum", "split", "original_filename", "image_id", "subject_id", "gt_label",
        "gt_label_code", "glasses", "reflection", "illumination", "sensor_id", "m",
        "pred", "correct"], out)

    n = len(selected)
    cols = 4
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 2.6, rows_n * 3.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (kind, stratum, r), p, s in zip(axes.ravel(), selected, pred, m):
        img = cv2.imread(str(RAW / r["relative_path"]), cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(f"{'Train' if kind == 'train_sample' else 'Val'} · {r['subject_id']} · kính={r['glasses']}\n"
                     f"GT {r['eye_state']} → {'CLOSED' if p == 1 else 'OPEN'}\nm = {s:+.3f}", fontsize=8)
    fig.suptitle("MRL Eye Dataset (Fusek, 2018) · HOG + LinearSVC đóng băng · m ≥ 0 → CLOSED",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "eye_samples_grid.png", dpi=150)
    print("wrote report_extra/eye_samples_grid.png")


if __name__ == "__main__":
    main()
