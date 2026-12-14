"""Deterministic subject-independent Train / Validation / Test split for MRL Eye Dataset.

Policy (DMS-ML-01 Section 8):
- Groups strictly by subject_id: every subject appears in AT MOST one split.
- Fixed random seed (default 42) with deterministic seeded search balancing:
    * Image count ratios near 70% train / 15% val / 15% test
    * OPEN / CLOSED class ratios across splits
    * Glasses & sensor coverage across splits
- Hard assertions verify:
    1. Zero subject overlap across splits (subject_leakage == 0).
    2. Zero content_hash overlap across splits (content_hash_leakage == 0).
- Test set is marked locked (`test_set_locked: true`); never use test set for tuning.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any


SPLIT_NAMES = ("train", "val", "test")
DEFAULT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def assign_subjects_deterministic(
    subject_stats: dict[str, dict[str, Any]],
    seed: int = 42,
    target_ratios: dict[str, float] | None = None,
    num_trials: int = 4000,
) -> dict[str, str]:
    """Deterministically assign subject_ids to train/val/test optimizing balance.

    Requires at least 3 distinct subjects to populate train, val, and test.
    """
    ratios = target_ratios if target_ratios is not None else DEFAULT_RATIOS
    subjects = sorted(subject_stats.keys())
    if len(subjects) < 3:
        raise ValueError(f"Need at least 3 distinct subjects for train/val/test split, got {len(subjects)}")

    total_imgs = sum(int(subject_stats[s]["total"]) for s in subjects)
    total_closed = sum(int(subject_stats[s]["closed"]) for s in subjects)
    total_glasses = sum(int(subject_stats[s]["glasses_yes"]) for s in subjects)
    all_sensors = sorted({k for s in subjects for k in subject_stats[s]["sensors"]})

    global_closed_rate = total_closed / max(total_imgs, 1)
    global_glasses_rate = total_glasses / max(total_imgs, 1)

    target_val_imgs = ratios["val"] * total_imgs
    target_test_imgs = ratios["test"] * total_imgs

    rng = random.Random(int(seed))
    best_score = float("inf")
    best_assignment: dict[str, str] | None = None

    for _ in range(max(1, int(num_trials))):
        perm = list(subjects)
        rng.shuffle(perm)

        # Pick val subjects from front until closest to target_val_imgs (leaving >=2 for test+train)
        val_subjs: list[str] = [perm[0]]
        val_sum = int(subject_stats[perm[0]]["total"])
        idx = 1
        while idx < len(perm) - 2:
            nxt = int(subject_stats[perm[idx]]["total"])
            if abs((val_sum + nxt) - target_val_imgs) < abs(val_sum - target_val_imgs):
                val_subjs.append(perm[idx])
                val_sum += nxt
                idx += 1
            else:
                break

        # Pick test subjects next until closest to target_test_imgs (leaving >=1 for train)
        test_subjs: list[str] = [perm[idx]]
        test_sum = int(subject_stats[perm[idx]]["total"])
        idx += 1
        while idx < len(perm) - 1:
            nxt = int(subject_stats[perm[idx]]["total"])
            if abs((test_sum + nxt) - target_test_imgs) < abs(test_sum - target_test_imgs):
                test_subjs.append(perm[idx])
                test_sum += nxt
                idx += 1
            else:
                break

        train_subjs = perm[idx:]
        if not train_subjs or not val_subjs or not test_subjs:
            continue

        split_groups = {"train": train_subjs, "val": val_subjs, "test": test_subjs}
        score = 0.0
        for sp_name, sp_subjs in split_groups.items():
            sp_total = sum(int(subject_stats[s]["total"]) for s in sp_subjs)
            sp_closed = sum(int(subject_stats[s]["closed"]) for s in sp_subjs)
            sp_glasses = sum(int(subject_stats[s]["glasses_yes"]) for s in sp_subjs)
            sp_sensors = {k for s in sp_subjs for k in subject_stats[s]["sensors"]}

            sp_ratio = sp_total / max(total_imgs, 1)
            sp_closed_rate = sp_closed / max(sp_total, 1)
            sp_glasses_rate = sp_glasses / max(sp_total, 1)

            # Weight ratio accuracy + class balance + glasses balance + sensor coverage
            score += 4.0 * abs(sp_ratio - ratios[sp_name])
            score += 3.0 * abs(sp_closed_rate - global_closed_rate)
            score += 1.0 * abs(sp_glasses_rate - global_glasses_rate)
            missing_sensors = len(all_sensors) - len(sp_sensors)
            score += 0.15 * missing_sensors

        if score < best_score:
            best_score = score
            best_assignment = {}
            for sp_name, sp_subjs in split_groups.items():
                for sid in sp_subjs:
                    best_assignment[sid] = sp_name

    if best_assignment is None:
        raise RuntimeError("Failed to compute a valid subject-independent split.")
    return dict(sorted(best_assignment.items()))


def create_subject_independent_split(
    manifest_path: str | Path,
    splits_dir: str | Path,
    report_path: str | Path,
    seed: int = 42,
    num_trials: int = 4000,
) -> dict[str, Any]:
    """Generate deterministic subject-independent train/val/test manifests and verification report."""
    m_path = Path(manifest_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {m_path}")

    manifest_sha256 = _sha256_file(m_path)

    with m_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    # Aggregate stats per subject across valid rows only
    subject_stats: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("valid", "").lower() != "true":
            continue
        sid = row["subject_id"]
        if sid not in subject_stats:
            subject_stats[sid] = {
                "total": 0,
                "open": 0,
                "closed": 0,
                "glasses_yes": 0,
                "sensors": set(),
            }
        st = subject_stats[sid]
        st["total"] += 1
        if int(row["label"]) == 1:
            st["closed"] += 1
        else:
            st["open"] += 1
        if row.get("glasses") == "1":
            st["glasses_yes"] += 1
        if row.get("sensor_id"):
            st["sensors"].add(row["sensor_id"])

    subject_to_split = assign_subjects_deterministic(
        subject_stats=subject_stats,
        seed=seed,
        num_trials=num_trials,
    )

    # Assign split column & enforce hard leakage checks
    out_dir = Path(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_cols = fieldnames + (["split"] if "split" not in fieldnames else [])

    split_rows: dict[str, list[dict[str, str]]] = {k: [] for k in SPLIT_NAMES}
    split_subjects: dict[str, set[str]] = {k: set() for k in SPLIT_NAMES}
    split_hashes: dict[str, set[str]] = {k: set() for k in SPLIT_NAMES}
    annotated_rows: list[dict[str, str]] = []

    for row in rows:
        out_row = dict(row)
        if row.get("valid", "").lower() == "true":
            sp = subject_to_split[row["subject_id"]]
            out_row["split"] = sp
            split_rows[sp].append(out_row)
            split_subjects[sp].add(row["subject_id"])
            split_hashes[sp].add(row["content_hash"])
        else:
            out_row["split"] = "EXCLUDED"
        annotated_rows.append(out_row)

    # Hard assertion 1: subject disjointness
    subj_overlap_tv = split_subjects["train"] & split_subjects["val"]
    subj_overlap_tt = split_subjects["train"] & split_subjects["test"]
    subj_overlap_vt = split_subjects["val"] & split_subjects["test"]
    if subj_overlap_tv or subj_overlap_tt or subj_overlap_vt:
        raise AssertionError("Subject leakage detected across splits!")

    # Hard assertion 2: content hash disjointness
    hash_overlap_tv = split_hashes["train"] & split_hashes["val"]
    hash_overlap_tt = split_hashes["train"] & split_hashes["test"]
    hash_overlap_vt = split_hashes["val"] & split_hashes["test"]
    if hash_overlap_tv or hash_overlap_tt or hash_overlap_vt:
        raise AssertionError("Content-hash duplicate leakage detected across splits!")

    # Write combined split manifest & individual train/val/test CSVs
    combined_path = out_dir / "mrl_splits.csv"
    with combined_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_cols)
        writer.writeheader()
        writer.writerows(annotated_rows)

    for sp in SPLIT_NAMES:
        sp_path = out_dir / f"{sp}.csv"
        with sp_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=out_cols)
            writer.writeheader()
            writer.writerows(split_rows[sp])

    total_valid = sum(len(split_rows[sp]) for sp in SPLIT_NAMES)
    split_summary: dict[str, Any] = {}
    for sp in SPLIT_NAMES:
        srows = split_rows[sp]
        n = len(srows)
        eye_c = Counter(r["eye_state"] for r in srows)
        glasses_c = Counter(r["glasses"] for r in srows)
        light_c = Counter(r["illumination"] for r in srows)
        refl_c = Counter(r["reflection"] for r in srows)
        sensor_c = Counter(r["sensor_id"] for r in srows)
        gender_c = Counter(r["gender_code"] for r in srows)
        split_summary[sp] = {
            "subject_count": len(split_subjects[sp]),
            "subjects": sorted(split_subjects[sp]),
            "image_count": n,
            "image_ratio": round(n / max(total_valid, 1), 4),
            "eye_state_counts": dict(sorted(eye_c.items())),
            "closed_ratio": round(eye_c.get("CLOSED", 0) / max(n, 1), 4),
            "glasses_counts": dict(sorted(glasses_c.items())),
            "illumination_counts": dict(sorted(light_c.items())),
            "reflection_counts": dict(sorted(refl_c.items())),
            "sensor_counts": dict(sorted(sensor_c.items())),
            "gender_counts": dict(sorted(gender_c.items())),
        }

    report: dict[str, Any] = {
        "split_version": "dms_ml_01_v1",
        "algorithm": "deterministic_seeded_subject_balanced_search",
        "random_seed": int(seed),
        "num_trials": int(num_trials),
        "target_ratios": DEFAULT_RATIOS,
        "manifest_sha256": manifest_sha256,
        "test_set_locked": True,
        "total_valid_images": total_valid,
        "leakage_checks": {
            "subject_overlap_train_val": len(subj_overlap_tv),
            "subject_overlap_train_test": len(subj_overlap_tt),
            "subject_overlap_val_test": len(subj_overlap_vt),
            "content_hash_overlap_train_val": len(hash_overlap_tv),
            "content_hash_overlap_train_test": len(hash_overlap_tt),
            "content_hash_overlap_val_test": len(hash_overlap_vt),
            "passed": True,
        },
        "splits": split_summary,
    }

    rep_out = Path(report_path)
    rep_out.parent.mkdir(parents=True, exist_ok=True)
    rep_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Create reproducible subject-independent MRL split.")
    parser.add_argument("--manifest", default="data/manifests/mrl_manifest.csv")
    parser.add_argument("--splits-dir", default="data/manifests")
    parser.add_argument("--report-out", default="artifacts/dataset/split_report.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        report = create_subject_independent_split(
            manifest_path=args.manifest,
            splits_dir=args.splits_dir,
            report_path=args.report_out,
            seed=args.seed,
        )
        for sp in SPLIT_NAMES:
            info = report["splits"][sp]
            print(
                f"{sp:5s}: {info['subject_count']:2d} subjects | {info['image_count']:6d} images "
                f"({info['image_ratio']*100:5.2f}%) | CLOSED={info['closed_ratio']*100:5.2f}%"
            )
        print("Leakage checks PASSED:", report["leakage_checks"]["passed"])
        return 0
    except Exception as exc:
        print(f"[ERROR] Split failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
