"""Data Integrity Gate for MRL Eye Dataset prior to HOG + Linear SVM training (DMS-ML-02).

Verifies:
- Manifest and split file SHA-256 fingerprints against split_report.json.
- Valid image counts and label convention (raw eye_state=1 -> OPEN(0), eye_state=0 -> CLOSED(1)).
- Portable relative paths and file existence under raw_dir.
- Subject disjointness across train / val / test.
- Byte-level content_hash disjointness and byte-hash verification on disk.
- Decoded-pixel duplicate detection (hashing shape, dtype, and decoded pixel bytes),
  explicitly distinguishing byte-level duplicates from decoded-pixel duplicates.
- Never mutates the locked test split. If cross-split leakage or conflicting labels
  are discovered, marks gate_passed=False so training halts for Project Lead review.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

from src.ml_data.mrl_schema import REASON_NONE, parse_mrl_filename


SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
REQUIRED_MANIFEST_COLUMNS: tuple[str, ...] = (
    "image_id",
    "relative_path",
    "subject_id",
    "eye_state",
    "label",
    "width",
    "height",
    "channels",
    "content_hash",
    "valid",
    "split",
)


def compute_file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 hash of a file in bounded memory."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_decoded_pixel_hash(image: np.ndarray) -> str:
    """Compute SHA-256 over image shape, dtype, and contiguous decoded pixel buffer."""
    contiguous = np.ascontiguousarray(image)
    header = f"shape={contiguous.shape}|dtype={contiguous.dtype.str}|".encode("ascii")
    hasher = hashlib.sha256()
    hasher.update(header)
    hasher.update(memoryview(contiguous))
    return hasher.hexdigest()


def _is_portable_relative_path(rel_path: str) -> bool:
    """Ensure manifest paths are portable POSIX relative paths without traversal."""
    if not rel_path or rel_path.startswith(("/", "\\")) or ":" in rel_path:
        return False
    if "\\" in rel_path:
        return False
    parts = Path(rel_path).parts
    if ".." in parts:
        return False
    return True


def run_data_integrity_gate(
    raw_dir: str | Path = "data/raw/mrl_eye",
    manifests_dir: str | Path = "data/manifests",
    split_report_path: str | Path = "artifacts/dataset/split_report.json",
    output_path: str | Path | None = "artifacts/ml/data_integrity_report.json",
    verify_disk_byte_hash: bool = True,
) -> dict[str, Any]:
    """Run all mandatory Data Integrity Gate checks and optionally persist JSON report."""
    raw_root = Path(raw_dir)
    m_dir = Path(manifests_dir)
    sr_path = Path(split_report_path)

    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_root}")

    manifest_files = {
        "mrl_manifest.csv": m_dir / "mrl_manifest.csv",
        "mrl_splits.csv": m_dir / "mrl_splits.csv",
        "train.csv": m_dir / "train.csv",
        "val.csv": m_dir / "val.csv",
        "test.csv": m_dir / "test.csv",
    }
    file_fingerprints: dict[str, dict[str, Any]] = {}
    for name, fpath in manifest_files.items():
        if not fpath.is_file():
            raise FileNotFoundError(f"Required manifest file not found: {fpath}")
        file_fingerprints[name] = {
            "path": fpath.as_posix(),
            "size_bytes": fpath.stat().st_size,
            "sha256": compute_file_sha256(fpath),
        }

    split_report: dict[str, Any] | None = None
    manifest_hash_matches_split_report: bool | None = None
    if sr_path.is_file():
        split_report = json.loads(sr_path.read_text(encoding="utf-8"))
        expected_hash = split_report.get("manifest_sha256")
        if expected_hash is not None:
            manifest_hash_matches_split_report = (
                file_fingerprints["mrl_manifest.csv"]["sha256"] == expected_hash
            )

    split_counts: dict[str, int] = {}
    split_subjects: dict[str, set[str]] = {sp: set() for sp in SPLIT_NAMES}
    split_byte_hashes: dict[str, set[str]] = {sp: set() for sp in SPLIT_NAMES}
    split_pixel_hashes: dict[str, set[str]] = {sp: set() for sp in SPLIT_NAMES}
    label_counts: dict[str, int] = {"OPEN_0": 0, "CLOSED_1": 0}

    non_portable_paths: list[str] = []
    missing_files: list[str] = []
    unreadable_files: list[str] = []
    byte_hash_mismatches: list[str] = []
    label_mapping_errors: list[str] = []
    invalid_rows_in_splits: list[str] = []

    # Group decoded pixel hashes across all valid split rows
    pixel_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    byte_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    total_checked = 0
    for sp in SPLIT_NAMES:
        csv_path = manifest_files[f"{sp}.csv"]
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            cols = set(reader.fieldnames or [])
            missing_cols = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in cols]
            if missing_cols:
                raise ValueError(f"{csv_path} missing required columns: {missing_cols}")

            sp_count = 0
            for row in reader:
                sp_count += 1
                total_checked += 1
                rel_path = row["relative_path"]
                sid = row["subject_id"]
                eye_state = row["eye_state"]
                label_int = int(row["label"])
                valid_flag = str(row["valid"]).strip().lower() == "true"
                row_split = row["split"].strip().lower()

                if not valid_flag or row_split != sp:
                    invalid_rows_in_splits.append(f"{sp}:{rel_path}")

                if not _is_portable_relative_path(rel_path):
                    non_portable_paths.append(rel_path)

                # Verify filename-to-label convention: raw 1 -> OPEN (0), raw 0 -> CLOSED (1)
                meta, parse_reason = parse_mrl_filename(Path(rel_path).name)
                if parse_reason != REASON_NONE or meta is None:
                    label_mapping_errors.append(f"parse_failed:{rel_path}")
                elif (
                    meta.eye_state != eye_state
                    or meta.label != label_int
                    or meta.subject_id != sid
                ):
                    label_mapping_errors.append(
                        f"mismatch:{rel_path}:expected=({meta.subject_id},{meta.eye_state},{meta.label}),"
                        f"got=({sid},{eye_state},{label_int})"
                    )
                elif not ((eye_state == "OPEN" and label_int == 0) or (eye_state == "CLOSED" and label_int == 1)):
                    label_mapping_errors.append(f"bad_convention:{rel_path}:({eye_state},{label_int})")

                if label_int == 0:
                    label_counts["OPEN_0"] += 1
                elif label_int == 1:
                    label_counts["CLOSED_1"] += 1

                split_subjects[sp].add(sid)
                csv_byte_hash = row["content_hash"]
                split_byte_hashes[sp].add(csv_byte_hash)

                abs_path = raw_root / rel_path
                if not abs_path.is_file():
                    missing_files.append(rel_path)
                    continue

                raw_bytes = abs_path.read_bytes()
                if verify_disk_byte_hash:
                    actual_byte_hash = hashlib.sha256(raw_bytes).hexdigest()
                    if actual_byte_hash != csv_byte_hash:
                        byte_hash_mismatches.append(rel_path)
                else:
                    actual_byte_hash = csv_byte_hash

                img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if img is None or img.size == 0:
                    unreadable_files.append(rel_path)
                    continue

                pixel_hash = compute_decoded_pixel_hash(img)
                split_pixel_hashes[sp].add(pixel_hash)

                entry = {
                    "split": sp,
                    "subject_id": sid,
                    "label": label_int,
                    "eye_state": eye_state,
                    "relative_path": rel_path,
                    "byte_hash": actual_byte_hash,
                    "shape": list(img.shape),
                    "dtype": str(img.dtype),
                }
                pixel_groups[pixel_hash].append(entry)
                byte_groups[actual_byte_hash].append(entry)

            split_counts[sp] = sp_count

    # Subject overlaps
    subj_tv = sorted(split_subjects["train"] & split_subjects["val"])
    subj_tt = sorted(split_subjects["train"] & split_subjects["test"])
    subj_vt = sorted(split_subjects["val"] & split_subjects["test"])

    # Byte-level overlaps
    byte_tv = sorted(split_byte_hashes["train"] & split_byte_hashes["val"])
    byte_tt = sorted(split_byte_hashes["train"] & split_byte_hashes["test"])
    byte_vt = sorted(split_byte_hashes["val"] & split_byte_hashes["test"])

    # Decoded-pixel overlaps
    pixel_tv = sorted(split_pixel_hashes["train"] & split_pixel_hashes["val"])
    pixel_tt = sorted(split_pixel_hashes["train"] & split_pixel_hashes["test"])
    pixel_vt = sorted(split_pixel_hashes["val"] & split_pixel_hashes["test"])

    # Analyze decoded-pixel duplicates in detail (distinguishing from byte-level duplicates)
    pixel_dup_stats: dict[str, Any] = {
        "total_duplicate_pixel_groups": 0,
        "pixel_only_duplicate_groups_different_bytes": 0,
        "conflicting_label_pixel_groups": 0,
        "conflicting_label_pixel_images": 0,
        "cross_split_pixel_groups": 0,
        "cross_split_pixel_images": 0,
        "cross_subject_same_split_pixel_groups": 0,
        "cross_subject_same_split_pixel_images": 0,
        "intra_subject_same_label_pixel_groups": 0,
        "intra_subject_same_label_pixel_extra_images": 0,
        "sample_cross_split_groups": [],
        "sample_conflicting_label_groups": [],
        "sample_intra_subject_pixel_groups": [],
    }

    for p_hash, entries in pixel_groups.items():
        if len(entries) <= 1:
            continue
        pixel_dup_stats["total_duplicate_pixel_groups"] += 1
        distinct_bytes = {e["byte_hash"] for e in entries}
        if len(distinct_bytes) > 1:
            pixel_dup_stats["pixel_only_duplicate_groups_different_bytes"] += 1

        distinct_labels = {e["label"] for e in entries}
        distinct_splits = {e["split"] for e in entries}
        distinct_subjects = {e["subject_id"] for e in entries}

        if len(distinct_labels) > 1:
            pixel_dup_stats["conflicting_label_pixel_groups"] += 1
            pixel_dup_stats["conflicting_label_pixel_images"] += len(entries)
            if len(pixel_dup_stats["sample_conflicting_label_groups"]) < 10:
                pixel_dup_stats["sample_conflicting_label_groups"].append(
                    {"pixel_hash": p_hash, "entries": entries}
                )

        if len(distinct_splits) > 1:
            pixel_dup_stats["cross_split_pixel_groups"] += 1
            pixel_dup_stats["cross_split_pixel_images"] += len(entries)
            if len(pixel_dup_stats["sample_cross_split_groups"]) < 10:
                pixel_dup_stats["sample_cross_split_groups"].append(
                    {"pixel_hash": p_hash, "entries": entries}
                )
        elif len(distinct_subjects) > 1:
            pixel_dup_stats["cross_subject_same_split_pixel_groups"] += 1
            pixel_dup_stats["cross_subject_same_split_pixel_images"] += len(entries)
        elif len(distinct_labels) == 1:
            pixel_dup_stats["intra_subject_same_label_pixel_groups"] += 1
            pixel_dup_stats["intra_subject_same_label_pixel_extra_images"] += len(entries) - 1
            if len(pixel_dup_stats["sample_intra_subject_pixel_groups"]) < 10:
                pixel_dup_stats["sample_intra_subject_pixel_groups"].append(
                    {"pixel_hash": p_hash, "entries": entries}
                )

    byte_dup_groups_remaining = sum(1 for entries in byte_groups.values() if len(entries) > 1)

    # Gate blocking conditions (strict zero-leakage policy)
    blockers: list[str] = []
    if manifest_hash_matches_split_report is False:
        blockers.append("mrl_manifest.csv SHA-256 does not match split_report.json")
    if invalid_rows_in_splits:
        blockers.append(f"Invalid or misassigned rows in split CSVs: {len(invalid_rows_in_splits)}")
    if non_portable_paths:
        blockers.append(f"Non-portable paths in manifests: {len(non_portable_paths)}")
    if missing_files:
        blockers.append(f"Missing image files on disk: {len(missing_files)}")
    if unreadable_files:
        blockers.append(f"Unreadable image files on disk: {len(unreadable_files)}")
    if byte_hash_mismatches:
        blockers.append(f"Disk byte SHA-256 mismatches vs manifest: {len(byte_hash_mismatches)}")
    if label_mapping_errors:
        blockers.append(f"Label mapping convention errors: {len(label_mapping_errors)}")
    if subj_tv or subj_tt or subj_vt:
        blockers.append(
            f"Subject leakage detected: train∩val={len(subj_tv)}, train∩test={len(subj_tt)}, val∩test={len(subj_vt)}"
        )
    if byte_tv or byte_tt or byte_vt:
        blockers.append(
            f"Byte-level duplicate leakage detected: train∩val={len(byte_tv)}, train∩test={len(byte_tt)}, val∩test={len(byte_vt)}"
        )
    if pixel_tv or pixel_tt or pixel_vt:
        blockers.append(
            f"Decoded-pixel cross-split leakage detected: train∩val={len(pixel_tv)}, train∩test={len(pixel_tt)}, val∩test={len(pixel_vt)}"
        )
    if pixel_dup_stats["conflicting_label_pixel_groups"] > 0:
        blockers.append(
            f"Decoded-pixel conflicting labels detected: {pixel_dup_stats['conflicting_label_pixel_groups']} groups "
            f"({pixel_dup_stats['conflicting_label_pixel_images']} images)"
        )

    gate_passed = len(blockers) == 0

    report: dict[str, Any] = {
        "checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_passed": gate_passed,
        "blockers": blockers,
        "manifest_fingerprints": file_fingerprints,
        "manifest_hash_matches_split_report": manifest_hash_matches_split_report,
        "total_valid_images_checked": total_checked,
        "split_counts": split_counts,
        "subject_counts": {sp: len(split_subjects[sp]) for sp in SPLIT_NAMES},
        "label_convention": {
            "raw_eye_state_1": "OPEN (label=0)",
            "raw_eye_state_0": "CLOSED (label=1)",
            "positive_class": "CLOSED (label=1)",
        },
        "label_counts": label_counts,
        "integrity_checks": {
            "invalid_rows_in_splits": len(invalid_rows_in_splits),
            "non_portable_paths": len(non_portable_paths),
            "missing_files": len(missing_files),
            "unreadable_files": len(unreadable_files),
            "disk_byte_hash_mismatches": len(byte_hash_mismatches),
            "label_mapping_errors": len(label_mapping_errors),
            "remaining_byte_duplicate_groups": byte_dup_groups_remaining,
        },
        "leakage_checks": {
            "subject_overlap": {
                "train_val": len(subj_tv),
                "train_test": len(subj_tt),
                "val_test": len(subj_vt),
            },
            "byte_level_sha256_overlap": {
                "train_val": len(byte_tv),
                "train_test": len(byte_tt),
                "val_test": len(byte_vt),
            },
            "decoded_pixel_sha256_overlap": {
                "train_val": len(pixel_tv),
                "train_test": len(pixel_tt),
                "val_test": len(pixel_vt),
            },
        },
        "decoded_pixel_duplicate_analysis": pixel_dup_stats,
        "scientific_note": (
            "Exact byte-level and decoded-pixel SHA-256 hashing catches bit-identical PNG files "
            "and re-encoded pixel-identical images, but does NOT prove absence of near-duplicates "
            "(e.g., consecutive video frames differing by sensor noise or 1-pixel shift)."
        ),
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DMS-ML-02 Data Integrity Gate on MRL manifests.")
    parser.add_argument("--raw-dir", default="data/raw/mrl_eye")
    parser.add_argument("--manifests-dir", default="data/manifests")
    parser.add_argument("--split-report", default="artifacts/dataset/split_report.json")
    parser.add_argument("--out", default="artifacts/ml/data_integrity_report.json")
    args = parser.parse_args()

    try:
        report = run_data_integrity_gate(
            raw_dir=args.raw_dir,
            manifests_dir=args.manifests_dir,
            split_report_path=args.split_report,
            output_path=args.out,
        )
        print(
            f"Data Integrity Gate: passed={report['gate_passed']} | "
            f"checked={report['total_valid_images_checked']} | "
            f"splits={report['split_counts']} | "
            f"pixel_dup_groups={report['decoded_pixel_duplicate_analysis']['total_duplicate_pixel_groups']} | "
            f"cross_split_pixel={report['decoded_pixel_duplicate_analysis']['cross_split_pixel_groups']} | "
            f"conflicting_pixel={report['decoded_pixel_duplicate_analysis']['conflicting_label_pixel_groups']}"
        )
        if not report["gate_passed"]:
            for b in report["blockers"]:
                print(f"[BLOCKER] {b}", file=sys.stderr)
            return 2
        return 0
    except Exception as exc:
        print(f"[ERROR] Data integrity gate failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
