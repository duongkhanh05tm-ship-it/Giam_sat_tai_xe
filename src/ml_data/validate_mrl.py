"""Streaming dataset validation and portable manifest generator for MRL Eye Dataset.

Policy (DMS-ML-01 Sections 6 & 7):
- Bounded memory: reads & decodes one image at a time, never loads the full dataset into RAM.
- Deterministic order: files sorted by POSIX relative path (portable, no hardcoded drive letter).
- Explicit exclusion reason codes for corrupt images, invalid filenames/metadata, and duplicates:
    * CONFLICTING_DUPLICATE_LABEL: same content_hash appears with both OPEN and CLOSED labels -> exclude all copies.
    * CROSS_SUBJECT_DUPLICATE: same content_hash appears across multiple subject_ids -> exclude all copies (zero cross-subject leakage).
    * INTRA_SUBJECT_DUPLICATE: exact duplicate within the same subject & label -> keep first deterministic copy, exclude duplicates.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

from src.ml_data.mrl_schema import (
    IMAGE_EXTENSIONS,
    REASON_CONFLICTING_DUPLICATE_LABEL,
    REASON_CROSS_SUBJECT_DUPLICATE,
    REASON_INTRA_SUBJECT_DUPLICATE,
    REASON_INVALID_DIMENSIONS,
    REASON_NONE,
    REASON_UNREADABLE_IMAGE,
    parse_mrl_filename,
)


MANIFEST_COLUMNS: list[str] = [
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
    "exclusion_reason",
    "gender_code",
    "glasses",
    "reflection",
    "illumination",
    "sensor_id",
]


def _decode_image_from_bytes(raw_bytes: bytes) -> tuple[int, int, int] | None:
    """Decode image dimensions (width, height, channels) from raw file bytes without loading dataset."""
    if not raw_bytes:
        return None
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        h, w = img.shape
        c = 1
    elif img.ndim == 3:
        h, w, c = img.shape
    else:
        return None
    return int(w), int(h), int(c)


def validate_mrl_directory(
    raw_dir: str | Path,
    manifest_path: str | Path,
    summary_path: str | Path,
    exclusion_path: str | Path,
) -> dict[str, Any]:
    """Validate all images under raw_dir, detect duplicates, and emit manifest + reports."""
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {root}")

    all_files = sorted(
        (p for p in root.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )

    non_image_files: list[str] = []
    records: list[dict[str, Any]] = []

    # Pass 1: streaming read, SHA-256 content hash, filename parsing, image decode
    for file_path in all_files:
        rel_posix = file_path.relative_to(root).as_posix()
        if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            non_image_files.append(rel_posix)
            continue

        raw_bytes = file_path.read_bytes()
        content_hash = hashlib.sha256(raw_bytes).hexdigest()

        meta, parse_reason = parse_mrl_filename(file_path.name)
        dims = _decode_image_from_bytes(raw_bytes)

        width = height = channels = 0
        decode_reason = REASON_NONE
        if dims is None:
            decode_reason = REASON_UNREADABLE_IMAGE
        else:
            width, height, channels = dims
            if width <= 0 or height <= 0 or channels <= 0:
                decode_reason = REASON_INVALID_DIMENSIONS

        if parse_reason != REASON_NONE:
            reason = parse_reason
            valid = False
        elif decode_reason != REASON_NONE:
            reason = decode_reason
            valid = False
        else:
            reason = REASON_NONE
            valid = True

        records.append(
            {
                "image_id": meta.image_id if meta is not None else file_path.stem,
                "relative_path": rel_posix,
                "subject_id": meta.subject_id if meta is not None else "",
                "eye_state": meta.eye_state if meta is not None else "UNKNOWN",
                "label": meta.label if meta is not None else -1,
                "width": width,
                "height": height,
                "channels": channels,
                "content_hash": content_hash,
                "valid": valid,
                "exclusion_reason": reason,
                "gender_code": meta.gender_code if meta is not None else "",
                "glasses": meta.glasses if meta is not None else "",
                "reflection": meta.reflection if meta is not None else "",
                "illumination": meta.illumination if meta is not None else "",
                "sensor_id": meta.sensor_id if meta is not None else "",
            }
        )

    # Pass 2: duplicate content-hash analysis across valid records
    hash_groups: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        if rec["valid"]:
            hash_groups[rec["content_hash"]].append(idx)

    duplicate_stats = {
        "duplicate_hash_groups_total": 0,
        "conflicting_label_groups": 0,
        "conflicting_label_images_excluded": 0,
        "cross_subject_same_label_groups": 0,
        "cross_subject_images_excluded": 0,
        "intra_subject_duplicate_groups": 0,
        "intra_subject_duplicate_images_excluded": 0,
    }

    for _h, indices in hash_groups.items():
        if len(indices) <= 1:
            continue
        duplicate_stats["duplicate_hash_groups_total"] += 1
        labels = {records[i]["label"] for i in indices}
        subjects = {records[i]["subject_id"] for i in indices}

        if len(labels) > 1:
            duplicate_stats["conflicting_label_groups"] += 1
            for i in indices:
                records[i]["valid"] = False
                records[i]["exclusion_reason"] = REASON_CONFLICTING_DUPLICATE_LABEL
                duplicate_stats["conflicting_label_images_excluded"] += 1
        elif len(subjects) > 1:
            duplicate_stats["cross_subject_same_label_groups"] += 1
            for i in indices:
                records[i]["valid"] = False
                records[i]["exclusion_reason"] = REASON_CROSS_SUBJECT_DUPLICATE
                duplicate_stats["cross_subject_images_excluded"] += 1
        else:
            duplicate_stats["intra_subject_duplicate_groups"] += 1
            # Keep deterministic first index (sorted by relative_path); exclude redundant copies
            for i in indices[1:]:
                records[i]["valid"] = False
                records[i]["exclusion_reason"] = REASON_INTRA_SUBJECT_DUPLICATE
                duplicate_stats["intra_subject_duplicate_images_excluded"] += 1

    # Write portable manifest CSV
    manifest_out = Path(manifest_path)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for rec in records:
            row = dict(rec)
            row["valid"] = "true" if rec["valid"] else "false"
            writer.writerow(row)

    # Aggregate summary & exclusion reports
    valid_records = [r for r in records if r["valid"]]
    excluded_records = [r for r in records if not r["valid"]]

    reason_counts = Counter(r["exclusion_reason"] for r in excluded_records)
    eye_counts = Counter(r["eye_state"] for r in valid_records)
    label_counts = Counter(str(r["label"]) for r in valid_records)
    channel_counts = Counter(str(r["channels"]) for r in valid_records)
    gender_counts = Counter(r["gender_code"] for r in valid_records)
    glasses_counts = Counter(r["glasses"] for r in valid_records)
    reflection_counts = Counter(r["reflection"] for r in valid_records)
    illumination_counts = Counter(r["illumination"] for r in valid_records)
    sensor_counts = Counter(r["sensor_id"] for r in valid_records)
    dim_pairs = Counter(f"{r['width']}x{r['height']}" for r in valid_records)

    widths = [r["width"] for r in valid_records]
    heights = [r["height"] for r in valid_records]

    per_subject: dict[str, dict[str, int]] = {}
    for r in valid_records:
        sid = r["subject_id"]
        if sid not in per_subject:
            per_subject[sid] = {"total": 0, "OPEN": 0, "CLOSED": 0}
        per_subject[sid]["total"] += 1
        per_subject[sid][r["eye_state"]] += 1

    summary: dict[str, Any] = {
        "total_files_scanned": len(all_files),
        "non_image_files_count": len(non_image_files),
        "non_image_files_sample": non_image_files[:20],
        "total_image_files": len(records),
        "valid_images": len(valid_records),
        "excluded_images": len(excluded_records),
        "unique_subjects_valid": len(per_subject),
        "subject_ids": sorted(per_subject.keys()),
        "label_convention": {"OPEN": 0, "CLOSED": 1, "raw_mrl_mapping": {"1": "OPEN(0)", "0": "CLOSED(1)"}},
        "eye_state_counts": dict(sorted(eye_counts.items())),
        "label_counts": dict(sorted(label_counts.items())),
        "channels_counts": dict(sorted(channel_counts.items())),
        "width_stats": {
            "min": int(min(widths)) if widths else 0,
            "median": float(np.median(widths)) if widths else 0.0,
            "mean": round(float(np.mean(widths)), 2) if widths else 0.0,
            "max": int(max(widths)) if widths else 0,
        },
        "height_stats": {
            "min": int(min(heights)) if heights else 0,
            "median": float(np.median(heights)) if heights else 0.0,
            "mean": round(float(np.mean(heights)), 2) if heights else 0.0,
            "max": int(max(heights)) if heights else 0,
        },
        "top_10_resolutions": dim_pairs.most_common(10),
        "metadata_counts": {
            "gender_code": dict(sorted(gender_counts.items())),
            "glasses": dict(sorted(glasses_counts.items())),
            "reflection": dict(sorted(reflection_counts.items())),
            "illumination": dict(sorted(illumination_counts.items())),
            "sensor_id": dict(sorted(sensor_counts.items())),
        },
        "duplicate_stats": duplicate_stats,
        "per_subject_counts": dict(sorted(per_subject.items())),
    }

    exclusion_samples: dict[str, list[str]] = defaultdict(list)
    for r in excluded_records:
        rc = r["exclusion_reason"]
        if len(exclusion_samples[rc]) < 20:
            exclusion_samples[rc].append(r["relative_path"])

    exclusion_report: dict[str, Any] = {
        "total_image_files": len(records),
        "valid_images": len(valid_records),
        "excluded_images": len(excluded_records),
        "exclusion_reason_counts": dict(sorted(reason_counts.items())),
        "duplicate_stats": duplicate_stats,
        "policy": {
            REASON_CONFLICTING_DUPLICATE_LABEL: "All copies excluded because identical bytes carry conflicting labels.",
            REASON_CROSS_SUBJECT_DUPLICATE: "All copies excluded to guarantee zero cross-subject / cross-split content leakage.",
            REASON_INTRA_SUBJECT_DUPLICATE: "First deterministic copy retained; redundant exact duplicates within same subject excluded.",
        },
        "sample_excluded_paths_by_reason": dict(sorted(exclusion_samples.items())),
    }

    summary_out = Path(summary_path)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    exclusion_out = Path(exclusion_path)
    exclusion_out.parent.mkdir(parents=True, exist_ok=True)
    exclusion_out.write_text(json.dumps(exclusion_report, indent=2), encoding="utf-8")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate MRL Eye Dataset and build manifest CSV.")
    parser.add_argument("--raw-dir", default="data/raw/mrl_eye")
    parser.add_argument("--manifest-out", default="data/manifests/mrl_manifest.csv")
    parser.add_argument("--summary-out", default="artifacts/dataset/dataset_summary.json")
    parser.add_argument("--exclusion-out", default="artifacts/dataset/exclusion_report.json")
    args = parser.parse_args()

    try:
        summary = validate_mrl_directory(
            raw_dir=args.raw_dir,
            manifest_path=args.manifest_out,
            summary_path=args.summary_out,
            exclusion_path=args.exclusion_out,
        )
        print(
            f"Validation complete: total_images={summary['total_image_files']}, "
            f"valid={summary['valid_images']}, excluded={summary['excluded_images']}, "
            f"subjects={summary['unique_subjects_valid']}"
        )
        return 0
    except Exception as exc:
        print(f"[ERROR] Validation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
