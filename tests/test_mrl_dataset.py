"""Unit and integration tests for MRL Eye Dataset acquisition, validation, split, and EDA.

Uses small synthetic fixtures in temporary directories ONLY for code verification;
synthetic fixtures are never used as real dataset EDA results.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import cv2
import numpy as np

from src.ml_data.acquisition import validate_zip_members_safe
from src.ml_data.eda_mrl import generate_eda_charts
from src.ml_data.mrl_schema import (
    REASON_CONFLICTING_DUPLICATE_LABEL,
    REASON_CROSS_SUBJECT_DUPLICATE,
    REASON_INTRA_SUBJECT_DUPLICATE,
    REASON_INVALID_FILENAME,
    REASON_INVALID_METADATA,
    REASON_NONE,
    REASON_UNREADABLE_IMAGE,
    parse_mrl_filename,
)
from src.ml_data.split_mrl import create_subject_independent_split
from src.ml_data.validate_mrl import MANIFEST_COLUMNS, validate_mrl_directory


def _write_gray_png(path: Path, value: int, size: tuple[int, int] = (48, 48), seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    img = np.clip(value + rng.integers(-15, 16, size=(size[1], size[0])), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode synthetic PNG")
    path.write_bytes(enc.tobytes())


class TestMRLDatasetPipeline(unittest.TestCase):
    """Covers all 11 mandatory test categories in DMS-ML-01 Section 13 + Zip Slip safety."""

    def test_filename_parser_and_verified_label_mapping(self) -> None:
        # Raw MRL eye_state=1 -> OPEN -> project label=0
        meta_open, reason_open = parse_mrl_filename("s0028_00001_0_1_1_2_1_02.png")
        self.assertEqual(reason_open, REASON_NONE)
        self.assertIsNotNone(meta_open)
        self.assertEqual(meta_open.subject_id, "s0028")
        self.assertEqual(meta_open.image_id, "s0028_00001")
        self.assertEqual(meta_open.gender_code, "0")
        self.assertEqual(meta_open.glasses, "1")
        self.assertEqual(meta_open.raw_eye_state, "1")
        self.assertEqual(meta_open.eye_state, "OPEN")
        self.assertEqual(meta_open.label, 0)
        self.assertEqual(meta_open.reflection, "2")
        self.assertEqual(meta_open.illumination, "1")
        self.assertEqual(meta_open.sensor_id, "02")

        # Raw MRL eye_state=0 -> CLOSED -> project label=1
        meta_closed, reason_closed = parse_mrl_filename("s0001_00002_1_0_0_0_0_01.png")
        self.assertEqual(reason_closed, REASON_NONE)
        self.assertIsNotNone(meta_closed)
        self.assertEqual(meta_closed.eye_state, "CLOSED")
        self.assertEqual(meta_closed.label, 1)

    def test_invalid_filename_and_invalid_metadata(self) -> None:
        m1, r1 = parse_mrl_filename("not_an_mrl_file.png")
        self.assertIsNone(m1)
        self.assertEqual(r1, REASON_INVALID_FILENAME)

        # Invalid eye_state=2
        m2, r2 = parse_mrl_filename("s0001_00001_0_0_2_0_1_01.png")
        self.assertIsNone(m2)
        self.assertEqual(r2, REASON_INVALID_METADATA)

        # Invalid sensor_id=99
        m3, r3 = parse_mrl_filename("s0001_00001_0_0_1_0_1_99.png")
        self.assertIsNone(m3)
        self.assertEqual(r3, REASON_INVALID_METADATA)

        # Invalid reflection=5
        m4, r4 = parse_mrl_filename("s0001_00001_0_0_1_5_1_01.png")
        self.assertIsNone(m4)
        self.assertEqual(r4, REASON_INVALID_METADATA)

    def test_zip_slip_path_traversal_blocked(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("../escape.txt", "malicious")
        buf.seek(0)
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(buf, "r") as zf:
                with self.assertRaises(ValueError):
                    validate_zip_members_safe(zf, tmp)

        buf_abs = io.BytesIO()
        with zipfile.ZipFile(buf_abs, "w") as zf:
            zf.writestr("C:/Windows/evil.txt", "malicious")
        buf_abs.seek(0)
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(buf_abs, "r") as zf:
                with self.assertRaises(ValueError):
                    validate_zip_members_safe(zf, tmp)

    def test_validation_corrupt_duplicates_manifest_schema_and_portable_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            # 4 valid subjects with distinct images
            seed = 100
            for subj_idx in range(1, 5):
                sid = f"s{subj_idx:04d}"
                for img_idx in range(1, 5):
                    raw_eye = "1" if img_idx % 2 == 0 else "0"
                    sensor = f"0{((subj_idx + img_idx) % 3) + 1}"
                    fname = f"{sid}_{img_idx:05d}_0_0_{raw_eye}_0_1_{sensor}.png"
                    _write_gray_png(root / sid / fname, value=120, seed=seed)
                    seed += 1

            # Corrupt image
            corrupt_path = root / "s0001" / "s0001_00090_0_0_1_0_1_01.png"
            corrupt_path.write_bytes(b"not-a-valid-png")

            # Invalid filename
            _write_gray_png(root / "s0001" / "badname.png", value=100, seed=999)

            # Intra-subject exact duplicate (same bytes as s0001_00001, same subject & label)
            src_bytes = (root / "s0001" / "s0001_00001_0_0_0_0_1_03.png").read_bytes()
            (root / "s0001" / "s0001_00091_0_0_0_0_1_03.png").write_bytes(src_bytes)

            # Conflicting duplicate label (identical bytes with OPEN=1 and CLOSED=0)
            conflict_img = root / "s0002" / "s0002_00092_0_0_1_0_1_01.png"
            _write_gray_png(conflict_img, value=180, seed=777)
            (root / "s0002" / "s0002_00093_0_0_0_0_1_01.png").write_bytes(conflict_img.read_bytes())

            # Cross-subject exact duplicate (same bytes across s0003 and s0004)
            cross_img = root / "s0003" / "s0003_00094_0_0_1_0_1_02.png"
            _write_gray_png(cross_img, value=90, seed=888)
            (root / "s0004" / "s0004_00095_0_0_1_0_1_02.png").write_bytes(cross_img.read_bytes())

            manifest_csv = Path(tmp) / "manifests" / "mrl_manifest.csv"
            summary_json = Path(tmp) / "artifacts" / "dataset_summary.json"
            excl_json = Path(tmp) / "artifacts" / "exclusion_report.json"

            summary = validate_mrl_directory(root, manifest_csv, summary_json, excl_json)
            excl = json.loads(excl_json.read_text(encoding="utf-8"))

            self.assertEqual(summary["valid_images"], 16)
            self.assertEqual(excl["exclusion_reason_counts"][REASON_UNREADABLE_IMAGE], 1)
            self.assertEqual(excl["exclusion_reason_counts"][REASON_INVALID_FILENAME], 1)
            self.assertEqual(excl["exclusion_reason_counts"][REASON_INTRA_SUBJECT_DUPLICATE], 1)
            self.assertEqual(excl["exclusion_reason_counts"][REASON_CONFLICTING_DUPLICATE_LABEL], 2)
            self.assertEqual(excl["exclusion_reason_counts"][REASON_CROSS_SUBJECT_DUPLICATE], 2)

            # Verify manifest schema & portable POSIX relative paths (no drive letters / backslashes)
            with manifest_csv.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertEqual(list(reader.fieldnames or []), MANIFEST_COLUMNS)
                rows = list(reader)
            for r in rows:
                self.assertNotIn("\\", r["relative_path"])
                self.assertNotIn(":", r["relative_path"])

    def test_deterministic_subject_and_hash_disjoint_split_and_eda(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            seed = 1000
            for subj_idx in range(1, 10):
                sid = f"s{subj_idx:04d}"
                glasses = "1" if subj_idx % 3 == 0 else "0"
                for img_idx in range(1, 7):
                    raw_eye = "1" if img_idx % 2 == 0 else "0"
                    sensor = f"0{(img_idx % 3) + 1}"
                    fname = f"{sid}_{img_idx:05d}_0_{glasses}_{raw_eye}_0_1_{sensor}.png"
                    _write_gray_png(root / sid / fname, value=110, seed=seed)
                    seed += 1

            manifest_csv = Path(tmp) / "mrl_manifest.csv"
            summary_json = Path(tmp) / "summary.json"
            excl_json = Path(tmp) / "excl.json"
            validate_mrl_directory(root, manifest_csv, summary_json, excl_json)

            # Run split twice with same seed -> MUST be 100% deterministic
            rep1 = create_subject_independent_split(
                manifest_csv, Path(tmp) / "run1", Path(tmp) / "rep1.json", seed=42, num_trials=300
            )
            rep2 = create_subject_independent_split(
                manifest_csv, Path(tmp) / "run2", Path(tmp) / "rep2.json", seed=42, num_trials=300
            )

            self.assertEqual(rep1["splits"], rep2["splits"])
            self.assertTrue(rep1["leakage_checks"]["passed"])
            self.assertTrue(rep1["test_set_locked"])
            self.assertEqual(rep1["leakage_checks"]["subject_overlap_train_val"], 0)
            self.assertEqual(rep1["leakage_checks"]["subject_overlap_train_test"], 0)
            self.assertEqual(rep1["leakage_checks"]["subject_overlap_val_test"], 0)
            self.assertEqual(rep1["leakage_checks"]["content_hash_overlap_train_val"], 0)
            self.assertEqual(rep1["leakage_checks"]["content_hash_overlap_train_test"], 0)
            self.assertEqual(rep1["leakage_checks"]["content_hash_overlap_val_test"], 0)

            # Verify EDA chart generation runs cleanly on outputs
            charts = generate_eda_charts(
                Path(tmp) / "run1" / "mrl_splits.csv",
                summary_json,
                excl_json,
                Path(tmp) / "rep1.json",
                Path(tmp) / "charts",
            )
            self.assertEqual(len(charts), 6)
            for p in charts:
                self.assertTrue(p.is_file())
                self.assertGreater(p.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
