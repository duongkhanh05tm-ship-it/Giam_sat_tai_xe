"""Automated unit and integration tests for DMS-ML-02 (HOG + Linear SVM pipeline).

Covers all 18 mandatory items in DMS-ML-02 Section 16 using small synthetic fixtures.
Synthetic fixtures are strictly for code/invariant verification and are NEVER reported
as real MRL Eye Dataset evaluation metrics.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.eye_preprocessing import (
    EyePreprocessingConfig,
    InvalidEyeImageError,
    decode_eye_image_bytes,
    preprocess_eye_image,
)
from src.ml.data_integrity import compute_decoded_pixel_hash, run_data_integrity_gate
from src.ml.evaluate_svm import run_locked_test_evaluation
from src.ml.feature_extractor import (
    EyeFeatureExtractor,
    FeatureCacheManager,
    HOGConfig,
    build_cache_key,
    compute_manifest_sha256,
)
from src.ml.metrics_utils import compute_binary_classification_metrics
from src.ml.model_bundle import (
    BUNDLE_SCHEMA_VERSION,
    EyeStateModelBundle,
    LABEL_CLOSED,
    LABEL_OPEN,
)


def _make_synthetic_open_eye(size: int = 64, seed: int = 0) -> np.ndarray:
    """Synthetic OPEN-like eye patch: dark circular pupil/iris inside bright sclera."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 195, dtype=np.uint8)
    center = (size // 2, size // 2)
    cv2.ellipse(img, center, (size // 3, size // 4), 0, 0, 360, 235, -1)
    cv2.circle(img, center, max(4, size // 6), 35, -1)
    cv2.circle(img, (center[0] - 2, center[1] - 2), max(1, size // 18), 240, -1)
    noise = rng.integers(-6, 7, size=(size, size), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _make_synthetic_closed_eye(size: int = 64, seed: int = 0) -> np.ndarray:
    """Synthetic CLOSED-like eye patch: horizontal dark eyelid crease across uniform skin."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 150, dtype=np.uint8)
    y_mid = size // 2
    cv2.line(img, (size // 6, y_mid), (5 * size // 6, y_mid), 30, thickness=max(2, size // 16))
    noise = rng.integers(-6, 7, size=(size, size), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class TestDMSML02Pipeline(unittest.TestCase):
    """Comprehensive verification of preprocessing, HOG, cache, bundle, metrics, and isolation."""

    def test_01_grayscale_and_02_bgr_rgb_explicit_conversion(self) -> None:
        cfg = EyePreprocessingConfig(image_size=(48, 48), normalization="raw_0_1")

        # 1. Grayscale input (2D and HxWx1)
        gray = _make_synthetic_open_eye(64, seed=1)
        out_2d = preprocess_eye_image(gray, color_space="GRAY", config=cfg)
        out_3d1 = preprocess_eye_image(gray[:, :, None], color_space="GRAY", config=cfg)
        self.assertEqual(out_2d.shape, (48, 48))
        self.assertEqual(out_2d.dtype, np.float32)
        np.testing.assert_array_equal(out_2d, out_3d1)

        # 2. Explicit BGR vs RGB conversion must NOT guess channel order
        # Pure Red in RGB is (255, 0, 0), whereas in BGR (255, 0, 0) is Pure Blue -> distinct luminance!
        patch = np.zeros((48, 48, 3), dtype=np.uint8)
        patch[:, :, 0] = 255
        out_as_bgr = preprocess_eye_image(patch, color_space="BGR", config=cfg)
        out_as_rgb = preprocess_eye_image(patch, color_space="RGB", config=cfg)
        self.assertGreater(float(np.mean(out_as_rgb)), float(np.mean(out_as_bgr)) + 0.1)

        # Verify exact parity with cv2.cvtColor
        expected_bgr = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        expected_rgb = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        np.testing.assert_allclose(out_as_bgr, expected_bgr, atol=1e-6)
        np.testing.assert_allclose(out_as_rgb, expected_rgb, atol=1e-6)

    def test_03_invalid_image_handling(self) -> None:
        cfg = EyePreprocessingConfig()
        with self.assertRaises(InvalidEyeImageError):
            preprocess_eye_image(None, color_space="GRAY", config=cfg)  # type: ignore[arg-type]
        with self.assertRaises(InvalidEyeImageError):
            preprocess_eye_image(np.array([], dtype=np.uint8), color_space="GRAY", config=cfg)
        with self.assertRaises(InvalidEyeImageError):
            preprocess_eye_image(np.zeros((1, 1), dtype=np.uint8), color_space="GRAY", config=cfg)
        with self.assertRaises(InvalidEyeImageError):
            # 3-channel image passed as GRAY must fail
            preprocess_eye_image(np.zeros((32, 32, 3), dtype=np.uint8), color_space="GRAY", config=cfg)
        with self.assertRaises(InvalidEyeImageError):
            # 2D grayscale passed as BGR must fail
            preprocess_eye_image(np.zeros((32, 32), dtype=np.uint8), color_space="BGR", config=cfg)
        with self.assertRaises(InvalidEyeImageError):
            # Unknown color_space
            preprocess_eye_image(np.zeros((32, 32), dtype=np.uint8), color_space="HSV", config=cfg)
        with self.assertRaises(InvalidEyeImageError):
            # Non-finite float image
            bad = np.ones((32, 32), dtype=np.float32)
            bad[5, 5] = np.nan
            preprocess_eye_image(bad, color_space="GRAY", config=cfg)
        with self.assertRaises(InvalidEyeImageError):
            decode_eye_image_bytes(b"not-a-valid-png")
        with self.assertRaises(InvalidEyeImageError):
            decode_eye_image_bytes(b"")

    def test_04_constant_intensity_05_deterministic_06_hog_dim_07_finite(self) -> None:
        # Check exact HOG feature dimensions across candidate configurations
        dim_cases = [
            ((48, 48), (8, 8), 9, 900),
            ((32, 32), (8, 8), 9, 324),
            ((64, 64), (8, 8), 9, 1764),
            ((48, 48), (6, 6), 9, 1764),
            ((48, 48), (8, 8), 8, 800),
        ]
        for size, ppc, ori, expected_dim in dim_cases:
            ext = EyeFeatureExtractor(
                EyePreprocessingConfig(image_size=size, normalization="raw_0_1"),
                HOGConfig(orientations=ori, pixels_per_cell=ppc, cells_per_block=(2, 2)),
            )
            self.assertEqual(ext.expected_feature_dim, expected_dim)

        # Constant-intensity images across all normalizations must stay finite (no NaN/Inf)
        for norm in ("raw_0_1", "per_image_minmax", "per_image_zscore", "clahe_0_1"):
            pre_cfg = EyePreprocessingConfig(image_size=(48, 48), normalization=norm)
            ext = EyeFeatureExtractor(pre_cfg, HOGConfig(transform_sqrt=False))
            for const_val in (0, 128, 255):
                const_img = np.full((60, 60), const_val, dtype=np.uint8)
                p1 = preprocess_eye_image(const_img, "GRAY", pre_cfg)
                p2 = preprocess_eye_image(const_img, "GRAY", pre_cfg)
                np.testing.assert_array_equal(p1, p2)  # Deterministic
                self.assertTrue(np.all(np.isfinite(p1)))
                feat = ext.extract_from_image(const_img, "GRAY")
                self.assertEqual(feat.shape, (900,))
                self.assertEqual(feat.dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(feat)))

        # transform_sqrt=True must reject signed zscore normalization
        with self.assertRaises(ValueError):
            EyeFeatureExtractor(
                EyePreprocessingConfig(normalization="per_image_zscore"),
                HOGConfig(transform_sqrt=True),
            )

    def test_08_label_09_score_dir_10_parity_11_roundtrip_12_schema_17_synthetic_18_integrity(self) -> None:
        pre_cfg = EyePreprocessingConfig(image_size=(32, 32), normalization="raw_0_1")
        hog_cfg = HOGConfig(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
        ext = EyeFeatureExtractor(pre_cfg, hog_cfg)

        # Build small separable synthetic dataset: OPEN=0, CLOSED=1
        X_list = []
        y_list = []
        open_imgs = [_make_synthetic_open_eye(64, seed=i) for i in range(16)]
        closed_imgs = [_make_synthetic_closed_eye(64, seed=100 + i) for i in range(16)]
        for img in open_imgs:
            X_list.append(ext.extract_from_image(img, "GRAY"))
            y_list.append(LABEL_OPEN)
        for img in closed_imgs:
            X_list.append(ext.extract_from_image(img, "GRAY"))
            y_list.append(LABEL_CLOSED)

        X_syn = np.vstack(X_list).astype(np.float32)
        y_syn = np.array(y_list, dtype=np.int32)

        pipe = Pipeline([("scaler", StandardScaler()), ("svm", LinearSVC(C=1.0, random_state=42))])
        pipe.fit(X_syn, y_syn)

        bundle = EyeStateModelBundle(
            preprocessing_config=pre_cfg,
            hog_config=hog_cfg,
            estimator=pipe,
            decision_threshold=0.0,
            metadata={"model_id": "synthetic_unit_test_model"},
        )

        # 08 & 09: Verify label mapping and decision score direction (CLOSED > 0, OPEN < 0)
        pred_open = bundle.predict_eye_image(open_imgs[0], "GRAY")
        pred_closed = bundle.predict_eye_image(closed_imgs[0], "GRAY")
        self.assertEqual(pred_open.label, LABEL_OPEN)
        self.assertEqual(pred_open.eye_state, "OPEN")
        self.assertLess(pred_open.decision_score, 0.0)
        self.assertEqual(pred_closed.label, LABEL_CLOSED)
        self.assertEqual(pred_closed.eye_state, "CLOSED")
        self.assertGreater(pred_closed.decision_score, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # 10: Shared preprocessing parity (disk PNG -> extract_from_file vs in-memory GRAY)
            sample_png = tmp_dir / "eye.png"
            cv2.imwrite(str(sample_png), closed_imgs[0])
            feat_disk = ext.extract_from_file(sample_png)
            feat_mem = ext.extract_from_image(closed_imgs[0], "GRAY")
            np.testing.assert_array_equal(feat_disk, feat_mem)

            # 11: Serialization round-trip
            model_path = tmp_dir / "eye_state_svm.joblib"
            meta_path = tmp_dir / "eye_state_svm.metadata.json"
            saved_meta = bundle.save(model_path, meta_path)
            self.assertIn("model_sha256", saved_meta)

            reloaded = EyeStateModelBundle.load(model_path, meta_path, verify_sha256=True)
            re_pred_closed = reloaded.predict_eye_image(closed_imgs[0], "GRAY")
            self.assertEqual(re_pred_closed.label, pred_closed.label)
            self.assertAlmostEqual(re_pred_closed.decision_score, pred_closed.decision_score, places=10)

            # 12: Metadata schema validation rejects tampered schema/label_mapping/feature_dim
            bad_meta_path = tmp_dir / "bad_schema.json"
            bad_meta = dict(saved_meta)
            bad_meta["schema_version"] = "wrong_schema_v999"
            bad_meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                EyeStateModelBundle.load(model_path, bad_meta_path, verify_sha256=True)

            bad_label_path = tmp_dir / "bad_labels.json"
            bad_label = dict(saved_meta)
            bad_label["label_mapping"] = {"OPEN": 1, "CLOSED": 0}
            bad_label_path.write_text(json.dumps(bad_label), encoding="utf-8")
            with self.assertRaises(ValueError):
                EyeStateModelBundle.load(model_path, bad_label_path, verify_sha256=True)

            # 18: Artifact integrity check catches modified joblib bytes
            tampered_model = tmp_dir / "tampered.joblib"
            raw_bytes = model_path.read_bytes()
            tampered_model.write_bytes(raw_bytes + b"X")
            with self.assertRaises(ValueError):
                EyeStateModelBundle.load(tampered_model, meta_path, verify_sha256=True)

    def test_13_feature_cache_invalidation_and_safe_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw"
            raw_dir.mkdir()
            manifest_csv = tmp_dir / "train.csv"
            rows = []
            for i in range(6):
                img = _make_synthetic_open_eye(48, seed=i) if i % 2 == 0 else _make_synthetic_closed_eye(48, seed=i)
                fname = f"s0001_{i:05d}_0_0_{1 if i % 2 == 0 else 0}_0_0_01.png"
                p = raw_dir / fname
                cv2.imwrite(str(p), img)
                rows.append({"relative_path": fname, "label": str(0 if i % 2 == 0 else 1)})

            with manifest_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["relative_path", "label"])
                w.writeheader()
                w.writerows(rows)

            cache_mgr = FeatureCacheManager(tmp_dir / "cache")
            ext_a = EyeFeatureExtractor(EyePreprocessingConfig(image_size=(32, 32), normalization="raw_0_1"))
            ext_b = EyeFeatureExtractor(EyePreprocessingConfig(image_size=(32, 32), normalization="clahe_0_1"))

            X1, y1, info1 = cache_mgr.extract_or_load_split("train", manifest_csv, raw_dir, ext_a, batch_size=2, max_workers=1)
            self.assertFalse(info1["cache_hit"])
            self.assertEqual(X1.shape, (6, 324))
            self.assertEqual(X1.dtype, np.float32)

            # Second call with identical manifest + config must hit cache
            X2, y2, info2 = cache_mgr.extract_or_load_split("train", manifest_csv, raw_dir, ext_a, batch_size=2, max_workers=1)
            self.assertTrue(info2["cache_hit"])
            np.testing.assert_array_equal(np.asarray(X1), np.asarray(X2))
            np.testing.assert_array_equal(y1, y2)

            # Changing preprocessing config must produce a DIFFERENT cache key (invalidation)
            sha = compute_manifest_sha256(manifest_csv)
            key_a = build_cache_key("train", sha, ext_a.config_fingerprint(), 6)
            key_b = build_cache_key("train", sha, ext_b.config_fingerprint(), 6)
            self.assertNotEqual(key_a, key_b)

            # Simulate interrupted cache (status='in_progress', completed_rows=2) -> must safely resume
            del X1, X2
            cache_dir_a = Path(info1["cache_dir"])
            meta_file = cache_dir_a / "cache_meta.json"
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            meta["status"] = "in_progress"
            meta["completed_rows"] = 2
            meta_file.write_text(json.dumps(meta), encoding="utf-8")
            X3, _y3, info3 = cache_mgr.extract_or_load_split("train", manifest_csv, raw_dir, ext_a, batch_size=2, max_workers=1)
            self.assertFalse(info3["cache_hit"])
            self.assertEqual(info3["resumed_from_row"], 2)
            self.assertEqual(info3["status"], "complete")
            del X3

    def test_14_isolation_decoded_pixel_leakage_and_16_portable_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw"
            m_dir = tmp_dir / "manifests"
            raw_dir.mkdir()
            m_dir.mkdir()

            # Create two PNGs with DIFFERENT compression levels (different file bytes)
            # but IDENTICAL decoded pixels across train and test -> MUST block Data Integrity Gate!
            shared_img = _make_synthetic_open_eye(48, seed=77)
            val_img = _make_synthetic_closed_eye(48, seed=88)

            f_train = "s0001_00001_0_0_1_0_0_01.png"
            f_val = "s0002_00001_0_0_0_0_0_01.png"
            f_test = "s0003_00001_0_0_1_0_0_01.png"

            cv2.imwrite(str(raw_dir / f_train), shared_img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            cv2.imwrite(str(raw_dir / f_val), val_img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            cv2.imwrite(str(raw_dir / f_test), shared_img, [cv2.IMWRITE_PNG_COMPRESSION, 9])

            b_train = (raw_dir / f_train).read_bytes()
            b_test = (raw_dir / f_test).read_bytes()
            # Ensure byte-level hashes differ while decoded-pixel hashes match!
            self.assertNotEqual(hashlib.sha256(b_train).hexdigest(), hashlib.sha256(b_test).hexdigest())
            self.assertEqual(
                compute_decoded_pixel_hash(cv2.imread(str(raw_dir / f_train), cv2.IMREAD_UNCHANGED)),
                compute_decoded_pixel_hash(cv2.imread(str(raw_dir / f_test), cv2.IMREAD_UNCHANGED)),
            )

            cols = [
                "image_id", "relative_path", "subject_id", "eye_state", "label",
                "width", "height", "channels", "content_hash", "valid", "split",
            ]

            def _row(fname: str, sid: str, es: str, lbl: int, sp: str) -> dict[str, str]:
                b = (raw_dir / fname).read_bytes()
                return {
                    "image_id": Path(fname).stem[:11],
                    "relative_path": fname,
                    "subject_id": sid,
                    "eye_state": es,
                    "label": str(lbl),
                    "width": "48",
                    "height": "48",
                    "channels": "1",
                    "content_hash": hashlib.sha256(b).hexdigest(),
                    "valid": "true",
                    "split": sp,
                }

            r_tr = _row(f_train, "s0001", "OPEN", 0, "train")
            r_va = _row(f_val, "s0002", "CLOSED", 1, "val")
            r_te = _row(f_test, "s0003", "OPEN", 0, "test")

            for name, rlist in [
                ("mrl_manifest.csv", [r_tr, r_va, r_te]),
                ("mrl_splits.csv", [r_tr, r_va, r_te]),
                ("train.csv", [r_tr]),
                ("val.csv", [r_va]),
                ("test.csv", [r_te]),
            ]:
                with (m_dir / name).open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=cols)
                    w.writeheader()
                    w.writerows(rlist)

            rep = run_data_integrity_gate(
                raw_dir=raw_dir,
                manifests_dir=m_dir,
                split_report_path=tmp_dir / "nonexistent_split_report.json",
                output_path=None,
            )
            self.assertFalse(rep["gate_passed"])
            self.assertEqual(rep["leakage_checks"]["byte_level_sha256_overlap"]["train_test"], 0)
            self.assertEqual(rep["leakage_checks"]["decoded_pixel_sha256_overlap"]["train_test"], 1)
            self.assertEqual(rep["decoded_pixel_duplicate_analysis"]["pixel_only_duplicate_groups_different_bytes"], 1)

            # 16: Non-portable Windows drive path must also fail gate
            r_bad_path = dict(r_tr)
            r_bad_path["relative_path"] = r"D:\Giam_Sat_Tai_Xe\raw\s0001_00001_0_0_1_0_0_01.png"
            with (m_dir / "train.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerow(r_bad_path)
            rep_path = run_data_integrity_gate(
                raw_dir=raw_dir,
                manifests_dir=m_dir,
                split_report_path=tmp_dir / "nonexistent_split_report.json",
                output_path=None,
            )
            self.assertFalse(rep_path["gate_passed"])
            self.assertGreater(rep_path["integrity_checks"]["non_portable_paths"], 0)

            # 14b: Locked Test evaluation MUST refuse to run without a valid model_freeze.json
            fake_cfg = tmp_dir / "cfg.json"
            fake_cfg.write_text(
                json.dumps(
                    {
                        "random_seed": 42,
                        "paths": {
                            "raw_dir": str(raw_dir),
                            "manifests_dir": str(m_dir),
                            "artifacts_dir": str(tmp_dir / "no_freeze_artifacts"),
                            "cache_dir": str(tmp_dir / "cache"),
                            "model_path": str(tmp_dir / "missing.joblib"),
                            "metadata_path": str(tmp_dir / "missing.json"),
                        },
                        "resources": {"batch_size": 8, "max_workers": 1},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                run_locked_test_evaluation(fake_cfg)

    def test_15_confusion_matrix_orientation_open_closed(self) -> None:
        # Actual: 5 OPEN (0), 4 CLOSED (1)
        # Pred  : 4 OPEN correct (TN=4), 1 OPEN predicted CLOSED (FP=1)
        #         2 CLOSED predicted OPEN (FN=2), 2 CLOSED correct (TP=2)
        y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
        y_pred = np.array([0, 0, 0, 0, 1, 0, 0, 1, 1], dtype=np.int32)
        scores = np.array([-2.0, -1.5, -1.0, -0.5, 0.3, -0.2, -0.1, 1.0, 2.0], dtype=np.float64)

        m = compute_binary_classification_metrics(y_true, y_pred, scores)
        cm = m["confusion_matrix"]
        self.assertEqual(cm["orientation"], "rows=actual, cols=predicted")
        self.assertEqual(cm["order"], ["OPEN", "CLOSED"])
        self.assertEqual(cm["matrix"], [[4, 1], [2, 2]])
        self.assertEqual(cm["tn_open_as_open"], 4)
        self.assertEqual(cm["fp_open_as_closed"], 1)
        self.assertEqual(cm["fn_closed_as_open"], 2)
        self.assertEqual(cm["tp_closed_as_closed"], 2)
        self.assertAlmostEqual(m["closed_fpr"], 1 / 5, places=6)
        self.assertAlmostEqual(m["closed_fnr"], 2 / 4, places=6)
        self.assertAlmostEqual(m["closed_recall"], 2 / 4, places=6)
        self.assertAlmostEqual(m["closed_precision"], 2 / 3, places=6)


if __name__ == "__main__":
    unittest.main()
