"""HOG feature extraction and bounded-memory resumable memmap caching (DMS-ML-02).

Design principles (Sections 5, 6, 8):
- Reuses src.eye_preprocessing.preprocess_eye_image so training and future inference share
  identical preprocessing.
- Produces deterministic float32 1D HOG feature vectors with verified finite values.
- Streaming/batched extraction backed by NumPy float32 memmap cache keyed by
  (split_name, manifest_sha256, preprocessing+HOG config_fingerprint, row_count).
- Supports safe resume across batches if interrupted and automatic invalidation whenever
  manifest contents or preprocessing/HOG configuration change.
- Limits worker threads to keep CPU/RAM usage bounded on consumer hardware.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from skimage.feature import hog

from src.eye_preprocessing import (
    NON_NEGATIVE_NORMALIZATIONS,
    EyePreprocessingConfig,
    load_eye_image_file,
    preprocess_eye_image,
)


VALID_BLOCK_NORMS: frozenset[str] = frozenset({"L1", "L1-sqrt", "L2", "L2-Hys"})


@dataclass(frozen=True)
class HOGConfig:
    """Explicit, serializable Histogram of Oriented Gradients configuration."""

    orientations: int = 9
    pixels_per_cell: tuple[int, int] = (8, 8)
    cells_per_block: tuple[int, int] = (2, 2)
    block_norm: str = "L2-Hys"
    transform_sqrt: bool = False
    feature_vector: bool = True

    def __post_init__(self) -> None:
        if int(self.orientations) < 2:
            raise ValueError(f"orientations must be >= 2, got {self.orientations}")
        px, py = self.pixels_per_cell
        if int(px) < 2 or int(py) < 2:
            raise ValueError(f"pixels_per_cell must be >= (2, 2), got {self.pixels_per_cell}")
        cx, cy = self.cells_per_block
        if int(cx) < 1 or int(cy) < 1:
            raise ValueError(f"cells_per_block must be >= (1, 1), got {self.cells_per_block}")
        if self.block_norm not in VALID_BLOCK_NORMS:
            raise ValueError(
                f"Unsupported block_norm {self.block_norm!r}. Valid: {sorted(VALID_BLOCK_NORMS)}"
            )
        if not self.feature_vector:
            raise ValueError("HOGConfig requires feature_vector=True for LinearSVC classification.")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pixels_per_cell"] = [int(self.pixels_per_cell[0]), int(self.pixels_per_cell[1])]
        d["cells_per_block"] = [int(self.cells_per_block[0]), int(self.cells_per_block[1])]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HOGConfig":
        return cls(
            orientations=int(data.get("orientations", 9)),
            pixels_per_cell=(
                int(data.get("pixels_per_cell", [8, 8])[0]),
                int(data.get("pixels_per_cell", [8, 8])[1]),
            ),
            cells_per_block=(
                int(data.get("cells_per_block", [2, 2])[0]),
                int(data.get("cells_per_block", [2, 2])[1]),
            ),
            block_norm=str(data.get("block_norm", "L2-Hys")),
            transform_sqrt=bool(data.get("transform_sqrt", False)),
            feature_vector=bool(data.get("feature_vector", True)),
        )

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class EyeFeatureExtractor:
    """Shared eye-image preprocessor + HOG descriptor extractor."""

    def __init__(
        self,
        preprocessing_config: EyePreprocessingConfig | None = None,
        hog_config: HOGConfig | None = None,
    ) -> None:
        self.preprocessing_config = preprocessing_config or EyePreprocessingConfig()
        self.hog_config = hog_config or HOGConfig()

        if (
            self.hog_config.transform_sqrt
            and self.preprocessing_config.normalization not in NON_NEGATIVE_NORMALIZATIONS
        ):
            raise ValueError(
                f"HOG transform_sqrt=True requires non-negative normalization "
                f"({sorted(NON_NEGATIVE_NORMALIZATIONS)}), got {self.preprocessing_config.normalization!r}"
            )

        w, h = self.preprocessing_config.image_size
        px, py = self.hog_config.pixels_per_cell
        cx, cy = self.hog_config.cells_per_block
        n_cells_x = w // px
        n_cells_y = h // py
        if n_cells_x < cx or n_cells_y < cy:
            raise ValueError(
                f"image_size={self.preprocessing_config.image_size} too small for "
                f"pixels_per_cell={self.hog_config.pixels_per_cell} and cells_per_block={self.hog_config.cells_per_block}"
            )

        # Verify exact feature dimension analytically and empirically
        dummy = np.zeros((h, w), dtype=np.float32)
        dummy_feat = self.extract_from_preprocessed(dummy)
        self.expected_feature_dim: int = int(dummy_feat.shape[0])

    def config_dict(self) -> dict[str, Any]:
        return {
            "preprocessing": self.preprocessing_config.to_dict(),
            "hog": self.hog_config.to_dict(),
            "expected_feature_dim": self.expected_feature_dim,
        }

    def config_fingerprint(self) -> str:
        payload = json.dumps(self.config_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def extract_from_preprocessed(self, gray_float: np.ndarray) -> np.ndarray:
        """Compute 1D float32 HOG vector from an already preprocessed 2D float32 eye image."""
        if gray_float.ndim != 2:
            raise ValueError(f"Expected 2D preprocessed grayscale image, got shape {gray_float.shape}")
        img_input = gray_float
        if self.hog_config.transform_sqrt:
            img_input = np.clip(gray_float, 0.0, None)

        vec = hog(
            img_input,
            orientations=int(self.hog_config.orientations),
            pixels_per_cell=self.hog_config.pixels_per_cell,
            cells_per_block=self.hog_config.cells_per_block,
            block_norm=self.hog_config.block_norm,
            transform_sqrt=bool(self.hog_config.transform_sqrt),
            feature_vector=True,
            channel_axis=None,
        )
        out = np.asarray(vec, dtype=np.float32)
        if not np.all(np.isfinite(out)):
            raise ValueError("HOG feature extraction produced NaN or Inf values.")
        return out

    def extract_from_image(self, image: np.ndarray, color_space: str) -> np.ndarray:
        """Preprocess an eye image (GRAY/BGR/RGB) and extract its float32 HOG vector."""
        pre = preprocess_eye_image(image, color_space=color_space, config=self.preprocessing_config)
        feat = self.extract_from_preprocessed(pre)
        if feat.shape[0] != self.expected_feature_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected {self.expected_feature_dim}, got {feat.shape[0]}"
            )
        return feat

    def extract_from_file(self, image_path: str | Path) -> np.ndarray:
        """Load, preprocess, and extract HOG vector from an image file on disk."""
        img, color_space = load_eye_image_file(image_path)
        return self.extract_from_image(img, color_space=color_space)


def compute_manifest_sha256(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_cache_key(
    split_name: str,
    manifest_sha256: str,
    config_fingerprint: str,
    row_count: int,
) -> str:
    """Compute a deterministic cache key sensitive to split, manifest bytes, and config."""
    raw = f"{split_name}|{manifest_sha256}|{config_fingerprint}|{row_count}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:20]
    return f"{split_name}_{digest}"


def load_manifest_rows(manifest_csv: str | Path) -> list[dict[str, str]]:
    """Read manifest CSV rows without loading image pixels."""
    with Path(manifest_csv).open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class FeatureCacheManager:
    """Bounded-memory float32 NumPy memmap cache with safe batch resume and strict invalidation."""

    def __init__(self, cache_root: str | Path = "artifacts/ml/cache") -> None:
        self.cache_root = Path(cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def get_cache_dir(
        self,
        split_name: str,
        manifest_sha256: str,
        extractor: EyeFeatureExtractor,
        row_count: int,
    ) -> Path:
        key = build_cache_key(
            split_name=split_name,
            manifest_sha256=manifest_sha256,
            config_fingerprint=extractor.config_fingerprint(),
            row_count=row_count,
        )
        return self.cache_root / key

    def is_cache_valid(
        self,
        cache_dir: Path,
        expected_manifest_sha256: str,
        expected_config_fingerprint: str,
        expected_row_count: int,
        expected_feature_dim: int,
    ) -> bool:
        meta_path = cache_dir / "cache_meta.json"
        feat_path = cache_dir / "features.dat"
        labels_path = cache_dir / "labels.npy"
        if not (meta_path.is_file() and feat_path.is_file() and labels_path.is_file()):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if meta.get("status") != "complete":
            return False
        if meta.get("manifest_sha256") != expected_manifest_sha256:
            return False
        if meta.get("config_fingerprint") != expected_config_fingerprint:
            return False
        if int(meta.get("row_count", -1)) != expected_row_count:
            return False
        if int(meta.get("feature_dim", -1)) != expected_feature_dim:
            return False
        expected_bytes = expected_row_count * expected_feature_dim * np.dtype(np.float32).itemsize
        if feat_path.stat().st_size != expected_bytes:
            return False
        return True

    def extract_or_load_split(
        self,
        split_name: str,
        manifest_csv: str | Path,
        raw_dir: str | Path,
        extractor: EyeFeatureExtractor,
        batch_size: int = 1024,
        max_workers: int | None = None,
        progress_callback: Any | None = None,
        row_indices: Sequence[int] | None = None,
        cache_tag: str | None = None,
    ) -> tuple[np.memmap, np.ndarray, dict[str, Any]]:
        """Extract features in streaming batches into a float32 memmap cache (resumable).

        Returns (features_memmap, labels_int32, cache_info).
        """
        m_path = Path(manifest_csv)
        raw_root = Path(raw_dir)
        all_rows = load_manifest_rows(m_path)
        manifest_sha = compute_manifest_sha256(m_path)

        if row_indices is not None:
            idx_list = [int(i) for i in row_indices]
            rows = [all_rows[i] for i in idx_list]
            # Mix selected indices into the effective manifest fingerprint so subset caches never collide
            idx_hash = hashlib.sha256(
                ",".join(str(i) for i in idx_list).encode("ascii")
            ).hexdigest()[:16]
            effective_manifest_sha = f"{manifest_sha}:subset_{idx_hash}"
            effective_split = f"{split_name}_{cache_tag}" if cache_tag else f"{split_name}_sub"
        else:
            rows = all_rows
            effective_manifest_sha = manifest_sha
            effective_split = f"{split_name}_{cache_tag}" if cache_tag else split_name

        n_rows = len(rows)
        if n_rows == 0:
            raise ValueError(f"Manifest {m_path} has 0 rows for split {split_name!r}")

        feat_dim = extractor.expected_feature_dim
        cfg_fp = extractor.config_fingerprint()
        cache_dir = self.get_cache_dir(
            split_name=effective_split,
            manifest_sha256=effective_manifest_sha,
            extractor=extractor,
            row_count=n_rows,
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        feat_path = cache_dir / "features.dat"
        labels_path = cache_dir / "labels.npy"
        meta_path = cache_dir / "cache_meta.json"

        # Fast path: valid complete cache hit
        if self.is_cache_valid(cache_dir, effective_manifest_sha, cfg_fp, n_rows, feat_dim):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            X_mm = np.memmap(feat_path, dtype=np.float32, mode="r", shape=(n_rows, feat_dim))
            y = np.load(labels_path)
            info = dict(meta)
            info["cache_hit"] = True
            info["cache_dir"] = cache_dir.as_posix()
            return X_mm, y, info

        # Check safe resume state
        start_row = 0
        expected_bytes = n_rows * feat_dim * np.dtype(np.float32).itemsize
        if meta_path.is_file() and feat_path.is_file() and feat_path.stat().st_size == expected_bytes:
            try:
                prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    prev_meta.get("manifest_sha256") == effective_manifest_sha
                    and prev_meta.get("config_fingerprint") == cfg_fp
                    and int(prev_meta.get("row_count", -1)) == n_rows
                    and int(prev_meta.get("feature_dim", -1)) == feat_dim
                    and 0 < int(prev_meta.get("completed_rows", 0)) < n_rows
                ):
                    start_row = int(prev_meta["completed_rows"])
            except Exception:
                start_row = 0

        mode = "r+" if start_row > 0 else "w+"
        X_mm = np.memmap(feat_path, dtype=np.float32, mode=mode, shape=(n_rows, feat_dim))
        y = np.array([int(r["label"]) for r in rows], dtype=np.int32)
        np.save(labels_path, y)

        # Bound worker threads safely (max 4 on typical desktop CPU to control RAM/CPU)
        cpu_count = os.cpu_count() or 2
        workers = int(max_workers) if max_workers is not None else min(4, max(1, cpu_count // 2))
        workers = max(1, workers)
        bs = max(1, int(batch_size))

        t0 = time.perf_counter()

        def _extract_one(rel_path: str) -> np.ndarray:
            return extractor.extract_from_file(raw_root / rel_path)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for offset in range(start_row, n_rows, bs):
                end = min(offset + bs, n_rows)
                batch_paths = [rows[i]["relative_path"] for i in range(offset, end)]
                if workers == 1:
                    feats = [_extract_one(p) for p in batch_paths]
                else:
                    feats = list(pool.map(_extract_one, batch_paths))
                X_mm[offset:end] = np.vstack(feats).astype(np.float32, copy=False)
                X_mm.flush()

                meta_state = {
                    "split_name": effective_split,
                    "manifest_sha256": effective_manifest_sha,
                    "config_fingerprint": cfg_fp,
                    "row_count": n_rows,
                    "feature_dim": feat_dim,
                    "dtype": "float32",
                    "completed_rows": end,
                    "status": "complete" if end == n_rows else "in_progress",
                    "batch_size": bs,
                    "max_workers": workers,
                    "extraction_sec": round(time.perf_counter() - t0, 3),
                    "resumed_from_row": start_row,
                    "config": extractor.config_dict(),
                }
                meta_path.write_text(json.dumps(meta_state, indent=2), encoding="utf-8")
                if progress_callback is not None:
                    progress_callback(effective_split, end, n_rows)

        # Re-open read-only to prevent accidental mutation during training/eval
        del X_mm
        X_ro = np.memmap(feat_path, dtype=np.float32, mode="r", shape=(n_rows, feat_dim))
        final_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        final_meta["cache_hit"] = False
        final_meta["cache_dir"] = cache_dir.as_posix()
        return X_ro, y, final_meta
