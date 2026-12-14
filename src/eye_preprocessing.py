"""Shared eye-region image preprocessing for offline ML training and future runtime inference.

Policy (DMS-ML-02 Section 5):
- Single source of truth for eye image decoding, validation, grayscale conversion,
  resizing, and per-image intensity normalization (no duplicated training vs inference logic).
- Explicit color_space ('GRAY', 'BGR', 'RGB'): never guesses channel order.
- Handles empty/invalid images by raising InvalidEyeImageError (never returns fake OPEN/CLOSED).
- Handles constant-intensity images safely without producing NaN or Inf.
- All statistical transforms that learn dataset parameters (e.g. StandardScaler) are NOT placed
  here; they belong strictly inside the sklearn training Pipeline fit on Train only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


VALID_COLOR_SPACES: frozenset[str] = frozenset({"GRAY", "BGR", "RGB"})
VALID_NORMALIZATION_MODES: frozenset[str] = frozenset(
    {"raw_0_1", "per_image_minmax", "per_image_zscore", "clahe_0_1"}
)
INTERPOLATION_MAP: dict[str, int] = {
    "INTER_AREA": cv2.INTER_AREA,
    "INTER_LINEAR": cv2.INTER_LINEAR,
    "INTER_CUBIC": cv2.INTER_CUBIC,
    "INTER_NEAREST": cv2.INTER_NEAREST,
}
NON_NEGATIVE_NORMALIZATIONS: frozenset[str] = frozenset(
    {"raw_0_1", "per_image_minmax", "clahe_0_1"}
)


class InvalidEyeImageError(ValueError):
    """Raised when an eye image input is empty, corrupt, malformed, or violates color_space."""


@dataclass(frozen=True)
class EyePreprocessingConfig:
    """Explicit, serializable preprocessing configuration for eye-state classification."""

    image_size: tuple[int, int] = (48, 48)  # (width, height)
    normalization: str = "raw_0_1"
    downsample_interpolation: str = "INTER_AREA"
    upsample_interpolation: str = "INTER_LINEAR"
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (4, 4)
    output_dtype: str = "float32"

    def __post_init__(self) -> None:
        w, h = self.image_size
        if int(w) < 8 or int(h) < 8:
            raise ValueError(f"image_size must be at least (8, 8), got {self.image_size}")
        if self.normalization not in VALID_NORMALIZATION_MODES:
            raise ValueError(
                f"Unsupported normalization {self.normalization!r}. "
                f"Valid modes: {sorted(VALID_NORMALIZATION_MODES)}"
            )
        if self.downsample_interpolation not in INTERPOLATION_MAP:
            raise ValueError(f"Unsupported downsample_interpolation: {self.downsample_interpolation!r}")
        if self.upsample_interpolation not in INTERPOLATION_MAP:
            raise ValueError(f"Unsupported upsample_interpolation: {self.upsample_interpolation!r}")
        if self.clahe_clip_limit <= 0:
            raise ValueError(f"clahe_clip_limit must be > 0, got {self.clahe_clip_limit}")
        tw, th = self.clahe_tile_grid_size
        if int(tw) < 1 or int(th) < 1:
            raise ValueError(f"clahe_tile_grid_size must be >= (1, 1), got {self.clahe_tile_grid_size}")
        if self.output_dtype != "float32":
            raise ValueError(f"Only output_dtype='float32' is supported, got {self.output_dtype!r}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["image_size"] = [int(self.image_size[0]), int(self.image_size[1])]
        d["clahe_tile_grid_size"] = [
            int(self.clahe_tile_grid_size[0]),
            int(self.clahe_tile_grid_size[1]),
        ]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EyePreprocessingConfig":
        return cls(
            image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
            normalization=str(data.get("normalization", "raw_0_1")),
            downsample_interpolation=str(data.get("downsample_interpolation", "INTER_AREA")),
            upsample_interpolation=str(data.get("upsample_interpolation", "INTER_LINEAR")),
            clahe_clip_limit=float(data.get("clahe_clip_limit", 2.0)),
            clahe_tile_grid_size=(
                int(data.get("clahe_tile_grid_size", [4, 4])[0]),
                int(data.get("clahe_tile_grid_size", [4, 4])[1]),
            ),
            output_dtype=str(data.get("output_dtype", "float32")),
        )

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def decode_eye_image_bytes(raw_bytes: bytes) -> tuple[np.ndarray, str]:
    """Decode encoded image bytes and return (image_array, explicit_color_space).

    Uses OpenCV IMREAD_UNCHANGED so 1-channel grayscale returns 'GRAY' and
    3-channel OpenCV color images return 'BGR'. Rejects empty/corrupt inputs.
    """
    if not raw_bytes:
        raise InvalidEyeImageError("Empty image byte buffer.")
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        raise InvalidEyeImageError("Failed to decode image bytes with cv2.imdecode.")
    if img.ndim == 2:
        return img, "GRAY"
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0], "GRAY"
    if img.ndim == 3 and img.shape[2] == 3:
        return img, "BGR"
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR), "BGR"
    raise InvalidEyeImageError(f"Unsupported decoded image shape: {img.shape}")


def load_eye_image_file(image_path: str | Path) -> tuple[np.ndarray, str]:
    """Read and decode an eye image file from disk."""
    path = Path(image_path)
    if not path.is_file():
        raise InvalidEyeImageError(f"Eye image file not found: {path}")
    return decode_eye_image_bytes(path.read_bytes())


def validate_eye_image(image: Any, color_space: str) -> np.ndarray:
    """Validate eye image array shape, dtype, finiteness, and explicit color_space."""
    if color_space not in VALID_COLOR_SPACES:
        raise InvalidEyeImageError(
            f"Explicit color_space must be one of {sorted(VALID_COLOR_SPACES)}, got {color_space!r}"
        )
    if not isinstance(image, np.ndarray):
        raise InvalidEyeImageError(f"Expected numpy.ndarray, got {type(image).__name__}")
    if image.size == 0:
        raise InvalidEyeImageError("Eye image array is empty.")

    if color_space == "GRAY":
        if image.ndim == 3 and image.shape[2] == 1:
            arr = image[:, :, 0]
        elif image.ndim == 2:
            arr = image
        else:
            raise InvalidEyeImageError(
                f"color_space='GRAY' requires 2D (H, W) or (H, W, 1) array, got shape {image.shape}"
            )
    else:
        if image.ndim != 3 or image.shape[2] != 3:
            raise InvalidEyeImageError(
                f"color_space={color_space!r} requires 3-channel (H, W, 3) array, got shape {image.shape}"
            )
        arr = image

    h, w = arr.shape[:2]
    if h < 2 or w < 2:
        raise InvalidEyeImageError(f"Eye image dimensions too small: {w}x{h} (minimum 2x2)")

    if arr.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
        raise InvalidEyeImageError(
            f"Unsupported image dtype {arr.dtype}. Supported: uint8, uint16, float32, float64"
        )

    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise InvalidEyeImageError("Eye image contains NaN or Inf values.")

    return arr


def _to_uint8_scale(arr: np.ndarray) -> np.ndarray:
    """Deterministically convert validated uint8/uint16/float image to uint8 [0, 255]."""
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return np.clip(np.rint(arr.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
    # Float array: handle [0, 1] or [0, 255] deterministically
    arr_f = arr.astype(np.float32, copy=False)
    max_val = float(np.max(arr_f))
    min_val = float(np.min(arr_f))
    if min_val >= 0.0 and max_val <= 1.0:
        return np.clip(np.rint(arr_f * 255.0), 0, 255).astype(np.uint8)
    return np.clip(np.rint(arr_f), 0, 255).astype(np.uint8)


def convert_to_grayscale_uint8(image: np.ndarray, color_space: str) -> np.ndarray:
    """Convert a validated GRAY, BGR, or RGB eye image into 2D uint8 grayscale."""
    arr = validate_eye_image(image, color_space)
    arr_u8 = _to_uint8_scale(arr)
    if color_space == "GRAY":
        return np.ascontiguousarray(arr_u8)
    if color_space == "BGR":
        return cv2.cvtColor(arr_u8, cv2.COLOR_BGR2GRAY)
    if color_space == "RGB":
        return cv2.cvtColor(arr_u8, cv2.COLOR_RGB2GRAY)
    raise InvalidEyeImageError(f"Unhandled color_space: {color_space!r}")


def preprocess_eye_image(
    image: np.ndarray,
    color_space: str,
    config: EyePreprocessingConfig | None = None,
) -> np.ndarray:
    """Run full deterministic eye preprocessing: validate -> gray -> resize -> normalize.

    Returns a contiguous float32 2D array of shape (target_height, target_width) with
    guaranteed finite values.
    """
    cfg = config if config is not None else EyePreprocessingConfig()
    gray_u8 = convert_to_grayscale_uint8(image, color_space)

    target_w, target_h = int(cfg.image_size[0]), int(cfg.image_size[1])
    src_h, src_w = gray_u8.shape[:2]

    if src_w == target_w and src_h == target_h:
        resized_u8 = gray_u8
    else:
        is_downsampling = target_w < src_w or target_h < src_h
        interp_name = cfg.downsample_interpolation if is_downsampling else cfg.upsample_interpolation
        interp_flag = INTERPOLATION_MAP[interp_name]
        resized_u8 = cv2.resize(gray_u8, (target_w, target_h), interpolation=interp_flag)

    mode = cfg.normalization
    if mode == "raw_0_1":
        out = resized_u8.astype(np.float32) / 255.0
    elif mode == "clahe_0_1":
        clahe = cv2.createCLAHE(
            clipLimit=float(cfg.clahe_clip_limit),
            tileGridSize=(int(cfg.clahe_tile_grid_size[0]), int(cfg.clahe_tile_grid_size[1])),
        )
        enhanced_u8 = clahe.apply(resized_u8)
        out = enhanced_u8.astype(np.float32) / 255.0
    elif mode == "per_image_minmax":
        arr_f = resized_u8.astype(np.float32)
        min_v = float(np.min(arr_f))
        max_v = float(np.max(arr_f))
        span = max_v - min_v
        if span < 1e-6:
            out = np.zeros((target_h, target_w), dtype=np.float32)
        else:
            out = (arr_f - min_v) / span
    elif mode == "per_image_zscore":
        arr_f = resized_u8.astype(np.float32)
        mean_v = float(np.mean(arr_f))
        std_v = float(np.std(arr_f))
        if std_v < 1e-6:
            out = np.zeros((target_h, target_w), dtype=np.float32)
        else:
            out = (arr_f - mean_v) / std_v
    else:
        raise InvalidEyeImageError(f"Unsupported normalization mode: {mode!r}")

    out = np.ascontiguousarray(out, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise InvalidEyeImageError("Preprocessed eye image produced non-finite values.")
    return out
