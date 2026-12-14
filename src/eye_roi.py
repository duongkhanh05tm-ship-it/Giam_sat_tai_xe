"""Anatomical Eye ROI extraction from MediaPipe FaceLandmarker landmarks (DMS-ML-03).

Design principles (Section 5):
- Extracts separate square ROIs for subject's anatomical LEFT and RIGHT eyes directly
  from the RAW unflipped BGR camera frame (never from HUD-annotated or letterboxed display frames).
- Anatomical mapping matches src.face_metrics:
    * Subject's anatomical LEFT eye : inner=362, outer=263, contour=LEFT_EYE_CONTOUR_IDX
    * Subject's anatomical RIGHT eye: outer=33,  inner=133, contour=RIGHT_EYE_CONTOUR_IDX
- Optional local roll alignment via bounded affine warp (no full-frame rotation, no aspect stretching).
- Configurable experimental quality checks with conservative hard gates so smoothly closed
  eyelids are NOT falsely rejected as invalid ROIs, and single brightness values are NOT
  treated as proof of glasses glare.
- Geometric difference vs MRL Eye Dataset:
    MRL patches were cropped offline by a HOG+SVM eye detector on near-IR images (square
    52x52..299x299, median 87x87), whereas MediaPipe crops are computed dynamically from
    16 2D eye landmarks on RGB webcam frames using padding_scale * eye_width (experimental 1.6).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Sequence

import cv2
import numpy as np

from src.face_metrics import (
    LEFT_EYE_CONTOUR_IDX,
    RIGHT_EYE_CONTOUR_IDX,
    _extract_xy_points,
)


# Anatomical corner landmark pairs ordered (leftmost_in_unflipped_face, rightmost_in_unflipped_face)
# On an unflipped camera frame of a frontal subject:
#   Subject's anatomical RIGHT eye sits on viewer's left  (outer=33 -> inner=133)
#   Subject's anatomical LEFT eye  sits on viewer's right (inner=362 -> outer=263)
RIGHT_EYE_CORNERS: tuple[int, int] = (33, 133)
LEFT_EYE_CORNERS: tuple[int, int] = (362, 263)

# Explicit ROI reason codes
ROI_REASON_OK = "OK"
ROI_REASON_INVALID_FRAME = "INVALID_FRAME"
ROI_REASON_LANDMARK_INVALID = "LANDMARK_INVALID"
ROI_REASON_TOO_SMALL = "ROI_TOO_SMALL"
ROI_REASON_OUT_OF_BOUNDS = "ROI_OUT_OF_BOUNDS"
ROI_REASON_EMPTY_OR_FLAT = "ROI_EMPTY_OR_FLAT"
ROI_REASON_EXTREME_DARK = "ROI_EXTREME_DARK"
ROI_REASON_EXTREME_BRIGHT = "ROI_EXTREME_BRIGHT"
ROI_REASON_EXTREME_BLUR = "ROI_EXTREME_BLUR"


@dataclass(frozen=True)
class EyeROIConfig:
    """Experimental configuration for square MediaPipe Eye ROI extraction & quality gates."""

    padding_scale: float = 1.6              # Experimental starting point (square side = scale * eye_width)
    enable_roll_alignment: bool = True
    min_align_roll_deg: float = 1.0         # Skip affine warp for tiny roll angles (<1 deg)
    max_abs_roll_deg: float = 45.0          # Reject extreme tilted/invalid corner geometry
    min_eye_width_px: float = 10.0          # Minimum horizontal eye corner span (px)
    min_roi_size_px: int = 16               # Minimum square ROI side length (px)
    max_oob_ratio: float = 0.12             # Reject if >12% of square extends outside frame bounds
    # Hard validity thresholds (very conservative so genuinely closed eyelids pass)
    min_contrast_std_hard: float = 1.5
    min_brightness_hard: float = 4.0
    max_brightness_hard: float = 251.0
    min_blur_var_hard: float = 0.5
    # Soft diagnostic warning thresholds (informational only; do NOT invalidate ROI)
    low_contrast_warn_std: float = 8.0
    low_brightness_warn: float = 25.0
    high_brightness_warn: float = 220.0
    low_blur_warn_var: float = 12.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EyeROIQualityMetrics:
    """Numeric quality diagnostics measured on an extracted eye patch."""

    mean_brightness: float
    contrast_std: float
    laplacian_var: float
    oob_ratio: float
    eye_width_px: float
    roi_side_px: int
    roll_deg: float


@dataclass
class EyeROIResult:
    """Extraction output for a single anatomical eye ('left' or 'right')."""

    side: str                               # "left" | "right" (anatomical)
    roi_bgr: np.ndarray | None
    roi_valid: bool
    quality_status: str                     # "OK" | warning tag | "INVALID"
    reason_code: str                        # ROI_REASON_*
    bbox_xyxy: tuple[int, int, int, int] | None = None
    center_xy: tuple[float, float] | None = None
    metrics: EyeROIQualityMetrics | None = None


@dataclass
class DualEyeROIResult:
    """Combined left & right anatomical Eye ROI extraction result."""

    left: EyeROIResult
    right: EyeROIResult
    extraction_latency_ms: float


def _compute_square_oob_ratio(
    cx: float,
    cy: float,
    side: float,
    roll_deg: float,
    frame_w: int,
    frame_h: int,
) -> float:
    """Estimate fraction of the rotated square ROI falling outside [0, frame_w) x [0, frame_h)."""
    half = side / 2.0
    if half <= 0.0:
        return 1.0
    rad = math.radians(roll_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    # Sample a deterministic 5x5 grid across the square ROI in local coords -> OOB fraction
    offsets = (-0.9, -0.45, 0.0, 0.45, 0.9)
    oob_count = 0
    total = 25
    for uy in offsets:
        ly = uy * half
        for ux in offsets:
            lx = ux * half
            fx = cx + lx * cos_a - ly * sin_a
            fy = cy + lx * sin_a + ly * cos_a
            if fx < 0.0 or fx >= float(frame_w) or fy < 0.0 or fy >= float(frame_h):
                oob_count += 1
    return oob_count / float(total)


def _extract_single_eye_roi(
    raw_bgr_frame: np.ndarray,
    landmarks: Sequence[object] | None,
    side: str,
    contour_indices: Sequence[int],
    corner_pair: tuple[int, int],
    config: EyeROIConfig,
) -> EyeROIResult:
    """Extract and validate one anatomical square eye ROI from raw unflipped BGR frame."""
    if (
        raw_bgr_frame is None
        or not isinstance(raw_bgr_frame, np.ndarray)
        or raw_bgr_frame.ndim != 3
        or raw_bgr_frame.shape[2] != 3
        or raw_bgr_frame.size == 0
    ):
        return EyeROIResult(
            side=side,
            roi_bgr=None,
            roi_valid=False,
            quality_status="INVALID",
            reason_code=ROI_REASON_INVALID_FRAME,
        )

    h, w = raw_bgr_frame.shape[:2]
    contour_pts = _extract_xy_points(landmarks, contour_indices, w, h)
    corner_pts = _extract_xy_points(landmarks, corner_pair, w, h)
    if contour_pts is None or corner_pts is None:
        return EyeROIResult(
            side=side,
            roi_bgr=None,
            roi_valid=False,
            quality_status="INVALID",
            reason_code=ROI_REASON_LANDMARK_INVALID,
        )

    # Eye corners & horizontal span
    p_a, p_b = corner_pts[0], corner_pts[1]
    dx = float(p_b[0] - p_a[0])
    dy = float(p_b[1] - p_a[1])
    eye_width = math.hypot(dx, dy)
    if not math.isfinite(eye_width) or eye_width < float(config.min_eye_width_px):
        return EyeROIResult(
            side=side,
            roi_bgr=None,
            roi_valid=False,
            quality_status="INVALID",
            reason_code=ROI_REASON_TOO_SMALL if eye_width > 0 else ROI_REASON_LANDMARK_INVALID,
        )

    # Orient corner vector left-to-right in image space so roll_deg is in [-90, 90]
    if dx < 0.0:
        dx = -dx
        dy = -dy
    roll_deg = math.degrees(math.atan2(dy, dx))
    if not math.isfinite(roll_deg) or abs(roll_deg) > float(config.max_abs_roll_deg):
        return EyeROIResult(
            side=side,
            roi_bgr=None,
            roi_valid=False,
            quality_status="INVALID",
            reason_code=ROI_REASON_LANDMARK_INVALID,
        )

    # Center on midpoint of eye contour bounding box (stable under eye closure/blinking)
    min_xy = np.min(contour_pts, axis=0)
    max_xy = np.max(contour_pts, axis=0)
    cx = float(0.5 * (min_xy[0] + max_xy[0]))
    cy = float(0.5 * (min_xy[1] + max_xy[1]))

    if cx < 0.0 or cx >= float(w) or cy < 0.0 or cy >= float(h):
        return EyeROIResult(
            side=side,
            roi_bgr=None,
            roi_valid=False,
            quality_status="INVALID",
            reason_code=ROI_REASON_OUT_OF_BOUNDS,
            center_xy=(cx, cy),
        )

    side_px = int(round(eye_width * float(config.padding_scale)))
    if side_px < int(config.min_roi_size_px):
        return EyeROIResult(
            side=side,
            roi_bgr=None,
            roi_valid=False,
            quality_status="INVALID",
            reason_code=ROI_REASON_TOO_SMALL,
            center_xy=(cx, cy),
        )

    align_angle = roll_deg if (config.enable_roll_alignment and abs(roll_deg) >= config.min_align_roll_deg) else 0.0
    oob_ratio = _compute_square_oob_ratio(cx, cy, float(side_px), align_angle, w, h)
    if oob_ratio > float(config.max_oob_ratio):
        return EyeROIResult(
            side=side,
            roi_bgr=None,
            roi_valid=False,
            quality_status="INVALID",
            reason_code=ROI_REASON_OUT_OF_BOUNDS,
            center_xy=(cx, cy),
            metrics=EyeROIQualityMetrics(
                mean_brightness=0.0,
                contrast_std=0.0,
                laplacian_var=0.0,
                oob_ratio=round(oob_ratio, 4),
                eye_width_px=round(eye_width, 2),
                roi_side_px=side_px,
                roll_deg=round(roll_deg, 2),
            ),
        )

    # Extract square patch without distorting aspect ratio
    half_f = side_px / 2.0
    x1_est = int(round(cx - half_f))
    y1_est = int(round(cy - half_f))
    x2_est = x1_est + side_px
    y2_est = y1_est + side_px
    bbox_clamped = (
        max(0, min(w - 1, x1_est)),
        max(0, min(h - 1, y1_est)),
        max(1, min(w, x2_est)),
        max(1, min(h, y2_est)),
    )

    if align_angle != 0.0:
        # Local roll-aligned square extraction directly into (side_px, side_px) canvas
        mat = cv2.getRotationMatrix2D((cx, cy), align_angle, 1.0)
        mat[0, 2] += (side_px / 2.0) - cx
        mat[1, 2] += (side_px / 2.0) - cy
        patch = cv2.warpAffine(
            raw_bgr_frame,
            mat,
            (side_px, side_px),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        # Axis-aligned square crop: keep inside frame bounds without stretching
        if x1_est >= 0 and y1_est >= 0 and x2_est <= w and y2_est <= h:
            patch = raw_bgr_frame[y1_est:y2_est, x1_est:x2_est].copy()
        else:
            # Within allowed max_oob_ratio: use warpAffine translation with minimal edge replication
            # so square aspect ratio is preserved cleanly without stretching
            mat = np.array(
                [[1.0, 0.0, (side_px / 2.0) - cx], [0.0, 1.0, (side_px / 2.0) - cy]],
                dtype=np.float64,
            )
            patch = cv2.warpAffine(
                raw_bgr_frame,
                mat,
                (side_px, side_px),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

    if patch is None or patch.size == 0 or patch.shape[0] < config.min_roi_size_px or patch.shape[1] < config.min_roi_size_px:
        return EyeROIResult(
            side=side,
            roi_bgr=None,
            roi_valid=False,
            quality_status="INVALID",
            reason_code=ROI_REASON_TOO_SMALL,
            bbox_xyxy=bbox_clamped,
            center_xy=(cx, cy),
        )

    # Quality metrics on grayscale patch
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    mean_b = float(np.mean(gray))
    std_c = float(np.std(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    q_metrics = EyeROIQualityMetrics(
        mean_brightness=round(mean_b, 2),
        contrast_std=round(std_c, 2),
        laplacian_var=round(lap_var, 2),
        oob_ratio=round(oob_ratio, 4),
        eye_width_px=round(eye_width, 2),
        roi_side_px=side_px,
        roll_deg=round(roll_deg, 2),
    )

    # Conservative hard quality gates (do NOT reject normal smooth closed eyelids)
    if std_c < float(config.min_contrast_std_hard):
        return EyeROIResult(
            side=side,
            roi_bgr=patch,
            roi_valid=False,
            quality_status="INVALID",
            reason_code=ROI_REASON_EMPTY_OR_FLAT,
            bbox_xyxy=bbox_clamped,
            center_xy=(cx, cy),
            metrics=q_metrics,
        )
    if mean_b < float(config.min_brightness_hard):
        return EyeROIResult(
            side=side,
            roi_bgr=patch,
            roi_valid=False,
            quality_status="INVALID",
            reason_code=ROI_REASON_EXTREME_DARK,
            bbox_xyxy=bbox_clamped,
            center_xy=(cx, cy),
            metrics=q_metrics,
        )
    if mean_b > float(config.max_brightness_hard):
        return EyeROIResult(
            side=side,
            roi_bgr=patch,
            roi_valid=False,
            quality_status="INVALID",
            reason_code=ROI_REASON_EXTREME_BRIGHT,
            bbox_xyxy=bbox_clamped,
            center_xy=(cx, cy),
            metrics=q_metrics,
        )
    if lap_var < float(config.min_blur_var_hard):
        return EyeROIResult(
            side=side,
            roi_bgr=patch,
            roi_valid=False,
            quality_status="INVALID",
            reason_code=ROI_REASON_EXTREME_BLUR,
            bbox_xyxy=bbox_clamped,
            center_xy=(cx, cy),
            metrics=q_metrics,
        )

    # Soft diagnostic quality warnings (informational; ROI remains valid for classification)
    warnings_tags: list[str] = []
    if std_c < float(config.low_contrast_warn_std):
        warnings_tags.append("LOW_CONTRAST")
    if mean_b < float(config.low_brightness_warn):
        warnings_tags.append("LOW_BRIGHT")
    elif mean_b > float(config.high_brightness_warn):
        warnings_tags.append("HIGH_BRIGHT")
    if lap_var < float(config.low_blur_warn_var):
        warnings_tags.append("LOW_SHARP")

    quality_status = "OK" if not warnings_tags else "|".join(warnings_tags)
    return EyeROIResult(
        side=side,
        roi_bgr=patch,
        roi_valid=True,
        quality_status=quality_status,
        reason_code=ROI_REASON_OK,
        bbox_xyxy=bbox_clamped,
        center_xy=(cx, cy),
        metrics=q_metrics,
    )


def extract_dual_eye_rois(
    raw_bgr_frame: np.ndarray,
    landmarks: Sequence[object] | None,
    config: EyeROIConfig | None = None,
) -> DualEyeROIResult:
    """Extract both anatomical LEFT and RIGHT square eye ROIs from a raw unflipped BGR frame."""
    cfg = config if config is not None else EyeROIConfig()
    t0 = time.perf_counter()
    left = _extract_single_eye_roi(
        raw_bgr_frame=raw_bgr_frame,
        landmarks=landmarks,
        side="left",
        contour_indices=LEFT_EYE_CONTOUR_IDX,
        corner_pair=LEFT_EYE_CORNERS,
        config=cfg,
    )
    right = _extract_single_eye_roi(
        raw_bgr_frame=raw_bgr_frame,
        landmarks=landmarks,
        side="right",
        contour_indices=RIGHT_EYE_CONTOUR_IDX,
        corner_pair=RIGHT_EYE_CORNERS,
        config=cfg,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return DualEyeROIResult(left=left, right=right, extraction_latency_ms=elapsed_ms)
