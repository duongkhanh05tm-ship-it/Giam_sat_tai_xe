"""Core facial geometry metrics (EAR, MAR, Head Pose).

Origin: ADAPTED from A1 (murugavel03/AI-Driver-Drowsiness-Distraction-Monitor,
commit 0863f68d29bc67cc84259d56567799db9bcac574, utils/face_metrics.py, MIT License).
Copyright (c) 2026 Murugavel J (MIT License) - preserved per THIRD_PARTY_NOTICES.md.

Key fixes & upgrades for DMS-BASE-01:
- eye_aspect_ratio(): added coordinate validation and denominator guard (zero-division safe)
  using pure NumPy float64 distances (sub-pixel precision, no int truncation).
- mouth_aspect_ratio(): FIXED A1 bug where landmarks 39 and 269 measured horizontal upper-lip
  width instead of vertical opening; now uses MediaPipe inner-lip landmarks (horizontal 78-308,
  three vertical inner-lip pairs 13-14, 82-87, 312-317).
- head_pose_from_matrix() & head_pose_angles(): NumPy 2.x safe scalar extraction via .item()
  and rotation decomposition via cv2.RQDecomp3x3 (avoids NumPy 2.x float(arr) TypeError).
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np


EPSILON = 1e-6

# MediaPipe 478-point anatomical eye landmarks (matching FaceLandmarksConnections)
# Subject's left eye: [inner_corner, upper_inner, upper_outer, outer_corner, lower_outer, lower_inner]
LEFT_EYE_IDX: tuple[int, ...] = (362, 385, 387, 263, 373, 380)
# Subject's right eye: [outer_corner, upper_outer, upper_inner, inner_corner, lower_inner, lower_outer]
RIGHT_EYE_IDX: tuple[int, ...] = (33, 160, 158, 133, 153, 144)

# Full 16-point eye contours for visualization and future Eye ROI extraction (ML prep)
LEFT_EYE_CONTOUR_IDX: tuple[int, ...] = (
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398,
)
RIGHT_EYE_CONTOUR_IDX: tuple[int, ...] = (
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246,
)

# MediaPipe inner-lip landmarks for vertical-to-horizontal Mouth Aspect Ratio (MAR)
MOUTH_HORIZONTAL_PAIR: tuple[int, int] = (78, 308)
MOUTH_VERTICAL_PAIRS: tuple[tuple[int, int], ...] = (
    (13, 14),   # center inner lip
    (82, 87),   # right-of-center inner lip
    (312, 317), # left-of-center inner lip
)

# 6-point landmarks for OpenCV solvePnP fallback (from A1)
NOSE_TIP = 1
CHIN = 152
LEFT_EYE_OUTER = 263
RIGHT_EYE_OUTER = 33
LEFT_MOUTH = 287
RIGHT_MOUTH = 57

HEAD_POSE_LANDMARKS: tuple[int, ...] = (
    NOSE_TIP,
    CHIN,
    LEFT_EYE_OUTER,
    RIGHT_EYE_OUTER,
    LEFT_MOUTH,
    RIGHT_MOUTH,
)

MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Left eye outer corner
        (225.0, 170.0, -135.0),   # Right eye outer corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0),  # Right mouth corner
    ],
    dtype=np.float64,
)


def _extract_xy_points(
    landmarks: Sequence[object],
    indices: Sequence[int],
    frame_w: int,
    frame_h: int,
) -> np.ndarray | None:
    """Convert selected normalized MediaPipe landmarks to float64 pixel coordinates."""
    if frame_w <= 0 or frame_h <= 0:
        return None
    if landmarks is None or len(landmarks) == 0:
        return None

    max_idx = len(landmarks) - 1
    pts = np.empty((len(indices), 2), dtype=np.float64)
    for row, idx in enumerate(indices):
        if idx < 0 or idx > max_idx:
            return None
        lm = landmarks[idx]
        x = float(lm.x) * float(frame_w)
        y = float(lm.y) * float(frame_h)
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        pts[row, 0] = x
        pts[row, 1] = y
    return pts


def compute_ear_from_points(eye_points: np.ndarray) -> float | None:
    """Compute Eye Aspect Ratio from a (6, 2) coordinate array.

    EAR = (||p1 - p5|| + ||p2 - p4||) / (2 * ||p0 - p3||)
    Returns None if geometry is invalid or horizontal span is degenerate.
    """
    pts = np.asarray(eye_points, dtype=np.float64)
    if pts.shape != (6, 2) or not np.all(np.isfinite(pts)):
        return None

    vertical_a = float(np.linalg.norm(pts[1] - pts[5]))
    vertical_b = float(np.linalg.norm(pts[2] - pts[4]))
    horizontal = float(np.linalg.norm(pts[0] - pts[3]))

    if horizontal <= EPSILON:
        return None

    ear = (vertical_a + vertical_b) / (2.0 * horizontal)
    return float(ear) if math.isfinite(ear) else None


def eye_aspect_ratio(
    landmarks: Sequence[object],
    eye_indices: Sequence[int],
    frame_w: int,
    frame_h: int,
) -> float | None:
    """Compute Eye Aspect Ratio (EAR) from MediaPipe normalized landmarks."""
    if len(eye_indices) != 6:
        return None
    pts = _extract_xy_points(landmarks, eye_indices, frame_w, frame_h)
    if pts is None:
        return None
    return compute_ear_from_points(pts)


def mouth_aspect_ratio(
    landmarks: Sequence[object],
    frame_w: int,
    frame_h: int,
) -> float | None:
    """Compute Mouth Aspect Ratio (MAR) from MediaPipe inner-lip landmarks.

    MAR = mean(||p_upper_i - p_lower_i||) / ||p_left_corner - p_right_corner||
    Returns None if landmarks or horizontal width are invalid.
    """
    all_indices = [MOUTH_HORIZONTAL_PAIR[0], MOUTH_HORIZONTAL_PAIR[1]]
    for top_idx, bot_idx in MOUTH_VERTICAL_PAIRS:
        all_indices.extend((top_idx, bot_idx))

    pts = _extract_xy_points(landmarks, all_indices, frame_w, frame_h)
    if pts is None:
        return None

    horizontal = float(np.linalg.norm(pts[0] - pts[1]))
    if horizontal <= EPSILON:
        return None

    v1 = float(np.linalg.norm(pts[2] - pts[3]))
    v2 = float(np.linalg.norm(pts[4] - pts[5]))
    v3 = float(np.linalg.norm(pts[6] - pts[7]))
    mar = (v1 + v2 + v3) / (3.0 * horizontal)
    return float(mar) if math.isfinite(mar) else None


def extract_eye_contour_pixels(
    landmarks: Sequence[object],
    eye_indices: Sequence[int],
    frame_w: int,
    frame_h: int,
) -> np.ndarray | None:
    """Return int32 polygon points for HUD overlay / future Eye ROI bounding box."""
    pts = _extract_xy_points(landmarks, eye_indices, frame_w, frame_h)
    if pts is None:
        return None
    return np.round(pts).astype(np.int32)


def _rotation_matrix_to_euler_deg(rmat: np.ndarray) -> tuple[float, float, float] | None:
    """Decompose a 3x3 rotation matrix into (pitch, yaw, roll) in degrees safely."""
    r = np.asarray(rmat, dtype=np.float64)
    if r.shape != (3, 3) or not np.all(np.isfinite(r)):
        return None

    # Normalize columns in case transform matrix carries uniform scale
    col_norms = np.linalg.norm(r, axis=0)
    if np.any(col_norms <= EPSILON):
        return None
    r_ortho = r / col_norms

    angles, *_ = cv2.RQDecomp3x3(r_ortho)
    pitch = float(np.asarray(angles[0]).item())
    yaw = float(np.asarray(angles[1]).item())
    roll = float(np.asarray(angles[2]).item())
    if not (math.isfinite(pitch) and math.isfinite(yaw) and math.isfinite(roll)):
        return None
    return pitch, yaw, roll


def head_pose_from_transform_matrix(
    transform_matrix: np.ndarray | None,
) -> tuple[float, float, float] | None:
    """Extract (pitch, yaw, roll) in degrees from MediaPipe 4x4 facial transform matrix.

    Note: Axis sign conventions should be validated empirically on real faces before
    enabling head-pose distraction alarms (R05).
    """
    if transform_matrix is None:
        return None
    mat = np.asarray(transform_matrix, dtype=np.float64)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        return None
    return _rotation_matrix_to_euler_deg(mat[:3, :3])


def head_pose_angles(
    landmarks: Sequence[object],
    frame_w: int,
    frame_h: int,
) -> tuple[float, float, float] | None:
    """Fallback 6-point solvePnP head pose estimation (NumPy 2.x compatible).

    Returns (pitch, yaw, roll) in degrees, or None if solvePnP fails.
    """
    image_points = _extract_xy_points(landmarks, HEAD_POSE_LANDMARKS, frame_w, frame_h)
    if image_points is None:
        return None

    focal_length = float(frame_w)
    center = (float(frame_w) / 2.0, float(frame_h) / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, _tvec = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    rmat, _ = cv2.Rodrigues(rvec)
    return _rotation_matrix_to_euler_deg(rmat)
