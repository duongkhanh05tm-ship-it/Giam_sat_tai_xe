"""MediaPipe Tasks API FaceLandmarker wrapper (RunningMode.VIDEO).

Origin: NEW (replaces deprecated mp.solutions.face_mesh from A1/A2/A4 for
compatibility with mediapipe==1.3.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from src.config import BaselineConfig


@dataclass
class FaceObservation:
    """Single-frame MediaPipe Face Landmarker output."""

    has_face: bool
    landmarks: list[Any] | None = None
    transform_matrix: np.ndarray | None = None
    blendshapes: dict[str, float] | None = None
    timestamp_ms: int = 0


class MediaPipeFaceLandmarker:
    """Lifecycle-managed wrapper around mediapipe.tasks.python.vision.FaceLandmarker."""

    def __init__(self, config: BaselineConfig) -> None:
        model_path = Path(config.model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe FaceLandmarker model not found at '{model_path}'. "
                "Download face_landmarker.task first (see src/model_downloader.py)."
            )

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=config.min_face_detection_confidence,
            min_face_presence_confidence=config.min_face_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            output_face_blendshapes=config.output_face_blendshapes,
            output_facial_transformation_matrixes=config.output_facial_transformation_matrixes,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._closed = False
        self._last_timestamp_ms: int | None = None

    def detect_video_frame(
        self,
        bgr_frame: np.ndarray,
        timestamp_ms: int,
    ) -> FaceObservation:
        """Run FaceLandmarker.detect_for_video on a BGR frame.

        Enforces MediaPipe's strictly increasing millisecond timestamp contract.
        """
        if self._closed:
            raise RuntimeError("MediaPipeFaceLandmarker has already been closed.")
        if bgr_frame is None or bgr_frame.size == 0:
            raise ValueError("Input frame is empty or None.")
        if timestamp_ms < 0:
            raise ValueError(f"timestamp_ms must be >= 0, got {timestamp_ms}")

        if self._last_timestamp_ms is not None and timestamp_ms <= self._last_timestamp_ms:
            raise ValueError(
                f"timestamp_ms must be strictly increasing "
                f"(got {timestamp_ms} <= previous {self._last_timestamp_ms})."
            )
        self._last_timestamp_ms = int(timestamp_ms)

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self._landmarker.detect_for_video(mp_image, self._last_timestamp_ms)

        if not result.face_landmarks:
            return FaceObservation(has_face=False, timestamp_ms=self._last_timestamp_ms)

        landmarks = list(result.face_landmarks[0])

        transform_matrix: np.ndarray | None = None
        if result.facial_transformation_matrixes:
            transform_matrix = np.asarray(
                result.facial_transformation_matrixes[0], dtype=np.float64
            )

        blendshapes: dict[str, float] | None = None
        if result.face_blendshapes:
            blendshapes = {
                cat.category_name: float(cat.score)
                for cat in result.face_blendshapes[0]
            }

        return FaceObservation(
            has_face=True,
            landmarks=landmarks,
            transform_matrix=transform_matrix,
            blendshapes=blendshapes,
            timestamp_ms=self._last_timestamp_ms,
        )

    def close(self) -> None:
        if not self._closed:
            self._landmarker.close()
            self._closed = True

    @property
    def is_closed(self) -> bool:
        return self._closed

    def __enter__(self) -> "MediaPipeFaceLandmarker":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
