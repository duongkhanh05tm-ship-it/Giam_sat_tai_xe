"""Unified webcam and video file input source with proper timestamps.

Origin: NEW (incorporates CLI source parsing from A1 and lifecycle cleanup
patterns from A2/B6 without duplicating webcam vs video code).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable

import cv2
import numpy as np


DEFAULT_VIDEO_FALLBACK_FPS = 30.0


def is_black_frame(
    frame: np.ndarray | None,
    mean_thresh: float = 5.0,
    std_thresh: float = 2.0,
) -> bool:
    """Return True if frame is completely or near-uniformly black (e.g., closed shutter)."""
    if frame is None or frame.size == 0:
        return True
    arr = np.asarray(frame)
    mean_val = float(arr.mean())
    if mean_val > float(mean_thresh):
        return False
    std_val = float(arr.std())
    return std_val <= float(std_thresh)


@dataclass
class FramePacket:
    """Captured frame paired with monotonic/source timing metadata."""

    frame: np.ndarray
    timestamp_sec: float
    timestamp_ms: int
    frame_index: int
    is_live: bool


def parse_video_source(source: str | int) -> tuple[int | str, bool]:
    """Parse CLI source string/int into (capture_target, is_live_webcam)."""
    if isinstance(source, int):
        if source < 0:
            raise ValueError(f"Webcam index must be >= 0, got {source}")
        return source, True

    cleaned = str(source).strip()
    if cleaned.isdigit():
        return int(cleaned), True

    path = Path(cleaned)
    if not path.is_file():
        raise FileNotFoundError(
            f"Video source '{cleaned}' is neither a webcam index nor an existing file."
        )
    return str(path), False


class VideoSource:
    """Unified wrapper around cv2.VideoCapture for webcam and recorded video files."""

    def __init__(
        self,
        source: str | int = 0,
        width: int | None = 640,
        height: int | None = 480,
        clock: Callable[[], float] = time.perf_counter,
        fallback_video_fps: float = DEFAULT_VIDEO_FALLBACK_FPS,
    ) -> None:
        self.target, self.is_live = parse_video_source(source)
        self._clock = clock
        self._fallback_video_fps = fallback_video_fps
        self._cap = cv2.VideoCapture(self.target)
        self._released = False

        if not self._cap.isOpened():
            self.release()
            raise RuntimeError(f"Could not open video source: {source}")

        if self.is_live:
            # Reapplying an already negotiated size can restart a webcam stream.
            same_size = (self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) == width
                         and self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) == height)
            if not same_size:
                if width:
                    self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                if height:
                    self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if math.isfinite(raw_fps) and 1.0 <= raw_fps <= 240.0:
            self.nominal_fps = raw_fps
        else:
            self.nominal_fps = float(fallback_video_fps)

        self._start_monotonic = self._clock()
        self._frame_index = 0
        self._last_ts_ms: int = -1

    def finish_camera_preview(self) -> None:
        """Start the live monitoring clock after preview, before the first inference."""
        if not self.is_live:
            raise ValueError("A recorded video has no camera preview")
        self._start_monotonic = self._clock()
        self._frame_index = 0
        self._last_ts_ms = -1

    @property
    def frame_count(self) -> int:
        if self.is_live:
            return 0
        count = float(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return int(count) if math.isfinite(count) and count > 0 else 0

    def read(self) -> FramePacket | None:
        """Read next frame packet, or return None on EOF / read failure."""
        if self._released:
            return None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None

        idx = self._frame_index
        self._frame_index += 1

        if self.is_live:
            ts_sec = max(0.0, self._clock() - self._start_monotonic)
            ts_ms = int(round(ts_sec * 1000.0))
        else:
            # Prefer OpenCV video presentation timestamp if valid & strictly monotonic,
            # otherwise fall back to frame_index / nominal_fps (explicit documented fallback).
            pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if math.isfinite(pos_msec) and pos_msec > self._last_ts_ms and idx > 0:
                ts_ms = int(round(pos_msec))
            else:
                ts_ms = int(round((idx / self.nominal_fps) * 1000.0))
            ts_sec = ts_ms / 1000.0

        # Guarantee strictly increasing timestamp_ms for MediaPipe VIDEO mode
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
            ts_sec = ts_ms / 1000.0

        self._last_ts_ms = ts_ms
        return FramePacket(
            frame=frame,
            timestamp_sec=ts_sec,
            timestamp_ms=ts_ms,
            frame_index=idx,
            is_live=self.is_live,
        )

    def release(self) -> None:
        if not self._released:
            self._cap.release()
            self._released = True

    @property
    def is_released(self) -> bool:
        return self._released

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()
