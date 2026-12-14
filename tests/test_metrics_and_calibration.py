"""Unit tests for facial metrics (EAR, MAR, Head Pose), HUD polarity, and calibration.

Covers mandatory checks #8, #9, plus regression tests for A1 fixes (MAR, EAR HUD color,
NumPy 2.x scalar conversion) and R04 median calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
import unittest

import numpy as np

from src.calibration import BaselineCalibrator
from src.face_metrics import (
    HEAD_POSE_LANDMARKS,
    LEFT_EYE_IDX,
    MOUTH_HORIZONTAL_PAIR,
    MOUTH_VERTICAL_PAIRS,
    compute_ear_from_points,
    eye_aspect_ratio,
    head_pose_angles,
    head_pose_from_transform_matrix,
    mouth_aspect_ratio,
)
from src.hud import COLOR_DANGER, COLOR_OK, fit_frame_to_window, resolve_metric_bar_color
from src.video_source import is_black_frame


@dataclass
class FakeLandmark:
    x: float
    y: float
    z: float = 0.0


def _make_blank_landmarks(count: int = 478) -> list[FakeLandmark]:
    return [FakeLandmark(0.5, 0.5, 0.0) for _ in range(count)]


class TestMetricsAndCalibration(unittest.TestCase):
    """Tests #8, #9 and A1 bug-fix regressions."""

    def test_08_ear_valid_geometry(self) -> None:
        # Open eye: horizontal width = 10, vertical spans = 3 and 3 -> EAR = 0.30
        open_pts = np.array(
            [[0.0, 0.0], [3.0, 1.5], [7.0, 1.5], [10.0, 0.0], [7.0, -1.5], [3.0, -1.5]],
            dtype=np.float64,
        )
        ear_open = compute_ear_from_points(open_pts)
        self.assertIsNotNone(ear_open)
        self.assertAlmostEqual(ear_open, 0.30, places=6)

        # Closed eye: horizontal width = 10, vertical spans = 0.4 -> EAR = 0.04
        closed_pts = np.array(
            [[0.0, 0.0], [3.0, 0.2], [7.0, 0.2], [10.0, 0.0], [7.0, -0.2], [3.0, -0.2]],
            dtype=np.float64,
        )
        ear_closed = compute_ear_from_points(closed_pts)
        self.assertIsNotNone(ear_closed)
        self.assertAlmostEqual(ear_closed, 0.04, places=6)
        self.assertLess(ear_closed, ear_open)

        # Normalized landmarks path
        lms = _make_blank_landmarks()
        coords = [(0.1, 0.5), (0.13, 0.485), (0.17, 0.485), (0.2, 0.5), (0.17, 0.515), (0.13, 0.515)]
        for idx, (cx, cy) in zip(LEFT_EYE_IDX, coords):
            lms[idx] = FakeLandmark(cx, cy)
        ear_lm = eye_aspect_ratio(lms, LEFT_EYE_IDX, frame_w=1000, frame_h=1000)
        self.assertIsNotNone(ear_lm)
        self.assertAlmostEqual(ear_lm, 0.30, places=6)

    def test_09_ear_zero_denominator_and_invalid_inputs(self) -> None:
        # Horizontal corners identical -> denominator = 0 -> must return None (no ZeroDivisionError)
        zero_width = np.array(
            [[5.0, 5.0], [5.0, 7.0], [5.0, 7.0], [5.0, 5.0], [5.0, 3.0], [5.0, 3.0]],
            dtype=np.float64,
        )
        self.assertIsNone(compute_ear_from_points(zero_width))

        # NaN / Inf coordinates
        nan_pts = np.full((6, 2), np.nan)
        self.assertIsNone(compute_ear_from_points(nan_pts))
        inf_pts = np.full((6, 2), np.inf)
        self.assertIsNone(compute_ear_from_points(inf_pts))

        # Wrong shape or empty landmarks
        self.assertIsNone(compute_ear_from_points(np.zeros((4, 2))))
        self.assertIsNone(eye_aspect_ratio([], LEFT_EYE_IDX, 640, 480))
        self.assertIsNone(eye_aspect_ratio(_make_blank_landmarks(10), LEFT_EYE_IDX, 640, 480))
        self.assertIsNone(eye_aspect_ratio(_make_blank_landmarks(), LEFT_EYE_IDX, 0, 480))

    def test_mar_measures_vertical_inner_lip_opening(self) -> None:
        lms = _make_blank_landmarks()
        # Horizontal inner lip width = 0.20 (200 px at 1000px)
        lms[MOUTH_HORIZONTAL_PAIR[0]] = FakeLandmark(0.40, 0.70)
        lms[MOUTH_HORIZONTAL_PAIR[1]] = FakeLandmark(0.60, 0.70)

        # Closed mouth: vertical opening = 0.02 -> MAR = 0.10
        for top_i, bot_i in MOUTH_VERTICAL_PAIRS:
            lms[top_i] = FakeLandmark(0.50, 0.69)
            lms[bot_i] = FakeLandmark(0.50, 0.71)
        mar_closed = mouth_aspect_ratio(lms, 1000, 1000)
        self.assertIsNotNone(mar_closed)
        self.assertAlmostEqual(mar_closed, 0.10, places=5)

        # Wide yawn: vertical opening = 0.16 -> MAR = 0.80
        for top_i, bot_i in MOUTH_VERTICAL_PAIRS:
            lms[top_i] = FakeLandmark(0.50, 0.62)
            lms[bot_i] = FakeLandmark(0.50, 0.78)
        mar_yawn = mouth_aspect_ratio(lms, 1000, 1000)
        self.assertIsNotNone(mar_yawn)
        self.assertAlmostEqual(mar_yawn, 0.80, places=5)
        self.assertGreater(mar_yawn, mar_closed)

    def test_head_pose_numpy2_scalar_compatibility(self) -> None:
        # Identity 4x4 transform matrix -> near-zero Euler angles as Python floats
        mat = np.eye(4, dtype=np.float64)
        angles = head_pose_from_transform_matrix(mat)
        self.assertIsNotNone(angles)
        self.assertEqual(len(angles), 3)
        for v in angles:
            self.assertIsInstance(v, float)
            self.assertAlmostEqual(v, 0.0, places=5)

        # solvePnP fallback with synthetic frontal 6 points must return 3 floats without NumPy 2.x TypeError
        lms = _make_blank_landmarks()
        frontal_pts = [
            (0.50, 0.50),  # nose
            (0.50, 0.78),  # chin
            (0.35, 0.36),  # left eye outer
            (0.65, 0.36),  # right eye outer
            (0.40, 0.63),  # left mouth
            (0.60, 0.63),  # right mouth
        ]
        for idx, (x, y) in zip(HEAD_POSE_LANDMARKS, frontal_pts):
            lms[idx] = FakeLandmark(x, y)
        pnp_angles = head_pose_angles(lms, 640, 480)
        self.assertIsNotNone(pnp_angles)
        for v in pnp_angles:
            self.assertIsInstance(v, float)

    def test_ear_hud_bar_color_not_inverted(self) -> None:
        # Low EAR (< threshold) must be DANGER; High EAR (>= threshold) must be OK
        self.assertEqual(resolve_metric_bar_color(0.15, 0.23, higher_is_bad=False), COLOR_DANGER)
        self.assertEqual(resolve_metric_bar_color(0.31, 0.23, higher_is_bad=False), COLOR_OK)
        # High MAR (>= threshold) must be DANGER; Low MAR (< threshold) must be OK
        self.assertEqual(resolve_metric_bar_color(0.80, 0.65, higher_is_bad=True), COLOR_DANGER)
        self.assertEqual(resolve_metric_bar_color(0.20, 0.65, higher_is_bad=True), COLOR_OK)

    def test_median_calibration_resists_blinks_and_validates_samples(self) -> None:
        cal = BaselineCalibrator(duration_sec=3.0, min_samples=20, multiplier=0.75)
        profile = None
        for i in range(35):
            ts = i * 0.1  # 0.0s .. 3.4s
            # Inject 5 blink frames (EAR=0.10) among normal open eyes (EAR=0.32)
            ear = 0.10 if i in (5, 6, 15, 16, 25) else 0.32
            res = cal.add_sample(ts, ear, ear, head_pose=(2.0, -3.0, 1.0))
            if res is not None:
                profile = res
                break

        self.assertIsNotNone(profile)
        self.assertTrue(profile.calibrated)
        self.assertAlmostEqual(profile.ear_base_avg, 0.32, places=3)
        self.assertAlmostEqual(profile.ear_threshold, 0.24, places=3)
        self.assertAlmostEqual(profile.neutral_pitch_deg, 2.0, places=2)
        self.assertAlmostEqual(profile.neutral_yaw_deg, -3.0, places=2)

        # Insufficient samples adaptively extends past duration_sec and falls back cleanly on max_duration_sec timeout
        cal_short = BaselineCalibrator(
            duration_sec=1.0,
            max_duration_sec=4.0,
            min_samples=25,
            default_threshold=0.23,
            stable_frames_required=2,
        )
        self.assertIsNone(cal_short.add_sample(0.0, 0.30, 0.30))
        self.assertIsNone(cal_short.add_sample(1.1, 0.30, 0.30))  # still extending
        fallback = cal_short.add_sample(4.1, 0.30, 0.30)          # timed out at 4.0s
        self.assertIsNotNone(fallback)
        self.assertFalse(fallback.calibrated)
        self.assertTrue(fallback.timed_out)
        self.assertAlmostEqual(fallback.ear_threshold, 0.23, places=4)

    def test_adaptive_calibration_extends_when_samples_insufficient_initially(self) -> None:
        # Simulate Owner's exact issue: intermittent tracking loss early -> only ~15 samples at 3.0s,
        # but extends adaptively up to 10.0s and succeeds once 25 valid samples are collected!
        cal = BaselineCalibrator(
            duration_sec=3.0,
            max_duration_sec=10.0,
            min_samples=25,
            multiplier=0.75,
            stable_frames_required=5,
        )
        profile = None
        t = 0.0
        # 0.0..1.0s: unstable flickering face (does not start collection timer prematurely)
        for i in range(10):
            ear = 0.28 if i % 2 == 0 else None
            self.assertIsNone(cal.add_sample(t, ear, ear))
            t += 0.1
        self.assertEqual(cal.progress_info(t).phase, "WAITING_FACE")

        # 1.0..1.5s: 5 consecutive valid frames stabilize tracking
        for _ in range(5):
            self.assertIsNone(cal.add_sample(t, 0.28, 0.28, head_pose=(3.0, 2.0, -1.0)))
            t += 0.1
        self.assertEqual(cal.progress_info(t).phase, "COLLECTING")

        # 1.5..4.5s: only 15 more valid samples (16 total < 25) -> MUST enter EXTENDING, NOT fail!
        for i in range(30):
            ear = 0.28 if i % 2 == 0 else None
            res = cal.add_sample(t, ear, ear, head_pose=(3.0, 2.0, -1.0))
            self.assertIsNone(res)
            t += 0.1
        self.assertEqual(cal.progress_info(t).phase, "EXTENDING")
        self.assertLess(cal.sample_count, 25)

        # Continue feeding valid samples: finishes cleanly before 10.0s max timeout
        for _ in range(15):
            res = cal.add_sample(t, 0.28, 0.28, head_pose=(3.0, 2.0, -1.0))
            t += 0.1
            if res is not None:
                profile = res
                break

        self.assertIsNotNone(profile)
        self.assertTrue(profile.calibrated)
        self.assertFalse(profile.timed_out)
        self.assertGreaterEqual(profile.sample_count, 25)
        self.assertAlmostEqual(profile.ear_threshold, 0.21, places=3)

    def test_adaptive_calibration_timeout_reports_explicit_failure(self) -> None:
        cal = BaselineCalibrator(
            duration_sec=3.0,
            max_duration_sec=10.0,
            min_samples=25,
            default_threshold=0.23,
            stable_frames_required=5,
        )
        profile = None
        for step in range(105):
            t = step * 0.1
            # Only 10 valid samples over 10 seconds -> must time out explicitly
            ear = 0.28 if step % 10 == 0 else None
            res = cal.add_sample(t, ear, ear)
            if res is not None:
                profile = res
                break

        self.assertIsNotNone(profile)
        self.assertFalse(profile.calibrated)
        self.assertTrue(profile.timed_out)
        self.assertIn("timed out", profile.status_message.lower())
        self.assertIn("default", profile.status_message.lower())
        self.assertAlmostEqual(profile.ear_threshold, 0.23, places=4)

    def test_fit_frame_to_window_preserves_aspect_ratio_without_distortion(self) -> None:
        # 640x480 (4:3) white source frame
        src = np.full((480, 640, 3), 255, dtype=np.uint8)

        # Widescreen 1280x720 (16:9): height fits 720, width scales uniformly to 960 (160px pillarbox each side)
        wide = fit_frame_to_window(src, 1280, 720, background=(0, 0, 0))
        self.assertEqual(wide.shape, (720, 1280, 3))
        self.assertTrue(np.all(wide[:, :155] == 0))      # left pillarbox
        self.assertTrue(np.all(wide[:, 1125:] == 0))     # right pillarbox
        self.assertTrue(np.all(wide[:, 165:1115] == 255))  # undistorted 4:3 content

        # Tall narrow 400x800: width fits 400, height scales uniformly to 300 (250px letterbox top/bottom)
        tall = fit_frame_to_window(src, 400, 800, background=(0, 0, 0))
        self.assertEqual(tall.shape, (800, 400, 3))
        self.assertTrue(np.all(tall[:245, :] == 0))
        self.assertTrue(np.all(tall[555:, :] == 0))
        self.assertTrue(np.all(tall[255:545, :] == 255))

        # Invalid/minimized dimensions return original frame safely
        self.assertEqual(fit_frame_to_window(src, 0, 0).shape, (480, 640, 3))

    def test_is_black_frame_distinguishes_shutter_from_textured_scene(self) -> None:
        pure_black = np.zeros((240, 320, 3), dtype=np.uint8)
        dark_shutter = np.full((240, 320, 3), 2, dtype=np.uint8)
        dim_textured = np.zeros((240, 320, 3), dtype=np.uint8)
        dim_textured[50:190, 80:240] = 35  # dark room with visible object

        self.assertTrue(is_black_frame(pure_black))
        self.assertTrue(is_black_frame(dark_shutter))
        self.assertFalse(is_black_frame(dim_textured))


if __name__ == "__main__":
    unittest.main()
