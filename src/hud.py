"""OpenCV HUD rendering helpers for the baseline monitor.

Origin: ADAPTED from A1 (murugavel03/AI-Driver-Drowsiness-Distraction-Monitor,
commit 0863f68d29bc67cc84259d56567799db9bcac574, monitor.py L68-230, MIT License).
Copyright (c) 2026 Murugavel J (MIT License) - preserved per THIRD_PARTY_NOTICES.md.

Key fixes & upgrades for DMS-BASE-01:
- Fixed EAR bar color inversion bug from A1: added higher_is_bad parameter so EAR
  uses higher_is_bad=False (low EAR = red/bad, high EAR = green/ok).
- Replaced full-frame img.copy() in draw_filled_rect with ROI-only blending.
- Displays decoupled states per R01/R02 (tracking_status, eye_state, drowsiness_state,
  head_state) without claiming "microsleep" or "asleep".
"""

from __future__ import annotations

import cv2
import numpy as np

from src.calibration import CalibrationProgressInfo
from src.temporal_detector import DriverStateSnapshot


FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

COLOR_OK = (0, 200, 80)
COLOR_WARN = (0, 180, 255)
COLOR_DANGER = (0, 40, 235)
COLOR_MUTED = (130, 130, 130)
COLOR_WHITE = (245, 245, 245)


def fit_frame_to_window(
    frame: np.ndarray,
    target_w: int,
    target_h: int,
    background: tuple[int, int, int] = (15, 15, 15),
) -> np.ndarray:
    """Scale frame uniformly with letterboxing so resizing/maximize never distorts aspect ratio."""
    h, w = frame.shape[:2]
    tw = int(target_w)
    th = int(target_h)
    if tw <= 0 or th <= 0 or h <= 0 or w <= 0:
        return frame
    if tw == w and th == h:
        return frame

    scale = min(tw / float(w), th / float(h))
    new_w = max(1, min(tw, int(round(w * scale))))
    new_h = max(1, min(th, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    canvas = np.empty((th, tw, 3), dtype=frame.dtype)
    canvas[:] = background
    offset_x = (tw - new_w) // 2
    offset_y = (th - new_h) // 2
    canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized
    return canvas


def draw_filled_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    alpha: float = 0.6,
) -> None:
    """Draw a semi-transparent filled rectangle using ROI-only blending (no full copy)."""
    h, w = img.shape[:2]
    rx1 = max(0, min(w, int(x1)))
    ry1 = max(0, min(h, int(y1)))
    rx2 = max(0, min(w, int(x2)))
    ry2 = max(0, min(h, int(y2)))
    if rx2 <= rx1 or ry2 <= ry1:
        return

    roi = img[ry1:ry2, rx1:rx2]
    rect = np.empty_like(roi)
    rect[:] = color
    cv2.addWeighted(rect, alpha, roi, 1.0 - alpha, 0.0, roi)


def resolve_metric_bar_color(
    value: float,
    threshold: float,
    higher_is_bad: bool = True,
    color_ok: tuple[int, int, int] = COLOR_OK,
    color_bad: tuple[int, int, int] = COLOR_DANGER,
) -> tuple[int, int, int]:
    """Return indicator color respecting metric polarity (fixes A1 EAR color inversion)."""
    is_bad = (value >= threshold) if higher_is_bad else (value < threshold)
    return color_bad if is_bad else color_ok


def draw_metric_bar(
    img: np.ndarray,
    x: int,
    y: int,
    label: str,
    value: float | None,
    vmin: float,
    vmax: float,
    threshold: float,
    higher_is_bad: bool = True,
    bar_w: int = 165,
    bar_h: int = 14,
) -> None:
    """Draw a labeled progress bar with threshold marker."""
    cv2.rectangle(img, (x, y), (x + bar_w, y + bar_h), (45, 45, 45), -1)

    if value is not None:
        pct = float(np.clip((value - vmin) / (vmax - vmin + 1e-6), 0.0, 1.0))
        color = resolve_metric_bar_color(value, threshold, higher_is_bad=higher_is_bad)
        fill_w = int(bar_w * pct)
        cv2.rectangle(img, (x, y), (x + fill_w, y + bar_h), color, -1)
        val_txt = f"{label}: {value:.3f}"
    else:
        val_txt = f"{label}: N/A"

    tpct = float(np.clip((threshold - vmin) / (vmax - vmin + 1e-6), 0.0, 1.0))
    tx = x + int(bar_w * tpct)
    cv2.line(img, (tx, y - 2), (tx, y + bar_h + 2), (0, 235, 255), 2)
    cv2.rectangle(img, (x, y), (x + bar_w, y + bar_h), (160, 160, 160), 1)
    cv2.putText(img, val_txt, (x, y - 4), FONT, 0.42, (230, 230, 230), 1)


def draw_eye_contours(
    img: np.ndarray,
    left_contour: np.ndarray | None,
    right_contour: np.ndarray | None,
    eye_state: str,
) -> None:
    """Draw eye landmark contours with state-appropriate color."""
    color = COLOR_DANGER if eye_state == "CLOSED" else COLOR_OK
    if left_contour is not None:
        cv2.polylines(img, [left_contour], True, color, 1, cv2.LINE_AA)
    if right_contour is not None:
        cv2.polylines(img, [right_contour], True, color, 1, cv2.LINE_AA)


def draw_hud(
    img: np.ndarray,
    snapshot: DriverStateSnapshot,
    fps: float,
    mar_threshold: float,
    calibration_progress: float | None = None,
    calibrated: bool = False,
    calibration_status: str | None = None,
    calibration_info: CalibrationProgressInfo | None = None,
) -> None:
    """Render decoupled baseline monitoring HUD in place."""
    h, w = img.shape[:2]

    # Top banner
    banner_h = 54
    draw_filled_rect(img, 0, 0, w, banner_h, (20, 20, 20), alpha=0.75)

    # Top-left: FPS & Tracking status (independent branch R01)
    trk_col = (
        COLOR_OK
        if snapshot.tracking_status == "TRACKING_OK"
        else COLOR_WARN
        if snapshot.tracking_status == "CAMERA_BLACK_FRAME"
        else COLOR_MUTED
    )
    cv2.putText(img, f"TRACKING: {snapshot.tracking_status}", (10, 20), FONT, 0.48, trk_col, 1)
    cv2.putText(
        img,
        f"FPS: {fps:.1f} | Blinks: {snapshot.blink_count} | Ep: {snapshot.episode_count}",
        (10, 42),
        FONT,
        0.46,
        (200, 200, 200),
        1,
    )

    # Top-right: Eye & Head independent statuses (R01)
    eye_col = (
        COLOR_DANGER if snapshot.eye_state == "CLOSED"
        else COLOR_OK if snapshot.eye_state == "OPEN"
        else COLOR_MUTED
    )
    cv2.putText(img, f"EYE: {snapshot.eye_state}", (w - 235, 20), FONT, 0.50, eye_col, 1)
    head_label = "OFF(EXP)" if snapshot.head_state == "EXPERIMENTAL_DISABLED" else snapshot.head_state
    head_col = COLOR_WARN if snapshot.head_state == "DISTRACTION_WARNING" else (180, 180, 180)
    cv2.putText(img, f"HEAD: {head_label}", (w - 235, 42), FONT, 0.45, head_col, 1)

    # Left sidebar
    sb_w = 195
    draw_filled_rect(img, 0, banner_h, sb_w, h, (18, 18, 18), alpha=0.65)
    sb_x = 12
    y0 = banner_h + 22

    if calibration_status == "FAILED":
        cal_tag = "CAL:FAIL->DEF"
        cal_col = COLOR_WARN
    elif calibration_status == "OK" or calibrated:
        cal_tag = "CAL:OK"
        cal_col = COLOR_OK
    else:
        cal_tag = "DEFAULT(EXP)"
        cal_col = (190, 210, 230)
    cv2.putText(img, f"EAR ({cal_tag})", (sb_x, y0), FONT, 0.42, cal_col, 1)
    draw_metric_bar(
        img, sb_x, y0 + 18, "L-EAR", snapshot.ear_left,
        0.0, 0.45, snapshot.ear_threshold, higher_is_bad=False,
    )
    draw_metric_bar(
        img, sb_x, y0 + 52, "R-EAR", snapshot.ear_right,
        0.0, 0.45, snapshot.ear_threshold, higher_is_bad=False,
    )
    draw_metric_bar(
        img, sb_x, y0 + 86, "AVG-EAR", snapshot.ear_avg,
        0.0, 0.45, snapshot.ear_threshold, higher_is_bad=False,
    )
    draw_metric_bar(
        img, sb_x, y0 + 124, "MAR", snapshot.mar,
        0.0, 1.20, mar_threshold, higher_is_bad=True,
    )

    cv2.putText(
        img,
        f"Closed(obs): {snapshot.observed_closed_sec:.2f}s",
        (sb_x, y0 + 162), FONT, 0.42, (220, 220, 220), 1,
    )
    cv2.putText(
        img,
        f"Evidence:    {snapshot.closure_evidence_sec:.2f}s",
        (sb_x, y0 + 182), FONT, 0.42, (220, 220, 220), 1,
    )

    if snapshot.rel_pitch_deg is not None and snapshot.rel_yaw_deg is not None:
        cv2.putText(
            img,
            f"dP:{snapshot.rel_pitch_deg:+.0f} dY:{snapshot.rel_yaw_deg:+.0f}",
            (sb_x, y0 + 206), FONT, 0.42, (180, 180, 180), 1,
        )

    # Calibration banner if active or if requested calibration fell back to default
    if calibration_info is not None and calibration_info.phase != "DONE":
        pct = int(calibration_info.progress * 100)
        draw_filled_rect(img, sb_w, banner_h, w, banner_h + 34, (140, 95, 0), alpha=0.88)
        if calibration_info.phase == "WAITING_FACE":
            cal_msg = (
                f"CALIBRATING: Waiting for stable face... "
                f"({calibration_info.elapsed_sec:.1f}/{calibration_info.max_duration_sec:.0f}s)"
            )
        elif calibration_info.phase == "EXTENDING":
            cal_msg = (
                f"CALIBRATING (Extending): {calibration_info.sample_count}/"
                f"{calibration_info.min_samples} samples "
                f"({calibration_info.elapsed_sec:.1f}/{calibration_info.max_duration_sec:.0f}s)"
            )
        else:
            cal_msg = (
                f"CALIBRATING (Open eyes): {pct}% | "
                f"{calibration_info.sample_count}/{calibration_info.min_samples} samples"
            )
        cv2.putText(img, cal_msg, (sb_w + 10, banner_h + 23), FONT, 0.46, COLOR_WHITE, 1)
    elif calibration_progress is not None and calibration_progress < 1.0:
        pct = int(calibration_progress * 100)
        draw_filled_rect(img, sb_w, banner_h, w, banner_h + 34, (140, 95, 0), alpha=0.85)
        cv2.putText(
            img,
            f"CALIBRATING (Look straight, eyes open)... {pct}%",
            (sb_w + 12, banner_h + 23),
            FONT, 0.52, COLOR_WHITE, 1,
        )
    elif calibration_status == "FAILED":
        draw_filled_rect(img, sb_w, banner_h, w, banner_h + 30, (0, 120, 180), alpha=0.82)
        cv2.putText(
            img,
            f"CALIBRATION FAILED -> Default EAR ({snapshot.ear_threshold:.3f}) | Press 'c' to retry",
            (sb_w + 10, banner_h + 20),
            FONT, 0.42, COLOR_WHITE, 1,
        )

    # Bottom warning banner (R02 scientific labels + escalation level)
    if snapshot.drowsiness_state == "DROWSINESS_WARNING":
        lvl = max(2, snapshot.alert_level)
        banner_col = (0, 0, 255) if lvl >= 3 else COLOR_DANGER
        msg = (
            f"DROWSINESS_WARNING [L{lvl}]: Prolonged eye closure!"
            if lvl >= 3
            else "DROWSINESS_WARNING [L2]: Prolonged eye closure"
        )
        draw_filled_rect(img, 0, h - 46, w, h, banner_col, alpha=0.90)
        cv2.putText(img, msg, (18, h - 16), FONT_BOLD, 0.64, COLOR_WHITE, 2)
    elif snapshot.drowsiness_state == "PROLONGED_EYE_CLOSURE":
        draw_filled_rect(img, 0, h - 46, w, h, COLOR_WARN, alpha=0.85)
        cv2.putText(
            img, "PROLONGED_EYE_CLOSURE [L1]: Stay alert",
            (20, h - 16), FONT_BOLD, 0.66, (20, 20, 20), 2,
        )
    elif snapshot.drowsiness_state == "RECOVERING":
        draw_filled_rect(img, 0, h - 40, w, h, (0, 140, 90), alpha=0.82)
        cv2.putText(
            img,
            f"RECOVERING: Eyes open ({snapshot.stable_open_sec:.2f}s)",
            (20, h - 13),
            FONT,
            0.56,
            COLOR_WHITE,
            1,
        )
    elif snapshot.head_state == "DISTRACTION_WARNING":
        draw_filled_rect(img, 0, h - 46, w, h, COLOR_WARN, alpha=0.85)
        cv2.putText(
            img, "DISTRACTION_WARNING: Head deviation",
            (20, h - 16), FONT_BOLD, 0.68, (20, 20, 20), 2,
        )
    elif snapshot.tracking_status == "CAMERA_BLACK_FRAME":
        draw_filled_rect(img, 0, h - 42, w, h, (0, 95, 165), alpha=0.88)
        cv2.putText(
            img, "CAMERA_BLACK_FRAME: Check camera shutter / video feed",
            (20, h - 14), FONT, 0.56, COLOR_WHITE, 1,
        )
    elif snapshot.tracking_status == "TRACKING_LOST":
        draw_filled_rect(img, 0, h - 40, w, h, (70, 70, 70), alpha=0.85)
        cv2.putText(
            img, "TRACKING_LOST: Face not detected",
            (20, h - 13), FONT, 0.60, COLOR_WHITE, 1,
        )
