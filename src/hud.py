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
from src.eye_roi import DualEyeROIResult
from src.svm_eye_classifier import DualEyeSVMOutput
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


def _eye_state_color(state: str) -> tuple[int, int, int]:
    if state == "CLOSED":
        return COLOR_DANGER
    if state == "OPEN":
        return COLOR_OK
    return COLOR_MUTED


def draw_debug_roi_inset(
    img: np.ndarray,
    dual_roi: DualEyeROIResult | None,
    svm_output: DualEyeSVMOutput | None = None,
    thumb_size: int = 76,
) -> None:
    """Render optional anatomical L/R eye ROI diagnostic thumbnails in top-right (never saves files)."""
    if dual_roi is None:
        return
    h, w = img.shape[:2]
    pad = 8
    box_w = thumb_size * 2 + pad * 3
    box_h = thumb_size + 36
    x0 = max(205, w - box_w - 8)
    y0 = 60
    if x0 + box_w > w or y0 + box_h > h - 50:
        return

    draw_filled_rect(img, x0, y0, x0 + box_w, y0 + box_h, (18, 18, 18), alpha=0.80)
    cv2.putText(img, "DEBUG EYE ROIs (Anat.)", (x0 + 6, y0 + 13), FONT, 0.36, (210, 210, 210), 1)

    items = [
        ("L", dual_roi.left, svm_output.left if svm_output is not None else None, x0 + pad),
        ("R", dual_roi.right, svm_output.right if svm_output is not None else None, x0 + pad * 2 + thumb_size),
    ]
    for tag, roi_res, svm_eye, tx in items:
        ty = y0 + 18
        if roi_res.roi_bgr is not None and roi_res.roi_bgr.size > 0:
            thumb = cv2.resize(roi_res.roi_bgr, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)
            img[ty : ty + thumb_size, tx : tx + thumb_size] = thumb
        else:
            cv2.rectangle(img, (tx, ty), (tx + thumb_size, ty + thumb_size), (35, 35, 35), -1)
            cv2.putText(img, "INVALID", (tx + 8, ty + thumb_size // 2), FONT, 0.38, COLOR_WARN, 1)

        border_col = COLOR_OK if roi_res.roi_valid else COLOR_WARN
        if svm_eye is not None and svm_eye.roi_valid:
            border_col = _eye_state_color(svm_eye.label)
        cv2.rectangle(img, (tx, ty), (tx + thumb_size, ty + thumb_size), border_col, 1)

        if svm_eye is not None and svm_eye.decision_margin is not None:
            caption = f"{tag}:{svm_eye.label[0]} ({svm_eye.decision_margin:+.2f})"
        else:
            caption = f"{tag}:{roi_res.reason_code[:9]}"
        cv2.putText(img, caption, (tx, ty + thumb_size + 12), FONT, 0.34, COLOR_WHITE, 1)


def draw_hud(
    img: np.ndarray,
    snapshot: DriverStateSnapshot,
    fps: float,
    mar_threshold: float,
    calibration_progress: float | None = None,
    calibrated: bool = False,
    calibration_status: str | None = None,
    calibration_info: CalibrationProgressInfo | None = None,
    compare_mode: bool = False,
    debug_roi: bool = False,
    dual_roi: DualEyeROIResult | None = None,
    svm_output: DualEyeSVMOutput | None = None,
) -> None:
    """Render decoupled baseline & diagnostic SVM monitoring HUD in place."""
    h, w = img.shape[:2]

    # Top banner
    banner_h = 54
    draw_filled_rect(img, 0, 0, w, banner_h, (20, 20, 20), alpha=0.75)

    # Top-left: Mode, Tracking status, FPS, Blinks, Episodes, Alert level
    trk_col = (
        COLOR_OK
        if snapshot.tracking_status == "TRACKING_OK"
        else COLOR_WARN
        if snapshot.tracking_status == "CAMERA_BLACK_FRAME"
        else COLOR_MUTED
    )
    mode_tag = snapshot.active_mode.upper()
    if compare_mode:
        other = "SVM" if snapshot.active_mode == "ear" else "EAR"
        mode_tag = f"{mode_tag}[+{other}]"
    cv2.putText(
        img,
        f"MODE:{mode_tag} | TRK:{snapshot.tracking_status}",
        (10, 20),
        FONT,
        0.44,
        trk_col,
        1,
    )
    cv2.putText(
        img,
        f"FPS:{fps:.1f} | Blinks:{snapshot.blink_count} | Ep:{snapshot.episode_count} | L{snapshot.alert_level}",
        (10, 42),
        FONT,
        0.44,
        (200, 200, 200),
        1,
    )

    # Top-right: Active Eye & Head independent statuses (R01)
    eye_col = _eye_state_color(snapshot.eye_state)
    cv2.putText(img, f"EYE({snapshot.active_mode.upper()}): {snapshot.eye_state}", (w - 235, 20), FONT, 0.46, eye_col, 1)
    head_label = "OFF(EXP)" if snapshot.head_state == "EXPERIMENTAL_DISABLED" else snapshot.head_state
    head_col = COLOR_WARN if snapshot.head_state == "DISTRACTION_WARNING" else (180, 180, 180)
    cv2.putText(img, f"HEAD: {head_label}", (w - 235, 42), FONT, 0.44, head_col, 1)

    # Left sidebar
    sb_w = 202
    draw_filled_rect(img, 0, banner_h, sb_w, h, (18, 18, 18), alpha=0.65)
    sb_x = 10
    y0 = banner_h + 18

    if calibration_status == "FAILED":
        cal_tag = "CAL:FAIL->DEF"
        cal_col = COLOR_WARN
    elif calibration_status == "OK" or calibrated:
        cal_tag = "CAL:OK"
        cal_col = COLOR_OK
    else:
        cal_tag = "DEFAULT(EXP)"
        cal_col = (190, 210, 230)
    cv2.putText(img, f"EAR:{snapshot.ear_eye_state} ({cal_tag})", (sb_x, y0), FONT, 0.39, cal_col, 1)
    draw_metric_bar(
        img, sb_x, y0 + 16, "L-EAR", snapshot.ear_left,
        0.0, 0.45, snapshot.ear_threshold, higher_is_bad=False,
    )
    draw_metric_bar(
        img, sb_x, y0 + 48, "R-EAR", snapshot.ear_right,
        0.0, 0.45, snapshot.ear_threshold, higher_is_bad=False,
    )
    draw_metric_bar(
        img, sb_x, y0 + 80, "AVG-EAR", snapshot.ear_avg,
        0.0, 0.45, snapshot.ear_threshold, higher_is_bad=False,
    )
    draw_metric_bar(
        img, sb_x, y0 + 114, "MAR", snapshot.mar,
        0.0, 1.20, mar_threshold, higher_is_bad=True,
    )

    cur_y = y0 + 148
    cv2.putText(
        img,
        f"Closed(obs): {snapshot.observed_closed_sec:.2f}s",
        (sb_x, cur_y), FONT, 0.40, (220, 220, 220), 1,
    )
    cur_y += 18
    cv2.putText(
        img,
        f"Evidence:    {snapshot.closure_evidence_sec:.2f}s",
        (sb_x, cur_y), FONT, 0.40, (220, 220, 220), 1,
    )

    # Diagnostic SVM block (shown when SVM mode or comparison mode is active; raw margins, NEVER %)
    show_svm = (snapshot.active_mode == "svm") or compare_mode or bool(snapshot.svm_agg_label)
    if show_svm:
        cur_y += 22
        agg_lbl = snapshot.svm_agg_label or "UNKNOWN"
        cv2.putText(
            img,
            f"SVM-AGG: {agg_lbl}",
            (sb_x, cur_y),
            FONT,
            0.42,
            _eye_state_color(agg_lbl),
            1,
        )
        cur_y += 17
        lm_str = f"{snapshot.svm_left_margin:+.2f}" if snapshot.svm_left_margin is not None else "N/A"
        rm_str = f"{snapshot.svm_right_margin:+.2f}" if snapshot.svm_right_margin is not None else "N/A"
        sl_lbl = snapshot.svm_left_label or "UNK"
        sr_lbl = snapshot.svm_right_label or "UNK"
        cv2.putText(img, f"SVM-L:{sl_lbl[:4]} m={lm_str}", (sb_x, cur_y), FONT, 0.38, (215, 215, 215), 1)
        cur_y += 16
        cv2.putText(img, f"SVM-R:{sr_lbl[:4]} m={rm_str}", (sb_x, cur_y), FONT, 0.38, (215, 215, 215), 1)
        cur_y += 16
        ql = snapshot.roi_quality_left or snapshot.roi_reason_left or "-"
        qr = snapshot.roi_quality_right or snapshot.roi_reason_right or "-"
        cv2.putText(img, f"ROI-Q: {ql[:8]}/{qr[:8]}", (sb_x, cur_y), FONT, 0.36, (185, 200, 210), 1)

    if snapshot.rel_pitch_deg is not None and snapshot.rel_yaw_deg is not None:
        cur_y += 20
        if cur_y < h - 55:
            cv2.putText(
                img,
                f"dP:{snapshot.rel_pitch_deg:+.0f} dY:{snapshot.rel_yaw_deg:+.0f}",
                (sb_x, cur_y), FONT, 0.40, (180, 180, 180), 1,
            )

    if debug_roi and dual_roi is not None:
        draw_debug_roi_inset(img, dual_roi, svm_output)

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
