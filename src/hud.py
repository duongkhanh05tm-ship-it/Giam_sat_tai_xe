"""Vietnamese Unicode OpenCV HUD renderer with desktop UX hierarchy (DMS-ML-03B).

Origin: ADAPTED from A1 (murugavel03/AI-Driver-Drowsiness-Distraction-Monitor,
commit 0863f68d29bc67cc84259d56567799db9bcac574, monitor.py L68-230, MIT License).
Copyright (c) 2026 Murugavel J (MIT License) - preserved per THIRD_PARTY_NOTICES.md.

Upgrades for DMS-ML-03B (applying UI/UX Pro Max desktop principles & Clean Code):
- Full Vietnamese localization via canonical src.localization (presentation layer only).
- Crisp Vietnamese diacritic rendering via src.unicode_text (Pillow + bounded LRU cache;
  NEVER passes Unicode strings to cv2.putText).
- Tabular monospace font for live numbers (FPS, EAR, MAR, SVM margins, timers) to prevent jitter.
- Semantic high-contrast dark palette (WCAG >= 4.5:1):
    * L0 Bình thường: Green (#16A34A / #22C55E)
    * L1 Nhắc nhở: Yellow (#FACC15) + dark text (#0F172A)
    * L2 Cảnh báo nguy hiểm: Orange (#F97316) + dark text (#0F172A)
    * L3 Cảnh báo khẩn cấp: Red (#DC2626) + white text (#FFFFFF)
    * Tracking loss / Unknown / Uncalibrated: Slate/Amber with explicit text badge (color-not-only).
- Clear information hierarchy: Alert/Tracking > Eye State & Mode > Closure Duration > Technical metrics > Debug ROI.
- Preserves fit_frame_to_window(), resize/maximize/fullscreen, and backward-compatible draw_hud() API.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.calibration import CalibrationProgressInfo
from src.eye_roi import DualEyeROIResult
from src.head_pose import HeadPoseSnapshot
from src.localization import (
    ALERT_BANNER_DETAIL_VI,
    UI_LABELS_VI,
    localize_calibration_phase,
    localize_calibration_status,
    localize_eye_state,
    localize_head_orientation,
    localize_head_state,
    localize_hybrid_reason,
    localize_mode,
    localize_roi_quality,
    localize_tracking_status,
    resolve_primary_status_vi,
)
from src.svm_eye_classifier import DualEyeSVMOutput
from src.temporal_detector import DriverStateSnapshot
from src.unicode_text import UnicodeTextRenderer, get_default_text_renderer


# Semantic dark monitoring palette (BGR tuples, inspired by ui-ux-pro-max dark dashboard tokens)
SURFACE_BG = (42, 23, 15)        # #0F172A (Slate 900)
SURFACE_CARD = (59, 41, 30)      # #1E293B (Slate 800)
BORDER_SUBTLE = (105, 85, 71)    # #475569 (Slate 600)
TEXT_PRIMARY = (252, 250, 248)   # #F8FAFC (Slate 50, ~17:1 on #0F172A)
TEXT_SECONDARY = (225, 213, 203) # #CBD5E1 (Slate 300, ~11:1 on #0F172A)
TEXT_DARK = (42, 23, 15)         # #0F172A (for bright yellow/orange/green badges)

COLOR_OK = (74, 163, 22)         # #16A34A (Green 600)
COLOR_OK_BRIGHT = (94, 197, 34)  # #22C55E (Green 500)
COLOR_L1_YELLOW = (21, 204, 250) # #FACC15 (Yellow 400 -> dark text ~13.6:1)
COLOR_L2_ORANGE = (22, 115, 249) # #F97316 (Orange 500 -> dark text ~7.4:1)
COLOR_L3_RED = (38, 38, 220)     # #DC2626 (Red 600 -> white text ~4.8:1 on badge/banner)
COLOR_DANGER_TEXT = (113, 113, 248) # #F87171 (Red 400 -> ~7.6:1 foreground text on #0F172A)
COLOR_WARN = COLOR_L1_YELLOW     # Backward-compatible export
COLOR_DANGER = COLOR_L3_RED      # Backward-compatible export
COLOR_MUTED = (139, 116, 100)    # #64748B (Slate 500)
COLOR_INFO_AMBER = (11, 158, 245) # #F59E0B (Amber 500)
COLOR_WHITE = (255, 255, 255)


def fit_frame_to_window(
    frame: np.ndarray,
    target_w: int,
    target_h: int,
    background: tuple[int, int, int] = (15, 15, 15),
    out_canvas: np.ndarray | None = None,
    init_borders: bool = True,
) -> np.ndarray:
    """Scale frame uniformly with letterboxing so resizing/maximize never distorts aspect ratio.

    Performance (DMS-ML-04 MEASURED):
    - Uses cv2.copyMakeBorder (5.8x faster than full-frame NumPy tuple broadcast fill).
    - When a caller-owned bounded `out_canvas` of shape (target_h, target_w, 3) is supplied,
      resizes directly into the centered ROI via cv2.resize(..., dst=...) (~35x faster at 1080p).
    """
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

    offset_x = (tw - new_w) // 2
    offset_y = (th - new_h) // 2

    if (
        out_canvas is not None
        and out_canvas.shape == (th, tw, 3)
        and out_canvas.dtype == frame.dtype
    ):
        if init_borders:
            if offset_y > 0:
                out_canvas[:offset_y, :] = background
                out_canvas[offset_y + new_h :, :] = background
            if offset_x > 0:
                out_canvas[offset_y : offset_y + new_h, :offset_x] = background
                out_canvas[offset_y : offset_y + new_h, offset_x + new_w :] = background
        cv2.resize(
            frame,
            (new_w, new_h),
            dst=out_canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w],
            interpolation=interp,
        )
        return out_canvas

    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)
    pad_top = offset_y
    pad_bottom = th - new_h - pad_top
    pad_left = offset_x
    pad_right = tw - new_w - pad_left
    return cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=background,
    )


def draw_filled_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    alpha: float = 0.72,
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


def _eye_state_color(state: str) -> tuple[int, int, int]:
    if state == "CLOSED":
        return COLOR_DANGER_TEXT
    if state == "OPEN":
        return COLOR_OK_BRIGHT
    return COLOR_INFO_AMBER


def _severity_badge_style(severity_key: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return (bg_bgr, fg_bgr) meeting high contrast (>= 4.5:1) for semantic alert badges."""
    if severity_key == "L3":
        return COLOR_L3_RED, COLOR_WHITE
    if severity_key == "L2":
        return COLOR_L2_ORANGE, TEXT_DARK
    if severity_key == "L1":
        return COLOR_L1_YELLOW, TEXT_DARK
    if severity_key == "RECOVERING":
        return COLOR_OK, COLOR_WHITE
    if severity_key == "CAMERA_BLACK":
        return COLOR_INFO_AMBER, TEXT_DARK
    if severity_key == "TRACKING_LOST":
        return SURFACE_CARD, COLOR_L1_YELLOW
    if severity_key == "EYE_UNKNOWN":
        return SURFACE_CARD, COLOR_INFO_AMBER
    if severity_key == "CALIBRATING":
        return (20, 95, 165), COLOR_WHITE
    return COLOR_OK, COLOR_WHITE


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
    bar_w: int = 188,
    bar_h: int = 10,
    renderer: UnicodeTextRenderer | None = None,
) -> None:
    """Draw a compact labeled progress bar with threshold marker and tabular numeric value."""
    tr = renderer if renderer is not None else get_default_text_renderer()
    val_txt = f"{value:5.3f}" if value is not None else "  N/A"
    tr.draw_text(img, label, x, y - 16, TEXT_SECONDARY, size=11, bold=False, mono=False)
    tr.draw_text(img, val_txt, x + bar_w - 42, y - 16, TEXT_PRIMARY, size=11, bold=True, mono=True)

    cv2.rectangle(img, (x, y), (x + bar_w, y + bar_h), (48, 38, 30), -1)
    if value is not None:
        pct = float(np.clip((value - vmin) / (vmax - vmin + 1e-6), 0.0, 1.0))
        color = resolve_metric_bar_color(value, threshold, higher_is_bad=higher_is_bad)
        fill_w = int(bar_w * pct)
        if fill_w > 0:
            cv2.rectangle(img, (x, y), (x + fill_w, y + bar_h), color, -1)

    tpct = float(np.clip((threshold - vmin) / (vmax - vmin + 1e-6), 0.0, 1.0))
    tx = x + int(bar_w * tpct)
    cv2.line(img, (tx, y - 2), (tx, y + bar_h + 2), COLOR_L1_YELLOW, 2)
    cv2.rectangle(img, (x, y), (x + bar_w, y + bar_h), BORDER_SUBTLE, 1)


def draw_eye_contours(
    img: np.ndarray,
    left_contour: np.ndarray | None,
    right_contour: np.ndarray | None,
    eye_state: str,
) -> None:
    """Draw eye landmark contours with state-appropriate color."""
    color = COLOR_L3_RED if eye_state == "CLOSED" else COLOR_OK_BRIGHT
    if left_contour is not None:
        cv2.polylines(img, [left_contour], True, color, 1, cv2.LINE_AA)
    if right_contour is not None:
        cv2.polylines(img, [right_contour], True, color, 1, cv2.LINE_AA)


def draw_debug_roi_inset(
    img: np.ndarray,
    dual_roi: DualEyeROIResult | None,
    svm_output: DualEyeSVMOutput | None = None,
    thumb_size: int = 78,
    renderer: UnicodeTextRenderer | None = None,
) -> None:
    """Render optional anatomical L/R eye ROI diagnostic thumbnails in top-right (never saves files)."""
    if dual_roi is None:
        return
    tr = renderer if renderer is not None else get_default_text_renderer()
    h, w = img.shape[:2]
    pad = 8
    box_w = thumb_size * 2 + pad * 3
    box_h = thumb_size + 42
    x0 = max(224, w - box_w - 8)
    y0 = 60
    if x0 + box_w > w or y0 + box_h > h - 46:
        return

    draw_filled_rect(img, x0, y0, x0 + box_w, y0 + box_h, SURFACE_BG, alpha=0.84)
    cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), BORDER_SUBTLE, 1)
    tr.draw_text(img, UI_LABELS_VI["debug_eye_rois"], x0 + 8, y0 + 4, TEXT_SECONDARY, size=11, bold=True)

    items = [
        ("Trái", dual_roi.left, svm_output.left if svm_output is not None else None, x0 + pad),
        ("Phải", dual_roi.right, svm_output.right if svm_output is not None else None, x0 + pad * 2 + thumb_size),
    ]
    for tag, roi_res, svm_eye, tx in items:
        ty = y0 + 22
        if roi_res.roi_bgr is not None and roi_res.roi_bgr.size > 0:
            src_h, src_w = roi_res.roi_bgr.shape[:2]
            # INTER_AREA downscales cleanly; INTER_LINEAR avoids blocky upscaling of small webcam ROIs
            roi_interp = cv2.INTER_AREA if (src_h >= thumb_size and src_w >= thumb_size) else cv2.INTER_LINEAR
            thumb = cv2.resize(roi_res.roi_bgr, (thumb_size, thumb_size), interpolation=roi_interp)
            img[ty : ty + thumb_size, tx : tx + thumb_size] = thumb
        else:
            cv2.rectangle(img, (tx, ty), (tx + thumb_size, ty + thumb_size), SURFACE_CARD, -1)
            tr.draw_text(img, "Lỗi ROI", tx + 10, ty + thumb_size // 2 - 7, COLOR_INFO_AMBER, size=11, bold=True)

        border_col = COLOR_OK_BRIGHT if roi_res.roi_valid else COLOR_INFO_AMBER
        if svm_eye is not None and svm_eye.roi_valid:
            border_col = _eye_state_color(svm_eye.label)
        cv2.rectangle(img, (tx, ty), (tx + thumb_size, ty + thumb_size), border_col, 1)

        if svm_eye is not None and svm_eye.decision_margin is not None:
            st_short = "Mở" if svm_eye.label == "OPEN" else ("Nhắm" if svm_eye.label == "CLOSED" else "?")
            prefix = "T" if tag == "Trái" else "P"
            caption = f"{prefix}:{st_short} {svm_eye.decision_margin:+.2f}"
        else:
            caption = f"{tag}: {localize_roi_quality(roi_res.quality_status)}"
        tr.draw_text(img, caption, tx, ty + thumb_size + 3, TEXT_PRIMARY, size=10, mono=True, max_width=thumb_size + 4)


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
    head_pose_snapshot: HeadPoseSnapshot | None = None,
    renderer: UnicodeTextRenderer | None = None,
) -> None:
    """Render Vietnamese desktop-UX diagnostic monitoring HUD in place."""
    tr = renderer if renderer is not None else get_default_text_renderer()
    h, w = img.shape[:2]

    # === 1. TOP HEADER BAR (Priority 1: Alert Status & Tracking, Priority 2: Mode & FPS) ===
    banner_h = 54
    draw_filled_rect(img, 0, 0, w, banner_h, SURFACE_BG, alpha=0.84)
    cv2.line(img, (0, banner_h), (w, banner_h), BORDER_SUBTLE, 1)

    is_calibrating = (
        (calibration_info is not None and calibration_info.phase != "DONE")
        or (calibration_progress is not None and calibration_progress < 1.0)
    )
    status_text, sev_key = resolve_primary_status_vi(
        snapshot.tracking_status,
        snapshot.alert_level,
        snapshot.drowsiness_state,
        eye_state=snapshot.eye_state,
        calibrating=is_calibrating,
    )
    badge_bg, badge_fg = _severity_badge_style(sev_key)

    # Primary semantic status pill (top-left, color + text + level badge)
    pill_w = min(230, max(165, w // 3))
    cv2.rectangle(img, (10, 8), (10 + pill_w, 30), badge_bg, -1)
    cv2.rectangle(img, (10, 8), (10 + pill_w, 30), BORDER_SUBTLE, 1)
    tr.draw_text(img, status_text, 16, 11, badge_fg, size=13, bold=True, max_width=pill_w - 12)

    # Row 2 left: Tracking status & Detection Mode
    trk_vi = localize_tracking_status(snapshot.tracking_status)
    mode_vi = localize_mode(snapshot.active_mode, compare_mode)
    trk_col = COLOR_OK_BRIGHT if snapshot.tracking_status == "TRACKING_OK" else COLOR_L1_YELLOW
    tr.draw_text(img, f"{trk_vi}  •  {UI_LABELS_VI['mode']}: {mode_vi}", 10, 34, trk_col, size=11, max_width=max(200, w - 210))

    # Top-right: Eye State + Tabular FPS / Blinks / Episodes
    eye_vi = localize_eye_state(snapshot.eye_state)
    eye_col = _eye_state_color(snapshot.eye_state)
    right_x = max(250, w - 215)
    tr.draw_text(img, f"{UI_LABELS_VI['eye_state']}: {eye_vi}", right_x, 9, eye_col, size=13, bold=True, max_width=w - right_x - 8)
    tr.draw_text(
        img,
        f"FPS {fps:4.1f} | Chớp {snapshot.blink_count:3d} | SK {snapshot.episode_count:2d}",
        right_x,
        33,
        TEXT_SECONDARY,
        size=11,
        mono=True,
        max_width=w - right_x - 8,
    )

    # === 2. LEFT DIAGNOSTIC SIDEBAR (Structured groups, unobtrusive width <= 214px) ===
    footer_h = 42 if (
        snapshot.alert_level >= 1
        or snapshot.drowsiness_state == "RECOVERING"
        or snapshot.tracking_status != "TRACKING_OK"
        or snapshot.head_state == "DISTRACTION_WARNING"
    ) else 26
    sb_w = min(214, max(185, int(w * 0.33)))
    draw_filled_rect(img, 0, banner_h, sb_w, h - footer_h, SURFACE_BG, alpha=0.76)
    cv2.line(img, (sb_w, banner_h), (sb_w, h - footer_h), BORDER_SUBTLE, 1)

    sb_x = 12
    bar_w = sb_w - 24
    cur_y = banner_h + 10

    # Group A: Temporal Closure & Evidence (Priority 6 — Tabular Monospace)
    tr.draw_text(img, UI_LABELS_VI["closed_obs"], sb_x, cur_y, TEXT_SECONDARY, size=11)
    tr.draw_text(
        img,
        f"{snapshot.observed_closed_sec:5.2f}s",
        sb_x + bar_w - 48,
        cur_y,
        COLOR_L3_RED if snapshot.observed_closed_sec >= 1.2 else TEXT_PRIMARY,
        size=12,
        bold=True,
        mono=True,
    )
    cur_y += 18
    tr.draw_text(img, UI_LABELS_VI["evidence"], sb_x, cur_y, TEXT_SECONDARY, size=11)
    tr.draw_text(
        img,
        f"{snapshot.closure_evidence_sec:5.2f}s",
        sb_x + bar_w - 48,
        cur_y,
        COLOR_L2_ORANGE if snapshot.closure_evidence_sec >= 1.2 else TEXT_PRIMARY,
        size=12,
        bold=True,
        mono=True,
    )
    cur_y += 20
    cv2.line(img, (sb_x, cur_y), (sb_x + bar_w, cur_y), BORDER_SUBTLE, 1)
    cur_y += 8

    # Group B: Hybrid (when active), EAR & MAR Technical Metrics
    if snapshot.active_mode == "hybrid":
        tr.draw_text(
            img,
            f"Hybrid: {localize_eye_state(snapshot.eye_state)}",
            sb_x,
            cur_y,
            _eye_state_color(snapshot.eye_state),
            size=12,
            bold=True,
            max_width=bar_w,
        )
        cur_y += 16
        if snapshot.hybrid_reason and (snapshot.hybrid_disagreement or snapshot.eye_state == "UNKNOWN"):
            reason_vi = localize_hybrid_reason(snapshot.hybrid_reason)
            tr.draw_text(
                img,
                f"{UI_LABELS_VI['hybrid_reason']}: {reason_vi}",
                sb_x,
                cur_y,
                COLOR_INFO_AMBER,
                size=10,
                max_width=bar_w,
            )
            cur_y += 14

    cal_vi = localize_calibration_status(calibration_status, calibrated)
    cal_col = COLOR_OK_BRIGHT if (calibration_status == "OK" or calibrated) else (
        COLOR_L1_YELLOW if calibration_status in ("FAILED", "UNRELIABLE", "INSUFFICIENT") else TEXT_SECONDARY
    )
    tr.draw_text(img, f"EAR: {localize_eye_state(snapshot.ear_eye_state)}", sb_x, cur_y, _eye_state_color(snapshot.ear_eye_state), size=12, bold=True)
    cur_y += 15
    ear_open_thr = (
        snapshot.ear_open_threshold
        if snapshot.ear_open_threshold > 0.0
        else snapshot.ear_threshold
    )
    if debug_roi:
        tr.draw_text(
            img,
            f"Đóng {snapshot.ear_threshold:.3f} | Mở {ear_open_thr:.3f}",
            sb_x,
            cur_y,
            cal_col,
            size=10,
            mono=True,
            max_width=bar_w,
        )
    else:
        tr.draw_text(img, cal_vi, sb_x, cur_y, cal_col, size=10, max_width=bar_w)
    cur_y += 26

    # Match EAR bar color polarity to active hysteresis threshold (fixes Case E green-bar-while-CLOSED mismatch)
    ear_bar_thr = ear_open_thr if snapshot.ear_eye_state == "CLOSED" else snapshot.ear_threshold
    draw_metric_bar(img, sb_x, cur_y, UI_LABELS_VI["ear_left"], snapshot.ear_left, 0.0, 0.45, ear_bar_thr, False, bar_w, 9, tr)
    cur_y += 26
    draw_metric_bar(img, sb_x, cur_y, UI_LABELS_VI["ear_right"], snapshot.ear_right, 0.0, 0.45, ear_bar_thr, False, bar_w, 9, tr)
    cur_y += 26
    draw_metric_bar(img, sb_x, cur_y, UI_LABELS_VI["ear_avg"], snapshot.ear_avg, 0.0, 0.45, ear_bar_thr, False, bar_w, 9, tr)
    cur_y += 26
    draw_metric_bar(img, sb_x, cur_y, UI_LABELS_VI["mar"], snapshot.mar, 0.0, 1.20, mar_threshold, True, bar_w, 9, tr)
    cur_y += 16

    # Group C: SVM Diagnostic Block (raw signed margin, NEVER % confidence)
    show_svm = (snapshot.active_mode in ("svm", "hybrid")) or compare_mode or bool(snapshot.svm_agg_label)
    if show_svm and (cur_y + 74) < (h - footer_h):
        cv2.line(img, (sb_x, cur_y), (sb_x + bar_w, cur_y), BORDER_SUBTLE, 1)
        cur_y += 7
        agg_raw = snapshot.svm_agg_label or "UNKNOWN"
        tr.draw_text(
            img,
            f"{UI_LABELS_VI['svm_agg']}: {localize_eye_state(agg_raw)}",
            sb_x,
            cur_y,
            _eye_state_color(agg_raw),
            size=12,
            bold=True,
            max_width=bar_w,
        )
        cur_y += 18
        lm_str = f"{snapshot.svm_left_margin:+5.2f}" if snapshot.svm_left_margin is not None else "  N/A"
        rm_str = f"{snapshot.svm_right_margin:+5.2f}" if snapshot.svm_right_margin is not None else "  N/A"
        sl_vi = "Mở" if snapshot.svm_left_label == "OPEN" else ("Nhắm" if snapshot.svm_left_label == "CLOSED" else "?")
        sr_vi = "Mở" if snapshot.svm_right_label == "OPEN" else ("Nhắm" if snapshot.svm_right_label == "CLOSED" else "?")
        tr.draw_text(img, f"{UI_LABELS_VI['svm_left']}: {sl_vi}", sb_x, cur_y, TEXT_SECONDARY, size=11)
        tr.draw_text(img, f"m={lm_str}", sb_x + bar_w - 60, cur_y, TEXT_PRIMARY, size=11, mono=True)
        cur_y += 16
        tr.draw_text(img, f"{UI_LABELS_VI['svm_right']}: {sr_vi}", sb_x, cur_y, TEXT_SECONDARY, size=11)
        tr.draw_text(img, f"m={rm_str}", sb_x + bar_w - 60, cur_y, TEXT_PRIMARY, size=11, mono=True)
        cur_y += 16
        ql = localize_roi_quality(snapshot.roi_quality_left)
        qr = localize_roi_quality(snapshot.roi_quality_right)
        tr.draw_text(img, f"{UI_LABELS_VI['roi_quality']}: {ql}/{qr}", sb_x, cur_y, TEXT_SECONDARY, size=10, max_width=bar_w)
        cur_y += 16

    # Group D: Head Pose status (compact sidebar or top-right card below ROI inset)
    if head_pose_snapshot is not None:
        ori_vi = localize_head_orientation(head_pose_snapshot.head_orientation)
        hcal_short = {
            "OK": "HC:OK",
            "CALIBRATING": "HC:Đang chạy",
            "UNRELIABLE": "HC:Không tin cậy",
            "INSUFFICIENT": "HC:Thiếu mẫu",
            "NONE": "HC:Mặc định",
        }.get(head_pose_snapshot.calibration_status, head_pose_snapshot.calibration_status)
        if (
            head_pose_snapshot.rel_yaw_deg is not None
            and head_pose_snapshot.rel_pitch_deg is not None
            and head_pose_snapshot.rel_roll_deg is not None
        ):
            ypr_txt = (
                f"Y:{head_pose_snapshot.rel_yaw_deg:+5.1f} "
                f"P:{head_pose_snapshot.rel_pitch_deg:+5.1f} "
                f"R:{head_pose_snapshot.rel_roll_deg:+5.1f}"
            )
        else:
            ypr_txt = "Y: N/A  P: N/A  R: N/A"
        head_col = (
            COLOR_L1_YELLOW
            if head_pose_snapshot.head_state == "DISTRACTION_WARNING"
            else (
                COLOR_INFO_AMBER
                if head_pose_snapshot.head_orientation in ("UNKNOWN", "HEAD_TILT", "CALIBRATING")
                else COLOR_OK_BRIGHT
            )
        )
        # Render compact head-pose card on right side (below debug ROI inset if shown) so 480p sidebar never clips
        hp_w = 180
        hp_h = 64
        hp_x = max(sb_w + 6, w - hp_w - 8)
        hp_y = (60 + 78 + 42 + 6) if (debug_roi and dual_roi is not None) else 60
        if hp_x + hp_w <= w and hp_y + hp_h <= h - footer_h - 4:
            draw_filled_rect(img, hp_x, hp_y, hp_x + hp_w, hp_y + hp_h, SURFACE_BG, alpha=0.84)
            cv2.rectangle(
                img,
                (hp_x, hp_y),
                (hp_x + hp_w, hp_y + hp_h),
                COLOR_L1_YELLOW if head_pose_snapshot.distraction_active else BORDER_SUBTLE,
                1,
            )
            tr.draw_text(img, f"Đầu: {ori_vi}", hp_x + 7, hp_y + 4, head_col, size=11, bold=True, max_width=hp_w - 12)
            tr.draw_text(img, ypr_txt, hp_x + 7, hp_y + 22, TEXT_PRIMARY, size=10, mono=True, max_width=hp_w - 12)
            state_tag = (
                f"Lệch {head_pose_snapshot.head_deviation_sec:.1f}s | {hcal_short}"
                if head_pose_snapshot.head_state != "EXPERIMENTAL_DISABLED"
                else f"CB tắt | {hcal_short}"
            )
            tr.draw_text(img, state_tag, hp_x + 7, hp_y + 40, TEXT_SECONDARY, size=10, mono=True, max_width=hp_w - 12)
    elif (cur_y + 18) < (h - footer_h):
        head_vi = localize_head_state(snapshot.head_state)
        head_col = COLOR_L1_YELLOW if snapshot.head_state == "DISTRACTION_WARNING" else TEXT_SECONDARY
        tr.draw_text(img, head_vi, sb_x, cur_y + 2, head_col, size=10, max_width=bar_w)

    # === 3. CALIBRATION BANNER (when active, open-eyes prompt, or unreliable/insufficient) ===
    if calibration_info is not None and calibration_info.phase != "DONE":
        pct = int(calibration_info.progress * 100)
        banner_col = COLOR_INFO_AMBER if calibration_info.phase == "OPEN_EYES_PROMPT" else (20, 95, 165)
        banner_fg = TEXT_DARK if calibration_info.phase == "OPEN_EYES_PROMPT" else COLOR_WHITE
        draw_filled_rect(img, sb_w, banner_h, w, banner_h + 32, banner_col, alpha=0.92)
        phase_vi = localize_calibration_phase(calibration_info.phase)
        if calibration_info.phase == "WAITING_FACE":
            cal_msg = (
                f"{phase_vi}… "
                f"({calibration_info.elapsed_sec:.1f}/{calibration_info.max_duration_sec:.0f}s)"
            )
        elif calibration_info.phase == "OPEN_EYES_PROMPT":
            cal_msg = (
                f"{phase_vi} — nhìn thẳng vào camera "
                f"({calibration_info.elapsed_sec:.1f}/{calibration_info.max_duration_sec:.0f}s)"
            )
        elif calibration_info.phase == "EXTENDING":
            cal_msg = (
                f"{phase_vi}: {calibration_info.sample_count}/{calibration_info.min_samples} mẫu "
                f"({calibration_info.elapsed_sec:.1f}/{calibration_info.max_duration_sec:.0f}s)"
            )
        else:
            cal_msg = (
                f"{phase_vi} (nhìn thẳng, mở mắt): {pct}% | "
                f"{calibration_info.sample_count}/{calibration_info.min_samples} mẫu"
            )
        tr.draw_text(img, cal_msg, sb_w + 10, banner_h + 7, banner_fg, size=12, bold=True, max_width=w - sb_w - 16)
    elif calibration_progress is not None and calibration_progress < 1.0:
        pct = int(calibration_progress * 100)
        draw_filled_rect(img, sb_w, banner_h, w, banner_h + 32, (20, 95, 165), alpha=0.88)
        tr.draw_text(
            img,
            f"Đang hiệu chuẩn (nhìn thẳng, mắt mở)… {pct}%",
            sb_w + 10,
            banner_h + 7,
            COLOR_WHITE,
            size=12,
            bold=True,
            max_width=w - sb_w - 16,
        )
    elif calibration_status in ("FAILED", "UNRELIABLE", "INSUFFICIENT"):
        draw_filled_rect(img, sb_w, banner_h, w, banner_h + 30, COLOR_INFO_AMBER, alpha=0.88)
        tpl_key = "cal_insufficient_banner" if calibration_status == "INSUFFICIENT" else "cal_failed_banner"
        tr.draw_text(
            img,
            UI_LABELS_VI[tpl_key].format(thr=snapshot.ear_threshold),
            sb_w + 10,
            banner_h + 7,
            TEXT_DARK,
            size=11,
            bold=True,
            max_width=w - sb_w - 16,
        )

    # === 4. OPTIONAL DEBUG ROI INSET (Priority 8, OFF by default) ===
    if debug_roi and dual_roi is not None:
        draw_debug_roi_inset(img, dual_roi, svm_output, renderer=tr)

    # === 5. BOTTOM ALERT BANNER OR VIETNAMESE HOTKEY FOOTER ===
    if snapshot.tracking_status == "CAMERA_BLACK_FRAME":
        draw_filled_rect(img, 0, h - footer_h, w, h, COLOR_INFO_AMBER, alpha=0.92)
        tr.draw_text(img, UI_LABELS_VI["black_frame_banner"], 14, h - footer_h + 11, TEXT_DARK, size=14, bold=True, max_width=w - 24)
    elif snapshot.tracking_status != "TRACKING_OK":
        draw_filled_rect(img, 0, h - footer_h, w, h, SURFACE_CARD, alpha=0.92)
        cv2.line(img, (0, h - footer_h), (w, h - footer_h), COLOR_L1_YELLOW, 2)
        tr.draw_text(img, UI_LABELS_VI["tracking_lost_banner"], 14, h - footer_h + 11, COLOR_L1_YELLOW, size=14, bold=True, max_width=w - 24)
    elif snapshot.alert_level >= 3:
        draw_filled_rect(img, 0, h - footer_h, w, h, COLOR_L3_RED, alpha=0.94)
        tr.draw_text(img, ALERT_BANNER_DETAIL_VI[3], 14, h - footer_h + 11, COLOR_WHITE, size=14, bold=True, max_width=w - 24)
    elif snapshot.alert_level == 2 or snapshot.drowsiness_state == "DROWSINESS_WARNING":
        draw_filled_rect(img, 0, h - footer_h, w, h, COLOR_L2_ORANGE, alpha=0.92)
        tr.draw_text(img, ALERT_BANNER_DETAIL_VI[2], 14, h - footer_h + 11, TEXT_DARK, size=14, bold=True, max_width=w - 24)
    elif snapshot.alert_level == 1 or snapshot.drowsiness_state == "PROLONGED_EYE_CLOSURE":
        draw_filled_rect(img, 0, h - footer_h, w, h, COLOR_L1_YELLOW, alpha=0.92)
        tr.draw_text(img, ALERT_BANNER_DETAIL_VI[1], 14, h - footer_h + 11, TEXT_DARK, size=14, bold=True, max_width=w - 24)
    elif snapshot.drowsiness_state == "RECOVERING":
        draw_filled_rect(img, 0, h - footer_h, w, h, COLOR_OK, alpha=0.90)
        tr.draw_text(
            img,
            UI_LABELS_VI["recovering_banner"].format(sec=snapshot.stable_open_sec),
            14,
            h - footer_h + 11,
            COLOR_WHITE,
            size=13,
            bold=True,
            max_width=w - 24,
        )
    elif snapshot.head_state == "DISTRACTION_WARNING":
        draw_filled_rect(img, 0, h - footer_h, w, h, COLOR_L1_YELLOW, alpha=0.90)
        tr.draw_text(img, "[!] Cảnh báo mất tập trung hướng đầu", 14, h - footer_h + 11, TEXT_DARK, size=14, bold=True, max_width=w - 24)
    else:
        draw_filled_rect(img, 0, h - footer_h, w, h, SURFACE_BG, alpha=0.82)
        cv2.line(img, (0, h - footer_h), (w, h - footer_h), BORDER_SUBTLE, 1)
        tr.draw_text(img, UI_LABELS_VI["shortcuts"], 12, h - footer_h + 5, TEXT_SECONDARY, size=11, max_width=w - 20)
