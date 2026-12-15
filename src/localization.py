"""Canonical Vietnamese presentation-layer localization for Giam_Sat_Tai_Xe (DMS-ML-03B).

Policy (Section 7):
- Single canonical owner for all Vietnamese user-facing UI labels.
- Applies STRICTLY to presentation layer (HUD, window title, shortcuts, CLI messages).
- NEVER modifies internal enums, model labels (OPEN=0, CLOSED=1), CSV schema columns,
  machine-readable reason codes, config keys, or scientific artifacts.
- Preserves standard technical terms: EAR, MAR, HOG, SVM, FPS, ROI, Decision margin.
"""

from __future__ import annotations


APP_TITLE_VI = "Giám sát tài xế"
WINDOW_TITLE_VI = "Giám sát tài xế - Nhóm 13"

# Canonical mapping for tracking, eye, drowsiness, head, calibration, and alert states
TRACKING_STATUS_VI: dict[str, str] = {
    "TRACKING_OK": "Đang theo dõi",
    "TRACKING_LOST": "Mất dấu khuôn mặt",
    "CAMERA_BLACK_FRAME": "Không có hình ảnh camera",
}

EYE_STATE_VI: dict[str, str] = {
    "OPEN": "Mắt mở",
    "CLOSED": "Mắt nhắm",
    "UNKNOWN": "Không xác định",
}

DROWSINESS_STATE_VI: dict[str, str] = {
    "NORMAL": "Bình thường",
    "PROLONGED_EYE_CLOSURE": "Nhắc nhở",
    "DROWSINESS_WARNING": "Cảnh báo nguy hiểm",
    "RECOVERING": "Đang phục hồi",
}

ALERT_LEVEL_VI: dict[int, str] = {
    0: "Bình thường",
    1: "Nhắc nhở",
    2: "Cảnh báo nguy hiểm",
    3: "Cảnh báo khẩn cấp",
}

ALERT_BANNER_DETAIL_VI: dict[int, str] = {
    1: "[!] CẤP 1 — NHẮC NHỞ: Nhắm mắt kéo dài, hãy chú ý!",
    2: "[!!] CẤP 2 — CẢNH BÁO NGUY HIỂM: Có dấu hiệu buồn ngủ!",
    3: "[!!!] CẤP 3 — CẢNH BÁO KHẨN CẤP: Nhắm mắt quá lâu, cần dừng nghỉ!",
}

CALIBRATION_PHASE_VI: dict[str, str] = {
    "WAITING_FACE": "Đang chờ khuôn mặt",
    "OPEN_EYES_PROMPT": "Vui lòng mở mắt tự nhiên",
    "COLLECTING": "Đang hiệu chuẩn",
    "EXTENDING": "Đang kéo dài hiệu chuẩn",
    "DONE": "Hoàn tất hiệu chuẩn",
}

CALIBRATION_STATUS_VI: dict[str, str] = {
    "OK": "Hiệu chuẩn thành công",
    "UNRELIABLE": "Hiệu chuẩn không đáng tin cậy",
    "INSUFFICIENT": "Chưa đủ dữ liệu hiệu chuẩn",
    "FAILED": "Hiệu chuẩn không đáng tin cậy",
    "DEFAULT": "Ngưỡng mặc định (thử nghiệm)",
}

HEAD_STATE_VI: dict[str, str] = {
    "EXPERIMENTAL_DISABLED": "Cảnh báo hướng đầu: Tắt",
    "CALIBRATING": "Hiệu chuẩn hướng đầu",
    "NORMAL": "Hướng đầu: Bình thường",
    "DISTRACTION_WARNING": "Cảnh báo mất tập trung hướng đầu",
    "UNKNOWN": "Hướng đầu: Không xác định",
}

HEAD_ORIENTATION_VI: dict[str, str] = {
    "CALIBRATING": "Đang hiệu chuẩn",
    "FORWARD": "Nhìn thẳng",
    "HEAD_LEFT": "Quay trái",
    "HEAD_RIGHT": "Quay phải",
    "HEAD_DOWN": "Cúi đầu",
    "HEAD_UP": "Ngẩng đầu",
    "HEAD_TILT": "Nghiêng đầu",
    "UNKNOWN": "Không xác định",
}

ROI_QUALITY_VI: dict[str, str] = {
    "OK": "Tốt",
    "INVALID": "Không đạt",
    "ERROR": "Lỗi xử lý",
    "LOW_CONTRAST": "Tương phản thấp",
    "LOW_BRIGHT": "Hơi tối",
    "HIGH_BRIGHT": "Hơi sáng",
    "LOW_SHARP": "Hơi mờ",
}

HYBRID_REASON_VI: dict[str, str] = {
    "AGREE_OPEN": "EAR & SVM đồng thuận mở",
    "AGREE_CLOSED": "EAR & SVM đồng thuận nhắm",
    "AGREE_CLOSED_DEEP": "Nhắm sâu — đồng thuận",
    "AGREE_CLOSED_BORDERLINE": "Cận ngưỡng — đồng thuận nhắm",
    "EAR_OPEN_SVM_UNKNOWN": "EAR mở (SVM chưa rõ)",
    "DISAGREE_EAR_OPEN_SVM_CLOSED": "Bất đồng: giữ EAR mở",
    "DEEP_EAR_OVERRIDES_SVM_OPEN": "EAR nhắm sâu (giữ an toàn)",
    "DEEP_EAR_CLOSED_SVM_UNKNOWN": "EAR nhắm sâu (SVM chưa rõ)",
    "BORDERLINE_EAR_MODERATED_SVM_OPEN": "Cận ngưỡng: SVM xác nhận mở",
    "BORDERLINE_EAR_MODERATED_SVM_OPEN_STABLE": "Cận ngưỡng: SVM mở ổn định",
    "BORDERLINE_EAR_SVM_OPEN_PENDING": "Cận ngưỡng: chờ SVM ổn định",
    "BORDERLINE_EAR_WEAK_SVM_OPEN": "Bất đồng yếu -> Không xác định",
    "BORDERLINE_EAR_SVM_UNKNOWN": "Cận ngưỡng & SVM chưa rõ",
    "DISAGREE_EAR_CLOSED_SVM_OPEN": "Bất đồng EAR/SVM -> Chưa rõ",
    "EAR_CLOSED_SVM_UNKNOWN": "EAR nhắm & SVM chưa rõ",
    "EAR_UNKNOWN": "EAR không xác định",
}

# Reusable UI field labels (Section 7.1)
UI_LABELS_VI: dict[str, str] = {
    "app_title": APP_TITLE_VI,
    "mode": "Chế độ nhận diện",
    "tracking": "Theo dõi",
    "eye_state": "Trạng thái mắt",
    "blinks": "Số lần chớp mắt",
    "episodes": "Số sự kiện nhắm mắt",
    "closed_obs": "Thời gian nhắm mắt",
    "evidence": "Bằng chứng tích lũy",
    "svm_agg": "Kết quả SVM",
    "svm_left": "SVM mắt trái",
    "svm_right": "SVM mắt phải",
    "hybrid_state": "Trạng thái Hybrid",
    "hybrid_reason": "Lý do",
    "roi_quality": "Chất lượng vùng mắt",
    "debug_eye_rois": "Vùng ảnh mắt",
    "recovering": "Đang phục hồi",
    "ear_left": "EAR trái",
    "ear_right": "EAR phải",
    "ear_avg": "EAR TB",
    "mar": "MAR",
    "margin": "Decision margin",
    "fps": "FPS",
    "shortcuts": "Phím tắt: [Q/ESC] Thoát | [C] Hiệu chuẩn | [F] Toàn màn hình | [V] Viền mắt | [R] Đặt lại",
    "cal_failed_banner": "Hiệu chuẩn không đáng tin cậy — dùng ngưỡng EAR mặc định ({thr:.3f}). Nhấn [C] để thử lại.",
    "cal_insufficient_banner": "Chưa đủ dữ liệu hiệu chuẩn — dùng ngưỡng EAR mặc định ({thr:.3f}). Nhấn [C] để thử lại.",
    "tracking_lost_banner": "[?] Mất dấu khuôn mặt — vui lòng nhìn vào camera",
    "black_frame_banner": "[!] Không có hình ảnh camera — kiểm tra nắp che hoặc kết nối",
    "recovering_banner": "[~] Đang phục hồi — mắt đã mở ({sec:.2f}s)",
}


def localize_tracking_status(status: str) -> str:
    return TRACKING_STATUS_VI.get(status, status)


def localize_eye_state(state: str) -> str:
    return EYE_STATE_VI.get(state, "Không xác định")


def localize_alert_level(level: int) -> str:
    return ALERT_LEVEL_VI.get(int(level), "Bình thường")


def localize_head_state(state: str) -> str:
    return HEAD_STATE_VI.get(state, state)


def localize_head_orientation(orientation: str) -> str:
    return HEAD_ORIENTATION_VI.get(orientation, "Không xác định")


def localize_calibration_phase(phase: str) -> str:
    return CALIBRATION_PHASE_VI.get(phase, phase)


def localize_calibration_status(status: str | None, calibrated: bool = False) -> str:
    if status == "UNRELIABLE":
        return CALIBRATION_STATUS_VI["UNRELIABLE"]
    if status == "INSUFFICIENT":
        return CALIBRATION_STATUS_VI["INSUFFICIENT"]
    if status == "FAILED":
        return CALIBRATION_STATUS_VI["FAILED"]
    if status == "OK" or calibrated:
        return CALIBRATION_STATUS_VI["OK"]
    return CALIBRATION_STATUS_VI["DEFAULT"]


def localize_roi_quality(quality_code: str) -> str:
    if not quality_code:
        return "Không xác định"
    if quality_code in ROI_QUALITY_VI:
        return ROI_QUALITY_VI[quality_code]
    parts = [ROI_QUALITY_VI.get(p, p) for p in quality_code.split("|")]
    return ", ".join(parts)


def localize_hybrid_reason(reason_code: str) -> str:
    if not reason_code:
        return ""
    return HYBRID_REASON_VI.get(reason_code, reason_code)


def localize_mode(active_mode: str, compare_mode: bool = False) -> str:
    base = active_mode.upper()
    if base == "HYBRID":
        return "HYBRID (EAR + SVM)"
    if compare_mode:
        other = "SVM" if base == "EAR" else "EAR"
        return f"{base} (So sánh +{other})"
    return base


def resolve_primary_status_vi(
    tracking_status: str,
    alert_level: int,
    drowsiness_state: str,
    eye_state: str = "OPEN",
    calibrating: bool = False,
) -> tuple[str, str]:
    """Return (status_badge_vi, severity_key) prioritizing tracking loss, calibration & UNKNOWN over 'Bình thường'.

    severity_key is one of:
    'L3' | 'L2' | 'L1' | 'RECOVERING' | 'CAMERA_BLACK' | 'TRACKING_LOST' | 'CALIBRATING' | 'EYE_UNKNOWN' | 'L0'.
    """
    if tracking_status == "CAMERA_BLACK_FRAME":
        return TRACKING_STATUS_VI["CAMERA_BLACK_FRAME"], "CAMERA_BLACK"
    if tracking_status != "TRACKING_OK":
        return TRACKING_STATUS_VI["TRACKING_LOST"], "TRACKING_LOST"
    if calibrating:
        return CALIBRATION_PHASE_VI["COLLECTING"], "CALIBRATING"
    if alert_level >= 3:
        return f"L3: {ALERT_LEVEL_VI[3]}", "L3"
    if alert_level == 2 or drowsiness_state == "DROWSINESS_WARNING":
        return f"L2: {ALERT_LEVEL_VI[2]}", "L2"
    if alert_level == 1 or drowsiness_state == "PROLONGED_EYE_CLOSURE":
        return f"L1: {ALERT_LEVEL_VI[1]}", "L1"
    if drowsiness_state == "RECOVERING":
        return DROWSINESS_STATE_VI["RECOVERING"], "RECOVERING"
    if eye_state == "UNKNOWN":
        return "Mắt: Không xác định", "EYE_UNKNOWN"
    return f"L0: {ALERT_LEVEL_VI[0]}", "L0"
