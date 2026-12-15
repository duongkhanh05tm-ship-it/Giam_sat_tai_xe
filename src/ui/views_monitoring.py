"""Screens 1 & 2: Live Monitoring (Basic/Technical) & Video Analysis views (DMS-UI-01)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.config import BaselineConfig
from src.localization import (
    localize_alert_level,
    localize_calibration_phase,
    localize_calibration_status,
    localize_eye_state,
    localize_head_orientation,
    localize_head_state,
    localize_hybrid_reason,
    localize_tracking_status,
)
from src.ui.icons import make_vector_icon
from src.ui.preferences import UIPreferences
from src.ui.theme import TOKENS
from src.ui.widgets import EyeROIPairWidget, MetricCard, StatusBadge, VideoCanvasWidget
from src.ui.worker import (
    DisplayFramePacket,
    LatestFrameSlot,
    MonitoringWorker,
    SessionFinishedSummary,
)


class _ControlBar(QFrame):
    """Wrap the two groups when their controls no longer fit on one line."""

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("card", True)
        self.groups = QHBoxLayout(self)
        self.groups.setContentsMargins(10, 8, 10, 8)
        self.groups.setSpacing(8)
        self.left = QHBoxLayout()
        self.right = QHBoxLayout()
        self.groups.addLayout(self.left)
        self.groups.addLayout(self.right)

    def resizeEvent(self, event) -> None:
        required = self.left.minimumSize().width() + self.right.minimumSize().width() + 28
        direction = QBoxLayout.Direction
        self.groups.setDirection(direction.TopToBottom if self.width() < required else direction.LeftToRight)
        super().resizeEvent(event)


def _stop_worker(worker: MonitoringWorker | None, wait_ms: int) -> bool:
    if worker is None:
        return True
    worker.request_stop()
    return not worker.isRunning() or worker.wait(wait_ms)


def _fmt_duration(sec: float) -> str:
    s = max(0, int(sec))
    mm, ss = divmod(s, 60)
    hh, mm = divmod(mm, 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}" if hh > 0 else f"{mm:02d}:{ss:02d}"


def _format_alert_banners(pkt: DisplayFramePacket) -> tuple[str, str, str, str, str, str]:
    """Compute non-obtrusive top guidance & bottom alert strip strictly from canonical states.

    Returns (top_text, top_color, bottom_text, bottom_bg, bottom_fg, border_color).
    """
    snap = pkt.snapshot
    hsnap = pkt.head_snapshot
    arb = pkt.arbitrated_alert
    top_text = ""
    top_color = TOKENS.accent

    # Top guidance pill: calibration progress or honest UNRELIABLE/INSUFFICIENT notice
    if pkt.calibration_info is not None and pkt.calibration_info.phase != "DONE":
        ci = pkt.calibration_info
        phase_vi = localize_calibration_phase(ci.phase)
        if ci.phase == "OPEN_EYES_PROMPT":
            top_text = f"{phase_vi} — nhìn thẳng vào camera ({ci.elapsed_sec:.1f}/{ci.max_duration_sec:.0f}s)"
            top_color = "#B45309"
        else:
            pct = int(ci.progress * 100)
            top_text = f"{phase_vi} (nhìn thẳng, mở mắt tự nhiên): {pct}% ({ci.sample_count}/{ci.min_samples} mẫu)"
            top_color = "#1D4ED8"
    elif pkt.calibration_profile is not None and not pkt.calibration_profile.calibrated:
        if pkt.calibration_profile.unreliable:
            top_text = (
                f"Hiệu chuẩn không đáng tin cậy ({pkt.calibration_profile.failure_reason}) — "
                f"dùng ngưỡng mặc định {snap.ear_threshold:.3f}. Nhấn 'Hiệu chuẩn lại'."
            )
        else:
            top_text = (
                f"Chưa đủ dữ liệu hiệu chuẩn — dùng ngưỡng mặc định {snap.ear_threshold:.3f}. "
                f"Nhấn 'Hiệu chuẩn lại'."
            )
        top_color = "#B45309"

    # Bottom alert strip: preserve Eye L3 > L2 > L1 > Head Distraction & never show UNKNOWN as safe
    bottom_text = ""
    bottom_bg = ""
    bottom_fg = "#FFFFFF"
    border = TOKENS.border

    if snap.tracking_status == "CAMERA_BLACK_FRAME":
        bottom_text = "[!] Không có hình ảnh camera — kiểm tra kết nối hoặc nắp che camera"
        bottom_bg = TOKENS.warn_l1
        bottom_fg = TOKENS.text_dark
        border = TOKENS.warn_l1
    elif snap.tracking_status != "TRACKING_OK":
        bottom_text = "[?] Không theo dõi được khuôn mặt — vui lòng điều chỉnh vị trí trước camera"
        bottom_bg = "#334155"
        bottom_fg = "#FDE68A"
        border = TOKENS.warn_l1
    elif arb.eye_alert_level >= 3:
        extra = " | Kèm nguy cơ mất tập trung hướng đầu" if arb.head_alert_active else ""
        bottom_text = f"[!!!] CẤP 3 — NGUY CƠ NGỦ GẬT CAO: Nhắm mắt kéo dài ({snap.observed_closed_sec:.1f}s){extra}"
        bottom_bg = TOKENS.danger_banner
        bottom_fg = "#FFFFFF"
        border = TOKENS.danger_l3
    elif arb.eye_alert_level == 2:
        extra = " | Kèm nguy cơ mất tập trung hướng đầu" if arb.head_alert_active else ""
        bottom_text = f"[!!] CẤP 2 — NGUY CƠ NGỦ GẬT: Nhắm mắt kéo dài ({snap.observed_closed_sec:.1f}s){extra}"
        bottom_bg = TOKENS.warn_l2
        bottom_fg = TOKENS.text_dark
        border = TOKENS.warn_l2
    elif arb.eye_alert_level == 1:
        extra = " | Kèm nguy cơ mất tập trung hướng đầu" if arb.head_alert_active else ""
        bottom_text = f"[!] CẤP 1 — NHẮC NHỞ: Nhắm mắt kéo dài ({snap.observed_closed_sec:.1f}s){extra}"
        bottom_bg = TOKENS.warn_l1
        bottom_fg = TOKENS.text_dark
        border = TOKENS.warn_l1
    elif arb.head_alert_active:
        ori = localize_head_orientation(hsnap.head_orientation)
        bottom_text = f"[!] NGUY CƠ MẤT TẬP TRUNG HƯỚNG ĐẦU: {ori} kéo dài ({hsnap.head_deviation_sec:.1f}s)"
        bottom_bg = TOKENS.warn_l1
        bottom_fg = TOKENS.text_dark
        border = TOKENS.warn_l1
    elif snap.drowsiness_state == "RECOVERING":
        bottom_text = f"[~] Đang phục hồi trạng thái mắt mở ({snap.stable_open_sec:.2f}s)"
        bottom_bg = TOKENS.ok_bg
        bottom_fg = "#6EE7B7"
        border = TOKENS.ok
    elif snap.eye_state == "UNKNOWN":
        bottom_text = "[?] Trạng thái mắt chưa xác định (UNKNOWN) — tiếp tục quan sát"
        bottom_bg = "#334155"
        bottom_fg = "#FDE68A"
        border = TOKENS.warn_l1
    else:
        border = TOKENS.ok if pkt.calibration_info is None else TOKENS.accent

    return top_text, top_color, bottom_text, bottom_bg, bottom_fg, border


class LiveMonitoringView(QWidget):
    """Screen 1: Live Monitoring with Basic & Technical modes (Hybrid H3a + C1 + Head Pose)."""

    session_status_changed = Signal(str, str)  # (code, label)
    fullscreen_requested = Signal()
    session_completed = Signal(object)         # SessionFinishedSummary

    def __init__(
        self,
        base_config: BaselineConfig,
        prefs: UIPreferences,
        before_start_hook: Callable[[], bool] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._base_config = base_config
        self._prefs = prefs
        self._before_start_hook = before_start_hook
        self._worker: MonitoringWorker | None = None
        self._frame_slot = LatestFrameSlot()
        self._display_frames_rendered = 0
        self._build_ui()
        self.apply_preferences(prefs)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # === Top Control Bar ===
        ctrl_card = _ControlBar()
        ctrl_lay = ctrl_card.left

        cam_lbl = QLabel("Nguồn camera:")
        cam_lbl.setProperty("transparent", True)
        self.cam_combo = QComboBox()
        self.cam_combo.addItem("Camera 0", 0)
        for index in range(1, 17):
            self.cam_combo.addItem(f"Camera {index}", index)
        self.cam_combo.setMinimumWidth(140)

        self.start_btn = QPushButton("Bắt đầu giám sát")
        self.start_btn.setProperty("variant", "primary")
        self.start_btn.clicked.connect(self.toggle_monitoring)

        self.recal_btn = QPushButton("Hiệu chuẩn lại")
        self.recal_btn.setIcon(make_vector_icon("refresh"))
        self.recal_btn.setEnabled(False)
        self.recal_btn.clicked.connect(self.request_recalibration)

        self.audio_chk = QCheckBox("Âm thanh")
        self.audio_chk.toggled.connect(self._on_audio_toggled)

        self.overlay_chk = QCheckBox("Overlay")
        self.overlay_chk.toggled.connect(self._on_overlay_toggled)

        self.head_warn_chk = QCheckBox("Hướng đầu (R05)")
        self.head_warn_chk.setToolTip("Tính năng thử nghiệm (P2): bật cảnh báo khi lệch hướng đầu kéo dài >= 2.0s")
        self.head_warn_chk.toggled.connect(self._on_head_warn_toggled)

        self.tech_chk = QCheckBox("Chế độ kỹ thuật")
        self.tech_chk.toggled.connect(self.set_technical_mode)

        self.fs_btn = QPushButton("Toàn màn hình")
        self.fs_btn.setIcon(make_vector_icon("expand"))
        self.fs_btn.clicked.connect(self.fullscreen_requested.emit)

        ctrl_lay.addWidget(cam_lbl)
        ctrl_lay.addWidget(self.cam_combo)
        ctrl_lay.addWidget(self.start_btn)
        ctrl_lay.addWidget(self.recal_btn)
        ctrl_lay = ctrl_card.right
        ctrl_lay.addWidget(self.audio_chk)
        ctrl_lay.addWidget(self.overlay_chk)
        ctrl_lay.addWidget(self.head_warn_chk)
        ctrl_lay.addWidget(self.tech_chk)
        ctrl_lay.addStretch(1)
        ctrl_lay.addWidget(self.fs_btn)
        root.addWidget(ctrl_card)

        # === Main Split: Primary Camera Preview (>= 68%) + Right Telemetry Panel ===
        body = QHBoxLayout()
        body.setSpacing(12)

        self.canvas = VideoCanvasWidget("Chưa bắt đầu giám sát trực tiếp")
        body.addWidget(self.canvas, stretch=7)

        # Scrollable right side panel so 1366x768 never clips horizontally or vertically
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(345)
        scroll.setMaximumWidth(395)
        side_host = QWidget()
        side_lay = QVBoxLayout(side_host)
        side_lay.setContentsMargins(2, 0, 6, 4)
        side_lay.setSpacing(8)

        # --- Basic Status Panel ---
        basic_card = QFrame()
        basic_card.setProperty("card", True)
        b_lay = QVBoxLayout(basic_card)
        b_lay.setContentsMargins(10, 10, 10, 10)
        b_lay.setSpacing(8)

        b_title = QLabel("Trạng thái giám sát (Hybrid H3a + C1)")
        b_title.setProperty("heading", True)
        b_lay.addWidget(b_title)

        # Simultaneous Dual Risk Badges (Eye Risk & Head Risk always visible together!)
        self.eye_alert_badge = StatusBadge("Cảnh báo mắt: Chưa hoạt động", "muted")
        self.head_alert_badge = StatusBadge("Hướng đầu: Cảnh báo đang tắt", "muted")
        b_lay.addWidget(self.eye_alert_badge)
        b_lay.addWidget(self.head_alert_badge)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.card_eye_state = MetricCard("Trạng thái mắt", "—")
        self.card_head_ori = MetricCard("Hướng đầu", "—")
        self.card_duration = MetricCard("Thời lượng phiên", "00:00")
        self.card_fps = MetricCard("FPS suy luận", "0.0")
        self.card_blinks = MetricCard("Số lần chớp mắt", "0")
        self.card_episodes = MetricCard("Sự kiện cảnh báo", "0")
        grid.addWidget(self.card_eye_state, 0, 0)
        grid.addWidget(self.card_head_ori, 0, 1)
        grid.addWidget(self.card_duration, 1, 0)
        grid.addWidget(self.card_fps, 1, 1)
        grid.addWidget(self.card_blinks, 2, 0)
        grid.addWidget(self.card_episodes, 2, 1)
        b_lay.addLayout(grid)
        side_lay.addWidget(basic_card)

        # --- Technical Diagnostics Panel (hidden in Basic Mode; ZERO second pipeline!) ---
        self.tech_card = QFrame()
        self.tech_card.setProperty("card", True)
        t_lay = QVBoxLayout(self.tech_card)
        t_lay.setContentsMargins(10, 10, 10, 10)
        t_lay.setSpacing(6)

        t_title = QLabel("Chẩn đoán kỹ thuật (Real-Time)")
        t_title.setProperty("heading", True)
        t_lay.addWidget(t_title)

        self.roi_widget = EyeROIPairWidget()
        t_lay.addWidget(self.roi_widget)

        self.tech_labels: dict[str, QLabel] = {}
        tech_fields = [
            ("ear_vals", "EAR (Trái / Phải / TB)"),
            ("ear_thr", "Ngưỡng EAR (Đóng / Mở)"),
            ("models", "Trạng thái (EAR / SVM / Hybrid)"),
            ("svm_margin", "SVM decision margin (không phải xác suất)"),
            ("hybrid_rsn", "Lý do Hybrid"),
            ("eye_timers", "Nhắm mắt (Quan sát / Bằng chứng)"),
            ("ypr", "Hướng đầu Y / P / R (°)"),
            ("head_dev", "Lệch hướng đầu & Hiệu chuẩn đầu"),
            ("cal_stat", "Hiệu chuẩn mắt (C1)"),
            ("trk_arb", "Theo dõi & Nguồn cảnh báo ưu tiên"),
            ("perf", "Độ trễ / FPS / Bỏ khung hiển thị"),
        ]
        for key, caption in tech_fields:
            row_w = QFrame()
            row_w.setProperty("subcard", True)
            rl = QVBoxLayout(row_w)
            rl.setContentsMargins(8, 5, 8, 5)
            rl.setSpacing(1)
            c_lbl = QLabel(caption)
            c_lbl.setProperty("sectionTitle", True)
            v_lbl = QLabel("—")
            v_lbl.setProperty("mono", True)
            v_lbl.setWordWrap(True)
            v_lbl.setStyleSheet(f"font-size: 11px; color: {TOKENS.text_primary}; background: transparent;")
            rl.addWidget(c_lbl)
            rl.addWidget(v_lbl)
            t_lay.addWidget(row_w)
            self.tech_labels[key] = v_lbl

        side_lay.addWidget(self.tech_card)
        side_lay.addStretch(1)
        scroll.setWidget(side_host)
        self.side_scroll = scroll
        body.addWidget(scroll, stretch=3)
        root.addLayout(body, stretch=1)

    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def apply_preferences(self, prefs: UIPreferences) -> None:
        self._prefs = prefs
        idx = self.cam_combo.findData(prefs.default_camera_index)
        if idx >= 0:
            self.cam_combo.setCurrentIndex(idx)
        self.audio_chk.setChecked(prefs.enable_audio)
        self.overlay_chk.setChecked(prefs.show_overlay)
        self.head_warn_chk.setChecked(prefs.enable_head_distraction_warning)
        self.tech_chk.setChecked(prefs.technical_mode)
        self.tech_card.setVisible(prefs.technical_mode)

    def set_technical_mode(self, enabled: bool) -> None:
        flag = bool(enabled)
        self.tech_card.setVisible(flag)
        if self.tech_chk.isChecked() != flag:
            self.tech_chk.setChecked(flag)
        if self._worker is not None:
            self._worker.set_technical_mode(flag)

    def _on_audio_toggled(self, enabled: bool) -> None:
        if self._worker is not None:
            self._worker.set_audio_enabled(enabled)

    def _on_overlay_toggled(self, enabled: bool) -> None:
        if self._worker is not None:
            self._worker.set_overlay_enabled(enabled)

    def _on_head_warn_toggled(self, enabled: bool) -> None:
        if self._worker is not None:
            self._worker.set_head_pose_warning_enabled(enabled)

    def toggle_monitoring(self) -> None:
        if self.is_running:
            self.stop_monitoring(wait_ms=0)
        else:
            self.start_monitoring()

    def start_monitoring(self, source_override: str | int | None = None, max_frames: int | None = None) -> None:
        if self.is_running:
            return
        if self._before_start_hook is not None and not self._before_start_hook():
            return

        src = self.cam_combo.currentData() if source_override is None else source_override
        cfg = self._prefs.apply_to_runtime_config(self._base_config)
        cfg.enable_audio = self.audio_chk.isChecked()
        cfg.enable_head_pose_warning = self.head_warn_chk.isChecked()

        self._frame_slot = LatestFrameSlot()
        self._display_frames_rendered = 0
        self.canvas.set_banners()
        self.canvas.set_placeholder("Đang mở nguồn camera…", "Đang khởi tạo MediaPipe & mô hình SVM đóng băng…", TOKENS.accent)
        self.start_btn.setText("Dừng giám sát")
        self.start_btn.setProperty("variant", "danger")
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        self.cam_combo.setEnabled(False)
        self.recal_btn.setEnabled(True)

        worker = MonitoringWorker(
            source=src,
            config=cfg,
            mode="hybrid",
            compare_mode=True,
            run_calibration=True,
            enable_log=self._prefs.enable_logging,
            show_overlay=self.overlay_chk.isChecked(),
            technical_mode=self.tech_chk.isChecked(),
            pace_realtime=False,
            max_frames=max_frames,
            frame_slot=self._frame_slot,
            parent=self,
        )
        worker.frame_available.connect(self._on_frame_available)
        worker.status_changed.connect(self._on_status_changed)
        worker.error_occurred.connect(self._on_error)
        worker.session_finished.connect(self._on_finished)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()

    def stop_monitoring(self, wait_ms: int = 5000) -> bool:
        return _stop_worker(self._worker, wait_ms)

    def request_recalibration(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_recalibration()

    def _on_status_changed(self, code: str, msg: str) -> None:
        if self.sender() is self._worker:
            self.session_status_changed.emit(code, msg)

    def _on_error(self, message: str) -> None:
        if self.sender() is not self._worker:
            return
        self.canvas.set_placeholder("Lỗi mở camera / nguồn dữ liệu", message, TOKENS.danger_l3)
        self.eye_alert_badge.set_badge("Lỗi nguồn camera", "l3")
        self.session_status_changed.emit("ERROR", f"Lỗi nguồn: {message}")

    def _on_frame_available(self) -> None:
        if self.sender() is not self._worker:
            return
        pkt = self._frame_slot.pop()
        if pkt is None:
            return
        self._display_frames_rendered += 1
        self.render_packet(pkt)

    def render_packet(self, pkt: DisplayFramePacket) -> None:
        """Render one DisplayFramePacket cleanly on the Qt main thread."""
        snap = pkt.snapshot
        hsnap = pkt.head_snapshot
        arb = pkt.arbitrated_alert

        self.canvas.set_frame(pkt.frame_qimage)
        top_t, top_c, bot_t, bot_bg, bot_fg, border = _format_alert_banners(pkt)
        self.canvas.set_banners(
            top_text=top_t,
            top_color=top_c,
            bottom_text=bot_t,
            bottom_bg=bot_bg,
            bottom_fg=bot_fg,
            border_color=border,
        )

        # Simultaneous Dual Alert Badges
        if snap.tracking_status != "TRACKING_OK":
            self.eye_alert_badge.set_badge(f"Mắt: {localize_tracking_status(snap.tracking_status)}", "amber")
        elif pkt.calibration_info is not None and pkt.calibration_info.phase != "DONE":
            self.eye_alert_badge.set_badge("Mắt: Đang hiệu chuẩn", "accent")
        elif arb.eye_alert_level >= 3:
            self.eye_alert_badge.set_badge("Cảnh báo mắt: CẤP 3 — Khẩn cấp", "l3")
        elif arb.eye_alert_level == 2:
            self.eye_alert_badge.set_badge("Cảnh báo mắt: CẤP 2 — Nguy hiểm", "l2")
        elif arb.eye_alert_level == 1:
            self.eye_alert_badge.set_badge("Cảnh báo mắt: CẤP 1 — Nhắc nhở", "l1")
        elif snap.eye_state == "UNKNOWN":
            self.eye_alert_badge.set_badge("Mắt: Không xác định (UNKNOWN)", "amber")
        else:
            self.eye_alert_badge.set_badge("Cảnh báo mắt: Bình thường", "ok")

        if hsnap.head_state == "EXPERIMENTAL_DISABLED":
            self.head_alert_badge.set_badge("Cảnh báo hướng đầu: Đang tắt (R05)", "muted")
        elif hsnap.head_state == "CALIBRATING":
            self.head_alert_badge.set_badge("Hướng đầu: Đang hiệu chuẩn", "accent")
        elif hsnap.head_state == "UNKNOWN":
            self.head_alert_badge.set_badge("Hướng đầu: Không xác định", "amber")
        elif hsnap.distraction_active:
            self.head_alert_badge.set_badge(
                f"Nguy cơ mất tập trung: {localize_head_orientation(hsnap.head_orientation)}",
                "l1",
            )
        else:
            self.head_alert_badge.set_badge("Hướng đầu: Bình thường", "ok")

        # Basic Cards
        eye_col = TOKENS.ok if snap.eye_state == "OPEN" else (TOKENS.danger_l3 if snap.eye_state == "CLOSED" else TOKENS.warn_l1)
        self.card_eye_state.set_value(localize_eye_state(snap.eye_state), eye_col)
        h_col = TOKENS.ok if hsnap.head_orientation == "FORWARD" else (TOKENS.warn_l1 if hsnap.head_orientation != "UNKNOWN" else TOKENS.text_muted)
        self.card_head_ori.set_value(localize_head_orientation(hsnap.head_orientation), h_col)
        self.card_duration.set_value(_fmt_duration(pkt.elapsed_session_sec))
        self.card_fps.set_value(f"{pkt.inference_fps:4.1f}")
        self.card_blinks.set_value(str(snap.blink_count))
        self.card_episodes.set_value(f"{snap.episode_count} mắt / {hsnap.distraction_episode_count} đầu")

        # Technical Diagnostics (only update text when panel is visible for zero wasted UI work)
        if self.tech_card.isVisible():
            l_txt = f"Trái: {snap.svm_left_label or '?'} ({snap.svm_left_margin:+.2f})" if snap.svm_left_margin is not None else "Trái: N/A"
            r_txt = f"Phải: {snap.svm_right_label or '?'} ({snap.svm_right_margin:+.2f})" if snap.svm_right_margin is not None else "Phải: N/A"
            lc = TOKENS.ok if snap.svm_left_label == "OPEN" else (TOKENS.danger_l3 if snap.svm_left_label == "CLOSED" else TOKENS.warn_l1)
            rc = TOKENS.ok if snap.svm_right_label == "OPEN" else (TOKENS.danger_l3 if snap.svm_right_label == "CLOSED" else TOKENS.warn_l1)
            self.roi_widget.update_rois(pkt.left_roi_qimage, pkt.right_roi_qimage, l_txt, r_txt, lc, rc)

            el = f"{snap.ear_left:.3f}" if snap.ear_left is not None else "N/A"
            er = f"{snap.ear_right:.3f}" if snap.ear_right is not None else "N/A"
            ea = f"{snap.ear_avg:.3f}" if snap.ear_avg is not None else "N/A"
            self.tech_labels["ear_vals"].setText(f"{el} / {er} / {ea}")
            open_thr = snap.ear_open_threshold if snap.ear_open_threshold > 0 else snap.ear_threshold
            self.tech_labels["ear_thr"].setText(f"Đóng {snap.ear_threshold:.3f} | Mở {open_thr:.3f}")
            self.tech_labels["models"].setText(f"EAR={snap.ear_eye_state} | SVM={snap.svm_agg_label or 'N/A'} | HYB={snap.eye_state}")
            ml = f"{snap.svm_left_margin:+.2f}" if snap.svm_left_margin is not None else "N/A"
            mr = f"{snap.svm_right_margin:+.2f}" if snap.svm_right_margin is not None else "N/A"
            ma = f"{snap.svm_agg_margin:+.2f}" if snap.svm_agg_margin is not None else "N/A"
            self.tech_labels["svm_margin"].setText(f"L={ml} | R={mr} | Agg={ma}")
            self.tech_labels["hybrid_rsn"].setText(localize_hybrid_reason(snap.hybrid_reason) if snap.hybrid_reason else "—")
            self.tech_labels["eye_timers"].setText(f"Quan sát {snap.observed_closed_sec:.2f}s | Bằng chứng {snap.closure_evidence_sec:.2f}s")
            if hsnap.rel_yaw_deg is not None and hsnap.rel_pitch_deg is not None and hsnap.rel_roll_deg is not None:
                self.tech_labels["ypr"].setText(f"Y={hsnap.rel_yaw_deg:+.1f}° | P={hsnap.rel_pitch_deg:+.1f}° | R={hsnap.rel_roll_deg:+.1f}°")
            else:
                self.tech_labels["ypr"].setText("N/A")
            self.tech_labels["head_dev"].setText(f"Lệch {hsnap.head_deviation_sec:.2f}s | HC đầu: {hsnap.calibration_status}")
            cal_p = pkt.calibration_profile
            cal_st = (
                ("OK" if cal_p.calibrated else ("UNRELIABLE" if cal_p.unreliable else "INSUFFICIENT"))
                if cal_p is not None
                else ("Đang hiệu chuẩn" if pkt.calibration_info is not None else "DEFAULT")
            )
            self.tech_labels["cal_stat"].setText(f"{localize_calibration_status(cal_st, bool(cal_p and cal_p.calibrated))} ({cal_st})")
            self.tech_labels["trk_arb"].setText(f"{snap.tracking_status} | Ưu tiên: {arb.active_source} ({arb.reason_code})")
            self.tech_labels["perf"].setText(f"{pkt.inference_ms:.1f} ms | {pkt.inference_fps:.1f} FPS | Bỏ hiển thị: {pkt.display_frames_dropped}")

    def _on_finished(self, summary: SessionFinishedSummary) -> None:
        if self.sender() is not self._worker:
            return
        self._worker = None
        self.start_btn.setText("Bắt đầu giám sát")
        self.start_btn.setProperty("variant", "primary")
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        self.cam_combo.setEnabled(True)
        self.recal_btn.setEnabled(False)
        self.roi_widget.update_rois(None, None, "Trái: —", "Phải: —")
        for label in self.tech_labels.values():
            label.setText("—")
        for card in (self.card_eye_state, self.card_head_ori, self.card_fps):
            card.set_value("—")
        self.eye_alert_badge.set_badge("Mắt: Chưa hoạt động", "muted")
        self.head_alert_badge.set_badge("Hướng đầu: Chưa hoạt động", "muted")
        self.canvas.set_banners()
        if summary.ended_reason == "ERROR":
            self.canvas.set_placeholder("Lỗi nguồn camera/video", summary.error_message, TOKENS.danger_l3)
            self.session_status_changed.emit("ERROR", "Lỗi nguồn camera")
        elif summary.ended_reason == "EOF":
            self.canvas.set_placeholder(
                "Đã kết thúc luồng video",
                f"Đã xử lý {summary.frames_processed} khung hình ({summary.duration_sec:.1f}s).",
                TOKENS.ok,
            )
            self.session_status_changed.emit("IDLE", "Chưa bắt đầu")
        else:
            self.canvas.set_placeholder(
                "Đã dừng giám sát",
                f"Phiên vừa kết thúc: {summary.frames_processed} khung hình, {summary.blink_count} chớp mắt, {summary.eye_episode_count} sự kiện mắt.",
                TOKENS.border,
            )
            self.session_status_changed.emit("IDLE", "Chưa bắt đầu")
        self.session_completed.emit(summary)


class VideoAnalysisView(QWidget):
    """Screen 2: Local video analysis using exact video timestamps (zero skipped inference frames)."""

    session_status_changed = Signal(str, str)
    session_completed = Signal(object)

    def __init__(
        self,
        base_config: BaselineConfig,
        prefs: UIPreferences,
        before_start_hook: Callable[[], bool] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._base_config = base_config
        self._prefs = prefs
        self._before_start_hook = before_start_hook
        self._selected_path: Path | None = None
        self._worker: MonitoringWorker | None = None
        self._paused: bool = False
        self._frame_slot = LatestFrameSlot()
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # File & Controls bar
        top_card = _ControlBar()
        top_lay = top_card.left

        self.choose_btn = QPushButton("Chọn tệp video…")
        self.choose_btn.setIcon(make_vector_icon("video"))
        self.choose_btn.clicked.connect(self.choose_video_file)

        self.file_lbl = QLabel("Chưa chọn video")
        self.file_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.file_lbl.setMinimumWidth(90)
        self.file_lbl.setProperty("transparent", True)
        self.file_lbl.setStyleSheet(f"color: {TOKENS.text_secondary}; background: transparent;")

        self.start_btn = QPushButton("Bắt đầu phân tích")
        self.start_btn.setProperty("variant", "primary")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(lambda: self.start_analysis())

        self.pause_btn = QPushButton("Tạm dừng")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self.toggle_pause)

        self.stop_btn = QPushButton("Dừng")
        self.stop_btn.setProperty("variant", "danger")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(lambda: self.stop_analysis(wait_ms=0))

        self.pace_audio_chk = QCheckBox("Tốc độ thực + Âm thanh")
        self.pace_audio_chk.setChecked(False)
        self.pace_audio_chk.setToolTip("Mặc định tắt âm thanh khi phân tích nhanh hơn thời gian thực")

        self.head_warn_chk = QCheckBox("Hướng đầu (R05)")
        self.head_warn_chk.setChecked(self._prefs.enable_head_distraction_warning)
        self.head_warn_chk.toggled.connect(self._on_head_warn_toggled)

        top_lay.addWidget(self.choose_btn)
        top_lay.addWidget(self.file_lbl, stretch=1)
        top_card.groups.setStretch(0, 1)
        top_lay = top_card.right
        top_lay.addWidget(self.pace_audio_chk)
        top_lay.addWidget(self.head_warn_chk)
        top_lay.addWidget(self.start_btn)
        top_lay.addWidget(self.pause_btn)
        top_lay.addWidget(self.stop_btn)
        root.addWidget(top_card)

        # Progress bar
        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_lbl = QLabel("0 / 0 khung hình (00:00)")
        self.progress_lbl.setProperty("mono", True)
        self.progress_lbl.setStyleSheet(f"color: {TOKENS.text_secondary}; font-size: 12px;")
        prog_row.addWidget(self.progress_bar, stretch=1)
        prog_row.addWidget(self.progress_lbl)
        root.addLayout(prog_row)

        # Body: Preview + Summary Panel
        body = QHBoxLayout()
        body.setSpacing(12)
        self.canvas = VideoCanvasWidget("Chọn video cục bộ để phân tích")
        body.addWidget(self.canvas, stretch=7)

        side = QFrame()
        side.setProperty("card", True)
        side.setMinimumWidth(290)
        side.setMaximumWidth(350)
        s_lay = QVBoxLayout(side)
        s_lay.setContentsMargins(12, 12, 12, 12)
        s_lay.setSpacing(8)

        s_hdr = QLabel("Tóm tắt phân tích video")
        s_hdr.setProperty("heading", True)
        s_lay.addWidget(s_hdr)

        self.state_badge = StatusBadge("Chưa bắt đầu", "muted")
        s_lay.addWidget(self.state_badge)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.m_eye = MetricCard("Trạng thái mắt", "—")
        self.m_head = MetricCard("Hướng đầu", "—")
        self.m_blinks = MetricCard("Chớp mắt", "0")
        self.m_eye_ep = MetricCard("Sự kiện mắt", "0")
        self.m_head_ep = MetricCard("Sự kiện đầu", "0")
        self.m_fps = MetricCard("Tốc độ xử lý", "0.0 FPS")
        grid.addWidget(self.m_eye, 0, 0)
        grid.addWidget(self.m_head, 0, 1)
        grid.addWidget(self.m_blinks, 1, 0)
        grid.addWidget(self.m_eye_ep, 1, 1)
        grid.addWidget(self.m_head_ep, 2, 0)
        grid.addWidget(self.m_fps, 2, 1)
        s_lay.addLayout(grid)

        self.summary_lbl = QLabel(
            "Sử dụng trực tiếp timestamp của tệp video (không bỏ khung suy luận). "
            "Không tự lưu ảnh khuôn mặt hoặc ROI."
        )
        self.summary_lbl.setWordWrap(True)
        self.summary_lbl.setStyleSheet(f"color: {TOKENS.text_muted}; font-size: 12px; background: transparent;")
        s_lay.addWidget(self.summary_lbl)
        s_lay.addStretch(1)

        body.addWidget(side, stretch=3)
        root.addLayout(body, stretch=1)

    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def apply_preferences(self, prefs: UIPreferences) -> None:
        self._prefs = prefs
        self.head_warn_chk.setChecked(prefs.enable_head_distraction_warning)

    def _on_head_warn_toggled(self, enabled: bool) -> None:
        if self._worker is not None:
            self._worker.set_head_pose_warning_enabled(enabled)

    def _reset_results(self) -> None:
        self.canvas.set_banners()
        self.progress_bar.setValue(0)
        self.progress_lbl.setText("0 / 0 khung hình (00:00)")
        self.m_eye.set_value("—")
        self.m_head.set_value("—")
        self.m_fps.set_value("—")
        for card in (self.m_blinks, self.m_eye_ep, self.m_head_ep):
            card.set_value("0")
        self.summary_lbl.setText("Dùng timestamp của video. Không tự lưu ảnh khuôn mặt hoặc ROI.")

    def set_video_path(self, path: str | Path) -> None:
        if self.is_running:
            return
        p = Path(path)
        self._reset_results()
        self._selected_path = p
        self.file_lbl.setText(p.name)
        self.file_lbl.setToolTip(str(p))
        self.start_btn.setEnabled(p.is_file())
        if p.is_file():
            self.canvas.set_placeholder(f"Sẵn sàng phân tích: {p.name}", str(p), TOKENS.accent)
            self.state_badge.set_badge("Sẵn sàng", "accent")
        else:
            self.canvas.set_placeholder("Không tìm thấy tệp video", str(p), TOKENS.danger_l3)
            self.state_badge.set_badge("Tệp không tồn tại", "l3")

    def choose_video_file(self) -> None:
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn video cần phân tích",
            "",
            "Video (*.mp4 *.avi *.mkv *.mov *.wmv);;Tất cả tệp (*.*)",
        )
        if fname:
            self.set_video_path(fname)

    def start_analysis(self, max_frames: int | None = None) -> None:
        if self._selected_path is None or not self._selected_path.is_file() or self.is_running:
            return
        if self._before_start_hook is not None and not self._before_start_hook():
            return

        cfg = self._prefs.apply_to_runtime_config(self._base_config)
        pace = self.pace_audio_chk.isChecked()
        cfg.enable_audio = bool(pace and self._prefs.enable_audio)
        cfg.enable_head_pose_warning = self.head_warn_chk.isChecked()

        self._paused = False
        self._frame_slot = LatestFrameSlot()
        self._reset_results()
        self.canvas.set_placeholder("Đang mở video…", self._selected_path.name)
        self.pace_audio_chk.setEnabled(False)
        self.choose_btn.setEnabled(False)
        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.pause_btn.setText("Tạm dừng")
        self.stop_btn.setEnabled(True)
        self.state_badge.set_badge("Đang xử lý video…", "accent")

        worker = MonitoringWorker(
            source=str(self._selected_path),
            config=cfg,
            mode="hybrid",
            compare_mode=True,
            run_calibration=True,
            enable_log=self._prefs.enable_logging,
            show_overlay=self._prefs.show_overlay,
            technical_mode=False,
            pace_realtime=pace,
            max_frames=max_frames,
            frame_slot=self._frame_slot,
            parent=self,
        )
        worker.frame_available.connect(self._on_frame_available)
        worker.status_changed.connect(self._on_status_changed)
        worker.error_occurred.connect(self._on_error)
        worker.session_finished.connect(self._on_finished)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()

    def _on_status_changed(self, code: str, message: str) -> None:
        if self.sender() is self._worker:
            self.session_status_changed.emit(code, message)

    def toggle_pause(self) -> None:
        if self._worker is None or not self._worker.isRunning():
            return
        self._paused = not self._paused
        self._worker.set_paused(self._paused)
        self.pause_btn.setText("Tiếp tục" if self._paused else "Tạm dừng")
        self.state_badge.set_badge("Đã tạm dừng" if self._paused else "Đang xử lý video…", "amber" if self._paused else "accent")

    def stop_analysis(self, wait_ms: int = 5000) -> bool:
        return _stop_worker(self._worker, wait_ms)

    def _on_frame_available(self) -> None:
        if self.sender() is not self._worker:
            return
        pkt = self._frame_slot.pop()
        if pkt is None:
            return
        self.render_packet(pkt)

    def render_packet(self, pkt: DisplayFramePacket) -> None:
        self.canvas.set_frame(pkt.frame_qimage)
        top_t, top_c, bot_t, bot_bg, bot_fg, border = _format_alert_banners(pkt)
        self.canvas.set_banners(
            top_text=top_t,
            top_color=top_c,
            bottom_text=bot_t,
            bottom_bg=bot_bg,
            bottom_fg=bot_fg,
            border_color=border,
        )
        if pkt.total_video_frames > 0:
            pct = min(100, int(round(pkt.frame_index / float(pkt.total_video_frames) * 100)))
            self.progress_bar.setValue(pct)
            self.progress_lbl.setText(f"{pkt.frame_index} / {pkt.total_video_frames} khung ({_fmt_duration(pkt.elapsed_session_sec)})")
        else:
            self.progress_lbl.setText(f"{pkt.frame_index} khung ({_fmt_duration(pkt.elapsed_session_sec)})")

        self.m_eye.set_value(localize_eye_state(pkt.snapshot.eye_state))
        self.m_head.set_value(localize_head_orientation(pkt.head_snapshot.head_orientation))
        self.m_blinks.set_value(str(pkt.snapshot.blink_count))
        self.m_eye_ep.set_value(str(pkt.snapshot.episode_count))
        self.m_head_ep.set_value(str(pkt.head_snapshot.distraction_episode_count))
        self.m_fps.set_value(f"{pkt.inference_fps:4.1f} FPS")

    def _on_error(self, message: str) -> None:
        if self.sender() is not self._worker:
            return
        self.canvas.set_placeholder("Lỗi đọc hoặc xử lý video", message, TOKENS.danger_l3)
        self.state_badge.set_badge("Lỗi video", "l3")

    def _on_finished(self, summary: SessionFinishedSummary) -> None:
        if self.sender() is not self._worker:
            return
        self._worker = None
        self.pace_audio_chk.setEnabled(True)
        self.choose_btn.setEnabled(True)
        self.start_btn.setEnabled(self._selected_path is not None and self._selected_path.is_file())
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        if summary.ended_reason == "EOF":
            self.progress_bar.setValue(100)
            self.state_badge.set_badge("Hoàn tất phân tích", "ok")
        elif summary.ended_reason == "ERROR":
            self.state_badge.set_badge("Lỗi phân tích", "l3")
        else:
            self.state_badge.set_badge("Đã dừng", "muted")

        cal_str = (
            f"Thành công (ngưỡng {summary.calibration_thr:.3f})"
            if summary.calibration_ok
            else (f"Fallback mặc định ({summary.calibration_thr:.3f})" if summary.calibration_thr else "Không chạy")
        )
        self.summary_lbl.setText(
            f"Kết quả ({summary.ended_reason}):\n"
            f"• Khung hình: {summary.frames_processed} (có mặt: {summary.faces_detected})\n"
            f"• Thời lượng video: {summary.duration_sec:.1f}s | Tốc độ TB: {summary.avg_inference_fps:.1f} FPS\n"
            f"• Chớp mắt: {summary.blink_count} | Sự kiện mắt: {summary.eye_episode_count} | Sự kiện đầu: {summary.head_episode_count}\n"
            f"• Hiệu chuẩn C1: {cal_str}\n"
            f"• Log CSV: {Path(summary.log_path).name if summary.log_path else 'Tắt'}"
        )
        self.session_status_changed.emit("IDLE", "Chưa bắt đầu")
        self.session_completed.emit(summary)
