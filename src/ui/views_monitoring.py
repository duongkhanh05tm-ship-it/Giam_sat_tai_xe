"""Live and file views of the same bounded stream of inference packets."""
from __future__ import annotations

from pathlib import Path
from time import monotonic
from typing import Callable

from PySide6.QtCore import Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QButtonGroup, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QProgressBar,
    QVBoxLayout, QWidget,
)

from src.config import BaselineConfig
from src.localization import (
    localize_calibration_phase, localize_calibration_status, localize_eye_state,
    localize_head_orientation, localize_hybrid_reason, localize_tracking_status,
)
from src.ui.icons import make_vector_icon
from src.ui.preferences import UIPreferences
from src.ui.theme import TOKENS
from src.ui.widgets import (
    EyeROIPairWidget, FileNameLabel, MetricCard, Selector, StatusBadge, Switch, VideoCanvasWidget,
    button, divider, format_duration, icon_label, label, panel, set_text, vertical_scroll,
)
from src.ui.worker import (
    DisplayFramePacket, LatestFrameSlot, MonitoringWorker, SessionFinishedSummary,
)


def _format_alert_banners(pkt: DisplayFramePacket) -> tuple[str, str, str, str, str, str]:
    """Present arbitration as-is. A blink alone never changes the overlay colour."""
    snap, head, arb = pkt.snapshot, pkt.head_snapshot, pkt.arbitrated_alert
    info, profile = pkt.calibration_info, pkt.calibration_profile
    note = ""
    note_bg = TOKENS.accent_soft
    if info is not None and info.phase != "DONE":
        note = f"{localize_calibration_phase(info.phase)}  ·  {int(info.progress * 100)}%"
        if snap.tracking_status == "TRACKING_OK" and info.phase in ("COLLECTING", "EXTENDING"):
            note += "  ·  Mở mắt tự nhiên"
    elif profile is not None and not profile.calibrated:
        reason = "Hiệu chuẩn không đáng tin cậy" if profile.unreliable else "Chưa đủ mẫu hiệu chuẩn"
        note = reason + "  ·  Dùng ngưỡng mặc định"
        note_bg = TOKENS.warn_l1_bg

    def strip(text, background, foreground, rim):
        return note, note_bg, text, background, foreground, rim

    if snap.tracking_status != "TRACKING_OK":
        message = localize_tracking_status(snap.tracking_status)
        hint = "Kiểm tra nguồn hình" if snap.tracking_status == "CAMERA_BLACK_FRAME" else "Đưa mặt vào khung"
        return strip(f"{message}  ·  {hint}", TOKENS.warn_l1_bg, TOKENS.warn_l1, TOKENS.warn_l1)
    if arb.eye_alert_level:
        level = arb.eye_alert_level
        action, bg, fg, rim = {
            1: ("Nhắm mắt kéo dài", TOKENS.warn_l1, TOKENS.text_dark, TOKENS.warn_l1),
            2: ("Nguy cơ ngủ gật", TOKENS.warn_l2, TOKENS.text_dark, TOKENS.warn_l2),
            3: ("Dừng nghỉ an toàn", TOKENS.danger_banner, "#FFFFFF", TOKENS.danger_l3),
        }[level]
        extra = "  ·  Lệch đầu" if arb.head_alert_active else ""
        return strip(f"CẤP {level}   {action}  ·  {snap.observed_closed_sec:.1f} s{extra}", bg, fg, rim)
    if arb.head_alert_active:
        return strip(f"Cảnh báo hướng đầu  ·  {localize_head_orientation(head.head_orientation)}"
                     f"  ·  {head.head_deviation_sec:.1f} s", TOKENS.warn_l1, TOKENS.text_dark, TOKENS.warn_l1)
    if info is not None and info.phase != "DONE":
        return strip("", "", "", TOKENS.tracking)
    if snap.eye_state == "UNKNOWN":
        return strip("Chưa xác định trạng thái mắt", TOKENS.warn_l1_bg, TOKENS.warn_l1, TOKENS.tracking)
    if snap.drowsiness_state == "RECOVERING":
        return strip("Đang phục hồi sau cảnh báo", TOKENS.accent_soft, TOKENS.accent_hover, TOKENS.tracking)
    return strip("Đang theo dõi khuôn mặt", TOKENS.ok_bg, TOKENS.ok, TOKENS.tracking)


def _value(value, spec=".3f") -> str:
    return format(value, spec) if value is not None else "—"


def _head_switch():
    switch = Switch("Cảnh báo hướng đầu")
    switch.setToolTip("Thử nghiệm · Cảnh báo khi tư thế đầu lệch kéo dài. Không đo hướng nhìn.")
    switch.setAccessibleDescription(switch.toolTip())
    return switch


def _status_row(title, icon):
    row = QHBoxLayout()
    row.setSpacing(12)
    row.addWidget(icon_label(icon, 26, TOKENS.text_muted))
    info = QVBoxLayout()
    info.setSpacing(3)
    info.addWidget(label(title, "caption"))
    value = label("—", "heading")
    info.addWidget(value)
    row.addLayout(info, 1)
    return row, value


class _MonitorView(QWidget):
    """Own session wiring once. Only the current worker may affect this view."""

    session_status_changed = Signal(str, str)
    session_completed = Signal(object)
    # Non-urgent numerical values only. Alerts and states are processed on every packet.
    READOUT_INTERVAL = .20

    def __init__(self, base_config: BaselineConfig, prefs: UIPreferences,
                 before_start_hook: Callable[[], bool] | None = None, parent=None):
        super().__init__(parent)
        self._base_config = base_config
        self._prefs = prefs
        self._before_start_hook = before_start_hook
        self._worker: MonitoringWorker | None = None
        self._frame_slot = LatestFrameSlot()
        self._paused = False
        self._status = "IDLE", "Chưa bắt đầu"
        self._next_readout = 0.0
        self._build_ui()
        self.apply_preferences(prefs)

    @property
    def is_running(self):
        return self._worker is not None and self._worker.isRunning()

    @property
    def session_status(self) -> tuple[str, str]:
        return self._status

    def _begin(self, source, config, *, max_frames, overlay, technical=False, pace=False):
        self._paused = False
        self._next_readout = 0
        self.canvas.set_overlay(overlay)
        self._frame_slot = LatestFrameSlot()
        camera_preview = isinstance(source, int)
        worker = MonitoringWorker(
            source=source, config=config, mode="hybrid", compare_mode=True, run_calibration=True,
            enable_log=self._prefs.enable_logging, show_overlay=overlay, technical_mode=technical,
            camera_preview=camera_preview, pace_realtime=pace, max_frames=max_frames,
            frame_slot=self._frame_slot, parent=self,
        )
        worker.frame_available.connect(self._on_frame_available)
        worker.status_changed.connect(self._on_status_changed)
        worker.error_occurred.connect(self._on_error)
        worker.session_finished.connect(self._on_finished)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        if camera_preview:
            self._announce("OPENING", "Đang mở camera")
        else:
            self._announce("INITIALIZING", "Đang nạp mô hình")
        worker.start()

    def _stop(self, wait_ms):
        if self._worker is None:
            return True
        self._worker.request_stop()
        if self.is_running:
            if self._status[0] in ("OPENING", "INITIALIZING"):
                self.canvas.set_placeholder("Đang dừng…", "Đang chờ khởi tạo kết thúc để giải phóng tài nguyên.")
            self._announce("STOPPING", "Đang dừng")
        return not self.is_running or self._worker.wait(wait_ms)

    def _announce(self, code, message):
        if self._status != (code, message):
            self._status = code, message
            self.session_status_changed.emit(code, message)

    def _on_status_changed(self, code, message):
        if (self.sender() is self._worker and code != "MONITORING" and not self._paused
                and self._status[0] not in ("ERROR", "STOPPING")):
            self._announce(code, {"CALIBRATING": "Đang hiệu chuẩn", "STOPPING": "Đang dừng"}.get(code, message))

    def _on_frame_available(self):
        if self.sender() is self._worker:
            pkt = self._frame_slot.pop()
            if isinstance(pkt, QImage):
                if self._status[0] in ("OPENING", "INITIALIZING"):
                    self.canvas.set_frame(pkt)
                    self.canvas.set_banners(
                        bottom_text="Đang nạp mô hình", top_text="Xem trước camera  ·  Chưa giám sát",
                        bottom_bg=TOKENS.accent_soft, bottom_fg=TOKENS.accent_hover,
                        border_color=TOKENS.accent,
                    )
            elif pkt is not None:
                self.render_packet(pkt)

    def _on_error(self, message):
        if self.sender() is self._worker:
            self._show_error(message)

    def _show_error(self, message):
        self.canvas.set_banners()
        self.canvas.set_placeholder("Không thể xử lý nguồn hình", "Kiểm tra nguồn và thử lại. Di chuột để xem lỗi.",
                                    TOKENS.danger_l3)
        self.canvas.setToolTip(message)
        self.canvas.setAccessibleDescription(message)
        self._announce("ERROR", "Lỗi nguồn hình")

    def _on_head_warn_toggled(self, enabled):
        if self._worker is not None:
            self._worker.set_head_pose_warning_enabled(enabled)

    def _on_overlay_toggled(self, enabled):
        self.canvas.set_overlay(enabled)
        if self._worker is not None:
            self._worker.set_overlay_enabled(enabled)

    def _render_frame(self, pkt):
        top, top_bg, text, bg, fg, rim = _format_alert_banners(pkt)
        contours = pkt.contours if pkt.snapshot.tracking_status == "TRACKING_OK" else ()
        self.canvas.set_frame(pkt.frame_qimage, contours, pkt.mirrored)
        self.canvas.set_banners(top_text=top, top_color=top_bg, bottom_text=text,
                                bottom_bg=bg, bottom_fg=fg, border_color=rim)
        if not self._paused and self._status[0] != "STOPPING":
            if pkt.snapshot.tracking_status != "TRACKING_OK":
                self._announce("LOST", localize_tracking_status(pkt.snapshot.tracking_status))
            elif pkt.arbitrated_alert.eye_alert_level:
                level = pkt.arbitrated_alert.eye_alert_level
                self._announce(f"L{level}", f"Cảnh báo mắt cấp {level}")
            elif pkt.arbitrated_alert.head_alert_active:
                self._announce("L1", "Cảnh báo hướng đầu")
            elif pkt.calibration_info and pkt.calibration_info.phase != "DONE":
                self._announce("CALIBRATING", "Đang hiệu chuẩn")
            elif pkt.snapshot.eye_state == "UNKNOWN":
                self._announce("LOST", "Mắt chưa xác định")
            else:
                self._announce("MONITORING", self.running_label)
        return rim

    def _readouts_due(self):
        now = monotonic()
        if now < self._next_readout:
            return False
        self._next_readout = now + self.READOUT_INTERVAL
        return True

    def _body(self):
        body = QHBoxLayout(self)
        body.setContentsMargins(22, 0, 22, 20)
        body.setSpacing(16)
        column = QVBoxLayout()
        column.setSpacing(12)
        body.addLayout(column, 1)
        side = QWidget()
        self.side_scroll = vertical_scroll(side)
        self.side_scroll.setFixedWidth(344)
        body.addWidget(self.side_scroll)
        right = QVBoxLayout(side)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(12)
        return column, right

    def resizeEvent(self, event):
        self.side_scroll.setFixedWidth(max(326, min(412, round(event.size().width() * .30))))
        super().resizeEvent(event)


class LiveMonitoringView(_MonitorView):
    running_label = "Đang giám sát"

    def _build_ui(self):
        column, side = self._body()
        controls = QHBoxLayout()
        controls.setSpacing(10)
        self.cam_combo = Selector("Chọn camera")
        self.cam_combo.setMinimumWidth(156)
        for index in range(17):
            self.cam_combo.addItem(make_vector_icon("camera"), f"Camera {index}", index)
        self.start_btn = button("Bắt đầu giám sát", self.toggle_monitoring, "play", "primary")
        self.start_btn.setMinimumWidth(178)
        self.recal_btn = button("Hiệu chuẩn lại", self.request_recalibration, "refresh")
        self.recal_btn.setToolTip("Hiệu chuẩn lại mắt và góc đầu trung tính (C)")
        self.recal_btn.setEnabled(False)
        controls.addWidget(self.cam_combo)
        controls.addStretch(1)
        controls.addWidget(self.recal_btn)
        controls.addWidget(self.start_btn)
        column.addLayout(controls)

        self.canvas = VideoCanvasWidget("Camera đang tắt")
        self.canvas.set_placeholder("Camera đang tắt", "Chọn camera rồi nhấn Bắt đầu giám sát.")
        column.addWidget(self.canvas, 1)

        options, box = panel(padding=10)
        row = QHBoxLayout()
        self.audio_chk = Switch("Âm thanh")
        self.audio_chk.toggled.connect(self._on_audio_toggled)
        self.overlay_chk = Switch("Viền mắt")
        self.overlay_chk.toggled.connect(self._on_overlay_toggled)
        self.head_warn_chk = _head_switch()
        self.head_warn_chk.toggled.connect(self._on_head_warn_toggled)
        for switch in (self.audio_chk, self.overlay_chk, self.head_warn_chk):
            if switch is not self.audio_chk:
                row.addStretch()
            row.addWidget(switch)
        row.addWidget(label("· Thử nghiệm", "caption"))
        box.addLayout(row)
        column.addWidget(options)

        tabs = QFrame()
        tabs.setProperty("role", "segment")
        tab_row = QHBoxLayout(tabs)
        tab_row.setContentsMargins(4, 4, 4, 4)
        tab_row.setSpacing(4)
        self.modes = QButtonGroup(self)
        self.basic_btn = button("Tổng quan", variant="tab")
        self.tech_chk = button("Kỹ thuật", variant="tab")
        for tab in (self.basic_btn, self.tech_chk):
            tab.setCheckable(True)
            self.modes.addButton(tab)
            tab_row.addWidget(tab, 1)
        self.tech_chk.toggled.connect(self._show_mode)
        side.addWidget(tabs)
        self.overview = self._build_overview()
        side.addWidget(self.overview, 1)
        self.tech_card = self._build_technical()
        side.addWidget(self.tech_card, 1)

    def _build_overview(self):
        overview = QWidget()
        layout = QVBoxLayout(overview)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        conditions, state = panel(padding=16, spacing=9)
        state.addWidget(label("Trạng thái tài xế", "heading"))
        state.addStretch(1)
        eyes, self.eye_value = _status_row("Trạng thái mắt", "eye")
        state.addLayout(eyes)
        self.eye_alert_badge = StatusBadge("Chưa có dữ liệu")
        state.addWidget(self.eye_alert_badge)
        state.addStretch(1)
        state.addWidget(divider())
        state.addStretch(1)
        pose, self.head_value = _status_row("Hướng đầu", "face")
        state.addLayout(pose)
        self.head_alert_badge = StatusBadge("Cảnh báo đang tắt")
        state.addWidget(self.head_alert_badge)
        state.addStretch(1)
        layout.addWidget(conditions, 5)

        session, info = panel(padding=16, spacing=10)
        info.addWidget(label("Phiên giám sát", "heading"))
        self.card_duration = MetricCard("Thời lượng", "00:00", icon="timer", grouped=True)
        self.card_fps = MetricCard("Tốc độ (FPS)", icon="pulse", grouped=True)
        self.card_blinks = MetricCard("Chớp mắt", "0", icon="eye", grouped=True)
        self.card_episodes = MetricCard("Cảnh báo", "0", icon="alert", grouped=True)
        grid = QGridLayout()
        grid.setVerticalSpacing(16)
        for i, card in enumerate((self.card_duration, self.card_fps, self.card_blinks, self.card_episodes)):
            grid.addWidget(card, i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        info.addLayout(grid, 1)
        info.addWidget(divider())
        self.episode_detail = label("0 sự kiện mắt   ·   0 sự kiện hướng đầu", "caption")
        info.addWidget(self.episode_detail)
        layout.addWidget(session, 4)
        return overview

    def _build_technical(self):
        card, column = panel(padding=14, spacing=3)
        column.addWidget(label("Vùng mắt và điểm SVM", "heading"))
        self._roi_rim = None
        self.roi_widget = EyeROIPairWidget()
        column.addWidget(self.roi_widget)
        column.addWidget(divider())
        self.tech_labels = {}
        for key, name in (
            ("ear_vals", "EAR trái / phải / TB"), ("ear_thr", "Ngưỡng đóng / mở"),
            ("models", "EAR / SVM / Hybrid"), ("svm_margin", "Biên SVM trái / phải / chung"),
            ("hybrid_rsn", "Lý do hợp nhất"), ("eye_timers", "Nhắm mắt / bằng chứng"),
            ("ypr", "Yaw / Pitch / Roll (°)"), ("head_dev", "Lệch đầu / hiệu chuẩn đầu"),
            ("cal_stat", "Hiệu chuẩn mắt"), ("trk_arb", "Theo dõi / ưu tiên"),
            ("perf", "Xử lý / FPS / bỏ hiển thị"),
        ):
            if key in ("eye_timers", "trk_arb"):
                column.addWidget(divider())
            caption = label(name, "caption")
            if key == "svm_margin":
                caption.setToolTip("Khoảng cách quyết định có dấu, không phải xác suất.")
            value = label("—", "body" if key in ("hybrid_rsn", "cal_stat") else "mono", wrap=True)
            value.setAccessibleName(name)
            if key in ("ypr", "ear_thr"):
                row = QHBoxLayout()
                row.addWidget(caption)
                row.addStretch()
                row.addWidget(value)
                column.addLayout(row)
            else:
                column.addWidget(caption)
                column.addWidget(value)
            self.tech_labels[key] = value
        column.addStretch()
        return card

    def apply_preferences(self, prefs):
        self._prefs = prefs
        if not self.is_running:
            self.cam_combo.setCurrentIndex(self.cam_combo.findData(prefs.default_camera_index))
        self.audio_chk.setChecked(prefs.enable_audio)
        self.overlay_chk.setChecked(prefs.show_overlay)
        self.head_warn_chk.setChecked(prefs.enable_head_distraction_warning)
        self.set_technical_mode(prefs.technical_mode)

    def set_technical_mode(self, enabled):
        if self.modes.checkedButton() is None and not enabled:
            self._show_mode(False)
        (self.tech_chk if enabled else self.basic_btn).setChecked(True)

    def _show_mode(self, enabled):
        self.overview.setVisible(not enabled)
        self.tech_card.setVisible(enabled)
        if not enabled:
            self._clear_technical()
        self._next_readout = 0
        self.side_scroll.verticalScrollBar().setValue(0)
        if self._worker is not None:
            self._worker.set_technical_mode(enabled)

    def _clear_technical(self):
        self._roi_rim = None
        self.roi_widget.update_rois(None, None, "—", "—")
        self.tech_labels["trk_arb"].setToolTip("")
        for widget in self.tech_labels.values():
            widget.setText("—")

    def _on_audio_toggled(self, enabled):
        if self._worker is not None:
            self._worker.set_audio_enabled(enabled)

    def toggle_monitoring(self):
        if self.is_running:
            self.stop_monitoring(wait_ms=0)
        else:
            self.start_monitoring()

    def _set_controls(self, running):
        self.cam_combo.setEnabled(not running)
        self.recal_btn.setEnabled(running)
        self.start_btn.setText("Dừng giám sát" if running else "Bắt đầu giám sát")
        self.start_btn.setProperty("variant", "danger" if running else "primary")
        self.start_btn.setIcon(make_vector_icon("stop" if running else "play",
                                                "#FFFFFF" if running else TOKENS.text_dark))
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)

    def start_monitoring(self, source_override=None, max_frames=None):
        if self.is_running or (self._before_start_hook and not self._before_start_hook()):
            return
        src = self.cam_combo.currentData() if source_override is None else source_override
        cfg = self._prefs.apply_to_runtime_config(self._base_config)
        cfg.enable_audio = self.audio_chk.isChecked()
        cfg.enable_head_pose_warning = self.head_warn_chk.isChecked()
        self._set_controls(True)
        self._show_counts(0, 0, 0)
        self.card_duration.set_value("00:00")
        self.canvas.set_banners()
        self.canvas.set_placeholder("Đang mở camera…", "Đang chuẩn bị theo dõi mắt và hướng đầu.", TOKENS.accent)
        self._begin(src, cfg, max_frames=max_frames, overlay=self.overlay_chk.isChecked(),
                    technical=self.tech_chk.isChecked())

    def stop_monitoring(self, wait_ms=5000):
        return self._stop(wait_ms)

    def request_recalibration(self):
        if self.is_running:
            self._worker.request_recalibration()

    def _show_counts(self, blinks, eye, head):
        self.card_blinks.set_value(str(blinks))
        self.card_episodes.set_value(str(eye + head))
        set_text(self.episode_detail, f"{eye} sự kiện mắt   ·   {head} sự kiện hướng đầu")

    def render_packet(self, pkt):
        rim = self._render_frame(pkt)
        snap, head, arb = pkt.snapshot, pkt.head_snapshot, pkt.arbitrated_alert
        tracked = snap.tracking_status == "TRACKING_OK"
        set_text(self.eye_value, localize_eye_state(snap.eye_state) if tracked else "Chưa xác định")
        set_text(self.head_value, localize_head_orientation(head.head_orientation) if tracked else "Chưa xác định")
        if not tracked:
            self.eye_alert_badge.set_badge(localize_tracking_status(snap.tracking_status), "amber")
        elif arb.eye_alert_level:
            level = arb.eye_alert_level
            self.eye_alert_badge.set_badge(f"CẤP {level}  ·  Nhắm mắt kéo dài", f"l{level}")
        elif pkt.calibration_info and pkt.calibration_info.phase != "DONE":
            self.eye_alert_badge.set_badge("Đang hiệu chuẩn", "accent")
        elif snap.eye_state == "UNKNOWN":
            self.eye_alert_badge.set_badge("Chưa xác định trạng thái mắt", "amber")
        elif snap.drowsiness_state == "RECOVERING":
            self.eye_alert_badge.set_badge("Đang phục hồi", "accent")
        else:
            self.eye_alert_badge.set_badge("Chưa có cảnh báo mắt", "ok")
        if head.head_state == "EXPERIMENTAL_DISABLED":
            self.head_alert_badge.set_badge("Cảnh báo đang tắt")
        elif not tracked or head.head_state == "UNKNOWN":
            self.head_alert_badge.set_badge("Chưa xác định hướng đầu", "amber")
        elif head.distraction_active:
            self.head_alert_badge.set_badge("Nguy cơ mất tập trung", "l1")
        elif head.head_state == "CALIBRATING":
            self.head_alert_badge.set_badge("Đang hiệu chuẩn", "accent")
        else:
            self.head_alert_badge.set_badge("Chưa có cảnh báo hướng đầu", "ok")
        self._show_counts(snap.blink_count, snap.episode_count, head.distraction_episode_count)
        due = self._readouts_due()
        if due:
            self.card_duration.set_value(format_duration(pkt.elapsed_session_sec))
            self.card_fps.set_value(f"{pkt.inference_fps:.1f}")
        if self.tech_card.isVisible():
            self._update_technical(pkt, rim, due)

    def _update_technical(self, pkt, rim, due):
        s, h, arb = pkt.snapshot, pkt.head_snapshot, pkt.arbitrated_alert
        def put(key, value):
            set_text(self.tech_labels[key], value)

        put("models", f"{s.ear_eye_state} / {s.svm_agg_label or '—'} / {s.eye_state}")
        put("hybrid_rsn", localize_hybrid_reason(s.hybrid_reason) if s.hybrid_reason else "—")
        put("trk_arb", f"{s.tracking_status} / {arb.active_source}")
        if self.tech_labels["trk_arb"].toolTip() != arb.reason_code:
            self.tech_labels["trk_arb"].setToolTip(arb.reason_code)
        profile = pkt.calibration_profile
        if profile is None:
            cal = "Đang hiệu chuẩn" if pkt.calibration_info else "Ngưỡng mặc định"
        else:
            status = "OK" if profile.calibrated else ("UNRELIABLE" if profile.unreliable else "INSUFFICIENT")
            cal = localize_calibration_status(status, profile.calibrated)
        put("cal_stat", cal)
        # Never delay alert colours or retain an ROI across loss of tracking.
        if not due and self._roi_rim == rim and s.tracking_status == "TRACKING_OK":
            return
        self._roi_rim = rim
        left, right = _value(s.svm_left_margin, "+.2f"), _value(s.svm_right_margin, "+.2f")
        if s.tracking_status == "TRACKING_OK":
            self.roi_widget.update_rois(pkt.left_roi_qimage, pkt.right_roi_qimage,
                                        f"{s.svm_left_label or '—'}  {left}",
                                        f"{s.svm_right_label or '—'}  {right}", rim)
        else:
            self.roi_widget.update_rois(None, None, "—", "—", rim)
        put("ear_vals", " / ".join(_value(v) for v in (s.ear_left, s.ear_right, s.ear_avg)))
        put("ear_thr", f"{s.ear_threshold:.3f} / {s.ear_open_threshold or s.ear_threshold:.3f}")
        put("svm_margin", f"{left} / {right} / {_value(s.svm_agg_margin, '+.2f')}")
        put("eye_timers", f"{s.observed_closed_sec:.2f} s / {s.closure_evidence_sec:.2f} s")
        put("ypr", " / ".join(_value(v, "+.1f") for v in (h.rel_yaw_deg, h.rel_pitch_deg, h.rel_roll_deg)))
        put("head_dev", f"{h.head_deviation_sec:.2f} s / {h.calibration_status}")
        put("perf", f"{pkt.inference_ms:.1f} ms / {pkt.inference_fps:.1f} / {pkt.display_frames_dropped}")

    def _on_finished(self, summary):
        if self.sender() is not self._worker:
            return
        self._worker = None
        self._set_controls(False)
        self._clear_technical()
        for widget in (self.eye_value, self.head_value):
            widget.setText("—")
        self.card_fps.set_value("—")
        self.card_duration.set_value(format_duration(summary.duration_sec))
        self._show_counts(summary.blink_count, summary.eye_episode_count, summary.head_episode_count)
        self.eye_alert_badge.set_badge("Chưa theo dõi")
        self.head_alert_badge.set_badge("Chưa theo dõi")
        self.canvas.set_banners()
        if summary.ended_reason == "ERROR":
            self._show_error(summary.error_message)
        else:
            self.canvas.set_placeholder("Đã dừng giám sát", f"Đã xử lý {summary.frames_processed} khung hình.")
            self._announce("IDLE", "Đã dừng")
        self.session_completed.emit(summary)


class VideoAnalysisView(_MonitorView):
    running_label = "Đang phân tích video"

    def _build_ui(self):
        self._selected_path: Path | None = None
        column, side = self._body()
        file_row = QHBoxLayout()
        self.choose_btn = button("Chọn video", self.choose_video_file, "folder")
        self.file_lbl = FileNameLabel()
        file_row.addWidget(self.choose_btn)
        file_row.addSpacing(6)
        file_row.addWidget(self.file_lbl, 1)
        self.state_badge = StatusBadge("Chưa bắt đầu")
        file_row.addWidget(self.state_badge)
        column.addLayout(file_row)
        self.canvas = VideoCanvasWidget("Chọn video để phân tích", icon="video")
        self.canvas.set_placeholder("Chọn video để phân tích", "Mở một tệp video có sẵn trên máy.")
        column.addWidget(self.canvas, 1)

        playback, controls = panel(padding=14, spacing=10)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setAccessibleName("Tiến trình phân tích video")
        controls.addWidget(self.progress_bar)
        position = QHBoxLayout()
        self.progress_lbl = label("0 khung hình", "mono")
        self.time_lbl = label("00:00", "mono")
        position.addWidget(self.progress_lbl)
        position.addStretch()
        position.addWidget(self.time_lbl)
        controls.addLayout(position)
        row = QHBoxLayout()
        self.start_btn = button("Bắt đầu", self.start_analysis, "play", "primary")
        self.start_btn.setEnabled(False)
        self.pause_btn = button("Tạm dừng", self.toggle_pause, "pause")
        self.pause_btn.setEnabled(False)
        self.stop_btn = button("Dừng", lambda: self.stop_analysis(0), "stop", "danger")
        self.stop_btn.setEnabled(False)
        row.addWidget(self.start_btn)
        row.addWidget(self.pause_btn)
        row.addStretch()
        row.addWidget(self.stop_btn)
        controls.addLayout(row)
        column.addWidget(playback)
        settings, form = panel(spacing=8)
        form.addWidget(label("Chế độ phân tích", "heading"))
        self.pace_audio_chk = Switch("Phát theo thời gian thực")
        self.pace_audio_chk.toggled.connect(self._mode_changed)
        self.mode_hint = label("", "caption", wrap=True)
        self.head_warn_chk = _head_switch()
        form.addWidget(self.pace_audio_chk)
        form.addWidget(self.mode_hint)
        form.addWidget(divider())
        self.overlay_chk = Switch("Viền mắt")
        self.overlay_chk.toggled.connect(self._on_overlay_toggled)
        form.addWidget(self.overlay_chk)
        self.head_warn_chk.toggled.connect(self._on_head_warn_toggled)
        head = QHBoxLayout()
        head.addWidget(self.head_warn_chk)
        head.addWidget(label("· Thử nghiệm", "caption"))
        head.addStretch()
        form.addLayout(head)
        side.addWidget(settings)

        metrics, box = panel()
        self.results_title = label("Kết quả phân tích", "heading")
        box.addWidget(self.results_title)
        self.m_eye = MetricCard("Mắt", grouped=True)
        self.m_head = MetricCard("Hướng đầu", grouped=True)
        self.m_blinks = MetricCard("Chớp mắt", grouped=True)
        self.m_fps = MetricCard("Tốc độ (FPS)", grouped=True)
        self.m_eye_ep = MetricCard("Sự kiện mắt", grouped=True)
        self.m_head_ep = MetricCard("Sự kiện hướng đầu", grouped=True)
        for metric in (self.m_eye, self.m_head):
            metric.value_lbl.setProperty("role", "heading")
            metric.value_lbl.setWordWrap(True)
        grid = QGridLayout()
        grid.setVerticalSpacing(16)
        for i, metric in enumerate((self.m_eye, self.m_head, self.m_blinks, self.m_fps,
                                    self.m_eye_ep, self.m_head_ep)):
            grid.addWidget(metric, i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        box.addLayout(grid, 1)
        box.addWidget(divider())
        self.summary_lbl = label("", "caption", wrap=True)
        box.addWidget(self.summary_lbl)
        side.addWidget(metrics, 1)
        self._reset_results()

    def _mode_changed(self):
        if self.pace_audio_chk.isChecked():
            msg = "Theo thời gian video · " + ("Có âm thanh" if self._prefs.enable_audio else "Âm thanh tắt")
        else:
            msg = "Xử lý nhanh · Tắt âm thanh"
        self.mode_hint.setText(msg)

    def apply_preferences(self, prefs):
        self._prefs = prefs
        self.overlay_chk.setChecked(prefs.show_overlay)
        self.head_warn_chk.setChecked(prefs.enable_head_distraction_warning)
        if not self.is_running:
            self.pace_audio_chk.setChecked(prefs.video_analysis_audio)
            self._mode_changed()

    def _reset_results(self):
        self.canvas.set_banners()
        self.progress_bar.setValue(0)
        self.progress_lbl.setText("0 khung hình")
        self.time_lbl.setText("00:00")
        self.results_title.setText("Kết quả phân tích")
        self.m_eye.title_lbl.setText("Mắt")
        self.m_head.title_lbl.setText("Hướng đầu")
        self.m_fps.title_lbl.setText("Tốc độ (FPS)")
        for metric in (self.m_eye, self.m_head, self.m_fps):
            metric.set_value("—")
        for metric in (self.m_blinks, self.m_eye_ep, self.m_head_ep):
            metric.set_value("0")
        self.summary_lbl.setText("Thời gian tính theo video, kể cả khi xử lý nhanh hoặc tạm dừng.")
        self.summary_lbl.setToolTip("")

    def set_video_path(self, path: str | Path):
        if self.is_running:
            return
        self._reset_results()
        self._selected_path = Path(path)
        self.file_lbl.set_path(self._selected_path)
        exists = self._selected_path.is_file()
        self.start_btn.setEnabled(exists)
        self._announce("IDLE", "Chưa bắt đầu")
        if exists:
            self.canvas.set_placeholder("Sẵn sàng phân tích", "Chọn chế độ phát rồi nhấn Bắt đầu.")
            self.state_badge.set_badge("Sẵn sàng", "accent")
        else:
            self.canvas.set_placeholder("Không tìm thấy video", "Chọn lại tệp trên máy.", TOKENS.danger_l3)
            self.state_badge.set_badge("Thiếu tệp", "l3")

    def choose_video_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Chọn video", "",
                                              "Video (*.mp4 *.avi *.mkv *.mov *.wmv);;Tất cả tệp (*.*)")
        if path:
            self.set_video_path(path)

    def start_analysis(self, max_frames=None):
        if self._selected_path is None or self.is_running:
            return
        if not self._selected_path.is_file():
            self.set_video_path(self._selected_path)
            return
        if self._before_start_hook and not self._before_start_hook():
            return
        cfg = self._prefs.apply_to_runtime_config(self._base_config)
        pace = self.pace_audio_chk.isChecked()
        cfg.enable_audio = bool(pace and self._prefs.enable_audio)
        cfg.enable_head_pose_warning = self.head_warn_chk.isChecked()
        self._reset_results()
        self.canvas.set_placeholder("Đang mở video…", "Đang chuẩn bị phân tích.", TOKENS.accent)
        self._set_controls(True)
        self.state_badge.set_badge("Đang xử lý", "accent")
        self._begin(str(self._selected_path), cfg, max_frames=max_frames,
                    overlay=self.overlay_chk.isChecked(), pace=pace)

    def _set_controls(self, running):
        self.pace_audio_chk.setEnabled(not running)
        self.choose_btn.setEnabled(not running)
        self.start_btn.setEnabled(not running and self._selected_path is not None and self._selected_path.is_file())
        self.pause_btn.setEnabled(running)
        self.pause_btn.setText("Tạm dừng")
        self.pause_btn.setIcon(make_vector_icon("pause"))
        self.stop_btn.setEnabled(running)

    def toggle_pause(self):
        if not self.is_running:
            return
        self._paused = not self._paused
        self._worker.set_paused(self._paused)
        self.canvas.set_paused(self._paused)
        self.pause_btn.setText("Tiếp tục" if self._paused else "Tạm dừng")
        self.pause_btn.setIcon(make_vector_icon("play" if self._paused else "pause"))
        if self._paused:
            self._announce("PAUSED", "Đã tạm dừng")
            self.state_badge.set_badge("Tạm dừng", "amber")
        else:
            self.state_badge.set_badge("Đang xử lý", "accent")
            self._announce("MONITORING", self.running_label)

    def stop_analysis(self, wait_ms=5000):
        return self._stop(wait_ms)

    def render_packet(self, pkt):
        self._render_frame(pkt)
        total = pkt.total_video_frames
        if total > 0:
            self.progress_bar.setValue(min(99, 100 * pkt.frame_index // total))
        count = f"{pkt.frame_index} / {total}" if total else str(pkt.frame_index)
        set_text(self.progress_lbl, f"{count} khung hình")
        set_text(self.time_lbl, format_duration(pkt.elapsed_session_sec))
        tracked = pkt.snapshot.tracking_status == "TRACKING_OK"
        self.m_eye.set_value(localize_eye_state(pkt.snapshot.eye_state) if tracked else "Chưa xác định")
        self.m_head.set_value(localize_head_orientation(pkt.head_snapshot.head_orientation) if tracked else "Chưa xác định")
        self.m_blinks.set_value(str(pkt.snapshot.blink_count))
        self.m_eye_ep.set_value(str(pkt.snapshot.episode_count))
        self.m_head_ep.set_value(str(pkt.head_snapshot.distraction_episode_count))
        if self._readouts_due():
            self.m_fps.set_value(f"{pkt.inference_fps:.1f}")

    def _on_finished(self, summary: SessionFinishedSummary):
        if self.sender() is not self._worker:
            return
        self._worker = None
        self._paused = False
        self.canvas.set_paused(False)
        self._set_controls(False)
        if summary.ended_reason == "ERROR":
            self._show_error(summary.error_message)
            self.state_badge.set_badge("Lỗi video", "l3")
            self.summary_lbl.setText("Phân tích bị gián đoạn. Kiểm tra tệp và thử lại.")
            self.session_completed.emit(summary)
            return
        if summary.ended_reason == "EOF":
            self.progress_bar.setValue(100)
            self.state_badge.set_badge("Hoàn tất", "ok")
            self.results_title.setText("Tổng kết video")
            self._announce("DONE", "Đã phân tích xong")
        else:
            self.state_badge.set_badge("Đã dừng")
            self.results_title.setText("Kết quả đến lúc dừng")
            self._announce("IDLE", "Đã dừng")
        if not summary.frames_processed:
            self.canvas.set_placeholder("Đã dừng phân tích", "Nhấn Bắt đầu để mở lại video.")
            self.summary_lbl.setText("Chưa xử lý khung hình nào.")
            self.session_completed.emit(summary)
            return
        self.canvas.finish_preview()
        self.m_eye.title_lbl.setText("Mắt ở khung cuối")
        self.m_head.title_lbl.setText("Đầu ở khung cuối")
        self.m_fps.title_lbl.setText("FPS xử lý TB")
        self.m_blinks.set_value(str(summary.blink_count))
        self.m_eye_ep.set_value(str(summary.eye_episode_count))
        self.m_head_ep.set_value(str(summary.head_episode_count))
        self.m_fps.set_value(f"{summary.avg_inference_fps:.1f}")
        self.progress_lbl.setText(f"{summary.frames_processed} khung hình")
        self.time_lbl.setText(format_duration(summary.duration_sec))
        calibration = "Thành công" if summary.calibration_ok else "Dùng ngưỡng mặc định"
        logging = "Đã ghi nhật ký" if summary.log_path else "Không ghi nhật ký"
        self.summary_lbl.setText(
            f"{summary.faces_detected} khung có khuôn mặt\n"
            f"Hiệu chuẩn mắt  ·  {calibration}\n{logging}"
        )
        self.summary_lbl.setToolTip(summary.log_path or "")
        self.session_completed.emit(summary)
