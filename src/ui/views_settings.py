"""User settings and a read-only description of the frozen pipeline."""
from __future__ import annotations

import json
import logging
from typing import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QSizePolicy, QSlider, QVBoxLayout, QWidget

from src.alert_system import AlertSystem, HEAD_DISTRACTION_AUDIO_KEY
from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.ui.icons import make_vector_icon
from src.ui.preferences import UIPreferences
from src.ui.widgets import StatusBadge, Selector, Switch, button, divider, icon_label, label, panel, vertical_scroll


class SettingsView(QWidget):
    """Screen 5: Safe user preferences + audio test + read-only frozen scientific info."""

    preferences_changed = Signal(object)  # UIPreferences

    def __init__(
        self,
        base_config: BaselineConfig,
        prefs: UIPreferences,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._base_config = base_config
        self._prefs = prefs
        self.session_active: Callable[[], bool] = lambda: False
        self._preview: AlertSystem | None = None
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self.stop_preview)
        self._build_ui()
        self.audio_chk.toggled.connect(self._audio_changed)
        self._load_into_controls(prefs)
        self._audio_changed(prefs.enable_audio)
        self.save_badge.set_badge("Tùy chọn trên máy")

    def _group(self, name, icon):
        card, layout = panel(padding=17, spacing=9)
        heading = QHBoxLayout()
        heading.addWidget(icon_label(icon))
        heading.addWidget(label(name, "heading"), 1)
        layout.addLayout(heading)
        layout.addWidget(divider())
        return card, layout

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 0, 22, 18)
        outer.setSpacing(12)
        host = QWidget()
        grid = QGridLayout(host)
        grid.setContentsMargins(0, 0, 4, 0)
        grid.setSpacing(14)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        camera, camera_box = self._group("Camera và giám sát", "camera")
        camera_row = QHBoxLayout()
        camera_row.addWidget(label("Camera mặc định"))
        self.cam_combo = Selector("Camera mặc định")
        self.cam_combo.setMinimumWidth(143)
        for index in range(17):
            self.cam_combo.addItem(f"Camera {index}", index)
        camera_row.addWidget(self.cam_combo)
        camera_box.addLayout(camera_row)
        head_row = QHBoxLayout()
        self.head_chk = Switch("Cảnh báo hướng đầu")
        head_row.addWidget(self.head_chk)
        head_row.addStretch()
        head_row.addWidget(StatusBadge("Thử nghiệm", "amber"))
        camera_box.addLayout(head_row)
        camera_box.addWidget(label(
            "Mặc định tắt. Hướng đầu vẫn được ước lượng khi tắt cảnh báo. "
            "Góc đầu không thể hiện hướng nhìn của mắt.", "caption", wrap=True))
        camera_box.addStretch()
        grid.addWidget(camera, 0, 0)

        audio, audio_box = self._group("Âm thanh và cảnh báo", "speaker")
        self.audio_chk = Switch("Phát âm thanh cảnh báo")
        audio_box.addWidget(self.audio_chk)
        volume = QHBoxLayout()
        volume.addWidget(label("Âm lượng"))
        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setAccessibleName("Âm lượng cảnh báo")
        self.vol_slider.setRange(10, 100)
        self.vol_lbl = label("100%", "mono")
        self.vol_lbl.setFixedWidth(42)
        self.vol_slider.valueChanged.connect(self._on_vol_changed)
        volume.addWidget(self.vol_slider, 1)
        volume.addWidget(self.vol_lbl)
        audio_box.addLayout(volume)
        samples = QHBoxLayout()
        samples.setSpacing(6)
        self.preview_buttons = []
        for name, level in (("Cấp 1", 1), ("Cấp 2", 2), ("Cấp 3", 3), ("Hướng đầu", HEAD_DISTRACTION_AUDIO_KEY)):
            preview = button(name, lambda n=level: self._preview_sound(n), "play")
            preview.setAccessibleName("Nghe thử " + name.lower())
            preview.setStyleSheet("padding: 3px 5px; font-size: 13px;")
            self.preview_buttons.append(preview)
            samples.addWidget(preview)
        audio_box.addLayout(samples)
        self.aud_status = label("", "caption", wrap=True)
        audio_box.addWidget(self.aud_status)
        grid.addWidget(audio, 0, 1)

        display, display_box = self._group("Hiển thị và giao diện", "screen")
        self.overlay_chk = Switch("Hiển thị viền mắt")
        self.tech_chk = Switch("Mở chế độ kỹ thuật khi giám sát")
        self.video_pace_chk = Switch("Phát video theo thời gian thực")
        for control in (self.overlay_chk, self.tech_chk, self.video_pace_chk):
            display_box.addWidget(control)
        display_box.addStretch()
        grid.addWidget(display, 1, 0)

        privacy, privacy_box = self._group("Nhật ký và quyền riêng tư", "shield")
        self.log_chk = Switch("Tự động ghi nhật ký phiên")
        privacy_box.addWidget(self.log_chk)
        privacy_box.addWidget(label(
            "Nhật ký CSV lưu các chỉ số và sự kiện trên máy. Tệp thông tin phiên có thể chứa đường dẫn nguồn.",
            "caption", wrap=True))
        privacy_box.addWidget(label(
            "Ứng dụng không lưu hình ảnh khuôn mặt hoặc vùng mắt và không gửi video qua mạng.",
            "caption", wrap=True))
        privacy_box.addStretch()
        grid.addWidget(privacy, 1, 1)

        self.advanced_btn = button("Thông tin thuật toán nâng cao   ·   Chỉ đọc", self._toggle_spec, "down")
        self.advanced_btn.setCheckable(True)
        grid.addWidget(self.advanced_btn, 2, 0, 1, 2)
        self.spec_card, spec = panel()
        for name, text in self._specification():
            line = QHBoxLayout()
            title = label(name, "caption")
            title.setFixedWidth(158)
            line.addWidget(title)
            value = label(text, "mono", wrap=True)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse |
                                          Qt.TextInteractionFlag.TextSelectableByKeyboard)
            value.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            line.addWidget(value, 1)
            spec.addLayout(line)
        grid.addWidget(self.spec_card, 3, 0, 1, 2)
        self.spec_card.hide()
        grid.setRowStretch(4, 1)
        self.scroll = vertical_scroll(host)
        outer.addWidget(self.scroll, 1)
        row = QHBoxLayout()
        self.save_badge = StatusBadge("Tùy chọn trên máy")
        self.save_btn = button("Lưu cài đặt", self.save_preferences, "check", "primary")
        self.reset_btn = button("Khôi phục mặc định", self.reset_defaults, "refresh")
        row.addWidget(self.save_badge)
        row.addStretch(1)
        row.addWidget(self.reset_btn)
        row.addWidget(self.save_btn)
        outer.addLayout(row)
        for switch in self._switches():
            switch.toggled.connect(self._mark_changed)
        self.vol_slider.valueChanged.connect(self._mark_changed)
        self.cam_combo.currentIndexChanged.connect(self._mark_changed)

    def _specification(self):
        cfg = self._base_config
        freeze_path = DEFAULT_CONFIG_PATH.with_name("eye_recognition_freeze.json")
        try:
            manifest = json.loads(freeze_path.read_text(encoding="utf8"))
            checksum = manifest["frozen_svm"]["model_sha256"]
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logging.getLogger(__name__).warning("Cannot read eye manifest: %s", exc)
            checksum = "Không đọc được tệp thông số"
        return (
            ("Vùng mắt R0", f"Hệ số mở rộng {cfg.roi_padding_scale:.2f} · HOG 48 × 48 · 800 đặc trưng"),
            ("SVM · SHA-256", checksum),
            ("Hiệu chuẩn C1", "Trung vị EAR sau lọc mẫu · Kiểm tra tư thế và độ tin cậy"),
            ("Hợp nhất H3a", f"{cfg.hybrid_policy} · EAR {cfg.hybrid_deep_ear_ratio} · Biên SVM {cfg.hybrid_svm_open_veto_margin}"),
            ("Nhắm mắt kéo dài", f"Cấp 1 / 2 / 3  ·  {cfg.prolonged_closure_sec} / {cfg.drowsiness_warning_sec} / "
                                  f"{cfg.severe_drowsiness_sec} s  ·  Phục hồi {cfg.recovery_open_sec} s"),
            ("Hướng đầu P2", f"R05 · Phương pháp A · Quay {cfg.head_yaw_threshold_deg:g}° · "
                              f"Cúi {cfg.head_pitch_threshold_deg:g}° · {cfg.head_distraction_sec:g} s"),
            ("Thứ tự cảnh báo", "Mắt cấp 3 > cấp 2 > cấp 1 > hướng đầu"),
            ("Giới hạn biên độ", f"{min(.45, cfg.audio_max_volume):.2f} với sounddevice"),
        )

    def _toggle_spec(self):
        enabled = self.advanced_btn.isChecked()
        self.spec_card.setVisible(enabled)
        self.advanced_btn.setIcon(make_vector_icon("up" if enabled else "down"))
        if enabled:
            # Wait for QScrollArea to compute the new scroll range after expansion.
            QTimer.singleShot(0, self, self._reveal_specification)

    def _reveal_specification(self):
        if self.advanced_btn.isChecked():
            self.scroll.ensureWidgetVisible(self.spec_card, 0, 8)

    def _switches(self):
        return (self.audio_chk, self.overlay_chk, self.tech_chk, self.head_chk, self.log_chk, self.video_pace_chk)

    def _mark_changed(self):
        self.save_badge.set_badge("Chưa lưu", "amber")

    def _on_vol_changed(self, value: int) -> None:
        self.vol_lbl.setText(f"{value}%")

    def _load_into_controls(self, prefs: UIPreferences) -> None:
        idx = self.cam_combo.findData(prefs.default_camera_index)
        if idx >= 0:
            self.cam_combo.setCurrentIndex(idx)
        self.vol_slider.setValue(int(round(prefs.audio_volume_scale * 100)))
        self.audio_chk.setChecked(prefs.enable_audio)
        self.overlay_chk.setChecked(prefs.show_overlay)
        self.tech_chk.setChecked(prefs.technical_mode)
        self.head_chk.setChecked(prefs.enable_head_distraction_warning)
        self.log_chk.setChecked(prefs.enable_logging)
        self.video_pace_chk.setChecked(prefs.video_analysis_audio)

    def collect_preferences(self) -> UIPreferences:
        prefs = UIPreferences(
            default_camera_index=int(self.cam_combo.currentData() or 0),
            enable_audio=self.audio_chk.isChecked(),
            audio_volume_scale=round(self.vol_slider.value() / 100.0, 2),
            show_overlay=self.overlay_chk.isChecked(),
            technical_mode=self.tech_chk.isChecked(),
            enable_head_distraction_warning=self.head_chk.isChecked(),
            enable_logging=self.log_chk.isChecked(),
            video_analysis_audio=self.video_pace_chk.isChecked(),
        )
        prefs.validate()
        return prefs

    def save_preferences(self) -> None:
        prefs = self.collect_preferences()
        try:
            prefs.save()
        except OSError as exc:
            self.save_badge.set_badge("Không thể lưu cài đặt", "l3")
            self.save_badge.setToolTip(str(exc))
            return
        self._prefs = prefs
        self.save_badge.set_badge("Đã lưu cài đặt", "ok")
        self.preferences_changed.emit(prefs)

    def reset_defaults(self) -> None:
        prefs = UIPreferences()
        self._load_into_controls(prefs)
        try:
            prefs.save()
        except OSError as exc:
            self.save_badge.set_badge("Không thể lưu cài đặt", "l3")
            self.save_badge.setToolTip(str(exc))
            return
        self._prefs = prefs
        self.save_badge.set_badge("Đã khôi phục mặc định", "accent")
        self.preferences_changed.emit(prefs)

    def _preview_sound(self, level: int) -> None:
        if self.session_active():
            self.aud_status.setText("Hãy dừng phiên đang chạy trước khi nghe thử.")
            return
        self.stop_preview()
        prefs = self.collect_preferences()
        if not prefs.enable_audio:
            self.aud_status.setText("Bật âm thanh để nghe thử.")
            return
        cfg = prefs.apply_to_runtime_config(self._base_config)
        preview = AlertSystem(enable_audio=True, config=cfg)
        if not preview.worker_alive:
            preview.close()
            self.aud_status.setText("Không có thiết bị âm thanh khả dụng.")
            return
        self._preview = preview
        self.aud_status.setText(f"Đang phát mẫu qua {preview.backend_name}…")
        preview.trigger(level)
        self._preview_timer.start(round(preview.pattern_specs[level].duration_sec * 1000) + 100)

    def _audio_changed(self, enabled: bool) -> None:
        for widget in (*self.preview_buttons, self.vol_slider):
            widget.setEnabled(enabled)
        if not enabled:
            self.stop_preview()
        self.aud_status.setText("Dừng phiên trước khi nghe thử." if enabled else "Bật âm thanh để nghe thử.")

    def stop_preview(self) -> None:
        self._preview_timer.stop()
        if self._preview is not None:
            self._preview.close()
            failed = self._preview.backend_error_count
            self._preview = None
            self.aud_status.setText("Lỗi phát âm thanh." if failed else "Đã dừng nghe thử.")
