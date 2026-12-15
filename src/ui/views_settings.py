"""Screen 5: Settings, Audio Preview & Read-Only Frozen Scientific Spec (DMS-UI-01)."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.alert_system import AlertSystem, HEAD_DISTRACTION_AUDIO_KEY
from src.config import BaselineConfig
from src.ui.preferences import UIPreferences
from src.ui.theme import TOKENS
from src.ui.widgets import StatusBadge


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

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        host = QWidget()
        root = QVBoxLayout(host)
        root.setContentsMargins(2, 0, 8, 8)
        root.setSpacing(12)

        # === User Preferences Card ===
        pref_card = QFrame()
        pref_card.setProperty("card", True)
        p_lay = QVBoxLayout(pref_card)
        p_lay.setContentsMargins(14, 12, 14, 12)
        p_lay.setSpacing(10)

        hdr = QHBoxLayout()
        t1 = QLabel("Cài đặt người dùng")
        t1.setProperty("heading", True)
        self.save_badge = StatusBadge("Đã đồng bộ", "ok")
        hdr.addWidget(t1)
        hdr.addStretch(1)
        hdr.addWidget(self.save_badge)
        p_lay.addLayout(hdr)

        grid = QGridLayout()
        grid.setSpacing(10)

        cam_lbl = QLabel("Camera mặc định:")
        cam_lbl.setStyleSheet("background: transparent;")
        grid.addWidget(cam_lbl, 0, 0)
        self.cam_combo = QComboBox()
        self.cam_combo.addItem("Camera 0 (Mặc định)", 0)
        for index in range(1, 17):
            self.cam_combo.addItem(f"Camera {index}", index)
        grid.addWidget(self.cam_combo, 0, 1)

        vol_title = QLabel("Âm lượng cảnh báo (giới hạn an toàn <= 0.45):")
        vol_title.setStyleSheet("background: transparent;")
        grid.addWidget(vol_title, 1, 0)
        vol_row = QHBoxLayout()
        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(10, 100)
        self.vol_slider.valueChanged.connect(self._on_vol_changed)
        self.vol_lbl = QLabel("100%")
        self.vol_lbl.setProperty("mono", True)
        vol_row.addWidget(self.vol_slider, stretch=1)
        vol_row.addWidget(self.vol_lbl)
        grid.addLayout(vol_row, 1, 1)

        self.audio_chk = QCheckBox("Bật âm thanh cảnh báo")
        self.overlay_chk = QCheckBox("Hiển thị overlay viền mắt trên khung hình")
        self.tech_chk = QCheckBox("Mở mặc định ở Chế độ kỹ thuật")
        self.head_chk = QCheckBox("Bật cảnh báo mất tập trung hướng đầu (R05 — Opt-in thử nghiệm)")
        self.log_chk = QCheckBox("Tự động ghi nhật ký phiên CSV (logs/)")

        grid.addWidget(self.audio_chk, 2, 0, 1, 2)
        grid.addWidget(self.overlay_chk, 3, 0, 1, 2)
        grid.addWidget(self.tech_chk, 4, 0, 1, 2)
        grid.addWidget(self.head_chk, 5, 0, 1, 2)
        grid.addWidget(self.log_chk, 6, 0, 1, 2)
        p_lay.addLayout(grid)

        btn_row = QHBoxLayout()
        self.save_btn = QPushButton("Lưu cài đặt")
        self.save_btn.setProperty("variant", "primary")
        self.save_btn.clicked.connect(self.save_preferences)
        self.reset_btn = QPushButton("Khôi phục mặc định")
        self.reset_btn.clicked.connect(self.reset_defaults)
        btn_row.addWidget(self.save_btn)
        btn_row.addWidget(self.reset_btn)
        btn_row.addStretch(1)
        p_lay.addLayout(btn_row)
        root.addWidget(pref_card)

        # === Audio Test Card (Canonical AlertSystem) ===
        aud_card = QFrame()
        aud_card.setProperty("card", True)
        a_lay = QVBoxLayout(aud_card)
        a_lay.setContentsMargins(14, 12, 14, 12)
        a_lay.setSpacing(8)
        t2 = QLabel("Nghe thử âm thanh cảnh báo (Canonical AlertSystem)")
        t2.setProperty("heading", True)
        a_lay.addWidget(t2)

        arow = QHBoxLayout()
        for lbl, lvl in (
            ("Cấp 1 — Nhắc nhở", 1),
            ("Cấp 2 — Nguy hiểm", 2),
            ("Cấp 3 — Khẩn cấp", 3),
            ("Cảnh báo hướng đầu", HEAD_DISTRACTION_AUDIO_KEY),
        ):
            b = QPushButton(lbl)
            b.clicked.connect(lambda _chk=False, lv=lvl: self._preview_sound(lv))
            arow.addWidget(b)
        arow.addStretch(1)
        a_lay.addLayout(arow)
        self.aud_status = QLabel("Nhấn nút để kiểm tra mẫu âm thanh bằng động cơ cảnh báo chuẩn.")
        self.aud_status.setStyleSheet(f"color: {TOKENS.text_muted}; font-size: 12px; background: transparent;")
        a_lay.addWidget(self.aud_status)
        root.addWidget(aud_card)

        # === Read-Only Frozen Scientific Spec & Privacy Card ===
        spec_card = QFrame()
        spec_card.setProperty("card", True)
        s_lay = QVBoxLayout(spec_card)
        s_lay.setContentsMargins(14, 12, 14, 12)
        s_lay.setSpacing(6)
        t3 = QLabel("Thông số thuật toán đã đóng băng (Chỉ đọc) & Quyền riêng tư")
        t3.setProperty("heading", True)
        s_lay.addWidget(t3)

        spec_txt = QLabel(
            "• Eye ROI: R0 (padding_scale=1.60, roll_alignment=True) | Preprocessing: 48×48 HOG (800-dim, raw [0,1])\n"
            "• Frozen Linear SVM: C=0.01, threshold=0.0, SHA-256 db0c26d84066fb59…\n"
            "• Eye Calibration: C1 (lọc đối xứng 2 mắt, góc đầu cực đoan, reset nhắm mắt >=0.45s, kiểm định độ tin cậy)\n"
            "• Hybrid Fusion: H3a (borderline_margin_aware, deep_ear_ratio=0.75, svm_open_veto_margin=0.25, EAR blink owner)\n"
            "• Temporal Eye Thresholds: L1 >= 1.2s | L2 >= 2.0s | L3 >= 4.0s | Recovery >= 0.5s\n"
            "• Head Pose (Experimental P2): Method A (transform_matrix), Yaw 30° / PitchDown 20° / PitchUp 24° / Roll 25° (Roll không kích cảnh báo mặc định), 2.0s\n"
            "• Ưu tiên cảnh báo (AlertArbitrator): Eye L3 > Eye L2 > Eye L1 > Head Distraction (1 worker duy nhất)\n"
            "• Quyền riêng tư: Xử lý 100% cục bộ, không lưu ảnh mặt/ROI mặc định, không gửi dữ liệu camera ra Internet."
        )
        spec_txt.setWordWrap(True)
        spec_txt.setProperty("mono", True)
        spec_txt.setStyleSheet(f"font-size: 11px; color: {TOKENS.text_secondary}; background: transparent;")
        s_lay.addWidget(spec_txt)
        root.addWidget(spec_card)
        root.addStretch(1)

        scroll.setWidget(host)
        outer.addWidget(scroll)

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

    def collect_preferences(self) -> UIPreferences:
        prefs = UIPreferences(
            default_camera_index=int(self.cam_combo.currentData() or 0),
            enable_audio=self.audio_chk.isChecked(),
            audio_volume_scale=round(self.vol_slider.value() / 100.0, 2),
            show_overlay=self.overlay_chk.isChecked(),
            technical_mode=self.tech_chk.isChecked(),
            enable_head_distraction_warning=self.head_chk.isChecked(),
            enable_logging=self.log_chk.isChecked(),
        )
        prefs.validate()
        return prefs

    def save_preferences(self) -> None:
        prefs = self.collect_preferences()
        try:
            prefs.save()
        except OSError as exc:
            self.save_badge.set_badge(f"Lỗi lưu cài đặt: {exc}", "l3")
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
            self.save_badge.set_badge(f"Lỗi lưu cài đặt: {exc}", "l3")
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
        if not enabled:
            self.stop_preview()

    def stop_preview(self) -> None:
        self._preview_timer.stop()
        if self._preview is not None:
            self._preview.close()
            failed = self._preview.backend_error_count
            self._preview = None
            self.aud_status.setText("Lỗi phát âm thanh." if failed else "Đã dừng nghe thử.")
