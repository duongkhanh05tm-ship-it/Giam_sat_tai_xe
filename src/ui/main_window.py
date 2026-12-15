"""Main PySide6 Desktop Monitoring Window (5 Screens, Compact Sidebar, Clean Shutdown)."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.localization import APP_TITLE_VI, WINDOW_TITLE_VI
from src.ui.icons import make_vector_icon
from src.ui.preferences import UIPreferences
from src.ui.theme import TOKENS, build_dark_stylesheet, ensure_vietnamese_fonts_loaded
from src.ui.views_analytics import HistoryView, StatisticsView
from src.ui.views_monitoring import LiveMonitoringView, VideoAnalysisView
from src.ui.views_settings import SettingsView
from src.ui.widgets import StatusBadge


class MainWindow(QMainWindow):
    """Unified single-window PySide6 Desktop Monitoring Dashboard (DMS-UI-01)."""

    NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
        ("live", "Giám sát trực tiếp", "camera"),
        ("video", "Phân tích video", "video"),
        ("history", "Lịch sử phiên", "history"),
        ("stats", "Thống kê", "chart"),
        ("settings", "Cài đặt", "settings"),
    )

    def __init__(
        self,
        config: BaselineConfig | None = None,
        prefs: UIPreferences | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.base_config = config if config is not None else BaselineConfig.load(DEFAULT_CONFIG_PATH)
        self.prefs = prefs if prefs is not None else UIPreferences.load()

        ensure_vietnamese_fonts_loaded()
        self.setWindowTitle(WINDOW_TITLE_VI)
        self.setMinimumSize(1024, 640)
        self.resize(1366, 768)
        self.setStyleSheet(build_dark_stylesheet())

        self._nav_buttons: dict[str, QPushButton] = {}
        self._is_preview_fullscreen = False
        self._build_ui()
        self._setup_shortcuts()
        self.switch_screen("live")

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        shell = QHBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        # === Compact Left Navigation Sidebar ===
        self.sidebar = QFrame()
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setFixedWidth(205)
        sb_lay = QVBoxLayout(self.sidebar)
        sb_lay.setContentsMargins(10, 14, 10, 12)
        sb_lay.setSpacing(6)

        brand = QLabel(APP_TITLE_VI)
        brand.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {TOKENS.text_primary}; padding: 4px 6px; background: transparent;")
        sub = QLabel("Nhóm 13 • Hybrid H3a + C1")
        sub.setStyleSheet(f"font-size: 11px; color: {TOKENS.text_muted}; padding: 0px 6px 10px 6px; background: transparent;")
        sb_lay.addWidget(brand)
        sb_lay.addWidget(sub)

        for key, label, icon_name in self.NAV_ITEMS:
            btn = QPushButton(label)
            btn.setProperty("navButton", True)
            btn.setProperty("active", False)
            btn.setIcon(make_vector_icon(icon_name, TOKENS.text_secondary, 18))
            btn.setIconSize(QSize(18, 18))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _chk=False, k=key: self.switch_screen(k))
            sb_lay.addWidget(btn)
            self._nav_buttons[key] = btn

        sb_lay.addStretch(1)
        foot = QLabel("Phím tắt:\n[F11] Toàn màn hình\n[C] Hiệu chuẩn lại")
        foot.setStyleSheet(f"font-size: 11px; color: {TOKENS.text_muted}; padding: 6px; background: transparent;")
        sb_lay.addWidget(foot)
        shell.addWidget(self.sidebar)

        # === Right Main Column: Header + Stacked 5 Screens ===
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        self.header = QFrame()
        self.header.setObjectName("TopHeader")
        self.header.setFixedHeight(50)
        h_lay = QHBoxLayout(self.header)
        h_lay.setContentsMargins(16, 6, 16, 6)
        self.header_title = QLabel("Giám sát trực tiếp")
        self.header_title.setStyleSheet(f"font-size: 15px; font-weight: 600; color: {TOKENS.text_primary}; background: transparent;")
        self.session_pill = StatusBadge("Chưa bắt đầu", "muted")
        h_lay.addWidget(self.header_title)
        h_lay.addStretch(1)
        h_lay.addWidget(self.session_pill)
        right_col.addWidget(self.header)

        self.stack = QStackedWidget()
        self.live_view = LiveMonitoringView(
            self.base_config,
            self.prefs,
            before_start_hook=self._stop_video_if_running,
        )
        self.video_view = VideoAnalysisView(
            self.base_config,
            self.prefs,
            before_start_hook=self._stop_live_if_running,
        )
        self.history_view = HistoryView(self.base_config.log_dir)
        self.stats_view = StatisticsView()
        self.settings_view = SettingsView(self.base_config, self.prefs)
        self.settings_view.session_active = lambda: self.live_view.is_running or self.video_view.is_running
        self._closing = False

        self.stack.addWidget(self.live_view)
        self.stack.addWidget(self.video_view)
        self.stack.addWidget(self.history_view)
        self.stack.addWidget(self.stats_view)
        self.stack.addWidget(self.settings_view)

        # Wire cross-screen signals cleanly
        self.live_view.session_status_changed.connect(self._update_header_status)
        self.video_view.session_status_changed.connect(self._update_header_status)
        self.live_view.fullscreen_requested.connect(self.toggle_preview_fullscreen)
        self.live_view.session_completed.connect(lambda _s: self._refresh_analytics_data())
        self.video_view.session_completed.connect(lambda _s: self._refresh_analytics_data())
        self.history_view.records_updated.connect(self.stats_view.set_records)
        self.settings_view.preferences_changed.connect(self._on_preferences_changed)

        right_col.addWidget(self.stack, stretch=1)
        shell.addLayout(right_col, stretch=1)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("F11"), self).activated.connect(self.toggle_preview_fullscreen)
        QShortcut(QKeySequence("Escape"), self).activated.connect(self._exit_preview_fullscreen)
        QShortcut(QKeySequence("C"), self).activated.connect(self.live_view.request_recalibration)

    def switch_screen(self, key: str) -> None:
        idx_map = {k: i for i, (k, _, _) in enumerate(self.NAV_ITEMS)}
        if key not in idx_map:
            return
        self.stack.setCurrentIndex(idx_map[key])
        title_map = {k: lbl for k, lbl, _ in self.NAV_ITEMS}
        self.header_title.setText(title_map[key])
        for k, btn in self._nav_buttons.items():
            btn.setProperty("active", k == key)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        if key in ("history", "stats"):
            self._refresh_analytics_data()

    def _refresh_analytics_data(self) -> None:
        if not self._closing:
            self.history_view.reload_async()

    def _on_preferences_changed(self, prefs: UIPreferences) -> None:
        self.prefs = prefs
        self.live_view.apply_preferences(prefs)
        self.video_view.apply_preferences(prefs)

    def _update_header_status(self, code: str, text: str) -> None:
        level_map = {
            "IDLE": "muted",
            "OPENING": "accent",
            "CALIBRATING": "accent",
            "MONITORING": "ok",
            "STOPPING": "amber",
            "ERROR": "l3",
        }
        self.session_pill.set_badge(text, level_map.get(code, "muted"))

    def _stop_live_if_running(self) -> bool:
        self.settings_view.stop_preview()
        return self._check_stopped(self.live_view.stop_monitoring(wait_ms=250))

    def _stop_video_if_running(self) -> bool:
        self.settings_view.stop_preview()
        return self._check_stopped(self.video_view.stop_analysis(wait_ms=250))

    def _check_stopped(self, stopped: bool) -> bool:
        if not stopped:
            self._update_header_status("STOPPING", "Đang dừng phiên trước, vui lòng thử lại.")
        return stopped

    def toggle_preview_fullscreen(self) -> None:
        self._is_preview_fullscreen = not self._is_preview_fullscreen
        self.sidebar.setVisible(not self._is_preview_fullscreen)
        self.header.setVisible(not self._is_preview_fullscreen)
        self.live_view.side_scroll.setVisible(not self._is_preview_fullscreen)
        if self._is_preview_fullscreen:
            self.showFullScreen()
        else:
            self.showNormal()

    def _exit_preview_fullscreen(self) -> None:
        if self._is_preview_fullscreen:
            self.toggle_preview_fullscreen()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._closing = True
        self.settings_view.stop_preview()
        history_done = self.history_view.cancel_loading()
        live_done = self.live_view.stop_monitoring(wait_ms=1000)
        video_done = self.video_view.stop_analysis(wait_ms=1000)
        if not self._check_stopped(history_done and live_done and video_done):
            self._closing = False
            event.ignore()
            return
        super().closeEvent(event)
