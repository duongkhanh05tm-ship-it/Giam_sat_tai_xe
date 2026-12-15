"""Main PySide6 Desktop Monitoring Window (5 Screens, Compact Sidebar, Clean Shutdown)."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QButtonGroup,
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
from src.ui.widgets import StatusBadge, button, divider, icon_label, label


class MainWindow(QMainWindow):
    """Unified single-window PySide6 Desktop Monitoring Dashboard (DMS-UI-02)."""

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
        # The dashboard owns the session and signal connections. A successful
        # close ends this window's lifetime, including when Qt itself stays up.
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.base_config = config if config is not None else BaselineConfig.load(DEFAULT_CONFIG_PATH)
        self.prefs = prefs if prefs is not None else UIPreferences.load()

        ensure_vietnamese_fonts_loaded()
        self.setWindowTitle(WINDOW_TITLE_VI)
        self.setMinimumSize(1024, 640)
        self.resize(1366, 768)
        self.setStyleSheet(build_dark_stylesheet())

        self._nav_buttons: dict[str, QPushButton] = {}
        self._is_preview_fullscreen = False
        self._was_maximized = False
        self._compact = None
        self._build_ui()
        self._setup_shortcuts()
        self.switch_screen("live")

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("Page")
        self.setCentralWidget(central)
        shell = QHBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        self.setWindowIcon(make_vector_icon("brand", size=48))

        self.sidebar = QFrame()
        self.sidebar.setObjectName("Sidebar")
        rail = QVBoxLayout(self.sidebar)
        rail.setContentsMargins(12, 20, 12, 18)
        rail.setSpacing(6)
        brand = QHBoxLayout()
        brand.setContentsMargins(6, 0, 0, 0)
        brand.setSpacing(10)
        brand.addWidget(icon_label("brand", 36))
        identity = QVBoxLayout()
        identity.setSpacing(1)
        title = label(APP_TITLE_VI, "brand")
        subtitle = label("Nhóm 13  ·  Học máy", "caption")
        identity.addWidget(title)
        identity.addWidget(subtitle)
        brand.addLayout(identity, 1)
        rail.addLayout(brand)
        rail.addSpacing(24)
        self._wide_only = [title, subtitle]
        self.nav_group = QButtonGroup(self)
        for index, (key, name, icon) in enumerate(self.NAV_ITEMS):
            if index in (0, 2):
                if index:
                    rail.addSpacing(18)
                section = label("  " + ("THEO DÕI" if index == 0 else "DỮ LIỆU"), "section")
                rail.addWidget(section)
                self._wide_only.append(section)
            if key == "settings":
                rail.addStretch(1)
                rail.addWidget(divider())
                rail.addSpacing(5)
            btn = button(name, lambda k=key: self.switch_screen(k), icon, "nav")
            btn.setCheckable(True)
            btn.setAccessibleName(name)
            btn.setToolTip(f"{name}   Ctrl+{index + 1}")
            btn.setIconSize(QSize(21, 21))
            self.nav_group.addButton(btn)
            rail.addWidget(btn)
            self._nav_buttons[key] = btn

        privacy = QHBoxLayout()
        privacy.setContentsMargins(13, 8, 0, 0)
        shield = icon_label("shield", 19, TOKENS.text_muted)
        shield.setToolTip("Xử lý cục bộ trên máy")
        privacy.addWidget(shield)
        local = label("Xử lý cục bộ", "caption")
        self._wide_only.append(local)
        privacy.addWidget(local, 1)
        rail.addLayout(privacy)
        shell.addWidget(self.sidebar)
        self._set_compact(False)

        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)
        self.header = QFrame()
        self.header.setFixedHeight(76)
        row = QHBoxLayout(self.header)
        row.setContentsMargins(22, 0, 22, 0)
        row.setSpacing(14)
        self.header_title = label("", "title")
        self.session_pill = StatusBadge()
        row.addWidget(self.header_title, 1)
        row.addWidget(self.session_pill)
        expand = button("F11", self.toggle_preview_fullscreen, "expand")
        expand.setToolTip("Toàn màn hình (F11) · Thoát bằng Esc")
        expand.setAccessibleName("Toàn màn hình")
        row.addWidget(expand)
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
        self.live_view.session_status_changed.connect(self._refresh_header)
        self.video_view.session_status_changed.connect(self._refresh_header)
        self.live_view.session_completed.connect(lambda _s: self._refresh_analytics_data())
        self.video_view.session_completed.connect(lambda _s: self._refresh_analytics_data())
        self.history_view.records_updated.connect(self.stats_view.set_records)
        self.settings_view.preferences_changed.connect(self._on_preferences_changed)

        right_col.addWidget(self.stack, stretch=1)
        shell.addLayout(right_col, stretch=1)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("F11"), self).activated.connect(self.toggle_preview_fullscreen)
        QShortcut(QKeySequence("Escape"), self).activated.connect(self._exit_preview_fullscreen)
        QShortcut(QKeySequence("C"), self.live_view).activated.connect(self.live_view.request_recalibration)

    def _set_compact(self, compact: bool):
        if self._compact == compact:
            return
        self._compact = compact
        self.sidebar.setFixedWidth(74 if compact else 218)
        for item in self._wide_only:
            item.setVisible(not compact)
        for index, (key, name, _) in enumerate(self.NAV_ITEMS):
            btn = self._nav_buttons[key]
            btn.setText("" if compact else "  " + name)
            btn.setShortcut(QKeySequence(f"Ctrl+{index + 1}"))
            btn.setProperty("compact", compact)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def resizeEvent(self, event):
        self._set_compact(event.size().width() < 1200)
        super().resizeEvent(event)

    def switch_screen(self, key: str) -> None:
        if key not in self._nav_buttons:
            return
        self.stack.setCurrentIndex(list(self._nav_buttons).index(key))
        self.header_title.setText(self._nav_buttons[key].accessibleName())
        self._nav_buttons[key].setChecked(True)
        if self.focusWidget() in self._nav_buttons.values():
            self._nav_buttons[key].setFocus()
        self._refresh_header()
        if key in ("history", "stats"):
            self._refresh_analytics_data()

    def _refresh_analytics_data(self) -> None:
        if not self._closing:
            self.history_view.reload_async()

    def _on_preferences_changed(self, prefs: UIPreferences) -> None:
        self.prefs = prefs
        self.live_view.apply_preferences(prefs)
        self.video_view.apply_preferences(prefs)

    def _refresh_header(self) -> None:
        """Keep an active monitor visible on every page. Completed results belong to their view."""
        monitors = (self.live_view, self.video_view)
        current = self.stack.currentWidget()
        owner = next((v for v in monitors if v.is_running), current)
        # Only the active preview can replace the header with its own status strip.
        self.header.setVisible(not self._is_preview_fullscreen or owner is not current or current not in monitors)
        if owner in monitors:
            self._update_header_status(*owner.session_status)
        else:
            self.session_pill.hide()

    def _update_header_status(self, code: str, text: str) -> None:
        level_map = {
            "IDLE": "muted",
            "INITIALIZING": "accent",
            "OPENING": "accent",
            "CALIBRATING": "accent",
            "MONITORING": "ok",
            "PAUSED": "amber",
            "DONE": "ok",
            "LOST": "amber",
            "L1": "l1", "L2": "l2", "L3": "l3",
            "STOPPING": "amber",
            "ERROR": "l3",
        }
        self.session_pill.set_badge(text, level_map.get(code, "muted"))
        self.session_pill.show()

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
        self._refresh_header()
        self.live_view.side_scroll.setVisible(not self._is_preview_fullscreen)
        self.video_view.side_scroll.setVisible(not self._is_preview_fullscreen)
        if self._is_preview_fullscreen:
            self._was_maximized = self.isMaximized()
            self.showFullScreen()
        elif self._was_maximized:
            self.showMaximized()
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
