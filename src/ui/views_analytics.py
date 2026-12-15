"""Screens 3 & 4: Session History & Statistics views (async CSV loading, Matplotlib charts)."""

from __future__ import annotations

import os
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.ui.icons import make_vector_icon
from src.ui.theme import TOKENS
from src.ui.widgets import MetricCard, StatusBadge
from src.ui.worker import SessionHistoryLoader, SessionHistoryRecord


class HistoryView(QWidget):
    """Screen 3: Historical CSV session table, detail inspection, folder open & report export."""

    records_updated = Signal(list)

    def __init__(self, log_dir: str | Path = "logs", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._log_dir = Path(log_dir)
        self._records: list[SessionHistoryRecord] = []
        self._loader: SessionHistoryLoader | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        bar = QHBoxLayout()
        title = QLabel("Lịch sử phiên giám sát (logs/session_*.csv)")
        title.setProperty("heading", True)
        self.status_badge = StatusBadge("Chưa tải", "muted")
        self.refresh_btn = QPushButton("Làm mới")
        self.refresh_btn.setIcon(make_vector_icon("refresh"))
        self.refresh_btn.clicked.connect(self.reload_async)
        self.open_dir_btn = QPushButton("Mở thư mục logs")
        self.open_dir_btn.clicked.connect(self._open_log_folder)
        self.export_btn = QPushButton("Xuất tóm tắt phiên…")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._export_selected_summary)

        bar.addWidget(title)
        bar.addWidget(self.status_badge)
        bar.addStretch(1)
        bar.addWidget(self.refresh_btn)
        bar.addWidget(self.open_dir_btn)
        bar.addWidget(self.export_btn)
        root.addLayout(bar)

        body = QHBoxLayout()
        body.setSpacing(12)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels([
            "Thời điểm bắt đầu",
            "Nguồn",
            "Chế độ",
            "Thời lượng (s)",
            "Chớp mắt",
            "SK Mắt",
            "SK Đầu",
            "Theo dõi OK (%)",
        ])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, 8):
            self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        body.addWidget(self.table, stretch=7)

        detail_card = QFrame()
        detail_card.setProperty("card", True)
        detail_card.setMinimumWidth(275)
        detail_card.setMaximumWidth(340)
        d_lay = QVBoxLayout(detail_card)
        d_lay.setContentsMargins(12, 12, 12, 12)
        d_lay.setSpacing(8)
        d_title = QLabel("Chi tiết phiên đã chọn")
        d_title.setProperty("heading", True)
        self.detail_lbl = QLabel("Chọn một phiên trong bảng để xem chi tiết.")
        self.detail_lbl.setWordWrap(True)
        self.detail_lbl.setProperty("mono", True)
        self.detail_lbl.setStyleSheet(f"font-size: 12px; color: {TOKENS.text_secondary}; background: transparent;")
        d_lay.addWidget(d_title)
        d_lay.addWidget(self.detail_lbl)
        d_lay.addStretch(1)
        body.addWidget(detail_card, stretch=3)

        root.addLayout(body, stretch=1)

    @property
    def records(self) -> list[SessionHistoryRecord]:
        return list(self._records)

    def reload_async(self) -> None:
        if self._loader is not None:
            return
        self.status_badge.set_badge("Đang tải nhật ký…", "accent")
        self.refresh_btn.setEnabled(False)
        loader = SessionHistoryLoader(self._log_dir, parent=self)
        loader.loaded.connect(self.set_records)
        loader.failed.connect(self._on_load_failed)
        loader.finished.connect(self._loading_finished)
        loader.finished.connect(loader.deleteLater)
        self._loader = loader
        loader.start()

    def cancel_loading(self) -> bool:
        if self._loader is None:
            return True
        self._loader.requestInterruption()
        return self._loader.wait(1000)

    def _loading_finished(self) -> None:
        self._loader = None
        self.refresh_btn.setEnabled(True)

    def set_records(self, records: list[SessionHistoryRecord]) -> None:
        self._records = list(records)
        self.records_updated.emit(self._records)
        self.refresh_btn.setEnabled(True)
        self.table.setRowCount(0)
        if not self._records:
            self.status_badge.set_badge("Chưa có phiên nào", "muted")
            self.detail_lbl.setText("Thư mục logs hiện chưa có tệp session_*.csv nào.\nHãy chạy một phiên giám sát hoặc phân tích video.")
            self.export_btn.setEnabled(False)
            return

        self.status_badge.set_badge(f"{len(self._records)} phiên", "ok")
        self.table.setRowCount(len(self._records))
        for r_idx, rec in enumerate(self._records):
            vals = [
                rec.created_at or rec.session_id,
                "Camera" if rec.source_type == "webcam" else ("Video" if rec.source_type == "video" else rec.source_type),
                rec.active_mode.upper(),
                f"{rec.duration_sec:.1f}",
                str(rec.blink_count),
                str(rec.eye_episodes),
                str(rec.head_episodes),
                f"{rec.tracking_ok_pct:.1f}%",
            ]
            for c_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c_idx >= 3:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(r_idx, c_idx, item)
        self.table.selectRow(0)

    def _on_load_failed(self, msg: str) -> None:
        self.refresh_btn.setEnabled(True)
        self.status_badge.set_badge("Lỗi đọc logs", "l3")
        self.detail_lbl.setText(f"Không thể đọc thư mục nhật ký:\n{msg}")

    def _on_selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self._records):
            self.export_btn.setEnabled(False)
            return
        rec = self._records[rows[0].row()]
        self.export_btn.setEnabled(True)
        self.detail_lbl.setText(
            f"Mã phiên     : {rec.session_id}\n"
            f"Thời điểm    : {rec.created_at}\n"
            f"Loại nguồn   : {rec.source_type}\n"
            f"Chế độ       : {rec.active_mode.upper()}\n"
            f"Thời lượng   : {rec.duration_sec:.1f}s ({rec.row_count} dòng log)\n"
            f"Theo dõi OK  : {rec.tracking_ok_pct:.1f}%\n"
            f"Chớp mắt     : {rec.blink_count}\n"
            f"SK Mắt (L1+) : {rec.eye_episodes}\n"
            f"SK Hướng đầu : {rec.head_episodes}\n"
            f"Mẫu L1/L2/L3 : {rec.l1_rows} / {rec.l2_rows} / {rec.l3_rows}\n"
            f"Mẫu lệch đầu : {rec.head_warn_rows}\n"
            f"Tệp CSV      : {Path(rec.csv_path).name}"
        )

    def _open_log_folder(self) -> None:
        self._log_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._log_dir.resolve())))

    def _export_selected_summary(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self._records):
            return
        rec = self._records[rows[0].row()]
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Xuất báo cáo tóm tắt phiên",
            f"{rec.session_id}_summary.txt",
            "Text (*.txt)",
        )
        if not dest:
            return
        try:
            Path(dest).write_text(self.detail_lbl.text() + "\n", encoding="utf-8")
        except OSError as exc:
            self.status_badge.set_badge(f"Lỗi xuất báo cáo: {exc}", "l3")


class StatisticsView(QWidget):
    """Screen 4: Real-log session statistics & Matplotlib EAR/Head-Pose timelines (zero fake data)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._records: list[SessionHistoryRecord] = []
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        top = QHBoxLayout()
        title = QLabel("Thống kê phiên & Biểu đồ chuỗi thời gian")
        title.setProperty("heading", True)
        self.session_combo = QComboBox()
        self.session_combo.setMinimumWidth(240)
        self.session_combo.currentIndexChanged.connect(self._render_charts)
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(QLabel("Phiên hiển thị:"))
        top.addWidget(self.session_combo)
        root.addLayout(top)

        # KPI Row
        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(8)
        self.k_sessions = MetricCard("Tổng số phiên", "0")
        self.k_duration = MetricCard("Tổng thời lượng", "0.0s")
        self.k_avail = MetricCard("Tracking OK TB", "—")
        self.k_alerts = MetricCard("Tổng SK Mắt / Đầu", "0 / 0")
        kpi_grid.addWidget(self.k_sessions, 0, 0)
        kpi_grid.addWidget(self.k_duration, 0, 1)
        kpi_grid.addWidget(self.k_avail, 0, 2)
        kpi_grid.addWidget(self.k_alerts, 0, 3)
        root.addLayout(kpi_grid)

        # Matplotlib Canvas (reuses existing matplotlib installation, zero new chart dependency)
        chart_card = QFrame()
        chart_card.setProperty("card", True)
        c_lay = QVBoxLayout(chart_card)
        c_lay.setContentsMargins(8, 8, 8, 8)
        self.figure = Figure(figsize=(10, 4.8), dpi=100, facecolor=TOKENS.card_bg)
        self.mpl_canvas = FigureCanvasQTAgg(self.figure)
        c_lay.addWidget(self.mpl_canvas)
        root.addWidget(chart_card, stretch=1)

        note = QLabel(
            "Lưu ý khoa học: Không tính Accuracy/F1 cho phiên webcam không có nhãn ground truth. "
            "Số liệu thực nghiệm định lượng độc lập nằm trong artifacts/evaluation/."
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {TOKENS.text_muted}; font-size: 11px;")
        root.addWidget(note)

    def set_records(self, records: list[SessionHistoryRecord]) -> None:
        self._records = list(records)
        self.session_combo.blockSignals(True)
        self.session_combo.clear()
        for r in self._records:
            self.session_combo.addItem(f"{r.session_id} ({r.source_type}, {r.duration_sec:.0f}s)")
        self.session_combo.blockSignals(False)

        total_dur = sum(r.duration_sec for r in self._records)
        total_eye = sum(r.eye_episodes for r in self._records)
        total_head = sum(r.head_episodes for r in self._records)
        avg_trk = (sum(r.tracking_ok_pct for r in self._records) / len(self._records)) if self._records else None

        self.k_sessions.set_value(str(len(self._records)))
        self.k_duration.set_value(f"{total_dur:.1f}s")
        self.k_avail.set_value(f"{avg_trk:.1f}%" if avg_trk is not None else "—")
        self.k_alerts.set_value(f"{total_eye} / {total_head}")
        self._render_charts()

    def _render_charts(self) -> None:
        self.figure.clear()
        if not self._records:
            ax = self.figure.add_subplot(111, facecolor=TOKENS.surface_bg)
            ax.text(
                0.5,
                0.5,
                "Chưa có dữ liệu phiên trong logs/.\nHãy chạy giám sát trực tiếp hoặc phân tích video để xem thống kê.",
                ha="center",
                va="center",
                color=TOKENS.text_muted,
                fontsize=11,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(TOKENS.border)
            self.mpl_canvas.draw_idle()
            return

        idx = max(0, min(self.session_combo.currentIndex(), len(self._records) - 1))
        rec = self._records[idx]

        ax1 = self.figure.add_subplot(2, 2, 1, facecolor=TOKENS.surface_bg)
        ax2 = self.figure.add_subplot(2, 2, 2, facecolor=TOKENS.surface_bg)
        ax3 = self.figure.add_subplot(2, 1, 2, facecolor=TOKENS.surface_bg)

        for ax in (ax1, ax2, ax3):
            ax.tick_params(colors=TOKENS.text_secondary, labelsize=8.5)
            for sp in ax.spines.values():
                sp.set_color(TOKENS.border)
            ax.grid(True, linestyle="--", alpha=0.25, color="#64748B")

        # Plot 1: Alert level distribution across all loaded sessions
        l1 = sum(r.l1_rows for r in self._records)
        l2 = sum(r.l2_rows for r in self._records)
        l3 = sum(r.l3_rows for r in self._records)
        hw = sum(r.head_warn_rows for r in self._records)
        cats = ["Mắt L1", "Mắt L2", "Mắt L3", "Hướng đầu"]
        vals = [l1, l2, l3, hw]
        cols = [TOKENS.warn_l1, TOKENS.warn_l2, TOKENS.danger_l3, "#38BDF8"]
        ax1.bar(cats, vals, color=cols, width=0.55)
        ax1.set_ylim(0, max(1, max(vals) * 1.1))
        ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax1.set_title("Phân bố mẫu cảnh báo theo cấp (tất cả phiên)", color=TOKENS.text_primary, fontsize=9.5, fontweight="bold")
        ax1.set_ylabel("Số mẫu log", color=TOKENS.text_secondary, fontsize=8.5)

        # Plot 2: Selected session EAR timeline
        if any(e is not None for e in rec.ear_series):
            ax2.plot(rec.ts_series, rec.ear_series, color="#10B981", linewidth=1.3, label="EAR TB")
            ax2.legend(loc="upper right", frameon=False, labelcolor=TOKENS.text_secondary, fontsize=8)
        else:
            ax2.text(0.5, 0.5, "Không có dữ liệu EAR", ha="center", va="center", color=TOKENS.text_muted, transform=ax2.transAxes)
        ax2.set_title(f"Chuỗi thời gian EAR — {rec.session_id}", color=TOKENS.text_primary, fontsize=9.5, fontweight="bold")
        ax2.set_xlabel("Thời gian (s)", color=TOKENS.text_secondary, fontsize=8.5)
        ax2.set_ylabel("EAR", color=TOKENS.text_secondary, fontsize=8.5)

        # Plot 3: Selected session Head Pose Yaw & Pitch timeline
        has_yaw = any(y is not None for y in rec.yaw_series)
        has_pitch = any(p is not None for p in rec.pitch_series)
        if has_yaw or has_pitch:
            if has_yaw:
                ax3.plot(rec.ts_series, rec.yaw_series, color="#38BDF8", linewidth=1.2, label="Yaw (°)")
            if has_pitch:
                ax3.plot(rec.ts_series, rec.pitch_series, color="#F59E0B", linewidth=1.2, label="Pitch (°)")
            ax3.axhline(0.0, color="#64748B", linewidth=0.8, linestyle=":")
            ax3.legend(loc="upper right", frameon=False, labelcolor=TOKENS.text_secondary, fontsize=8)
        else:
            ax3.text(0.5, 0.5, "Không có dữ liệu góc hướng đầu trong log phiên này", ha="center", va="center", color=TOKENS.text_muted, transform=ax3.transAxes)
        ax3.set_title("Chuỗi thời gian hướng đầu tương đối (Yaw / Pitch)", color=TOKENS.text_primary, fontsize=9.5, fontweight="bold")
        ax3.set_xlabel("Thời gian (s)", color=TOKENS.text_secondary, fontsize=8.5)
        ax3.set_ylabel("Góc (°)", color=TOKENS.text_secondary, fontsize=8.5)

        self.figure.tight_layout(pad=1.3)
        self.mpl_canvas.draw_idle()
