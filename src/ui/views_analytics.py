"""Session browser and plots over the bounded, asynchronously loaded CSV summaries."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PySide6.QtCore import QSignalBlocker, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog, QGridLayout, QHBoxLayout, QHeaderView, QSizePolicy,
    QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from src.ui.theme import TOKENS
from src.ui.widgets import (
    MetricCard, Selector, StatusBadge, button, divider, format_duration, icon_label,
    label, panel, vertical_scroll,
)
from src.ui.worker import SessionHistoryLoader, SessionHistoryRecord


def _time(record):
    if not record.created_at:
        return "Chưa rõ thời điểm"
    try:
        return datetime.fromisoformat(record.created_at).strftime("%d/%m/%Y  %H:%M:%S")
    except ValueError:
        return record.created_at


def _source(record):
    return {"webcam": "Camera", "video": "Video"}.get(record.source_type, "Khác")


def _summary(record):
    return "\n".join((
        f"Phiên {record.session_id}",
        f"Thời điểm bắt đầu  ·  {_time(record)}",
        f"Nguồn  ·  {_source(record)}",
        f"Chế độ  ·  {record.active_mode.upper()}",
        f"Thời lượng  ·  {record.duration_sec:.1f} giây",
        f"Số mẫu nhật ký  ·  {record.row_count}",
        f"Mẫu theo dõi được  ·  {record.tracking_ok_pct:.1f}%",
        f"Số lần chớp mắt  ·  {record.blink_count}",
        f"Sự kiện mắt  ·  {record.eye_episodes}",
        f"Sự kiện hướng đầu  ·  {record.head_episodes}",
        f"Mẫu cảnh báo mắt cấp 1 / 2 / 3  ·  {record.l1_rows} / {record.l2_rows} / {record.l3_rows}",
        f"Mẫu cảnh báo hướng đầu  ·  {record.head_warn_rows}",
        f"Tệp  ·  {Path(record.csv_path).name}",
    )) + "\n"


def _empty_state(icon, title, hint):
    container, box = panel()
    box.setAlignment(Qt.AlignmentFlag.AlignCenter)
    for item in (icon_label(icon, 40), label(title, "heading"), label(hint, "caption", wrap=True)):
        box.addWidget(item, alignment=Qt.AlignmentFlag.AlignHCenter)
    return container


class HistoryView(QWidget):
    records_updated = Signal(list)

    def __init__(self, log_dir: str | Path = "logs", parent=None):
        super().__init__(parent)
        self._log_dir = Path(log_dir)
        self._records: list[SessionHistoryRecord] = []
        self._visible_records = []
        self._loader: SessionHistoryLoader | None = None
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 0, 22, 20)
        root.setSpacing(16)
        bar = QHBoxLayout()
        bar.setSpacing(10)
        self.source_filter = Selector("Lọc theo nguồn")
        self.source_filter.setMinimumWidth(160)
        for text, key in (("Tất cả nguồn", None), ("Camera", "webcam"), ("Video", "video")):
            self.source_filter.addItem(text, key)
        self.source_filter.currentIndexChanged.connect(self._filter)
        self.status_badge = StatusBadge("Chưa tải")
        self.refresh_btn = button("Làm mới", self.reload_async, "refresh")
        self.open_dir_btn = button("Mở thư mục", self._open_log_folder, "folder")
        self.export_btn = button("Xuất tóm tắt", self._export_selected_summary, "export", "primary")
        self.export_btn.setEnabled(False)
        bar.addWidget(self.source_filter)
        bar.addWidget(self.status_badge)
        bar.addStretch()
        for control in (self.refresh_btn, self.open_dir_btn, self.export_btn):
            bar.addWidget(control)
        root.addLayout(bar)

        self.pages = QStackedWidget()
        self.empty = _empty_state("history", "Chưa có phiên phù hợp",
                                  "Chọn nguồn khác hoặc bật ghi nhật ký trong Cài đặt rồi chạy một phiên.")
        self.pages.addWidget(self.empty)
        content = QWidget()
        body = QHBoxLayout(content)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(14)
        self.table = QTableWidget(0, 5)
        self.table.setAccessibleName("Danh sách phiên giám sát")
        self.table.setHorizontalHeaderLabels(["Bắt đầu", "Nguồn", "Thời lượng", "Sự kiện mắt", "Sự kiện đầu"])
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(46)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        body.addWidget(self.table, 1)
        card, detail = panel(padding=16, spacing=10)
        self.detail_time = label("—", "heading")
        detail.addWidget(self.detail_time)
        self.detail_source = label("—", "caption")
        detail.addWidget(self.detail_source)
        detail.addWidget(divider())
        metrics = QGridLayout()
        metrics.setVerticalSpacing(15)
        self.metrics = []
        for i, (title, icon) in enumerate((("Thời lượng", "timer"), ("Chớp mắt", "eye"),
                                           ("Sự kiện mắt", "alert"), ("Sự kiện đầu", "face"))):
            metric = MetricCard(title, icon=icon, grouped=True)
            metrics.addWidget(metric, i // 2, i % 2)
            self.metrics.append(metric)
        detail.addLayout(metrics)
        detail.addWidget(divider())
        detail.addWidget(label("Mẫu nhật ký", "heading"))
        self.sample_values = []
        for name in ("Tổng số mẫu", "Theo dõi được", "Mắt cấp 1 / 2 / 3", "Cảnh báo hướng đầu"):
            row = QHBoxLayout()
            row.addWidget(label(name, "caption"), 1)
            value = label("—", "mono")
            row.addWidget(value)
            self.sample_values.append(value)
            detail.addLayout(row)
        detail.addStretch()
        detail.addWidget(divider())
        detail.addWidget(label("Tệp dữ liệu", "caption"))
        self.filename = label("", "body", wrap=True)
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        detail.addWidget(self.filename)
        scroll = vertical_scroll(card)
        scroll.setFixedWidth(304)
        body.addWidget(scroll)
        self.pages.addWidget(content)
        root.addWidget(self.pages, 1)
        root.addWidget(label("Hiển thị tối đa 100 phiên gần nhất. Tỷ lệ theo dõi tính trên số mẫu đã ghi.", "caption"))

    @property
    def records(self):
        return list(self._records)

    def reload_async(self):
        if self._loader is not None:
            return
        self.status_badge.set_badge("Đang tải…", "accent")
        self.refresh_btn.setEnabled(False)
        loader = SessionHistoryLoader(self._log_dir, parent=self)
        loader.loaded.connect(self.set_records)
        loader.failed.connect(self._on_load_failed)
        loader.finished.connect(self._loading_finished)
        loader.finished.connect(loader.deleteLater)
        self._loader = loader
        loader.start()

    def cancel_loading(self):
        if self._loader is None:
            return True
        self._loader.requestInterruption()
        return self._loader.wait(1000)

    def _loading_finished(self):
        self._loader = None
        self.refresh_btn.setEnabled(True)

    def set_records(self, records):
        self.status_badge.setToolTip("")
        self._records = list(records)
        self._filter()
        self.records_updated.emit(self._records)

    def _selected(self):
        rows = self.table.selectionModel().selectedRows()
        if rows and rows[0].row() < len(self._visible_records):
            return self._visible_records[rows[0].row()]
        return None

    def _filter(self):
        selected = self._selected()
        source = self.source_filter.currentData()
        self._visible_records = [r for r in self._records if not source or r.source_type == source]
        count = len(self._visible_records)
        self.status_badge.set_badge(f"{count} phiên", "accent" if count else "muted")
        self.pages.setCurrentIndex(1 if count else 0)
        with QSignalBlocker(self.table):
            self.table.clearContents()
            self.table.setRowCount(count)
            index = 0
            for row, record in enumerate(self._visible_records):
                if selected and record.csv_path == selected.csv_path:
                    index = row
                values = (_time(record), _source(record), format_duration(record.duration_sec),
                          str(record.eye_episodes), str(record.head_episodes))
                for col, value in enumerate(values):
                    cell = QTableWidgetItem(value)
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.table.setItem(row, col, cell)
            if count:
                self.table.selectRow(index)
        self._on_selection_changed()

    def _on_load_failed(self, message):
        self.status_badge.set_badge("Lỗi đọc nhật ký", "l3")
        self.status_badge.setToolTip(message)

    def _on_selection_changed(self):
        rec = self._selected()
        self.export_btn.setEnabled(rec is not None)
        if rec is None:
            return
        self.detail_time.setText(_time(rec))
        self.detail_source.setText(f"{_source(rec)}  ·  {rec.active_mode.upper()}")
        values = (format_duration(rec.duration_sec), rec.blink_count, rec.eye_episodes, rec.head_episodes)
        for metric, value in zip(self.metrics, values):
            metric.set_value(str(value))
        samples = (rec.row_count, f"{rec.tracking_ok_pct:.1f}%",
                   f"{rec.l1_rows} / {rec.l2_rows} / {rec.l3_rows}", rec.head_warn_rows)
        for widget, value in zip(self.sample_values, samples):
            widget.setText(str(value))
        self.filename.setText(Path(rec.csv_path).name)
        self.filename.setToolTip(rec.csv_path)

    def _open_log_folder(self):
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._log_dir.resolve()))):
                raise OSError("Không mở được thư mục.")
        except OSError as exc:
            self.status_badge.set_badge("Lỗi mở thư mục", "l3")
            self.status_badge.setToolTip(str(exc))

    def _export_selected_summary(self):
        record = self._selected()
        if record is None:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Xuất tóm tắt phiên",
                                              f"{Path(record.csv_path).stem}_tom_tat.txt", "Văn bản (*.txt)")
        if dest:
            try:
                Path(dest).write_text(_summary(record), encoding="utf8")
                self.status_badge.set_badge("Đã xuất tệp", "ok")
            except OSError as exc:
                self.status_badge.set_badge("Lỗi xuất tệp", "l3")
                self.status_badge.setToolTip(str(exc))


class StatisticsView(QWidget):
    """One reusable figure. Global cards and per-session plots have explicit scopes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._records: list[SessionHistoryRecord] = []
        self._plotted = None
        self._draw_pending = False
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 0, 22, 18)
        root.setSpacing(12)
        self.scope = label("Tất cả phiên", "heading")
        root.addWidget(self.scope)
        row = QHBoxLayout()
        row.setSpacing(12)
        self.k_duration = MetricCard("Tổng thời lượng", icon="timer")
        self.k_avail = MetricCard("Theo dõi TB mỗi phiên", icon="eye")
        self.k_alerts = MetricCard("Sự kiện mắt", icon="alert")
        self.k_head = MetricCard("Sự kiện hướng đầu", icon="face")
        for metric in (self.k_duration, self.k_avail, self.k_alerts, self.k_head):
            row.addWidget(metric, 1)
        root.addLayout(row)
        selection = QHBoxLayout()
        selection.addWidget(label("Chi tiết phiên", "heading"))
        self.detail = label("", "caption")
        selection.addWidget(self.detail)
        selection.addStretch()
        self.session_combo = Selector("Phiên hiển thị")
        self.session_combo.setMinimumWidth(336)
        self.session_combo.currentIndexChanged.connect(self._render_charts)
        selection.addWidget(self.session_combo)
        root.addLayout(selection)
        self.pages = QStackedWidget()
        self.pages.addWidget(_empty_state("chart", "Chưa có dữ liệu thống kê",
                                           "Bật ghi nhật ký rồi chạy một phiên để xem biểu đồ."))
        chart, layout = panel(padding=4)
        self.figure = Figure(figsize=(10, 4.8), dpi=100, facecolor=TOKENS.card_bg)
        self.mpl_canvas = FigureCanvasQTAgg(self.figure)
        self.mpl_canvas.setAccessibleName("Mẫu cảnh báo, độ mở mắt và góc đầu theo thời gian")
        self.mpl_canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        layout.addWidget(self.mpl_canvas)
        self.pages.addWidget(chart)
        root.addWidget(self.pages, 1)
        root.addWidget(label("Một sự kiện có thể gồm nhiều mẫu cảnh báo. Đường ngắt quãng tại các mẫu thiếu dữ liệu.",
                             "caption"))
        self.set_records([])

    def set_records(self, records):
        if records and self._records == records:
            return
        previous = self.session_combo.currentData()
        self._records = list(records)
        with QSignalBlocker(self.session_combo):
            self.session_combo.clear()
            for record in records:
                self.session_combo.addItem(
                    f"{_time(record)}  ·  {_source(record)}  ·  {format_duration(record.duration_sec)}",
                    record.csv_path)
            self.session_combo.setCurrentIndex(max(0, self.session_combo.findData(previous)))
        self.session_combo.setEnabled(bool(records))
        self.pages.setCurrentIndex(1 if records else 0)
        self.scope.setText(f"Tổng hợp  ·  {len(records)} phiên")
        self.k_duration.set_value(format_duration(sum(r.duration_sec for r in records)) if records else "—")
        tracked = [r.tracking_ok_pct for r in records if r.row_count]
        self.k_avail.set_value(f"{sum(tracked) / len(tracked):.1f}%" if tracked else "—")
        self.k_alerts.set_value(str(sum(r.eye_episodes for r in records)) if records else "—")
        self.k_head.set_value(str(sum(r.head_episodes for r in records)) if records else "—")
        self._render_charts()

    @staticmethod
    def _message(ax, text):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(.5, .5, text, ha="center", va="center", transform=ax.transAxes,
                color=TOKENS.text_secondary, fontsize=10)

    def _render_charts(self):
        index = self.session_combo.currentIndex()
        record = self._records[index] if 0 <= index < len(self._records) else None
        if self._plotted == record:
            return
        self.figure.clear()
        self._plotted = record
        self._draw_pending = False
        if record is None:
            self.detail.clear()
            return
        self.detail.setText(f"   {record.eye_episodes} sự kiện mắt  ·  {record.head_episodes} sự kiện đầu")
        grid = self.figure.add_gridspec(2, 2, width_ratios=(1, 2.2), hspace=.65, wspace=.28,
                                        left=.075, right=.97, bottom=.16, top=.87)
        levels = self.figure.add_subplot(grid[:, 0])
        ear = self.figure.add_subplot(grid[0, 1])
        angles = self.figure.add_subplot(grid[1, 1], sharex=ear)
        for ax, title in ((levels, "Mẫu cảnh báo"), (ear, "Độ mở mắt (EAR)"), (angles, "Hướng đầu (°)")):
            ax.set_facecolor(TOKENS.card_bg)
            ax.set_axisbelow(True)
            ax.set_title(title, color=TOKENS.text_primary, loc="left", fontsize=11, weight="bold", pad=11)
            ax.tick_params(colors=TOKENS.text_secondary, labelsize=9, length=0, pad=6)
            ax.grid(axis="x" if ax is levels else "y", color=TOKENS.border, linewidth=.8)
            for spine in ax.spines.values():
                spine.set_visible(False)

        counts = [record.l1_rows, record.l2_rows, record.l3_rows, record.head_warn_rows]
        if any(counts):
            bars = levels.barh(["Cấp 1", "Cấp 2", "Cấp 3", "Đầu"], counts, height=.36,
                               color=[TOKENS.warn_l1, TOKENS.warn_l2, TOKENS.danger_l3, TOKENS.accent])
            levels.invert_yaxis()
            levels.bar_label(bars, padding=5, color=TOKENS.text_primary, fontsize=10)
            levels.set_xlim(0, max(counts) * 1.32)
            levels.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            levels.set_xlabel("Số mẫu nhật ký", color=TOKENS.text_secondary, fontsize=9, labelpad=7)
        else:
            levels.set_ylim(0, 1)
            self._message(levels, "Không có mẫu cảnh báo" if record.row_count else "Chưa có mẫu nhật ký")

        ts = record.ts_series
        if any(v is not None for v in record.ear_series):
            ear.plot(ts, record.ear_series, color=TOKENS.ok, linewidth=1.55, marker="." if len(ts) < 5 else None)
        else:
            self._message(ear, "Không có mẫu EAR")
        for series, name, color, style in (
            (record.yaw_series, "Quay (Yaw)", TOKENS.accent, "-"),
            (record.pitch_series, "Cúi / ngẩng (Pitch)", TOKENS.warn_l1, "--"),
        ):
            if any(v is not None for v in series):
                angles.plot(ts, series, color=color, label=name, linewidth=1.55,
                            linestyle=style, marker="." if len(ts) < 5 else None)
        if angles.lines:
            angles.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2, borderaxespad=0,
                          frameon=False, labelcolor=TOKENS.text_secondary, fontsize=8.5)
        else:
            self._message(angles, "Không có mẫu hướng đầu")
        if ts and ts[-1] > ts[0]:
            angles.set_xlim(ts[0], ts[-1])
        angles.set_xlabel("Thời gian (giây)", color=TOKENS.text_secondary, fontsize=9, labelpad=6)
        angles.xaxis.set_major_locator(MaxNLocator(7))
        ear.tick_params(labelbottom=False)
        for axis in (ear, angles):
            if axis.lines:
                axis.yaxis.set_major_locator(MaxNLocator(4, prune="both"))
                axis.margins(y=.15)
        self.mpl_canvas.setAccessibleDescription(
            f"{_time(record)}. Số mẫu cảnh báo cấp 1, 2, 3 và hướng đầu lần lượt là "
            + ", ".join(map(str, counts)))
        if self.isVisible():
            self.mpl_canvas.draw_idle()
        else:
            self._draw_pending = True

    def showEvent(self, event):
        super().showEvent(event)
        if self._draw_pending:
            self._draw_pending = False
            self.mpl_canvas.draw_idle()
