"""Native controls shared across the five desktop screens."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QSizePolicy, QStyle, QStyleOptionButton, QVBoxLayout, QWidget,
)

from src.ui.icons import make_vector_icon
from src.ui.theme import TOKENS


def format_duration(sec: float) -> str:
    minutes, seconds = divmod(max(0, int(sec)), 60)
    hours, minutes = divmod(minutes, 60)
    return (f"{hours:02d}:" if hours else "") + f"{minutes:02d}:{seconds:02d}"


def label(text: str, role: str = "body", *, wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setProperty("role", role)
    widget.setWordWrap(wrap)
    return widget


def icon_label(name: str, size: int = 20, color: str = TOKENS.accent) -> QLabel:
    widget = QLabel()
    widget.setFixedSize(size, size)
    widget.setPixmap(make_vector_icon(name, color, size).pixmap(size, size))
    return widget


def button(text: str, action=None, icon: str = "", variant: str = "normal") -> QPushButton:
    widget = QPushButton(text)
    widget.setProperty("variant", variant)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    if icon:
        color = TOKENS.text_dark if variant == "primary" else TOKENS.text_primary
        widget.setIcon(make_vector_icon(icon, color))
        widget.setIconSize(QSize(18, 18))
    # Never pass clicked(bool) as an optional frame count, wait timeout, or camera ID.
    if action is not None:
        widget.clicked.connect(lambda: action())
    return widget


def divider() -> QFrame:
    line = QFrame()
    line.setProperty("role", "line")
    line.setFixedHeight(1)
    return line


def panel(*, padding: int = 16, spacing: int = 12) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setProperty("card", True)
    box = QVBoxLayout(frame)
    box.setContentsMargins(padding, padding, padding, padding)
    box.setSpacing(spacing)
    return frame, box


def vertical_scroll(content: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    content.setObjectName("ScrollContent")
    area.setWidget(content)
    return area


def set_text(widget: QLabel, text: str) -> None:
    if widget.text() != text:
        widget.setText(text)


class FileNameLabel(QLabel):
    """Elide using the final label width, also when a neighbouring badge changes."""

    def __init__(self):
        super().__init__("Chưa chọn tệp")
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setProperty("role", "body")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_path(self, path):
        self.setAccessibleName(path.name)
        self.setToolTip(str(path))
        self._fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _fit(self):
        if self.accessibleName():
            set_text(self, self.fontMetrics().elidedText(
                self.accessibleName(), Qt.TextElideMode.ElideMiddle, self.contentsRect().width()))


class Selector(QComboBox):
    """Maintain a visible chevron on both Windows and the offscreen backend."""

    def __init__(self, name: str):
        super().__init__()
        self.setAccessibleName(name)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._chevron = make_vector_icon("down", TOKENS.text_secondary, 16)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(4)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        self._chevron.paint(painter, self.width() - 23, (self.height() - 16) // 2, 16, 16)
        painter.end()


class Switch(QCheckBox):
    """Retain native checkbox semantics, focus and keyboard operation."""

    def __init__(self, text: str):
        super().__init__(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event):
        super().paintEvent(event)
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        rect = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, opt, self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        active = self.isChecked()
        painter.setBrush(QColor(TOKENS.accent if active else TOKENS.border_strong))
        painter.drawRoundedRect(QRectF(rect), 10, 10)
        painter.setBrush(QColor(TOKENS.text_dark if active else TOKENS.text_primary))
        painter.drawEllipse(rect.x() + (17 if active else 3), rect.y() + 3, 14, 14)
        painter.end()


class StatusBadge(QLabel):
    """Only change the native style when the semantic state changes."""

    STYLES = {
        "ok": (TOKENS.ok_bg, TOKENS.ok),
        "l1": (TOKENS.warn_l1_bg, TOKENS.warn_l1),
        "l2": (TOKENS.warn_l2_bg, TOKENS.warn_l2),
        "l3": (TOKENS.danger_l3_bg, TOKENS.danger_l3),
        "amber": (TOKENS.warn_l1_bg, TOKENS.warn_l1),
        "accent": (TOKENS.accent_soft, TOKENS.accent_hover),
        "muted": (TOKENS.muted_badge_bg, TOKENS.text_secondary),
    }

    def __init__(self, text: str = "Chưa bắt đầu", level: str = "muted", parent=None):
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedHeight(30)
        self._level = None
        self.set_badge(text, level)

    def set_badge(self, text: str, level: str = "muted") -> None:
        set_text(self, text)
        if self._level == level:
            return
        self._level = level
        bg, fg = self.STYLES[level]
        self.setStyleSheet(
            f"background: {bg}; color: {fg}; border-radius: 7px;"
            "padding: 5px 10px; font-size: 13px; font-weight: 600;"
        )


class MetricCard(QFrame):
    """Readout with a stable numerical baseline, optionally within a group."""

    def __init__(self, title: str, initial: str = "—", *, icon: str = "", grouped: bool = False):
        super().__init__()
        self.setProperty("card", not grouped)
        box = QVBoxLayout(self)
        margin = 0 if grouped else 15
        box.setContentsMargins(margin, margin, margin, margin)
        box.setSpacing(6)
        box.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        row = QHBoxLayout()
        row.setSpacing(7)
        if icon:
            row.addWidget(icon_label(icon, 17))
        self.title_lbl = label(title, "caption")
        row.addWidget(self.title_lbl, 1)
        box.addLayout(row)
        self.value_lbl = label(initial, "number")
        self.value_lbl.setAccessibleName(title)
        box.addWidget(self.value_lbl)
        self._color = TOKENS.text_primary

    def set_value(self, text: str, color: str = TOKENS.text_primary) -> None:
        set_text(self.value_lbl, text)
        if color != self._color:
            self._color = color
            self.value_lbl.setStyleSheet(f"color: {color};")


def bgr_to_owned_qimage(frame_bgr: np.ndarray) -> QImage:
    """Convert straight into Qt's own 32-bit raster storage (Windows little endian)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return QImage()
    h, w = frame_bgr.shape[:2]
    image = QImage(w, h, QImage.Format.Format_RGB32)
    pixels = np.ndarray((h, w, 4), dtype=np.uint8, buffer=image.bits())
    cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2BGRA, dst=pixels)
    return image


def _ui_font(size: int, bold: bool = False) -> QFont:
    font = QFont(TOKENS.font_ui)
    font.setPixelSize(size)
    if bold:
        font.setWeight(QFont.Weight.DemiBold)
    return font


class VideoCanvasWidget(QWidget):
    """Draw one owned frame, its optional registration marks and a separate status strip."""

    OVERLAY_OPACITY = .72

    def __init__(self, placeholder_title: str, *, icon: str = "camera"):
        super().__init__()
        self.setMinimumSize(300, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self._icon = make_vector_icon(icon, TOKENS.accent, 42)
        self._image = None
        self._contours = ()
        self._mirrored = False
        self._overlay = True
        self._paused = False
        self.set_banners()
        self.set_placeholder(placeholder_title)

    def set_overlay(self, enabled: bool):
        self._overlay = enabled
        self.update()

    def set_paused(self, paused: bool):
        self._paused = paused
        self.update()

    def set_frame(self, image, contours=(), mirrored=False):
        self._image = image if image is not None and not image.isNull() else None
        self._contours = contours
        self._mirrored = mirrored
        self.update()

    def set_placeholder(self, title: str, subtitle: str = "", border_color: str = TOKENS.border):
        self._image = None
        self._contours = ()
        self._paused = False
        self._placeholder_title = title
        self._placeholder_sub = subtitle
        self._state_color = border_color
        self.setAccessibleName(title)
        self.setAccessibleDescription(subtitle)
        self.setToolTip("")
        self.update()

    def finish_preview(self):
        """Retain the last video frame without implying tracking is still active."""
        self._contours = ()
        self.set_banners()

    def set_banners(self, *, top_text="", top_color=TOKENS.accent, bottom_text="",
                    bottom_bg="", bottom_fg=TOKENS.text_primary, border_color=TOKENS.border):
        self._top_banner_text = top_text
        self._top_banner_color = top_color
        self._bottom_banner_text = bottom_text
        self._bottom_banner_bg = bottom_bg
        self._bottom_banner_fg = bottom_fg
        self._state_color = border_color
        status = " · ".join(filter(None, (bottom_text, top_text)))
        if self.accessibleName() != status:
            self.setAccessibleName(status)
            self.setToolTip(status)
        self.update()

    @staticmethod
    def fit_frame(area: QRect, size: QSize) -> QRect:
        scaled = size.scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRect(0, 0, scaled.width(), scaled.height())
        target.moveCenter(area.center())
        return target

    def paint_contours(self, painter: QPainter, target: QRect):
        """Map original pixel centres, including webcam mirroring, at paint time."""
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(self._state_color)
        if self._state_color == TOKENS.tracking:
            color.setAlphaF(self.OVERLAY_OPACITY)
        width = min(1.25, 2.0 / self.devicePixelRatioF())
        painter.setPen(QPen(color, width, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        sx = target.width() / self._image.width()
        sy = target.height() / self._image.height()
        x0 = target.x()
        if self._mirrored:
            sx = -sx
            x0 += target.width()
        painter.setClipRect(target)
        for eye in self._contours:
            painter.drawPolygon([QPointF(x0 + (x + .5) * sx, target.y() + (y + .5) * sy) for x, y in eye])
        painter.restore()

    def _paint_prompt(self, painter, rect):
        x, y = rect.center().x(), rect.center().y()
        failed = self._state_color == TOKENS.danger_l3
        color = TOKENS.danger_l3 if failed else TOKENS.accent
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(TOKENS.danger_l3_bg if failed else "#132C3D"))
        painter.drawRoundedRect(QRectF(x - 38, y - 80, 76, 76), 22, 22)
        icon = make_vector_icon("alert", color, 42) if failed else self._icon
        icon.paint(painter, x - 21, y - 63, 42, 42)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QColor(TOKENS.text_primary))
        painter.setFont(_ui_font(21, True))
        center = Qt.AlignmentFlag.AlignCenter
        painter.drawText(QRect(12, y + 10, rect.width() - 24, 32), center, self._placeholder_title)
        painter.setFont(_ui_font(14))
        painter.setPen(QColor(TOKENS.text_muted))
        painter.drawText(QRect(24, y + 47, rect.width() - 48, 54),
                         Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                         self._placeholder_sub)

    def _paint_status(self, painter, rect):
        primary = self._bottom_banner_text or self._top_banner_text
        detail = self._top_banner_text if self._bottom_banner_text else ""
        bg = self._bottom_banner_bg or self._top_banner_color
        fg = self._bottom_banner_fg if self._bottom_banner_text else TOKENS.text_primary
        if self._paused:
            detail = "Tạm dừng video"
        painter.fillRect(rect, QColor(bg))
        painter.setPen(QColor(fg))
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        painter.setFont(_ui_font(16 if self.width() < 680 else 18, True))
        main = rect.adjusted(18, 0, -16, -19 if detail else 0)
        painter.drawText(main, left, painter.fontMetrics().elidedText(
            primary, Qt.TextElideMode.ElideRight, main.width()))
        if detail:
            painter.setFont(_ui_font(13))
            painter.drawText(rect.adjusted(18, 30, -16, -2), left,
                             painter.fontMetrics().elidedText(detail, Qt.TextElideMode.ElideRight, main.width()))

    def paintEvent(self, event):
        painter = QPainter(self)
        rect = self.rect()
        painter.fillRect(rect, QColor("#070D16"))
        if self._image is None:
            self._paint_prompt(painter, rect)
        else:
            has_strip = bool(self._bottom_banner_text or self._top_banner_text)
            area = rect.adjusted(1, 1, -1, -59 if has_strip else -1)
            target = self.fit_frame(area, self._image.size())
            painter.drawImage(target, self._image)
            if self._overlay and self._contours:
                self.paint_contours(painter, target)
            if has_strip:
                self._paint_status(painter, QRect(0, rect.height() - 58, rect.width(), 58))
        painter.setPen(QPen(QColor(self._state_color), 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))
        painter.end()


class EyeROIPairWidget(QFrame):
    """Anatomical order stays fixed even when the live image is mirrored."""

    def __init__(self):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self._slots = []
        for name in ("Mắt trái", "Mắt phải"):
            slot = QVBoxLayout()
            slot.setSpacing(4)
            image = label("—", "caption")
            image.setAlignment(Qt.AlignmentFlag.AlignCenter)
            image.setFixedSize(88, 78)
            caption = label("—", "caption")
            for item in (label(name), image, caption):
                slot.addWidget(item, alignment=Qt.AlignmentFlag.AlignCenter)
            self._slots.append((image, caption))
            row.addLayout(slot)
        self.update_rois(None, None, "—", "—")

    def update_rois(self, left, right, left_text, right_text, color=TOKENS.border_strong):
        for (image, caption), roi, text in zip(self._slots, (left, right), (left_text, right_text)):
            if roi is None or roi.isNull():
                image.setText("—")
            else:
                pix = QPixmap.fromImage(roi).scaled(84, 74, Qt.AspectRatioMode.KeepAspectRatio,
                                                    Qt.TransformationMode.SmoothTransformation)
                image.setPixmap(pix)
            if image.property("rim") != color:
                image.setProperty("rim", color)
                image.setStyleSheet(f"background: #070D16; border: 1px solid {color}; border-radius: 6px;")
            set_text(caption, text)
