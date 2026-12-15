"""Reusable PySide6 desktop widgets for Giam_Sat_Tai_Xe (DMS-UI-01)."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from src.ui.theme import TOKENS


def bgr_to_owned_qimage(frame_bgr: np.ndarray) -> QImage:
    """Convert BGR NumPy array to a Qt-owned RGB888 QImage (thread-safe across QThread)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return QImage()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    # .copy() transfers full buffer ownership to Qt so NumPy can safely free/reuse memory
    return QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()


class StatusBadge(QLabel):
    """High-contrast semantic pill badge (always text + color, never color-only)."""

    STYLES: dict[str, tuple[str, str, str]] = {
        "ok": (TOKENS.ok_bg, "#6EE7B7", TOKENS.ok),
        "l1": (TOKENS.warn_l1_bg, "#FDE68A", TOKENS.warn_l1),
        "l2": (TOKENS.warn_l2_bg, "#FDBA74", TOKENS.warn_l2),
        "l3": (TOKENS.danger_l3_bg, "#FCA5A5", TOKENS.danger_l3),
        "amber": (TOKENS.warn_l1_bg, "#FDE68A", TOKENS.warn_l1),
        "accent": (TOKENS.accent_soft, "#93C5FD", TOKENS.accent),
        "muted": (TOKENS.muted_badge_bg, TOKENS.text_secondary, TOKENS.border_strong),
    }

    def __init__(self, text: str = "Chưa bắt đầu", level: str = "muted", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_badge(text, level)

    def set_badge(self, text: str, level: str = "muted") -> None:
        bg, fg, border = self.STYLES.get(level, self.STYLES["muted"])
        self.setText(text)
        self.setStyleSheet(
            f"QLabel {{ background-color: {bg}; color: {fg}; border: 1px solid {border}; "
            f"border-radius: 12px; padding: 3px 10px; font-weight: 600; font-size: 12px; }}"
        )


class MetricCard(QFrame):
    """Compact telemetry card with label + tabular monospace readout."""

    def __init__(self, title: str, initial: str = "—", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("subcard", True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(2)
        self.title_lbl = QLabel(title)
        self.title_lbl.setProperty("sectionTitle", True)
        self.value_lbl = QLabel(initial)
        self.value_lbl.setProperty("mono", True)
        self.value_lbl.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {TOKENS.text_primary}; background: transparent;")
        lay.addWidget(self.title_lbl)
        lay.addWidget(self.value_lbl)

    def set_value(self, text: str, color: str | None = None) -> None:
        self.value_lbl.setText(text)
        c = color if color is not None else TOKENS.text_primary
        self.value_lbl.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {c}; background: transparent;")


class VideoCanvasWidget(QWidget):
    """Aspect-ratio-preserving video preview widget with clean non-obtrusive status/alert banners."""

    def __init__(self, placeholder_title: str = "Chưa bắt đầu giám sát", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image: QImage | None = None
        self._placeholder_title = placeholder_title
        self._placeholder_sub = "Nhấn 'Bắt đầu giám sát' để mở camera hoặc chọn video cục bộ."
        self._state_color = TOKENS.border
        self._top_banner_text: str = ""
        self._top_banner_color: str = TOKENS.accent
        self._bottom_banner_text: str = ""
        self._bottom_banner_bg: str = ""
        self._bottom_banner_fg: str = "#FFFFFF"

    def set_frame(self, image: QImage | None) -> None:
        self._image = image if (image is not None and not image.isNull()) else None
        self.update()

    def set_placeholder(self, title: str, subtitle: str = "", border_color: str = TOKENS.border) -> None:
        self._image = None
        self._placeholder_title = title
        self._placeholder_sub = subtitle
        self._state_color = border_color
        self.update()

    def set_banners(
        self,
        *,
        top_text: str = "",
        top_color: str = TOKENS.accent,
        bottom_text: str = "",
        bottom_bg: str = "",
        bottom_fg: str = "#FFFFFF",
        border_color: str = TOKENS.border,
    ) -> None:
        self._top_banner_text = top_text
        self._top_banner_color = top_color
        self._bottom_banner_text = bottom_text
        self._bottom_banner_bg = bottom_bg
        self._bottom_banner_fg = bottom_fg
        self._state_color = border_color
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        rect = self.rect()
        p.fillRect(rect, QColor("#060A13"))

        if self._image is not None and not self._image.isNull():
            iw, ih = self._image.width(), self._image.height()
            if iw > 0 and ih > 0:
                scale = min(rect.width() / float(iw), rect.height() / float(ih))
                nw = max(1, int(round(iw * scale)))
                nh = max(1, int(round(ih * scale)))
                ox = (rect.width() - nw) // 2
                oy = (rect.height() - nh) // 2
                target = QRect(ox, oy, nw, nh)
                p.drawImage(target, self._image)
        else:
            p.setPen(QColor(TOKENS.text_primary))
            f_title = QFont(TOKENS.font_ui, 13, QFont.Weight.DemiBold)
            p.setFont(f_title)
            p.drawText(rect.adjusted(24, -18, -24, 0), Qt.AlignmentFlag.AlignCenter, self._placeholder_title)
            if self._placeholder_sub:
                p.setPen(QColor(TOKENS.text_muted))
                p.setFont(QFont(TOKENS.font_ui, 10))
                p.drawText(rect.adjusted(28, 28, -28, 0), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._placeholder_sub)

        # Compact non-obtrusive top calibration / guidance pill
        if self._top_banner_text:
            bar = QRect(12, 10, max(120, rect.width() - 24), 30)
            bg = QColor(self._top_banner_color)
            bg.setAlpha(220)
            p.fillRect(bar, bg)
            p.setPen(QColor("#FFFFFF"))
            p.setFont(QFont(TOKENS.font_ui, 10, QFont.Weight.DemiBold))
            p.drawText(bar.adjusted(10, 0, -10, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._top_banner_text)

        # Compact bottom alert strip (never covers full camera preview)
        if self._bottom_banner_text and self._bottom_banner_bg:
            bar = QRect(12, max(10, rect.height() - 44), max(120, rect.width() - 24), 34)
            bg = QColor(self._bottom_banner_bg)
            bg.setAlpha(232)
            p.fillRect(bar, bg)
            p.setPen(QColor(self._bottom_banner_fg))
            p.setFont(QFont(TOKENS.font_ui, 10, QFont.Weight.Bold))
            p.drawText(bar.adjusted(12, 0, -12, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._bottom_banner_text)

        # Crisp semantic frame border
        p.setPen(QPen(QColor(self._state_color), 2))
        p.drawRect(rect.adjusted(1, 1, -1, -1))
        p.end()


class EyeROIPairWidget(QFrame):
    """Technical-mode anatomical Left & Right Eye ROI preview with raw SVM margins."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("subcard", True)
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        hdr = QLabel("Vùng ảnh mắt giải phẫu (ROI R0) & SVM margin")
        hdr.setProperty("sectionTitle", True)
        root.addWidget(hdr)

        row = QHBoxLayout()
        row.setSpacing(10)
        self._left_img, self._left_lbl = self._make_eye_slot("Mắt trái")
        self._right_img, self._right_lbl = self._make_eye_slot("Mắt phải")
        row.addLayout(self._left_slot_layout)
        row.addLayout(self._right_slot_layout)
        root.addLayout(row)

    def _make_eye_slot(self, title: str) -> tuple[QLabel, QLabel]:
        box = QVBoxLayout()
        box.setSpacing(6)
        img_lbl = QLabel("Chưa có ROI")
        img_lbl.setFixedSize(76, 76)
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_lbl.setStyleSheet(
            f"background-color: #060A13; border: 1px solid {TOKENS.border_strong}; "
            f"border-radius: 6px; color: {TOKENS.text_muted}; font-size: 10px;"
        )
        cap_lbl = QLabel(f"{title}: —")
        cap_lbl.setProperty("mono", True)
        cap_lbl.setStyleSheet(f"font-size: 11px; color: {TOKENS.text_secondary}; background: transparent;")
        box.addWidget(img_lbl, alignment=Qt.AlignmentFlag.AlignCenter)
        box.addWidget(cap_lbl, alignment=Qt.AlignmentFlag.AlignCenter)
        if title == "Mắt trái":
            self._left_slot_layout = box
        else:
            self._right_slot_layout = box
        return img_lbl, cap_lbl

    def update_rois(
        self,
        left_qimg: QImage | None,
        right_qimg: QImage | None,
        left_text: str,
        right_text: str,
        left_color: str = TOKENS.border_strong,
        right_color: str = TOKENS.border_strong,
    ) -> None:
        for lbl, cap, qimg, txt, col in (
            (self._left_img, self._left_lbl, left_qimg, left_text, left_color),
            (self._right_img, self._right_lbl, right_qimg, right_text, right_color),
        ):
            if qimg is not None and not qimg.isNull():
                px = QPixmap.fromImage(qimg).scaled(76, 76, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                lbl.setPixmap(px)
            else:
                lbl.clear()
                lbl.setText("Không có ROI")
            lbl.setStyleSheet(
                f"background-color: #060A13; border: 2px solid {col}; border-radius: 6px; color: {TOKENS.text_muted}; font-size: 10px;"
            )
            cap.setText(txt)
