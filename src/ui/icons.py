"""Crisp offline vector QPainter icons (zero Internet dependency, DPI-independent)."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap


def make_vector_icon(name: str, color: str = "#CBD5E1", size: int = 20) -> QIcon:
    """Draw a minimal stroke-consistent vector icon locally via QPainter."""
    px = QPixmap(size, size)
    px.fill(Qt.GlobalColor.transparent)
    p = QPainter(px)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)

    s = float(size)
    if name == "camera":
        p.drawRoundedRect(QRectF(s * 0.12, s * 0.25, s * 0.56, s * 0.50), 2.5, 2.5)
        p.drawPolygon([QPointF(s * 0.68, s * 0.42), QPointF(s * 0.90, s * 0.28), QPointF(s * 0.90, s * 0.72), QPointF(s * 0.68, s * 0.58)])
    elif name == "video":
        p.drawRoundedRect(QRectF(s * 0.12, s * 0.18, s * 0.76, s * 0.64), 2.5, 2.5)
        p.drawPolygon([QPointF(s * 0.42, s * 0.35), QPointF(s * 0.66, s * 0.50), QPointF(s * 0.42, s * 0.65)])
    elif name == "history":
        p.drawEllipse(QRectF(s * 0.14, s * 0.14, s * 0.72, s * 0.72))
        p.drawLine(QPointF(s * 0.50, s * 0.30), QPointF(s * 0.50, s * 0.52))
        p.drawLine(QPointF(s * 0.50, s * 0.52), QPointF(s * 0.66, s * 0.60))
    elif name == "chart":
        p.drawLine(QPointF(s * 0.16, s * 0.82), QPointF(s * 0.86, s * 0.82))
        p.drawRect(QRectF(s * 0.22, s * 0.52, s * 0.14, s * 0.30))
        p.drawRect(QRectF(s * 0.44, s * 0.32, s * 0.14, s * 0.50))
        p.drawRect(QRectF(s * 0.66, s * 0.20, s * 0.14, s * 0.62))
    elif name == "settings":
        p.drawEllipse(QRectF(s * 0.33, s * 0.33, s * 0.34, s * 0.34))
        p.drawEllipse(QRectF(s * 0.16, s * 0.16, s * 0.68, s * 0.68))
    elif name == "eye":
        p.drawArc(QRectF(s * 0.10, s * 0.24, s * 0.80, s * 0.52), 0, 180 * 16)
        p.drawArc(QRectF(s * 0.10, s * 0.24, s * 0.80, s * 0.52), 180 * 16, 180 * 16)
        p.drawEllipse(QRectF(s * 0.40, s * 0.40, s * 0.20, s * 0.20))
    elif name == "alert":
        p.drawPolygon([QPointF(s * 0.50, s * 0.14), QPointF(s * 0.88, s * 0.84), QPointF(s * 0.12, s * 0.84)])
        p.drawLine(QPointF(s * 0.50, s * 0.40), QPointF(s * 0.50, s * 0.62))
        p.drawPoint(QPointF(s * 0.50, s * 0.73))
    elif name == "expand":
        p.drawLine(QPointF(s * 0.18, s * 0.18), QPointF(s * 0.38, s * 0.18))
        p.drawLine(QPointF(s * 0.18, s * 0.18), QPointF(s * 0.18, s * 0.38))
        p.drawLine(QPointF(s * 0.82, s * 0.82), QPointF(s * 0.62, s * 0.82))
        p.drawLine(QPointF(s * 0.82, s * 0.82), QPointF(s * 0.82, s * 0.62))
    elif name == "refresh":
        p.drawArc(QRectF(s * 0.18, s * 0.18, s * 0.64, s * 0.64), 40 * 16, 280 * 16)
    else:
        p.drawEllipse(QRectF(s * 0.25, s * 0.25, s * 0.50, s * 0.50))

    p.end()
    return QIcon(px)
