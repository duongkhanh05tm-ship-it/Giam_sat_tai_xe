"""Offline vector icons on a shared 24-unit grid, with high-DPI backing."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from src.ui.theme import TOKENS


def make_vector_icon(name: str, color: str = TOKENS.text_secondary, size: int = 20) -> QIcon:
    pix = QPixmap(size * 2, size * 2)
    pix.setDevicePixelRatio(2)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / 24, size / 24)
    ink = QColor(color)
    p.setPen(QPen(ink, 1.75, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))

    def line(*points):
        p.drawPolyline([QPointF(x, y) for x, y in zip(points[::2], points[1::2])])

    def circle(x, y, r):
        p.drawEllipse(QPointF(x, y), r, r)

    if name == "brand":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(TOKENS.accent))
        p.drawRoundedRect(QRectF(0, 0, 24, 24), 6, 6)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(TOKENS.text_dark), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        circle(12, 12, 7.5)
        p.drawArc(QRectF(5, 10, 14, 7), 0, 180 * 16)
        line(5, 13, 9, 14, 11, 19)
        line(19, 13, 15, 14, 13, 19)
        circle(12, 12.5, .45)
    elif name == "camera":
        p.drawRoundedRect(QRectF(2, 5, 14, 14), 3, 3)
        line(16, 10, 22, 6.5, 22, 17.5, 16, 14)
    elif name == "video":
        p.drawRoundedRect(QRectF(2, 4, 20, 16), 3, 3)
        line(10, 8.5, 15.6, 12, 10, 15.5, 10, 8.5)
    elif name == "history":
        p.drawArc(QRectF(3, 3, 18, 18), 168 * 16, -328 * 16)
        line(2.4, 5.7, 2.4, 10, 7, 10)
        line(12, 7, 12, 12, 15.5, 14.5)
    elif name == "timer":
        circle(12, 13.5, 8)
        line(10, 2, 14, 2)
        line(12, 13.5, 15, 10.5)
        line(18, 7, 20, 5)
    elif name == "chart":
        line(3, 3, 3, 21, 21, 21)
        for x, y in ((8, 12), (13, 5), (18, 9)):
            line(x, 17, x, y)
    elif name == "pulse":
        line(2, 13, 7, 13, 10, 4, 14, 20, 17, 11, 19, 13, 22, 13)
    elif name == "settings":
        for x, y in ((5, 7), (12, 16), (19, 10)):
            line(x, 3, x, y - 2)
            circle(x, y, 2)
            line(x, y + 2, x, 21)
    elif name == "eye":
        path = QPainterPath(QPointF(2, 12))
        path.cubicTo(7, 3, 17, 3, 22, 12)
        path.cubicTo(17, 21, 7, 21, 2, 12)
        p.drawPath(path)
        circle(12, 12, 3)
    elif name in ("face", "expand"):
        for _ in range(4):
            line(3, 8, 3, 3, 8, 3)
            p.translate(12, 12)
            p.rotate(90)
            p.translate(-12, -12)
        if name == "face":
            line(9, 9, 9, 10)
            line(15, 9, 15, 10)
            p.drawArc(QRectF(8, 11, 8, 5), 205 * 16, 130 * 16)
    elif name == "alert":
        line(12, 3, 22, 20, 2, 20, 12, 3)
        line(12, 9, 12, 13)
        p.drawPoint(12, 16)
    elif name == "check":
        circle(12, 12, 9)
        line(8, 12, 11, 15, 16.5, 9)
    elif name == "info":
        circle(12, 12, 9)
        line(12, 11, 12, 16)
        p.drawPoint(12, 7.5)
    elif name == "shield":
        path = QPainterPath(QPointF(12, 2))
        path.lineTo(20, 5)
        path.cubicTo(20, 13, 20, 17, 12, 22)
        path.cubicTo(4, 17, 4, 13, 4, 5)
        path.closeSubpath()
        p.drawPath(path)
        line(8.5, 11.5, 11, 14, 15.5, 9)
    elif name == "refresh":
        p.drawArc(QRectF(4, 4, 16, 16), 35 * 16, 270 * 16)
        line(14.3, 7.5, 19, 7.5, 19, 3)
    elif name == "folder":
        line(2, 6, 2, 19, 22, 19, 22, 7, 11, 7, 9, 4, 2, 4, 2, 6)
        line(2, 10, 22, 10)
    elif name == "export":
        line(4, 16, 4, 20, 20, 20, 20, 16)
        line(12, 3, 12, 15)
        line(7.5, 10.5, 12, 15, 16.5, 10.5)
    elif name == "speaker":
        line(3, 9, 7, 9, 12, 5, 12, 19, 7, 15, 3, 15, 3, 9)
        p.drawArc(QRectF(11, 7, 6, 10), -55 * 16, 110 * 16)
        p.drawArc(QRectF(8, 3, 13, 18), -50 * 16, 100 * 16)
    elif name == "play":
        p.setBrush(ink)
        p.drawPolygon([QPointF(7, 4.5), QPointF(19, 12), QPointF(7, 19.5)])
    elif name == "pause":
        for x in (8, 16):
            p.fillRect(QRectF(x - 2, 5, 4, 14), ink)
    elif name == "stop":
        p.setBrush(ink)
        p.drawRoundedRect(QRectF(5, 5, 14, 14), 2, 2)
    elif name == "down":
        line(6, 9, 12, 15, 18, 9)
    elif name == "up":
        line(6, 15, 12, 9, 18, 15)
    elif name == "screen":
        p.drawRoundedRect(QRectF(2, 4, 20, 13), 2, 2)
        line(12, 17, 12, 21)
        line(8, 21, 16, 21)
    else:
        p.end()
        raise ValueError(f"Unknown icon {name!r}")
    p.end()
    return QIcon(pix)
