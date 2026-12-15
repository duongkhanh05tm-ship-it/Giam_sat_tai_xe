"""Colour, type and native control styles for the desktop dashboard."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtGui import QFontDatabase


@dataclass(frozen=True)
class ThemeTokens:
    canvas_bg: str = "#0B111C"
    surface_bg: str = "#101927"
    card_bg: str = "#151F2F"
    elevated_bg: str = "#1C2A3D"
    border: str = "#2A394E"
    border_strong: str = "#526580"
    focus_ring: str = "#90EAFE"
    text_primary: str = "#F1F6FC"
    text_secondary: str = "#C7D4E5"
    text_muted: str = "#A0B2CA"
    text_dark: str = "#071A28"
    accent: str = "#56D6FA"
    accent_hover: str = "#8DE6FF"
    accent_soft: str = "#12364A"
    tracking: str = "#65B8A6"
    ok: str = "#86D9BC"
    ok_bg: str = "#10382F"
    warn_l1: str = "#FCD169"
    warn_l1_bg: str = "#42341D"
    warn_l2: str = "#FF9E57"
    warn_l2_bg: str = "#4B2A1D"
    danger_l3: str = "#FF8C97"
    danger_banner: str = "#B32038"
    danger_l3_bg: str = "#4D1F2C"
    muted_badge_bg: str = "#202F43"
    font_ui: str = "Segoe UI"
    font_mono: str = "Consolas"


TOKENS = ThemeTokens()
_FONTS_LOADED = False


def ensure_vietnamese_fonts_loaded() -> None:
    """The Qt offscreen backend may not register Windows system fonts."""
    global _FONTS_LOADED
    if _FONTS_LOADED:
        return
    families = set(QFontDatabase.families())
    if "Segoe UI" not in families or "Consolas" not in families:
        for name in ("segoeui", "segoeuib", "seguisb", "consola", "consolab", "arial"):
            path = Path("C:/Windows/Fonts") / f"{name}.ttf"
            if path.is_file():
                QFontDatabase.addApplicationFont(str(path))
    _FONTS_LOADED = True


def build_dark_stylesheet(t: ThemeTokens = TOKENS) -> str:
    return f"""
    QWidget {{
        font: 14px "{t.font_ui}";
        color: {t.text_primary};
    }}
    QMainWindow, QWidget#Page, QWidget#ScrollContent {{
        background: {t.canvas_bg};
    }}
    QLabel, QCheckBox, QSlider {{ background: transparent; }}
    QLabel[role="brand"] {{ font-size: 17px; font-weight: 700; }}
    QLabel[role="title"] {{ font-size: 24px; font-weight: 700; }}
    QLabel[role="heading"] {{ font-size: 16px; font-weight: 600; }}
    QLabel[role="caption"] {{ font-size: 13px; color: {t.text_muted}; }}
    QLabel[role="section"] {{
        color: {t.text_muted}; font-size: 12px; font-weight: 600; letter-spacing: 1px;
    }}
    QLabel[role="mono"] {{ font: 14px "{t.font_mono}"; }}
    QLabel[role="number"] {{ font: bold 24px "{t.font_mono}"; }}
    QLabel[role="body"] {{ color: {t.text_secondary}; }}
    QFrame#Sidebar {{
        background: {t.surface_bg}; border-right: 1px solid {t.border};
    }}
    QFrame[card="true"] {{
        background: {t.card_bg}; border: 1px solid {t.border}; border-radius: 12px;
    }}
    QFrame[role="segment"] {{
        background: {t.surface_bg}; border: 1px solid {t.border}; border-radius: 9px;
    }}
    QFrame[role="line"] {{ background: {t.border}; border: none; }}
    QPushButton {{
        background-color: {t.elevated_bg}; color: {t.text_primary};
        border: 1px solid #3B4E66; border-radius: 8px;
        padding: 6px 13px; min-height: 24px; font-weight: 600;
    }}
    QPushButton:hover {{ background: #283C55; border-color: #62809C; }}
    QPushButton:pressed {{ background: {t.surface_bg}; }}
    QPushButton[variant="primary"] {{
        background: {t.accent}; border-color: {t.accent}; color: {t.text_dark};
    }}
    QPushButton[variant="primary"]:hover {{ background: {t.accent_hover}; }}
    QPushButton[variant="primary"]:pressed {{ background: #35BBE8; }}
    QPushButton[variant="danger"] {{
        background: {t.danger_banner}; border-color: #DE5364; color: #FFFFFF;
    }}
    QPushButton[variant="danger"]:hover {{ background: #C02A40; }}
    QPushButton[variant="nav"], QPushButton[variant="tab"] {{
        background: transparent; border-color: transparent; color: {t.text_secondary};
        font-weight: 500;
    }}
    QPushButton[variant="nav"] {{
        text-align: left; padding: 10px 12px; font-size: 14px;
    }}
    QPushButton[variant="nav"][compact="true"] {{ text-align: center; padding: 10px 0; }}
    QPushButton[variant="tab"] {{ padding: 4px 8px; }}
    QPushButton[variant="nav"]:hover, QPushButton[variant="tab"]:hover {{
        background: {t.elevated_bg}; color: {t.text_primary};
    }}
    QPushButton[variant="nav"]:checked, QPushButton[variant="tab"]:checked {{
        background: {t.accent_soft}; color: {t.accent_hover}; font-weight: 600;
        border-color: #1E5870;
    }}
    QComboBox {{
        background: {t.elevated_bg}; color: {t.text_primary};
        border: 1px solid #415570; border-radius: 8px;
        padding: 6px 10px; min-height: 24px;
    }}
    QComboBox::down-arrow {{ image: none; width: 0; height: 0; }}
    QComboBox::drop-down {{ border: none; width: 27px; }}
    QComboBox QAbstractItemView {{
        background: {t.elevated_bg}; color: {t.text_primary}; padding: 4px;
        selection-background-color: {t.accent_soft}; selection-color: {t.accent_hover};
        border: 1px solid {t.border_strong};
    }}
    QCheckBox {{ spacing: 8px; border: 1px solid transparent; padding: 3px; border-radius: 5px; }}
    QCheckBox::indicator {{ width: 34px; height: 20px; border: none; background: transparent; }}
    QCheckBox:hover {{ color: {t.accent_hover}; }}
    QSlider {{ border: 1px solid transparent; border-radius: 5px; padding: 5px; }}
    QSlider::groove:horizontal {{ height: 5px; background: {t.border_strong}; border-radius: 2px; }}
    QSlider::sub-page:horizontal {{ background: {t.accent}; border-radius: 2px; }}
    QSlider::sub-page:horizontal:disabled {{ background: {t.border_strong}; }}
    QSlider::handle:horizontal {{
        width: 16px; margin: -6px 0; border-radius: 8px; background: {t.text_primary};
    }}
    QSlider::handle:horizontal:disabled {{ background: {t.text_muted}; }}
    QProgressBar {{ background: {t.border}; border-radius: 3px; border: none; }}
    QProgressBar::chunk {{ background: {t.accent}; border-radius: 3px; }}
    QTableWidget {{
        background: {t.card_bg}; alternate-background-color: #182436;
        color: {t.text_secondary}; border: 1px solid {t.border}; border-radius: 9px;
        selection-background-color: {t.accent_soft}; selection-color: {t.accent_hover};
    }}
    QHeaderView {{ background: {t.elevated_bg}; border: none; }}
    QHeaderView::section {{
        background: {t.elevated_bg}; color: {t.text_secondary}; padding: 9px 5px;
        border: none; border-bottom: 1px solid {t.border}; font-size: 13px; font-weight: 600;
    }}
    QTableWidget::item {{ padding: 4px; border: none; }}
    QTableWidget::item:selected {{ color: {t.accent_hover}; background: #163C52; }}
    QScrollArea {{ border: none; background: transparent; }}
    QScrollBar:vertical {{ background: {t.canvas_bg}; width: 9px; }}
    QScrollBar::handle:vertical {{ background: {t.border_strong}; border-radius: 4px; min-height: 28px; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
    QPushButton:disabled, QPushButton[variant]:disabled, QComboBox:disabled {{
        background: {t.surface_bg}; color: {t.text_muted}; border-color: {t.border};
    }}
    QCheckBox:disabled {{ color: {t.text_muted}; }}
    QPushButton:focus, QPushButton[variant]:focus, QPushButton[variant]:checked:focus,
    QComboBox:focus, QCheckBox:focus, QSlider:focus, QTableWidget:focus {{
        border: 1px solid {t.focus_ring};
    }}
    QToolTip {{
        background: {t.elevated_bg}; border: 1px solid {t.border_strong};
        color: {t.text_primary}; padding: 6px;
    }}
    """
