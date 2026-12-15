"""Centralized dark desktop design tokens & QSS stylesheet (DMS-UI-01).

Applies desktop-appropriate UI/UX Pro Max principles:
- Neutral dark monitoring surface (#0B1120 canvas, #111827 sidebar/cards, #1E293B elevated)
  with zero heavy gradients or GPU-expensive blur/animations.
- High-contrast accessible typography (Segoe UI for Vietnamese diacritics, Consolas tabular
  monospace for real-time numbers/timers/EAR/margins/angles) meeting WCAG AA/AAA (>= 7:1).
- Semantic status colors (Emerald / Amber / Orange / Red / Slate) ALWAYS paired with text
  and icons (color-not-only).
- Visible 2px keyboard focus rings (#38BDF8) for full keyboard accessibility.
- Responsive to 1366x768, 1920x1080, maximize, fullscreen, and Windows DPI scaling.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtGui import QFontDatabase


@dataclass(frozen=True)
class ThemeTokens:
    canvas_bg: str = "#0B1120"
    surface_bg: str = "#111827"
    card_bg: str = "#162033"
    elevated_bg: str = "#1E293B"
    border: str = "#2B394F"
    border_strong: str = "#3E506B"
    focus_ring: str = "#38BDF8"

    text_primary: str = "#F8FAFC"
    text_secondary: str = "#CBD5E1"
    text_muted: str = "#94A3B8"
    text_dark: str = "#0F172A"

    accent: str = "#2563EB"
    accent_hover: str = "#1D4ED8"
    accent_soft: str = "#172554"

    ok: str = "#10B981"
    ok_bg: str = "#064E3B"
    warn_l1: str = "#F59E0B"
    warn_l1_bg: str = "#451A03"
    warn_l2: str = "#F97316"
    warn_l2_bg: str = "#431407"
    danger_l3: str = "#F87171"
    danger_banner: str = "#B91C1C"
    danger_l3_bg: str = "#450A0A"
    muted_badge: str = "#475569"
    muted_badge_bg: str = "#1E293B"

    font_ui: str = "Segoe UI"
    font_mono: str = "Consolas"


TOKENS = ThemeTokens()

_FONTS_LOADED = False


def ensure_vietnamese_fonts_loaded() -> None:
    """Register Windows Segoe UI & Consolas TTF fonts (fixes offscreen Qt tofu rendering)."""
    global _FONTS_LOADED
    if _FONTS_LOADED:
        return
    families = set(QFontDatabase.families())
    if "Segoe UI" not in families or "Consolas" not in families:
        win_fonts = Path("C:/Windows/Fonts")
        for fname in ("segoeui.ttf", "segoeuib.ttf", "seguisb.ttf", "consola.ttf", "consolab.ttf", "arial.ttf"):
            fpath = win_fonts / fname
            if fpath.is_file():
                QFontDatabase.addApplicationFont(str(fpath))
    _FONTS_LOADED = True


def build_dark_stylesheet(t: ThemeTokens = TOKENS) -> str:
    """Return centralized QSS for the entire PySide6 desktop dashboard."""
    return f"""
    QMainWindow, QWidget {{
        background-color: {t.canvas_bg};
        color: {t.text_primary};
        font-family: "{t.font_ui}", "Arial", sans-serif;
        font-size: 13px;
    }}

    QWidget:focus {{
        outline: none;
    }}

    QPushButton:focus, QComboBox:focus, QSpinBox:focus, QCheckBox:focus, QSlider:focus, QTableWidget:focus {{
        border: 2px solid {t.focus_ring};
    }}

    /* Sidebar Navigation */
    QFrame#Sidebar {{
        background-color: {t.surface_bg};
        border-right: 1px solid {t.border};
    }}

    QPushButton[navButton="true"] {{
        background-color: transparent;
        color: {t.text_secondary};
        border: 1px solid transparent;
        border-radius: 8px;
        text-align: left;
        padding: 10px 12px;
        font-size: 13px;
        font-weight: 500;
    }}
    QPushButton[navButton="true"]:hover {{
        background-color: {t.elevated_bg};
        color: {t.text_primary};
    }}
    QPushButton[navButton="true"][active="true"] {{
        background-color: {t.accent_soft};
        color: {t.text_primary};
        border: 1px solid {t.accent};
        font-weight: 600;
    }}

    /* Top Header */
    QFrame#TopHeader {{
        background-color: {t.surface_bg};
        border-bottom: 1px solid {t.border};
    }}

    /* Cards & Panels */
    QFrame[card="true"] {{
        background-color: {t.card_bg};
        border: 1px solid {t.border};
        border-radius: 10px;
    }}

    QFrame[subcard="true"] {{
        background-color: {t.elevated_bg};
        border: 1px solid {t.border};
        border-radius: 8px;
    }}

    QLabel[heading="true"] {{
        font-size: 15px;
        font-weight: 600;
        color: {t.text_primary};
        background: transparent;
    }}

    QLabel[sectionTitle="true"] {{
        font-size: 12px;
        font-weight: 600;
        color: {t.text_muted};
        background: transparent;
    }}

    QLabel[mono="true"] {{
        font-family: "{t.font_mono}", "Courier New", monospace;
        background: transparent;
    }}

    QLabel[transparent="true"] {{
        background: transparent;
    }}

    /* Primary & Secondary Buttons */
    QPushButton {{
        background-color: {t.elevated_bg};
        color: {t.text_primary};
        border: 1px solid {t.border_strong};
        border-radius: 7px;
        padding: 7px 14px;
        font-weight: 500;
        min-height: 20px;
    }}
    QPushButton:hover {{
        background-color: #273549;
    }}
    QPushButton:disabled {{
        background-color: {t.surface_bg};
        color: {t.text_muted};
        border-color: {t.border};
    }}

    QPushButton[variant="primary"] {{
        background-color: {t.accent};
        color: #FFFFFF;
        border: 1px solid {t.accent};
        font-weight: 600;
    }}
    QPushButton[variant="primary"]:hover {{
        background-color: {t.accent_hover};
    }}

    QPushButton[variant="danger"] {{
        background-color: #991B1B;
        color: #FFFFFF;
        border: 1px solid {t.danger_l3};
        font-weight: 600;
    }}
    QPushButton[variant="danger"]:hover {{
        background-color: #B91C1C;
    }}

    QPushButton[variant]:disabled {{
        background-color: {t.surface_bg};
        border: 1px solid {t.border};
        color: {t.text_muted};
    }}
    QPushButton[variant]:focus, QPushButton[navButton="true"][active]:focus {{
        border: 2px solid {t.focus_ring};
    }}

    /* Form Controls */
    QComboBox, QSpinBox, QLineEdit {{
        background-color: {t.elevated_bg};
        color: {t.text_primary};
        border: 1px solid {t.border_strong};
        border-radius: 6px;
        padding: 5px 10px;
        min-height: 20px;
    }}
    QComboBox::drop-down {{
        border: none;
        width: 24px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {t.elevated_bg};
        color: {t.text_primary};
        selection-background-color: {t.accent};
        border: 1px solid {t.border_strong};
    }}

    QCheckBox {{
        border: 2px solid transparent;
        spacing: 8px;
        color: {t.text_primary};
        background: transparent;
    }}
    QCheckBox::indicator {{
        width: 17px;
        height: 17px;
        border-radius: 4px;
        border: 1px solid {t.border_strong};
        background-color: {t.elevated_bg};
    }}
    QCheckBox::indicator:checked {{
        background-color: {t.accent};
        border-color: {t.accent};
    }}

    QSlider::groove:horizontal {{
        height: 6px;
        background: {t.elevated_bg};
        border-radius: 3px;
    }}
    QSlider::sub-page:horizontal {{
        background: {t.accent};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        width: 14px;
        height: 14px;
        margin: -4px 0;
        border-radius: 7px;
        background: {t.text_primary};
        border: 1px solid {t.accent};
    }}

    QProgressBar {{
        background-color: {t.elevated_bg};
        border: 1px solid {t.border};
        border-radius: 5px;
        text-align: center;
        color: {t.text_primary};
        font-family: "{t.font_mono}", monospace;
        font-size: 11px;
        min-height: 16px;
    }}
    QProgressBar::chunk {{
        background-color: {t.accent};
        border-radius: 4px;
    }}

    /* Tables */
    QTableWidget {{
        background-color: {t.card_bg};
        alternate-background-color: {t.surface_bg};
        gridline-color: {t.border};
        border: 1px solid {t.border};
        border-radius: 8px;
        selection-background-color: {t.accent_soft};
        selection-color: {t.text_primary};
    }}
    QHeaderView::section {{
        background-color: {t.elevated_bg};
        color: {t.text_secondary};
        padding: 6px 8px;
        border: none;
        border-right: 1px solid {t.border};
        border-bottom: 1px solid {t.border};
        font-weight: 600;
        font-size: 12px;
    }}

    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QScrollBar:vertical {{
        background: {t.surface_bg};
        width: 9px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical {{
        background: {t.border_strong};
        border-radius: 4px;
        min-height: 24px;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """
