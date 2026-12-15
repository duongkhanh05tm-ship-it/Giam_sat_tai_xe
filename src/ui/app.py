"""Desktop application entry point for Giam_Sat_Tai_Xe PySide6 Dashboard (DMS-UI-01).

Usage:
    python -m src.ui.app
"""

from __future__ import annotations

import argparse
import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication

from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.ui.main_window import MainWindow
from src.ui.preferences import UIPreferences


def launch_desktop_app(argv: list[str] | None = None) -> int:
    """Create Qt application with Windows HiDPI scaling and run MainWindow."""
    raw_argv = list(sys.argv if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--auto-close-ms", type=int, default=0)
    known, qt_rest = parser.parse_known_args(raw_argv[1:])
    qt_argv = [raw_argv[0], *qt_rest]

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(qt_argv)
    app.setApplicationName("Giam_Sat_Tai_Xe")

    config = BaselineConfig.load(DEFAULT_CONFIG_PATH)
    prefs = UIPreferences.load()
    window = MainWindow(config=config, prefs=prefs)
    window.show()

    if known.auto_close_ms > 0:
        QTimer.singleShot(known.auto_close_ms, window.close)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(launch_desktop_app())
