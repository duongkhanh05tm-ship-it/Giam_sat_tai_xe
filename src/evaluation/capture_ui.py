"""Capture real Qt windows using a labelled, local Simuletic presentation fixture."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
from PySide6.QtCore import QEvent, QRect
from PySide6.QtWidgets import QApplication

from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.ui.main_window import MainWindow
from src.ui.preferences import UIPreferences

IMAGES = Path("data/external_rgb/simuletic_dms/Simuletic_DMS_Dataset/images")
OUT = Path("artifacts/ui_screenshots/ui_02")


def make_demo(path: Path):
    """Only for screenshots. Build a wide, retimed clip from synthetic stills."""
    writer = None
    try:
        sequence = [("no_sleep", i, 5) for i in range(5, 141, 5)]
        sequence += [("full_sleep", i, 5) for i in range(5, 86, 5)]
        sequence += [("full_sleep", 85, 110)]
        sequence += [("no_sleep", i, 5) for i in range(10, 71, 5)]
        for clip, index, repeats in sequence:
            source = IMAGES / f"driver_{clip}_f{index}.jpg"
            frame = cv2.imread(str(source))
            if frame is None:
                raise FileNotFoundError(source)
            h, w = frame.shape[:2]
            height = round(w * 9 / 32) * 2
            top = int(h * .67) - height // 2
            if writer is None:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (w, height))
                if not writer.isOpened():
                    raise RuntimeError("Cannot write presentation fixture")
            for _ in range(repeats):
                writer.write(frame[top:top + height])
    finally:
        if writer is not None:
            writer.release()


def pump(app, ready, timeout=90):
    deadline = monotonic() + timeout
    while not ready():
        if monotonic() > deadline:
            raise TimeoutError("Timed out waiting for Qt")
        app.processEvents()
        sleep(.003)
    app.processEvents()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


SIZES = ((1366, 768), (1920, 1080))


def save(pix, name):
    path = OUT / f"{name}.png"
    if not pix.save(str(path)):
        raise OSError(path)
    print(path)


def overlay_variants(canvas):
    """Capture the same source pixels at three opacities, without modifying the input."""
    area = canvas.rect().adjusted(1, 1, -1, -59)
    frame = canvas._image
    target = canvas.fit_frame(area, frame.size())
    xs, ys = zip(*(pt for eye in canvas._contours for pt in eye))
    cx = target.x() + round((min(xs) + max(xs)) * .5 * target.width() / frame.width())
    cy = target.y() + round((min(ys) + max(ys)) * .5 * target.height() / frame.height())
    rect = QRect(cx - 112, cy - 44, 224, 88)
    original = canvas.OVERLAY_OPACITY
    try:
        for opacity in (65, 72, 80):
            canvas.OVERLAY_OPACITY = opacity / 100
            save(canvas.grab(rect), f"eyes_{opacity}")
    finally:
        canvas.OVERLAY_OPACITY = original
        canvas.update()


def capture_sizes(app, window, name):
    for w, h in SIZES:
        window.resize(w, h)
        for _ in range(3):
            app.processEvents()
        pix = window.grab()
        if (pix.width(), pix.height()) != (w, h):
            raise AssertionError("Use 100% Qt scale for reference screenshots")
        save(pix, f"{name}_{w}x{h}")
        if name == "live" and w == 1366:
            overlay_variants(window.live_view.canvas)
    window.resize(*SIZES[0])
    app.processEvents()


def capture_session(app, window, path, *, live):
    """Hold the displayed packet during grabs. Do not change detector state or timestamps."""
    view = window.live_view if live else window.video_view
    if live:
        view.cam_combo.addItem("Mô phỏng", str(path))
        view.cam_combo.setCurrentIndex(view.cam_combo.count() - 1)
    else:
        view.set_video_path(path)
    done = []
    view.session_completed.connect(done.append)
    original = view.render_packet
    pending = []
    captured = set()
    alerts = set()

    def render(packet):
        level = packet.arbitrated_alert.eye_alert_level
        alerts.add(level)
        if pending:
            # A read may already be in flight when the pause flag is set.
            return
        original(packet)
        name = None
        if live:
            if packet.frame_index == 115:
                name = "live"
            elif packet.frame_index >= 130 and "technical" not in captured and packet.left_roi_qimage:
                name = "technical"
            elif level:
                alert_name = "alert" if level == 2 else f"alert_l{level}"
                if alert_name not in captured:
                    name = alert_name
        elif packet.frame_index >= 121 and "video" not in captured:
            name = "video"
        if name:
            view._worker.set_paused(True)
            pending.append((name, packet.frame_index))

    view.render_packet = render
    try:
        if live:
            view.start_monitoring(source_override=str(path))
        else:
            view.start_btn.click()
        while not done:
            pump(app, lambda: pending or done)
            if pending:
                name, frame = pending[0]
                print(name, frame)
                capture_sizes(app, window, name)
                captured.add(name)
                if live:
                    view.set_technical_mode(name == "live")
                pending.clear()
                view._worker.set_paused(False)
    finally:
        view.render_packet = original
        view.session_completed.disconnect(done.append)
    summary = done[0]
    print(summary, captured, alerts)
    required = {"live", "technical", "alert_l1", "alert", "alert_l3"} if live else {"video"}
    if (summary.ended_reason != "EOF" or summary.frames_processed != 400
            or captured != required or alerts != {0, 1, 2, 3}):
        raise AssertionError((summary, captured, alerts))
    pump(app, lambda: window.history_view._loader is None)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    with TemporaryDirectory(dir="logs") as folder:
        path = Path(folder, "Mô phỏng giám sát.avi")
        make_demo(path)
        cfg = BaselineConfig.load(DEFAULT_CONFIG_PATH)
        cfg.log_dir = folder
        window = MainWindow(cfg, UIPreferences(enable_audio=False, enable_logging=True))
        window.show()
        try:
            capture_sizes(app, window, "idle")
            capture_session(app, window, path, live=True)
            window.switch_screen("video")
            capture_session(app, window, path, live=False)
            capture_sizes(app, window, "eof")
            for page in ("history", "stats", "settings"):
                window.switch_screen(page)
                pump(app, lambda: window.history_view._loader is None)
                if len(window.history_view.records) != 2:
                    raise AssertionError("Expected two real sessions from the demo file")
                capture_sizes(app, window, page)
        finally:
            if not window.close():
                raise RuntimeError("Window cleanup failed")


if __name__ == "__main__":
    main()
