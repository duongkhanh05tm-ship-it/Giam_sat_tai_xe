"""Fast Unicode Vietnamese text renderer on OpenCV BGR frames using Pillow + bounded LRU cache.

Design principles (DMS-ML-03B Section 8 & Clean Code Performance First):
- Verified capability: OpenCV 5.1.0 lacks cv2.freetype, whereas Pillow 13.0.0 and Windows
  TrueType Unicode fonts (Segoe UI, Arial, Tahoma, Consolas) are available in .venv with
  ZERO new dependencies.
- Portable font discovery: resolves fonts from %WINDIR%/Fonts (Windows) or standard system
  font directories without hardcoding drive letters; falls back safely to Pillow default font.
- Bounded caches (owned by UnicodeTextRenderer):
    * _font_cache: bounded at max_fonts=24 (never re-instantiates FreeType font per frame).
    * _mask_cache: OrderedDict LRU bounded at max_masks=384 storing tight grayscale alpha
      bitmaps so static Vietnamese labels blend directly onto only their small (h, w) ROI
      without converting the full camera frame to/from PIL!
- Supports separate Sans (labels/headings) and Monospace (tabular numbers to prevent HUD jitter).
"""

from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import time
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Portable font candidate filenames (in priority order)
SANS_REGULAR_CANDIDATES: tuple[str, ...] = (
    "segoeui.ttf",
    "arial.ttf",
    "tahoma.ttf",
    "DejaVuSans.ttf",
    "NotoSans-Regular.ttf",
)
SANS_BOLD_CANDIDATES: tuple[str, ...] = (
    "segoeuib.ttf",
    "arialbd.ttf",
    "tahomabd.ttf",
    "DejaVuSans-Bold.ttf",
    "NotoSans-Bold.ttf",
)
MONO_REGULAR_CANDIDATES: tuple[str, ...] = (
    "consola.ttf",
    "CascadiaMono.ttf",
    "cour.ttf",
    "DejaVuSansMono.ttf",
)
MONO_BOLD_CANDIDATES: tuple[str, ...] = (
    "consolab.ttf",
    "CascadiaMono.ttf",
    "courbd.ttf",
    "DejaVuSansMono-Bold.ttf",
)


def _system_font_dirs() -> list[Path]:
    """Return portable candidate system font directories without hardcoding C:\\."""
    dirs: list[Path] = []
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    if windir:
        dirs.append(Path(windir) / "Fonts")
    localappdata = os.environ.get("LOCALAPPDATA")
    if localappdata:
        dirs.append(Path(localappdata) / "Microsoft" / "Windows" / "Fonts")
    # POSIX fallbacks for cross-platform portability
    dirs.extend(
        [
            Path("/usr/share/fonts/truetype/dejavu"),
            Path("/usr/share/fonts/truetype/noto"),
            Path("/System/Library/Fonts"),
        ]
    )
    return [d for d in dirs if d.is_dir()]


def discover_font_path(
    candidates: Iterable[str],
    search_dirs: Iterable[Path] | None = None,
) -> Path | None:
    """Locate the first existing TrueType font matching candidates in search_dirs."""
    dirs = list(search_dirs) if search_dirs is not None else _system_font_dirs()
    for d in dirs:
        for fname in candidates:
            p = d / fname
            if p.is_file():
                return p
    return None


def _sanitize_text(text: str) -> str:
    """Strip non-printable control characters and invalid surrogates safely."""
    cleaned: list[str] = []
    for ch in str(text):
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            cleaned.append("?")
        elif code < 32 and ch not in ("\t",):
            continue
        else:
            cleaned.append(ch)
    return "".join(cleaned)


class UnicodeTextRenderer:
    """Bounded-cache Unicode text renderer drawing directly onto NumPy BGR images."""

    def __init__(
        self,
        max_fonts: int = 24,
        max_masks: int = 384,
        font_dirs: Iterable[Path] | None = None,
    ) -> None:
        self._max_fonts = max(4, int(max_fonts))
        self._max_masks = max(16, int(max_masks))
        self._font_dirs = list(font_dirs) if font_dirs is not None else _system_font_dirs()

        self._sans_regular_path = discover_font_path(SANS_REGULAR_CANDIDATES, self._font_dirs)
        self._sans_bold_path = discover_font_path(SANS_BOLD_CANDIDATES, self._font_dirs) or self._sans_regular_path
        self._mono_regular_path = (
            discover_font_path(MONO_REGULAR_CANDIDATES, self._font_dirs) or self._sans_regular_path
        )
        self._mono_bold_path = (
            discover_font_path(MONO_BOLD_CANDIDATES, self._font_dirs) or self._mono_regular_path
        )

        self._font_cache: OrderedDict[tuple[str, int, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = OrderedDict()
        # Maps (text, family, size, bold) -> (alpha_float_or_u8_mask, top_offset_y)
        self._mask_cache: OrderedDict[tuple[str, str, int, bool], tuple[np.ndarray, int]] = OrderedDict()
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.last_draw_ms: float = 0.0

    @property
    def has_truetype_unicode_font(self) -> bool:
        return self._sans_regular_path is not None

    @property
    def resolved_fonts(self) -> dict[str, str | None]:
        return {
            "sans_regular": str(self._sans_regular_path) if self._sans_regular_path else None,
            "sans_bold": str(self._sans_bold_path) if self._sans_bold_path else None,
            "mono_regular": str(self._mono_regular_path) if self._mono_regular_path else None,
            "mono_bold": str(self._mono_bold_path) if self._mono_bold_path else None,
        }

    @property
    def mask_cache_size(self) -> int:
        return len(self._mask_cache)

    @property
    def font_cache_size(self) -> int:
        return len(self._font_cache)

    def clear_cache(self) -> None:
        """Explicit cache invalidation freeing cached glyph masks and font handles."""
        self._mask_cache.clear()
        self._font_cache.clear()

    def _get_font(self, family: str, size: int, bold: bool) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        key = (family, int(size), bool(bold))
        cached = self._font_cache.get(key)
        if cached is not None:
            self._font_cache.move_to_end(key)
            return cached

        if family == "mono":
            path = self._mono_bold_path if bold else self._mono_regular_path
        else:
            path = self._sans_bold_path if bold else self._sans_regular_path

        font_obj: ImageFont.FreeTypeFont | ImageFont.ImageFont
        if path is not None:
            try:
                font_obj = ImageFont.truetype(str(path), size=int(size))
            except Exception:
                font_obj = ImageFont.load_default()
        else:
            font_obj = ImageFont.load_default()

        self._font_cache[key] = font_obj
        while len(self._font_cache) > self._max_fonts:
            self._font_cache.popitem(last=False)
        return font_obj

    def _render_mask(self, text: str, family: str, size: int, bold: bool) -> tuple[np.ndarray, int]:
        key = (text, family, int(size), bool(bold))
        cached = self._mask_cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            self._mask_cache.move_to_end(key)
            return cached

        self.cache_misses += 1
        font = self._get_font(family, size, bold)
        # Compute tight bounding box via Pillow getbbox
        dummy = Image.new("L", (1, 1), 0)
        draw_tmp = ImageDraw.Draw(dummy)
        try:
            bbox = draw_tmp.textbbox((0, 0), text, font=font)
        except Exception:
            safe_ascii = text.encode("ascii", errors="replace").decode("ascii")
            bbox = draw_tmp.textbbox((0, 0), safe_ascii, font=font)
            text = safe_ascii

        left, top, right, bottom = bbox
        pad = 2
        w = max(1, (right - left) + pad * 2)
        h = max(1, (bottom - top) + pad * 2)

        canvas = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(canvas)
        draw.text((pad - left, pad - top), text, fill=255, font=font)
        mask = np.asarray(canvas, dtype=np.uint8)
        top_offset = int(top - pad)

        self._mask_cache[key] = (mask, top_offset)
        while len(self._mask_cache) > self._max_masks:
            self._mask_cache.popitem(last=False)
        return mask, top_offset

    def measure_text(
        self,
        text: str,
        size: int = 14,
        bold: bool = False,
        mono: bool = False,
    ) -> tuple[int, int]:
        """Return (width, height) in pixels of the rendered Unicode string."""
        clean = _sanitize_text(text)
        if not clean:
            return 0, 0
        mask, _ = self._render_mask(clean, "mono" if mono else "sans", size, bold)
        return int(mask.shape[1]), int(mask.shape[0])

    def draw_text(
        self,
        bgr_img: np.ndarray,
        text: str,
        x: int,
        y: int,
        color_bgr: tuple[int, int, int] = (248, 250, 252),
        size: int = 14,
        bold: bool = False,
        mono: bool = False,
        max_width: int | None = None,
    ) -> tuple[int, int]:
        """Blend Unicode text directly onto bgr_img in place at top-left (x, y).

        Returns (drawn_width, drawn_height). Never converts the full frame to PIL.
        """
        t0 = time.perf_counter()
        clean = _sanitize_text(text)
        if not clean or bgr_img is None or bgr_img.ndim != 3 or bgr_img.size == 0:
            return 0, 0

        family = "mono" if mono else "sans"
        mask, _top_offset = self._render_mask(clean, family, size, bold)

        # Optional clean ellipsis truncation when max_width is specified
        if max_width is not None and max_width > 12 and mask.shape[1] > max_width:
            trimmed = clean
            while len(trimmed) > 3:
                trimmed = trimmed[:-1]
                cand = trimmed + "…"
                m_try, _ = self._render_mask(cand, family, size, bold)
                if m_try.shape[1] <= max_width:
                    mask = m_try
                    break

        img_h, img_w = bgr_img.shape[:2]
        mh, mw = mask.shape[:2]
        x1 = int(x)
        y1 = int(y)
        x2 = x1 + mw
        y2 = y1 + mh

        # Clip cleanly to image bounds
        cx1 = max(0, x1)
        cy1 = max(0, y1)
        cx2 = min(img_w, x2)
        cy2 = min(img_h, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            return 0, 0

        mx1 = cx1 - x1
        my1 = cy1 - y1
        mx2 = mx1 + (cx2 - cx1)
        my2 = my1 + (cy2 - cy1)

        roi = bgr_img[cy1:cy2, cx1:cx2]
        alpha_u8 = mask[my1:my2, mx1:mx2]
        # Fast integer alpha blending on ONLY the tight bounding box (avoids float alloc on full frame)
        a = alpha_u8[:, :, None].astype(np.uint16)
        inv_a = 255 - a
        col = np.array(color_bgr, dtype=np.uint16).reshape(1, 1, 3)
        blended = (roi.astype(np.uint16) * inv_a + col * a + 127) // 255
        roi[:] = blended.astype(np.uint8)

        self.last_draw_ms = (time.perf_counter() - t0) * 1000.0
        return int(cx2 - cx1), int(cy2 - cy1)


# Module-level canonical renderer instance (reused across frames; bounded cache=384)
_DEFAULT_RENDERER: UnicodeTextRenderer | None = None


def get_default_text_renderer() -> UnicodeTextRenderer:
    global _DEFAULT_RENDERER
    if _DEFAULT_RENDERER is None:
        _DEFAULT_RENDERER = UnicodeTextRenderer()
    return _DEFAULT_RENDERER
