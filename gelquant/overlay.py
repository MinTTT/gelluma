"""Annotated renderings of the gel for the UI.

Everything here returns plain ``uint8`` RGB arrays so that the Streamlit layer
stays free of drawing logic and the functions are easy to test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .preprocess import to_uint8


# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Palette:
    lane: tuple[int, int, int] = (0, 200, 255)
    lane_weak: tuple[int, int, int] = (90, 140, 160)
    marker: tuple[int, int, int] = (255, 190, 0)
    band: tuple[int, int, int] = (255, 80, 60)
    text: tuple[int, int, int] = (255, 255, 255)
    grid: tuple[int, int, int] = (0, 220, 120)


PALETTE = Palette()
PALETTE_NEGATIVE = Palette(
    lane=(0, 119, 204),
    lane_weak=(100, 116, 139),
    marker=(217, 119, 6),
    band=(220, 38, 38),
    text=(255, 255, 255),
    grid=(0, 150, 75),
)


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #
def draw_hline(img: np.ndarray, y: int, x0: int, x1: int, colour: tuple[int, int, int], width: int = 1) -> None:
    h, w = img.shape[:2]
    y0 = int(np.clip(round(y), 0, h - 1))
    y1 = int(np.clip(y0 + max(1, width), 0, h))
    a = int(np.clip(round(min(x0, x1)), 0, w))
    b = int(np.clip(round(max(x0, x1)), 0, w))
    if b > a:
        img[y0:y1, a:b] = colour


def draw_vline(img: np.ndarray, x: int, y0: int, y1: int, colour: tuple[int, int, int], width: int = 1) -> None:
    h, w = img.shape[:2]
    x0 = int(np.clip(round(x), 0, w - 1))
    x1 = int(np.clip(x0 + max(1, width), 0, w))
    a = int(np.clip(round(min(y0, y1)), 0, h))
    b = int(np.clip(round(max(y0, y1)), 0, h))
    if b > a:
        img[a:b, x0:x1] = colour


# 5x7 bitmap font (only the glyphs needed for lane labels and sizes).
_GLYPHS: dict[str, tuple[str, ...]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "b": ("10000", "10000", "10110", "11001", "10001", "10001", "10110"),
    "k": ("10000", "10000", "10010", "10100", "11000", "10100", "10010"),
    "p": ("00000", "00000", "10110", "11001", "10001", "11110", "10000"),
    "x": ("00000", "00000", "10001", "01010", "00100", "01010", "10001"),
    " ": ("00000",) * 7,
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "m": ("00000", "00000", "10101", "11011", "10101", "10101", "10101"),
}


def draw_text(
    img: np.ndarray,
    x: int,
    y: int,
    text: str,
    colour: tuple[int, int, int] = (255, 255, 255),
    scale: int = 2,
    background: tuple[int, int, int] | None = (0, 0, 0),
) -> None:
    """Draw ``text`` with the built-in 5x7 font, top-left anchored at (x, y)."""
    h, w = img.shape[:2]
    scale = max(1, int(scale))
    glyph_w = 5 * scale + scale
    pad = scale
    if background is not None and text:
        bw = min(w, len(text) * glyph_w + pad)
        bh = min(h, 7 * scale + 2 * pad)
        x0 = int(np.clip(x, 0, max(0, w - 1)))
        y0 = int(np.clip(y, 0, max(0, h - 1)))
        img[y0 : min(h, y0 + bh), x0 : min(w, x0 + bw)] = background
    cursor = int(np.clip(x + pad, 0, max(0, w - 1)))
    for char in text:
        glyph = _GLYPHS.get(char)
        if glyph is None:
            glyph = _GLYPHS.get(char.upper(), _GLYPHS[" "])
        for row_i, row in enumerate(glyph):
            for col_i, bit in enumerate(row):
                if bit != "1":
                    continue
                px = cursor + col_i * scale
                py = int(np.clip(y + pad, 0, max(0, h - 1))) + row_i * scale
                if 0 <= px < w and py < h:
                    img[py : min(h, py + scale), px : min(w, px + scale)] = colour
        cursor += glyph_w
        if cursor >= w:
            break


# --------------------------------------------------------------------------- #
# Base image
# --------------------------------------------------------------------------- #
def base_image(
    plane: np.ndarray,
    *,
    low: float = 0.5,
    high: float = 99.5,
    gamma: float = 1.0,
    invert: bool = False,
) -> np.ndarray:
    """Greyscale render of a plane as an RGB array."""
    grey = to_uint8(plane, low=low, high=high, gamma=gamma, invert=invert)
    return np.repeat(grey[:, :, None], 3, axis=2)


def with_lanes(
    base: np.ndarray,
    lanes,
    *,
    title: str | None = None,
    show_bounds: bool = True,
    show_labels: bool = True,
    show_anchors: bool = True,
    label_every: int = 1,
    palette: Palette = PALETTE,
) -> np.ndarray:
    """Draw lane centres (and optionally their measurement bounds)."""
    img = base.copy()
    h, w = img.shape[:2]
    text_scale = max(1, int(round(min(h, w) / 700)))
    for lane in lanes:
        colour = palette.marker if lane.is_marker else (palette.lane_weak if lane.is_empty else palette.lane)
        if show_anchors:
            x = int(round(lane.x_center))
            draw_vline(img, x, 0, h, colour, width=1)
        if show_bounds:
            half = lane.half_width
            for x in (lane.x_center - half, lane.x_center + half):
                draw_vline(img, int(round(x)), 0, h, colour, width=1)
        if show_labels and (lane.lane_id - 1) % max(1, label_every) == 0:
            label = lane.label or f"L{lane.lane_id}"
            y_text = 2
            if lane.is_marker:
                y_text = 2 + 10 * text_scale
            draw_text(img, int(round(lane.x_center - 3 * text_scale)), y_text, label, colour, scale=text_scale)
    if title:
        draw_text(img, 4, h - 11 * text_scale, title, palette.text, scale=text_scale)
    return img


def with_marker_bands(
    base: np.ndarray,
    *,
    lane_x: float,
    half_width: int,
    bands,
    show_sizes: bool = True,
    colour: tuple[int, int, int] = PALETTE.band,
    text_scale: int | None = None,
) -> np.ndarray:
    """Overlay the detected/labelled bands of one marker lane."""
    img = base.copy()
    h, w = img.shape[:2]
    text_scale = text_scale or max(1, int(round(min(h, w) / 700)))
    for band in bands:
        y = int(round(band.y))
        draw_hline(img, y, lane_x - half_width, lane_x + half_width, colour, width=max(1, text_scale))
        if show_sizes and band.size:
            label = f"{int(round(band.size))}"
            draw_text(img, int(lane_x + half_width + 3), y - 4 * text_scale, label, colour, scale=text_scale)
    return img


def with_calibration_grid(
    base: np.ndarray,
    curve,
    *,
    sizes: list[float] | None = None,
    colour: tuple[int, int, int] = PALETTE.grid,
) -> np.ndarray:
    """Draw horizontal guide lines at the expected migration of given sizes."""
    img = base.copy()
    h, w = img.shape[:2]
    text_scale = max(1, int(round(min(h, w) / 700)))
    if sizes is None:
        sizes = list(curve.size)
    for size in sizes:
        y = float(curve.y_for_size(size))
        if not (0 <= y < h):
            continue
        for x0 in range(int(0.02 * w), int(0.06 * w)):
            img[int(y), x0 : min(w, x0 + 3)] = colour
        draw_text(img, int(0.07 * w), int(y) - 4 * text_scale, f"{int(size)}", colour, scale=text_scale)
    return img


def with_size_axis(
    base: np.ndarray,
    curve,
    *,
    n_ticks: int = 12,
    colour: tuple[int, int, int] = PALETTE.grid,
) -> np.ndarray:
    """Right-hand axis with fragment sizes at their calibrated positions."""
    img = base.copy()
    h, w = img.shape[:2]
    text_scale = max(1, int(round(min(h, w) / 700)))
    y_min, y_max = curve.y_min, curve.y_max
    for y in np.linspace(max(0, y_min), min(h - 1, y_max), int(n_ticks)):
        size = float(curve.size_at(y))
        draw_hline(img, int(round(y)), w - int(0.04 * w), w - 2, colour, width=1)
        draw_text(img, w - int(0.04 * w) - 26 * text_scale, int(round(y)) - 4 * text_scale, f"{int(round(size))}", colour, scale=text_scale)
    return img
