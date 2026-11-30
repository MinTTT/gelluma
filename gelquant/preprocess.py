"""Preprocessing steps applied before lane detection.

All functions operate on 2-D float32 planes ``(y, x)`` and never modify their
inputs in place.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


# --------------------------------------------------------------------------- #
# Signal polarity and contrast
# --------------------------------------------------------------------------- #
def ensure_bright_bands(plane: np.ndarray, invert: bool | None = None) -> tuple[np.ndarray, bool]:
    """Return ``(sign, inverted)`` where ``sign`` has bright bands on dark bg.

    When ``invert`` is ``None`` the polarity is guessed from the skewness of
    the intensity histogram: positive skew means some bright bands on a large
    dark background (typical of fluorescence / Gel Doc "white bands"), while
    negative skew means dark bands on a bright background (typical of
    coomassie / ethidium-bromide trans-illumination).
    """
    plane = np.asarray(plane, dtype=np.float32)
    if invert is None:
        lo = float(np.percentile(plane, 0.5))
        hi = float(np.percentile(plane, 99.5))
        if hi <= lo:
            inverted = False
        else:
            norm = (plane - lo) / (hi - lo)
            mean = float(norm.mean())
            var = float(norm.var())
            skew = float(((norm - mean) ** 3).mean() / (var ** 1.5)) if var > 0 else 0.0
            inverted = skew < 0
    else:
        inverted = bool(invert)
    return (-plane if inverted else plane).astype(np.float32, copy=False), inverted


def normalise_percentile(
    plane: np.ndarray,
    low: float = 0.5,
    high: float = 99.5,
    gamma: float = 1.0,
) -> np.ndarray:
    """Percentile contrast stretch to ``[0, 1]`` with an optional gamma."""
    plane = np.asarray(plane, dtype=np.float32)
    lo = float(np.percentile(plane, low))
    hi = float(np.percentile(plane, high))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(plane, dtype=np.float32)
    out = np.clip((plane - lo) / (hi - lo), 0.0, 1.0)
    if gamma != 1.0:
        out = np.power(out, 1.0 / max(gamma, 1e-3))
    return out.astype(np.float32, copy=False)


def to_uint8(plane: np.ndarray, low: float = 0.5, high: float = 99.5, gamma: float = 1.0, invert: bool = False) -> np.ndarray:
    """Render a plane as an 8-bit greyscale array for display."""
    norm = normalise_percentile(plane, low, high, gamma)
    if invert:
        norm = 1.0 - norm
    return (norm * 255.0 + 0.5).astype(np.uint8)


def background(plane: np.ndarray, size: int = 101) -> np.ndarray:
    """Large-scale illumination background estimated with a box filter."""
    size = max(3, int(size) | 1)  # odd
    return ndi.uniform_filter(np.asarray(plane, dtype=np.float32), size=size, mode="nearest")


def subtract_background(plane: np.ndarray, size: int = 101) -> np.ndarray:
    """Clip(plane - local background).  Keeps additive band intensity linear."""
    plane = np.asarray(plane, dtype=np.float32)
    return np.clip(plane - background(plane, size), 0.0, None)


# --------------------------------------------------------------------------- #
# Geometry: crop, rotate
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GelBounds:
    """Bounding box of the gel slab inside the image (inclusive-exclusive)."""

    top: int
    bottom: int
    left: int
    right: int

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def width(self) -> int:
        return self.right - self.left

    def as_dict(self) -> dict[str, int]:
        return {"top": self.top, "bottom": self.bottom, "left": self.left, "right": self.right}


def detect_gel_bounds(plane: np.ndarray, pad: int = 4) -> GelBounds:
    """Locate the bright gel slab in a (usually dark-surround) scan.

    The gel is assumed to be the large contiguous region that is brighter than
    the scanner background.  Empty rows/columns (margins) are trimmed using the
    row/column means, which are robust to the individual bands.
    """
    plane = np.asarray(plane, dtype=np.float32)
    h, w = plane.shape
    if h < 8 or w < 8:
        return GelBounds(0, h, 0, w)

    row_mean = ndi.gaussian_filter1d(plane.mean(axis=1), 2.0)
    col_mean = ndi.gaussian_filter1d(plane.mean(axis=0), 2.0)

    def _bounds(profile: np.ndarray, length: int) -> tuple[int, int]:
        lo = float(np.percentile(profile, 2))
        hi = float(np.percentile(profile, 98))
        if hi - lo <= 0:
            return 0, length
        level = lo + 0.25 * (hi - lo)
        mask = profile >= level
        # Keep the longest run of "inside" samples.
        best_start, best_len = 0, 0
        start = None
        for i, flag in enumerate(mask):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                if i - start > best_len:
                    best_start, best_len = start, i - start
                start = None
        if start is not None and len(mask) - start > best_len:
            best_start, best_len = start, len(mask) - start
        if best_len <= 0:
            return 0, length
        return max(0, best_start - pad), min(length, best_start + best_len + pad)

    top, bottom = _bounds(row_mean, h)
    left, right = _bounds(col_mean, w)
    if bottom - top < h * 0.2:  # detection failed -> keep everything
        top, bottom = 0, h
    if right - left < w * 0.2:
        left, right = 0, w
    return GelBounds(int(top), int(bottom), int(left), int(right))


def rotate(plane: np.ndarray, angle_deg: float, order: int = 1) -> np.ndarray:
    """Rotate counter-clockwise by ``angle_deg``; output keeps the frame size."""
    if abs(float(angle_deg)) < 1e-9:
        return np.asarray(plane, dtype=np.float32).copy()
    out = ndi.rotate(
        np.asarray(plane, dtype=np.float32),
        float(angle_deg),
        reshape=False,
        order=order,
        # Replicate edge pixels: a constant fill paints black corner
        # triangles whose hard edges disturb lane and tilt detection.
        mode="nearest",
        prefilter=True,
    )
    return out.astype(np.float32, copy=False)


def estimate_tilt_angle(
    plane: np.ndarray,
    angle_range: tuple[float, float] = (-2.0, 2.0),
    step: float = 0.05,
    band_rows: tuple[float, float] = (0.15, 0.95),
    passes: int = 3,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate the residual gel rotation from the slope of the band rows.

    Bands and well rows are horizontally elongated features, so the image
    gradient is nearly vertical at their edges: a histogram of gradient
    orientations votes directly for the dominant row slope.  Iterating the
    vote with progressively weaker edges (re-weighted toward the current
    consensus) makes the estimate robust to dirt and lane boundaries.

    Returns ``(angle_deg, slope_grid, votes)`` where ``angle_deg`` is the
    counter-clockwise correction to apply with :func:`rotate`.  A gel whose
    bands drop towards the right needs a negative (clockwise) rotation.
    ``slope_grid``/``votes`` describe the final orientation histogram and are
    returned for display only.
    """
    plane = np.asarray(plane, dtype=np.float32)
    h, w = plane.shape
    if h < 40 or w < 40:
        return 0.0, np.zeros(1), np.zeros(1)

    y0, y1 = int(h * band_rows[0]), int(h * band_rows[1])
    region = ndi.gaussian_filter(plane[y0:y1], 1.2)
    gy = ndi.sobel(region, axis=0, mode="nearest")
    gx = ndi.sobel(region, axis=1, mode="nearest")
    magnitude = np.hypot(gx, gy)
    if magnitude.max() <= 0:
        return 0.0, np.zeros(1), np.zeros(1)

    # Feature orientation from the gradient direction: for a near-horizontal
    # row the gradient is vertical (±90°), so orientation = theta_grad - 90
    # wrapped into [-90, 90).  Wrapping (instead of folding with |gy|) makes
    # the top and bottom edges of every band vote for the *same* slope –
    # otherwise they cancel and tilted bands look horizontal.
    theta = np.degrees(np.arctan2(gy, gx))
    orientation = (theta - 90.0 + 90.0) % 180.0 - 90.0
    lo, hi = float(angle_range[0]) - 0.5, float(angle_range[1]) + 0.5
    # Only near-horizontal features vote; values outside the histogram range
    # are dropped (clipping them would pile votes into the edge bins).
    valid = (orientation >= lo) & (orientation < hi)
    orientation = orientation[valid]
    weights = magnitude[valid]
    if orientation.size == 0:
        return 0.0, np.zeros(1), np.zeros(1)

    nbins = int(max(101, round((hi - lo) / max(step, 1e-3))))
    edges = np.linspace(lo, hi, nbins + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    kernel = np.array([0.25, 0.5, 1.0, 0.5, 0.25])
    kernel /= kernel.sum()

    centre = 0.0
    hist = np.zeros_like(centres)
    for p in range(max(1, int(passes))):
        percentile = max(70.0, 99.0 - 4.0 * p)
        strong = weights >= np.percentile(weights, percentile)
        theta = orientation[strong]
        w = weights[strong]
        if p > 0:  # re-weight toward the current consensus
            w = w * np.exp(-0.5 * ((theta - centre) / 0.8) ** 2) + 1e-12
        hist, _ = np.histogram(theta, bins=edges, weights=w)
        hist = np.convolve(hist, kernel, mode="same")
        peak = int(np.argmax(hist))
        centre = float(centres[peak])

    # Sub-bin precision from a local parabola on (log) votes.
    i_best = int(np.argmin(np.abs(centres - centre)))
    best = centre
    if 0 < i_best < centres.size - 1 and hist[i_best] > 0:
        y0p, y1p, y2p = hist[i_best - 1], hist[i_best], hist[i_best + 1]
        denom = y0p - 2 * y1p + y2p
        if abs(denom) > 1e-12:
            offset = float(np.clip(0.5 * (y0p - y2p) / denom, -1.0, 1.0))
            best = float(centres[i_best] + offset * step)
    best = float(np.clip(best, angle_range[0], angle_range[1]))
    return best, centres, hist


def correction_angle_from_slope(slope_dy_dx: float) -> float:
    """CCW rotation (degrees, for :func:`rotate`) that levels a row of slope dy/dx.

    Image rows grow downwards, so a positive slope means the features drop to
    the right; :func:`rotate` with a positive angle lifts the right-hand side.
    """
    return float(np.degrees(np.arctan(float(slope_dy_dx))))


def pooled_slope(groups: list[tuple[np.ndarray, np.ndarray]], reject: float = 3.0) -> tuple[float, float, int]:
    """Common slope of several point groups that should each be horizontal.

    Every group (e.g. one ladder band seen in several marker lanes, or the
    well row) has its own intercept but they share the slope ``dy/dx``: a
    pooled within-group regression.  Returns ``(slope, rmse_px, n_points)``.
    """
    xs, ys, gid = [], [], []
    for k, (x, y) in enumerate(groups):
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 2:
            continue
        xs.append(x[ok])
        ys.append(y[ok])
        gid.append(np.full(int(ok.sum()), k))
    if not xs:
        return float("nan"), float("nan"), 0
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    g = np.concatenate(gid)
    keep = np.ones(x.size, dtype=bool)
    slope = 0.0
    rmse = float("nan")
    for _ in range(4):
        xc = x.copy()
        yc = y.copy()
        for k in np.unique(g[keep]):
            m = (g == k)
            mk = m & keep
            if mk.sum() < 2:
                continue
            xc[m] = x[m] - x[mk].mean()
            yc[m] = y[m] - y[mk].mean()
        usable = keep & np.isin(g, [k for k in np.unique(g) if (keep & (g == k)).sum() >= 2])
        denom = float((xc[usable] ** 2).sum())
        if denom <= 0:
            return float("nan"), float("nan"), 0
        slope = float((xc[usable] * yc[usable]).sum() / denom)
        resid = yc - slope * xc
        rmse = float(np.sqrt(np.mean(resid[usable] ** 2)))
        scale = 1.4826 * float(np.median(np.abs(resid[usable]))) if usable.sum() > 3 else rmse
        new_keep = np.abs(resid) <= max(1.0, reject * scale)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return slope, rmse, int(keep.sum())


# --------------------------------------------------------------------------- #
# One-shot preparation
# --------------------------------------------------------------------------- #
@dataclass
class PreparedImage:
    """Result of all geometry/polarity preprocessing for one gel view."""

    plane: np.ndarray  # bright-band-normalised, cropped/rotated, background-free
    raw_plane: np.ndarray  # polarity-normalised but not background-free
    inverted: bool
    angle: float
    crop: GelBounds
    display_gamma: float = 1.0

    @property
    def height(self) -> int:
        return int(self.plane.shape[0])

    @property
    def width(self) -> int:
        return int(self.plane.shape[1])


def prepare_plane(
    plane: np.ndarray,
    *,
    invert: bool | None = None,
    angle: float = 0.0,
    crop: GelBounds | None = None,
    background_size: int = 101,
    display_gamma: float = 1.0,
) -> PreparedImage:
    """Polarity-normalise, crop, rotate and background-correct one gel plane.

    Order matters: crop first (so the background filter does not sample the
    scanner surround), then rotate, then background-subtract.
    """
    work = np.asarray(plane, dtype=np.float32)
    bounds = crop if crop is not None else GelBounds(0, work.shape[0], 0, work.shape[1])
    work = work[bounds.top : bounds.bottom, bounds.left : bounds.right]
    work = rotate(work, angle)
    sign, inverted = ensure_bright_bands(work, invert=invert)
    sub = subtract_background(sign, size=background_size)
    return PreparedImage(
        plane=sub,
        raw_plane=sign,
        inverted=inverted,
        angle=float(angle),
        crop=bounds,
        display_gamma=display_gamma,
    )
