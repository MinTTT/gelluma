"""Vertical intensity profiles of gel lanes, and warping between profiles.

A lane profile is the intensity of one gel lane as a function of the migration
coordinate ``y`` (image row).  Profiles are the common currency of everything
downstream: marker band detection, the size standard curve and the
fragment-length distribution all work on them.

Warping
-------
Marker lanes on the same gel may sit at different rows (tilt, smile, casting
artefacts).  A :class:`WarpField` encodes a smooth vertical correction as a set
of per-lane affine transforms ``y_ref = a + b * y_orig`` estimated by matching
the bands of every marker lane against one reference marker lane.  Transforms
are interpolated linearly in ``x`` between marker columns and held constant
outside them.

Working in a single reference frame means the size standard curve is valid for
every lane, which is what makes multi-lane marker correction possible: samples
between two markers are analysed in an interpolation of both corrections.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi


# --------------------------------------------------------------------------- #
# Band correspondence
# --------------------------------------------------------------------------- #
def align_band_sequences(
    a: np.ndarray,
    b: np.ndarray,
    max_step: float | None = None,
) -> list[tuple[int, int]]:
    """Order-preserving correspondence between two ascending band sequences.

    Bands are matched in migration order (top = large fragment) with a simple
    dynamic programme, so a ladder that is missing a band in one lane still
    matches its neighbours correctly instead of shifting every label by one.

    ``max_step`` limits how far apart two matched bands may be (in pixels);
    by default it is estimated from the median spacing of each sequence.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size == 0 or b.size == 0:
        return []
    if max_step is None:
        spacings = [np.diff(x) for x in (a, b) if x.size > 1]
        base = float(np.median(np.concatenate(spacings))) if spacings else 20.0
        max_step = max(12.0, 3.0 * base)

    n, m = a.size, b.size
    inf = float("inf")
    cost = np.full((n + 1, m + 1), inf)
    cost[0, 0] = 0.0
    # Costs: match = |a-b| ; skip a band = max_step/2
    skip = max_step / 2.0
    for i in range(1, n + 1):
        cost[i, 0] = cost[i - 1, 0] + skip
    for j in range(1, m + 1):
        cost[0, j] = cost[0, j - 1] + skip
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = abs(a[i - 1] - b[j - 1])
            match = cost[i - 1, j - 1] + (d if d <= max_step else inf)
            cost[i, j] = min(match, cost[i - 1, j] + skip, cost[i, j - 1] + skip)

    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        d = abs(a[i - 1] - b[j - 1])
        if d <= max_step and np.isclose(cost[i, j], cost[i - 1, j - 1] + d):
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif cost[i, j] == cost[i - 1, j] + skip:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def fit_affine(y_from: np.ndarray, y_to: np.ndarray, min_points: int = 2) -> tuple[float, float, int]:
    """Robust fit of ``y_to = a + b * y_from``; returns ``(a, b, n_used)``.

    Falls back to a pure shift (``b = 1``) when fewer than ``min_points``
    matched bands are available or the fitted slope is implausible.
    """
    y_from = np.asarray(y_from, dtype=float).ravel()
    y_to = np.asarray(y_to, dtype=float).ravel()
    n = min(y_from.size, y_to.size)
    y_from, y_to = y_from[:n], y_to[:n]
    if n == 0:
        return 0.0, 1.0, 0
    keep = np.ones(n, dtype=bool)
    a, b = float(np.median(y_to - y_from)), 1.0
    for _ in range(4):
        if keep.sum() >= min_points:
            b_fit, a_fit = np.polyfit(y_from[keep], y_to[keep], 1)
            if np.isfinite(b_fit) and 0.5 <= b_fit <= 2.0:
                a, b = float(a_fit), float(b_fit)
        resid = y_to - (a + b * y_from)
        scale = 1.4826 * np.median(np.abs(resid - np.median(resid))) if resid.size > 2 else 0.0
        thresh = max(1.5, 3.0 * scale)
        new_keep = np.abs(resid) <= thresh
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return a, b, int(keep.sum())


# --------------------------------------------------------------------------- #
# Warp field
# --------------------------------------------------------------------------- #
@dataclass
class WarpField:
    """Per-lane affine vertical correction to a common reference frame."""

    lanes: list[tuple[float, float, float, int]] = field(default_factory=list)
    """``(x, a, b, n_bands)``: correction is ``y_ref = a + b * y_orig``."""

    identity: bool = True

    # ------------------------------------------------------------- constructors
    @classmethod
    def identity_field(cls) -> "WarpField":
        return cls(lanes=[], identity=True)

    @classmethod
    def from_marker_matches(
        cls,
        reference_x: float,
        matches: list[tuple[float, np.ndarray, np.ndarray]],
        ref_y: np.ndarray | None = None,
    ) -> "WarpField":
        """Build from band matches against a reference marker lane.

        ``matches`` holds ``(x, y_this_lane, y_reference_lane)`` for every other
        marker lane; the reference lane itself is added as the identity.
        """
        lanes: list[tuple[float, float, float, int]] = []
        if ref_y is not None and np.asarray(ref_y).size:
            lanes.append((float(reference_x), 0.0, 1.0, int(np.asarray(ref_y).size)))
        for x, y_lane, y_ref in matches:
            a, b, n = fit_affine(y_lane, y_ref)
            lanes.append((float(x), a, b, n))
        if len(lanes) < 1:
            return cls.identity_field()
        is_identity = all(abs(a) < 1e-9 and abs(b - 1.0) < 1e-9 for _, a, b, _ in lanes)
        if is_identity:
            return cls(lanes=lanes, identity=True)
        lanes.sort(key=lambda t: t[0])
        return cls(lanes=lanes, identity=False)

    # -------------------------------------------------------------- properties
    @property
    def n_lanes(self) -> int:
        return len(self.lanes)

    @property
    def x_positions(self) -> list[float]:
        return [x for x, _, _, _ in self.lanes]

    @property
    def x_range(self) -> tuple[float, float] | None:
        if not self.lanes:
            return None
        xs = [x for x, _, _, _ in self.lanes]
        return float(min(xs)), float(max(xs))

    # ---------------------------------------------------------------- internals
    def _bracket(self, x: float) -> tuple[float, float, float]:
        """Return ``(a, b, t)`` interpolated at ``x`` (``t`` = weight of upper)."""
        if not self.lanes:
            return 0.0, 1.0, 0.0
        xs = np.array([lane[0] for lane in self.lanes], dtype=float)
        idx = int(np.searchsorted(xs, x, side="right"))
        if idx <= 0:
            a, b = self.lanes[0][1], self.lanes[0][2]
            return a, b, 0.0
        if idx >= len(self.lanes):
            a, b = self.lanes[-1][1], self.lanes[-1][2]
            return a, b, 0.0
        x_lo, a_lo, b_lo = self.lanes[idx - 1][:3]
        x_hi, a_hi, b_hi = self.lanes[idx][:3]
        span = x_hi - x_lo
        t = 0.0 if span <= 0 else float(np.clip((x - x_lo) / span, 0.0, 1.0))
        a = (1.0 - t) * a_lo + t * a_hi
        b = (1.0 - t) * b_lo + t * b_hi
        return a, b, t

    # ----------------------------------------------------------------- mapping
    def forward(self, x: float | np.ndarray, y: np.ndarray) -> np.ndarray:
        """Original rows -> reference rows (``y_ref = a + b * y``)."""
        y = np.asarray(y, dtype=float)
        if self.identity or not self.lanes:
            return y
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 0:
            a, b, _ = self._bracket(float(x_arr))
            return a + b * y
        out = np.empty_like(y, dtype=float)
        for i, xi in enumerate(x_arr.ravel()):
            a, b, _ = self._bracket(float(xi))
            out.ravel()[i] = a + b * y.ravel()[i]
        return out

    def inverse(self, x: float | np.ndarray, y_ref: np.ndarray) -> np.ndarray:
        """Reference rows -> original rows."""
        y_ref = np.asarray(y_ref, dtype=float)
        if self.identity or not self.lanes:
            return y_ref
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 0:
            a, b, _ = self._bracket(float(x_arr))
            return (y_ref - a) / b
        out = np.empty_like(y_ref, dtype=float)
        for i, xi in enumerate(x_arr.ravel()):
            a, b, _ = self._bracket(float(xi))
            out.ravel()[i] = (y_ref.ravel()[i] - a) / b
        return out

    # ---------------------------------------------------------------- reporting
    def summary(self) -> dict[str, float | int | bool]:
        info: dict[str, float | int | bool] = {"n_marker_lanes": self.n_lanes, "identity": self.identity}
        if self.lanes:
            shifts = [a for _, a, _, _ in self.lanes]
            slopes = [b for _, _, b, _ in self.lanes]
            info.update(
                {
                    "shift_min": float(np.min(shifts)),
                    "shift_max": float(np.max(shifts)),
                    "shift_median": float(np.median(shifts)),
                    "slope_min": float(np.min(slopes)),
                    "slope_max": float(np.max(slopes)),
                }
            )
        return info

    def lane_transform(self, x: float) -> tuple[float, float]:
        a, b, _ = self._bracket(float(x))
        return a, b


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #
@dataclass
class LaneProfile:
    """Intensity of one lane versus the original image row."""

    lane_id: int
    x_center: float
    y: np.ndarray  # rows in the prepared image
    signal: np.ndarray  # background-subtracted, non-negative
    raw: np.ndarray  # smoothed mean intensity (background included)
    noise: float
    window: int
    saturated_fraction: float = 0.0
    label: str = ""

    def __len__(self) -> int:
        return int(self.y.size)

    @property
    def snr(self) -> float:
        return float(self.signal.max() / self.noise) if self.noise > 0 else float("inf")

    @property
    def total_signal(self) -> float:
        return float(self.signal.sum())


def subtract_rolling_background(
    profile: np.ndarray,
    width: int = 41,
    percentile: float = 20.0,
    noise_sigma: float = 0.0,
) -> np.ndarray:
    """Remove the slowly varying lane background with a rolling percentile.

    A low percentile tracks the "empty gel" level between bands and is robust
    against the bands themselves; subtracting it keeps band intensity additive
    (proportional to DNA mass) while flattening illumination gradients.
    """
    profile = np.asarray(profile, dtype=np.float32)
    width = max(5, int(width) | 1)  # odd
    bg = ndi.percentile_filter(profile, percentile, size=width, mode="nearest")
    out = profile - bg
    if noise_sigma > 0:
        out = out - noise_sigma
    return np.clip(out, 0.0, None)


def estimate_noise(profile: np.ndarray) -> float:
    """Robust pixel-noise estimate from consecutive differences of a profile."""
    profile = np.asarray(profile, dtype=float)
    diffs = np.diff(profile)
    if diffs.size == 0:
        return 0.0
    med = np.median(diffs)
    mad = np.median(np.abs(diffs - med))
    return float(mad * 1.4826 / np.sqrt(2.0))


def extract_profile(
    plane: np.ndarray,
    x_center: float,
    half_width: int,
    *,
    y_range: tuple[int, int] | None = None,
    reduce: str = "mean",
    background_width: int | None = None,
    background_percentile: float = 20.0,
    smooth_sigma: float = 1.2,
    noise_sigma: float | None = None,
    lane_id: int = 0,
    label: str = "",
    saturation_level: float | None = None,
    background: str = "rolling",
    gap_offset: float | None = None,
    gap_half_width: int = 3,
    baseline_percentile: float = 2.0,
) -> LaneProfile:
    """Measure one lane and return a background-corrected profile.

    ``background`` selects how the gel background is removed:

    ``"rolling"``  rolling low percentile along the lane – removes everything
                   broader than ``background_width``; right for *peak*
                   detection (marker bands) but it also removes broad smears.
    ``"lateral"``  per-row gel level measured in the gaps on both sides of the
                   lane (``x ± gap_offset``), followed by a constant baseline
                   (``baseline_percentile`` of the corrected profile).  This
                   preserves smears and is what fragment-length distributions
                   must use.
    ``"none"``     raw intensity minus its ``baseline_percentile``.
    """
    plane = np.asarray(plane, dtype=np.float32)
    h, w = plane.shape
    y0, y1 = (0, h) if y_range is None else (max(0, int(y_range[0])), min(h, int(y_range[1])))
    half = max(1, int(half_width))
    xa = int(np.clip(round(x_center) - half, 0, max(0, w - 1)))
    xb = int(np.clip(round(x_center) + half + 1, xa + 1, w))
    block = plane[y0:y1, xa:xb]
    if block.size == 0:
        raise ValueError(f"empty lane window for lane at x={x_center}")

    if reduce == "mean":
        raw = block.mean(axis=1)
    elif reduce == "median":
        raw = np.median(block, axis=1)
    elif reduce == "max":
        raw = block.max(axis=1)
    else:
        raise ValueError(f"unknown reduce mode {reduce!r}")
    raw = raw.astype(np.float32)
    if smooth_sigma > 0:
        raw = ndi.gaussian_filter1d(raw, smooth_sigma)

    noise = estimate_noise(raw) if noise_sigma is None else float(noise_sigma)
    if background == "rolling":
        width = background_width if background_width is not None else max(31, int((y1 - y0) * 0.12) | 1)
        signal = subtract_rolling_background(raw, width=width, percentile=background_percentile)
    elif background == "lateral":
        offset = float(gap_offset if gap_offset is not None else 2.0 * half)
        gh = max(1, int(gap_half_width))
        sides = []
        for xg in (x_center - offset, x_center + offset):
            ga = int(round(xg)) - gh
            gb = int(round(xg)) + gh + 1
            if ga >= 0 and gb <= w:
                sides.append(np.median(plane[y0:y1, ga:gb], axis=1))
        if sides:
            lateral = np.mean(sides, axis=0).astype(np.float32)
            lateral = ndi.gaussian_filter1d(lateral, max(2.0, smooth_sigma * 2.0))
            corrected = raw - lateral
        else:  # lane at the image edge: fall back to a flat baseline
            corrected = raw.copy()
        # Only a *positive* residual offset is removed: when the gaps are
        # brighter than the lane (halo of a bright neighbour) adding a pedestal
        # would spread fake signal over the whole lane.
        base = max(0.0, float(np.percentile(corrected, baseline_percentile))) if corrected.size else 0.0
        signal = np.clip(corrected - base, 0.0, None).astype(np.float32)
    elif background == "none":
        base = float(np.percentile(raw, baseline_percentile)) if raw.size else 0.0
        signal = np.clip(raw - base, 0.0, None).astype(np.float32)
    else:
        raise ValueError(f"unknown background mode {background!r}")

    sat_frac = 0.0
    if saturation_level is not None and saturation_level > 0:
        sat_frac = float((block >= saturation_level - 1e-6).mean())

    return LaneProfile(
        lane_id=int(lane_id),
        x_center=float(x_center),
        y=np.arange(y0, y1, dtype=float),
        signal=signal,
        raw=raw,
        noise=noise,
        window=xb - xa,
        saturated_fraction=sat_frac,
        label=label,
    )


def resample_profile(
    profile: LaneProfile,
    warp: WarpField,
    y_ref: np.ndarray,
) -> np.ndarray:
    """Evaluate a lane profile on a reference row grid, through ``warp``.

    Reference rows are mapped back to the lane's own rows and the signal is
    interpolated there (0 outside the measured range).  This is the exact
    inverse of :meth:`WarpField.forward`, so marker bands land on their
    corrected rows.
    """
    y_ref = np.asarray(y_ref, dtype=float)
    if warp.identity or not warp.lanes:
        return np.interp(y_ref, profile.y, profile.signal, left=0.0, right=0.0)
    y_src = warp.inverse(profile.x_center, y_ref)
    return np.interp(y_src, profile.y, profile.signal, left=0.0, right=0.0)


def _row_pixel_edges(coordinates: np.ndarray) -> np.ndarray:
    """Edges of unit/local-spacing pixel footprints around ascending row centres."""
    coordinates = np.asarray(coordinates, dtype=float).ravel()
    if not np.isfinite(coordinates).all():
        raise ValueError("profile coordinates must be finite")
    if coordinates.size > 1 and np.any(np.diff(coordinates) <= 0.0):
        raise ValueError("profile coordinates must be strictly increasing")
    if coordinates.size == 0:
        return np.zeros(0, dtype=float)
    edges = np.empty(coordinates.size + 1, dtype=float)
    if coordinates.size == 1:
        edges[:] = (coordinates[0] - 0.5, coordinates[0] + 0.5)
        return edges
    edges[1:-1] = 0.5 * (coordinates[:-1] + coordinates[1:])
    edges[0] = coordinates[0] - 0.5 * (coordinates[1] - coordinates[0])
    edges[-1] = coordinates[-1] + 0.5 * (coordinates[-1] - coordinates[-2])
    return edges


def resample_profile_mass(
    profile: LaneProfile,
    warp: WarpField,
    y_ref: np.ndarray,
) -> np.ndarray:
    """Conservatively regrid per-row signal as integrated mass.

    Unlike :func:`resample_profile`, which samples intensity at points, this
    variant treats every source sample as mass uniformly distributed over its
    pixel footprint.  Each reference footprint is mapped back through the
    affine warp, and a cumulative piecewise-linear integral gives its exact
    overlap with the source pixels, including partial edge overlaps.  No
    additional scalar Jacobian is needed.
    """
    y = np.asarray(profile.y, dtype=float).ravel()
    signal = np.asarray(profile.signal, dtype=float).ravel()
    y_ref = np.asarray(y_ref, dtype=float).ravel()
    if y.size != signal.size:
        raise ValueError("profile coordinates and signal must have the same length")
    if y.size == 0:
        return np.zeros(y_ref.size, dtype=float)

    source_edges = _row_pixel_edges(y)
    reference_edges = _row_pixel_edges(y_ref)
    if reference_edges.size == 0:
        return np.zeros(0, dtype=float)
    if warp.identity or not warp.lanes:
        mapped_edges = reference_edges
    else:
        _, warp_b = warp.lane_transform(profile.x_center)
        if not np.isfinite(warp_b) or warp_b == 0.0:
            raise ValueError("warp scale must be finite and non-zero")
        mapped_edges = warp.inverse(profile.x_center, reference_edges)

    # F(x) is the integrated source mass below x.  Within each source pixel,
    # uniform mass makes F piecewise linear; F(high)-F(low) is therefore the
    # exact overlap-conservative mass in the mapped reference footprint.
    cumulative = np.r_[0.0, np.cumsum(signal, dtype=float)]
    low = np.minimum(mapped_edges[:-1], mapped_edges[1:])
    high = np.maximum(mapped_edges[:-1], mapped_edges[1:])
    integral_low = np.interp(low, source_edges, cumulative, left=0.0, right=cumulative[-1])
    integral_high = np.interp(high, source_edges, cumulative, left=0.0, right=cumulative[-1])
    return integral_high - integral_low
