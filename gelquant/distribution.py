"""Fragment-length distributions from lane profiles.

The physics of the measurement
------------------------------
In an ethidium-stained agarose gel, the fluorescence of a band is
approximately proportional to the *mass* of DNA in it.  A lane profile is
therefore a mass per pixel-row signal.  Converting it to a size distribution
needs the local Jacobian of the calibration:

* a row of pixels ``dy`` contains fragments spanning ``dS = |dS/dy| dy``
  base pairs, so the **mass density per bp** is ``w / |dS/dy|``;
* the number of molecules is proportional to mass / length, so the
  **molar (molecule) density per bp** is ``w / (|dS/dy| S)``.

Both are reported.  Sizing decisions for NGS libraries (average fragment
length, percentage of adaptor-dimer / over-long fragments) are usually made on
the mass distribution, while molar quantities matter for pooling.

All weights are kept in "pixel intensity" units so that a lane's totals remain
comparable to the raw image.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .calibration import StandardCurve
from .profile import WarpField, LaneProfile, resample_profile_mass

EPS = 1e-12


# --------------------------------------------------------------------------- #
# Weighted statistics helpers
# --------------------------------------------------------------------------- #
def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: np.ndarray | float) -> np.ndarray:
    """Weighted quantiles using the midpoint of the cumulative weight."""
    values = np.asarray(values, dtype=float).ravel()
    weights = np.asarray(weights, dtype=float).ravel()
    good = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[good], weights[good]
    if values.size == 0:
        return np.full(np.atleast_1d(q).shape, np.nan)
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cum = np.cumsum(weights)
    total = cum[-1]
    if total <= 0:
        return np.full(np.atleast_1d(q).shape, np.nan)
    # Weighted CDF evaluated at the sample midpoints.
    cdf = (cum - 0.5 * weights) / total
    out = np.interp(q, cdf, values, left=values[0], right=values[-1])
    return out


def weighted_mode(log_values: np.ndarray, weights: np.ndarray, bins: int = 240) -> float:
    """Mode of a weighted distribution of (log) sizes, in bp."""
    log_values = np.asarray(log_values, dtype=float).ravel()
    weights = np.asarray(weights, dtype=float).ravel()
    good = np.isfinite(log_values) & np.isfinite(weights) & (weights > 0)
    if good.sum() < 3:
        return float("nan")
    lv, w = log_values[good], weights[good]
    lo, hi = float(lv.min()), float(lv.max())
    if hi - lo <= 0:
        return float(10 ** lo)
    edges = np.linspace(lo, hi, int(bins) + 1)
    hist, _ = np.histogram(lv, bins=edges, weights=w)
    centres = 0.5 * (edges[1:] + edges[:-1])
    if hist.sum() <= 0:
        return float("nan")
    # Light smoothing so the mode is stable against binning noise.
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    kernel /= kernel.sum()
    smooth = np.convolve(hist, kernel, mode="same")
    return float(10 ** centres[int(np.argmax(smooth))])


@dataclass
class Bin:
    """One size bin of a distribution."""

    low: float
    high: float
    centre: float
    mass: float
    molar: float
    mass_fraction: float = 0.0
    molar_fraction: float = 0.0


@dataclass
class LaneDistribution:
    """Size distribution measured in one lane, with summary statistics."""

    lane_id: int
    label: str
    x_center: float
    is_marker: bool
    size_min: float
    size_max: float

    #: per-row samples (reference frame).  ``weight`` is the DNA mass in each
    #: pixel row; ``mass_density``/``molar_density`` are per log10(bp), i.e.
    #: what an electropherogram on a log size axis shows.
    y_ref: np.ndarray
    weight: np.ndarray
    size: np.ndarray
    mass_density: np.ndarray
    molar_density: np.ndarray

    total_signal: float
    snr: float
    noise: float
    saturated_fraction: float

    bins: list[Bin] = field(default_factory=list)
    stats: dict[str, float] = field(default_factory=dict)
    quality: list[str] = field(default_factory=list)

    # ------------------------------------------------------------- accessors
    @property
    def molar_weight(self) -> np.ndarray:
        """Molecules per pixel row (mass / length)."""
        return self.weight / np.maximum(self.size, EPS)

    @property
    def cumulative_mass(self) -> np.ndarray:
        order = np.argsort(self.size)
        weight = self.weight[order]
        total = weight.sum()
        if total <= 0:
            return np.zeros_like(weight)
        return np.cumsum(weight) / total

    @property
    def cumulative_molar(self) -> np.ndarray:
        order = np.argsort(self.size)
        weight = self.molar_weight[order]
        total = weight.sum()
        if total <= 0:
            return np.zeros_like(weight)
        return np.cumsum(weight) / total

    def sorted_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(size, mass density, molar density)`` sorted by size (for plots)."""
        order = np.argsort(self.size)
        return self.size[order], self.mass_density[order], self.molar_density[order]

    def sorted_weights(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(size, mass per row, molecules per row)`` sorted by size (for sums)."""
        order = np.argsort(self.size)
        return self.size[order], self.weight[order], self.molar_weight[order]

    def as_row(self) -> dict[str, float | str | int]:
        row: dict[str, float | str | int] = {
            "lane": self.lane_id,
            "label": self.label,
            "marker": int(self.is_marker),
            "x_center": round(float(self.x_center), 1),
            "total_signal": round(float(self.total_signal), 1),
            "snr": round(float(self.snr), 2) if np.isfinite(self.snr) else np.inf,
            "saturated_pct": round(100.0 * float(self.saturated_fraction), 2),
        }
        row.update({k: (round(float(v), 3) if np.isfinite(v) else np.nan) for k, v in self.stats.items()})
        return row


def bin_edges_for_window(
    size_min: float,
    size_max: float,
    *,
    n_bins: int = 60,
    bin_mode: str = "log",
    bin_width: float = 25.0,
) -> np.ndarray:
    """Bin edges for the analysis window (log-spaced by default)."""
    lo = max(float(size_min), 1e-3)
    hi = max(float(size_max), lo * (1 + 1e-6))
    if bin_mode == "linear":
        width = max(1.0, float(bin_width))
        n = int(np.ceil((hi - lo) / width))
        n = int(np.clip(n, 5, 400))
        return np.linspace(lo, hi, n + 1)
    n = int(np.clip(n_bins, 5, 400))
    return np.geomspace(lo, hi, n + 1)


def _bin_values(
    size: np.ndarray,
    weight: np.ndarray,
    edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum per-row mass and molecule counts into size bins."""
    if size.size == 0:
        return np.zeros(edges.size - 1), np.zeros(edges.size - 1)
    idx = np.digitize(size, edges) - 1
    ok = (idx >= 0) & (idx < edges.size - 1)
    mass_bins = np.bincount(idx[ok], weights=weight[ok], minlength=edges.size - 1).astype(float)
    molar_weights = weight[ok] / np.maximum(size[ok], EPS)
    molar_bins = np.bincount(idx[ok], weights=molar_weights, minlength=edges.size - 1).astype(float)
    return mass_bins, molar_bins


def analyse_lane(
    profile: LaneProfile,
    curve: StandardCurve,
    warp: WarpField,
    *,
    size_range: tuple[float, float],
    n_bins: int = 60,
    bin_mode: str = "log",
    bin_width: float = 25.0,
    size_bins: list[tuple[str, float, float]] | None = None,
) -> LaneDistribution:
    """Measure the fragment-length distribution of one lane.

    ``profile`` is in original image coordinates; it is resampled through
    ``warp`` onto the calibration's reference rows before sizing, so that lanes
    between two marker lanes are corrected by an interpolation of both.
    """
    size_lo, size_hi = float(min(size_range)), float(max(size_range))
    if size_hi <= size_lo:
        raise ValueError("size_range must be increasing")

    # Row window covering the requested size interval (size decreases as y grows).
    y_top = float(curve.y_for_size(size_hi))
    y_bottom = float(curve.y_for_size(size_lo))
    y_lo, y_hi = min(y_top, y_bottom), max(y_top, y_bottom)

    y_ref = np.arange(np.floor(y_lo), np.ceil(y_hi) + 1.0, dtype=float)
    if y_ref.size < 3:
        raise ValueError("analysis window is smaller than the image resolution")
    # Integrate source-pixel mass into each reference-pixel footprint.  This
    # overlap-conservative regridding already includes the affine row Jacobian
    # and neither drops nor duplicates mass under compression or expansion.
    signal = resample_profile_mass(profile, warp, y_ref)

    size = np.asarray(curve.size_at(y_ref), dtype=float)
    inside = (size >= size_lo) & (size <= size_hi) & np.isfinite(size)
    # |d log10(size) / dy|: converts mass per pixel row into mass per log10(bp).
    jacobian = np.abs(np.asarray(curve.dlog_size_dy(y_ref), dtype=float))
    jacobian = np.maximum(jacobian, EPS)

    weight = np.where(inside, signal, 0.0)
    weight = np.clip(weight, 0.0, None)
    total = float(weight.sum())

    edges = bin_edges_for_window(size_lo, size_hi, n_bins=n_bins, bin_mode=bin_mode, bin_width=bin_width)
    mass_bins, molar_bins = _bin_values(size[inside], weight[inside], edges)
    centres = np.sqrt(edges[1:] * edges[:-1]) if bin_mode != "linear" else 0.5 * (edges[1:] + edges[:-1])
    mass_total = float(mass_bins.sum())
    molar_total = float(molar_bins.sum())
    bins = [
        Bin(
            low=float(edges[i]),
            high=float(edges[i + 1]),
            centre=float(centres[i]),
            mass=float(mass_bins[i]),
            molar=float(molar_bins[i]),
            mass_fraction=float(mass_bins[i] / mass_total) if mass_total > 0 else 0.0,
            molar_fraction=float(molar_bins[i] / molar_total) if molar_total > 0 else 0.0,
        )
        for i in range(len(mass_bins))
    ]

    stats: dict[str, float] = {}
    quality: list[str] = []
    if total > 0:
        s_ok = size[inside]
        w_ok = weight[inside]
        molar_w = w_ok / np.maximum(s_ok, EPS)  # molecules per row
        # The mode is the peak of the electropherogram (mass per log bp).
        stats["mode_bp"] = weighted_mode(np.log10(s_ok), w_ok)
        stats["mean_bp"] = float(np.average(s_ok, weights=w_ok))
        stats["median_bp"] = float(weighted_quantile(s_ok, w_ok, 0.5))
        stats["d10_bp"] = float(weighted_quantile(s_ok, w_ok, 0.10))
        stats["d90_bp"] = float(weighted_quantile(s_ok, w_ok, 0.90))
        stats["molar_mean_bp"] = float(np.average(s_ok, weights=molar_w))
        stats["molar_median_bp"] = float(weighted_quantile(s_ok, molar_w, 0.5))
        stats["frac_under_50"] = float(w_ok[s_ok < 50].sum() / total)
        stats["frac_under_100"] = float(w_ok[s_ok < 100].sum() / total)
        stats["frac_under_150"] = float(w_ok[s_ok < 150].sum() / total)
        stats["frac_over_1000"] = float(w_ok[s_ok > 1000].sum() / total)
        for name, low, high in size_bins or []:
            key = f"pct_{name}"
            stats[key] = float(100.0 * w_ok[(s_ok >= low) & (s_ok < high)].sum() / total)
        stats["window_px"] = float(y_ref.size)
    else:
        for key in (
            "mode_bp",
            "mean_bp",
            "median_bp",
            "d10_bp",
            "d90_bp",
            "molar_mean_bp",
            "molar_median_bp",
            "frac_under_50",
            "frac_under_100",
            "frac_under_150",
            "frac_over_1000",
        ):
            stats[key] = float("nan")

    if total <= 0:
        quality.append("no signal in window")
    elif profile.noise > 0 and total < 20 * profile.noise * max(1.0, y_ref.size) ** 0.5:
        quality.append("low signal (close to noise)")
    if profile.saturated_fraction > 0.5:
        quality.append("band saturation >50%")
    elif profile.saturated_fraction > 0.05:
        quality.append("partially saturated")

    return LaneDistribution(
        lane_id=profile.lane_id,
        label=profile.label or f"L{profile.lane_id}",
        x_center=float(profile.x_center),
        is_marker=False,
        size_min=size_lo,
        size_max=size_hi,
        y_ref=y_ref,
        weight=weight,
        size=size,
        mass_density=weight / jacobian,
        molar_density=weight / jacobian / np.maximum(size, EPS),
        total_signal=total,
        snr=profile.snr,
        noise=profile.noise,
        saturated_fraction=profile.saturated_fraction,
        bins=bins,
        stats=stats,
        quality=quality,
    )


def distributions_to_frame(dists: list[LaneDistribution]) -> pd.DataFrame:
    """One row per lane (the summary table shown in the UI)."""
    if not dists:
        return pd.DataFrame()
    return pd.DataFrame([d.as_row() for d in dists])


def profile_long_frame(dists: list[LaneDistribution]) -> pd.DataFrame:
    """Per-row size/density table for export and fine-grained plotting."""
    frames = []
    for dist in dists:
        s, mass, molar = dist.sorted_arrays()
        _, w_mass, w_molar = dist.sorted_weights()
        frames.append(
            pd.DataFrame(
                {
                    "lane": dist.lane_id,
                    "label": dist.label,
                    "size_bp": s,
                    "mass_per_log10bp": mass,
                    "molar_per_log10bp": molar,
                    "mass_fraction": w_mass / w_mass.sum() if w_mass.sum() > 0 else 0.0,
                    "molar_fraction": w_molar / w_molar.sum() if w_molar.sum() > 0 else 0.0,
                }
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def bin_frame(dists: list[LaneDistribution]) -> pd.DataFrame:
    rows = []
    for dist in dists:
        for b in dist.bins:
            rows.append(
                {
                    "lane": dist.lane_id,
                    "label": dist.label,
                    "bin_low_bp": round(b.low, 1),
                    "bin_high_bp": round(b.high, 1),
                    "bin_centre_bp": round(b.centre, 1),
                    "mass": b.mass,
                    "molar": b.molar,
                    "mass_fraction": b.mass_fraction,
                    "molar_fraction": b.molar_fraction,
                }
            )
    return pd.DataFrame(rows)


def matrix_for_heatmap(
    dists: list[LaneDistribution],
    *,
    n_bins: int = 80,
    size_min: float | None = None,
    size_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Row-normalised mass matrix (lanes × log-spaced bins) and the bin edges."""
    if not dists:
        return np.zeros((0, 0)), np.zeros(0), []
    lo = size_min if size_min is not None else min(d.size_min for d in dists)
    hi = size_max if size_max is not None else max(d.size_max for d in dists)
    edges = np.geomspace(max(lo, 1e-3), max(hi, lo * 1.01), int(n_bins) + 1)
    matrix = np.zeros((len(dists), edges.size - 1), dtype=float)
    labels: list[str] = []
    for i, dist in enumerate(dists):
        s, mass, _ = dist.sorted_weights()
        idx = np.digitize(s, edges) - 1
        ok = (idx >= 0) & (idx < edges.size - 1)
        row = np.bincount(idx[ok], weights=mass[ok], minlength=edges.size - 1).astype(float)
        total = row.sum()
        matrix[i] = row / total if total > 0 else row
        labels.append(dist.label)
    return matrix, edges, labels


def _parse_bp_value(text: str) -> float | None:
    """Parse a fragment length such as ``'150'``, ``'1000bp'``, ``'1.5 kb'`` into bp."""
    s = text.strip().lower().replace(" ", "")
    if not s:
        return None
    scale = 1.0
    if s.endswith("kb"):
        scale = 1000.0
        s = s[:-2]
    elif s.endswith("bp"):
        s = s[:-2]
    try:
        val = float(s) * scale
    except ValueError:
        return None
    return val if np.isfinite(val) and val > 0 else None


def parse_size_bins(text: str) -> list[tuple[str, float, float]]:
    """Parse region ranges such as ``"100-150; 150-1000bp"`` into ``(name, low_bp, high_bp)``."""
    bins: list[tuple[str, float, float]] = []
    cleaned = text.replace("\n", ",").replace(";", ",")
    for token in cleaned.split(","):
        token = token.strip()
        if not token:
            continue
        for sep in ("–", "..", ":", "-"):
            if sep in token:
                a, b = token.split(sep, 1)
                low = _parse_bp_value(a)
                high = _parse_bp_value(b)
                if low is not None and high is not None and high > low > 0:
                    bins.append((f"{int(round(low))}_{int(round(high))}", low, high))
                break
    return bins


def analyse_regions(
    dists: list[LaneDistribution],
    regions: list[tuple[str, float, float]],
) -> pd.DataFrame:
    """Region-level fragment-length and mole-ratio analysis per lane.

    For every ``(lane, region)`` returns mass-weighted and molar-weighted
    average size, median, mode, mass fraction of the lane (``mass_pct``),
    molar fraction of the lane (``molar_pct``), and molar share among the
    defined regions (``region_molar_pct``).
    """
    columns = [
        "lane",
        "label",
        "region",
        "from_bp",
        "to_bp",
        "mean_bp",
        "molar_mean_bp",
        "median_bp",
        "mode_bp",
        "molar_pct",
        "region_molar_pct",
        "mass_pct",
        "signal",
    ]
    if not dists or not regions:
        return pd.DataFrame(columns=columns)

    lows = {float(lo) for _, lo, _ in regions}
    rows: list[dict[str, float | int | str]] = []
    for dist in dists:
        s, w_mass, w_molar = dist.sorted_weights()
        total_mass = float(w_mass.sum())
        total_molar = float(w_molar.sum())

        masks: list[np.ndarray] = []
        reg_molar: list[float] = []
        for _, lo, hi in regions:
            lo_f, hi_f = float(lo), float(hi)
            # Use half-open [lo, hi) when hi is also the start of another region
            # so adjacent ranges (e.g. 100-150; 150-1000) never double-count.
            upper = (s < hi_f) if (hi_f in lows and hi_f != lo_f) else (s <= hi_f)
            mask = (s >= lo_f) & upper
            masks.append(mask)
            reg_molar.append(float(w_molar[mask].sum()))
        regions_total_molar = float(sum(reg_molar))

        for (_, lo, hi), mask, molar_in in zip(regions, masks, reg_molar):
            lo_f, hi_f = float(lo), float(hi)
            s_r = s[mask]
            wm_r = w_mass[mask]
            wn_r = w_molar[mask]
            mass_in = float(wm_r.sum())
            if mass_in > 0 and molar_in > 0 and s_r.size > 0:
                mean_bp = float(np.average(s_r, weights=wm_r))
                molar_mean_bp = float(np.average(s_r, weights=wn_r))
                median_bp = float(weighted_quantile(s_r, wm_r, 0.5))
                mode_bp = weighted_mode(np.log10(s_r), wm_r)
                if not np.isfinite(mode_bp):
                    mode_bp = float(s_r[int(np.argmax(wm_r))])
            else:
                mean_bp = molar_mean_bp = median_bp = mode_bp = float("nan")

            rows.append(
                {
                    "lane": int(dist.lane_id),
                    "label": dist.label,
                    "region": f"{int(round(lo_f))}–{int(round(hi_f))} bp",
                    "from_bp": round(lo_f, 1),
                    "to_bp": round(hi_f, 1),
                    "mean_bp": round(mean_bp, 1) if np.isfinite(mean_bp) else np.nan,
                    "molar_mean_bp": round(molar_mean_bp, 1) if np.isfinite(molar_mean_bp) else np.nan,
                    "median_bp": round(median_bp, 1) if np.isfinite(median_bp) else np.nan,
                    "mode_bp": round(mode_bp, 1) if np.isfinite(mode_bp) else np.nan,
                    "molar_pct": round(100.0 * molar_in / total_molar, 2) if total_molar > 0 else 0.0,
                    "region_molar_pct": round(100.0 * molar_in / regions_total_molar, 2) if regions_total_molar > 0 else 0.0,
                    "mass_pct": round(100.0 * mass_in / total_mass, 2) if total_mass > 0 else 0.0,
                    "signal": round(mass_in, 1),
                }
            )
    return pd.DataFrame(rows, columns=columns)
