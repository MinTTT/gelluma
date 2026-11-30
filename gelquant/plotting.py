"""Static Matplotlib figures (PNG bytes) for the report and the ZIP export.

Interactive in-app charts live in :mod:`gelquant.interactive`; these figures
are the archival versions.  Every function returns encoded PNG bytes
(``png=True``) or the :class:`matplotlib.figure.Figure` (``png=False``).
"""

from __future__ import annotations

import io
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")  # headless server-side rendering

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .calibration import StandardCurve  # noqa: E402
from .distribution import LaneDistribution, matrix_for_heatmap  # noqa: E402

LANE_CMAP = "viridis"


def _encode(fig: plt.Figure, dpi: int = 130) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buffer.getvalue()


def _prepare(ax: plt.Axes) -> None:
    ax.grid(True, alpha=0.25, linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _lane_colors(n: int) -> np.ndarray:
    return plt.get_cmap(LANE_CMAP)(np.linspace(0.05, 0.92, max(n, 1)))


def _size_ticks(ax: plt.Axes, lo: float, hi: float) -> None:
    candidates = [50, 75, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 10000, 20000]
    ticks = [t for t in candidates if lo * 0.98 <= t <= hi * 1.02]
    if len(ticks) >= 2:
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.minorticks_off()


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def figure_calibration(
    curve: StandardCurve,
    *,
    png: bool = True,
    size: tuple[float, float] = (5.4, 4.2),
) -> bytes | plt.Figure:
    """Migration (reference frame) versus fragment length with the PCHIP curve."""
    fig, ax = plt.subplots(figsize=size)
    grid = curve.grid(200)
    ax.plot(curve.size_at(grid), grid, color="tab:blue", lw=1.8, label="PCHIP standard curve")
    points = curve.per_point
    if not points.empty:
        ax.scatter(
            points["size_bp"], points["y"], s=26, c="tab:red", zorder=3,
            label="marker bands (corrected)", edgecolors="white", linewidths=0.6,
        )
    ax.set_xscale("log")
    ax.invert_yaxis()  # migration runs downwards
    ax.set_xlabel("fragment length (bp)")
    ax.set_ylabel("migration y (px, reference frame)")
    ax.set_title(f"Standard curve (R² = {curve.r2:.4f}, n = {curve.n_points})")
    _size_ticks(ax, float(curve.size.min()), float(curve.size.max()))
    ax.legend(loc="best", fontsize=8)
    _prepare(ax)
    return _encode(fig) if png else fig


# --------------------------------------------------------------------------- #
# Distributions
# --------------------------------------------------------------------------- #
def figure_profile_overlay(
    dists: Iterable[LaneDistribution],
    *,
    png: bool = True,
    size: tuple[float, float] = (9.5, 4.6),
    normalise: bool = True,
    molar: bool = False,
) -> bytes | plt.Figure:
    """Electropherogram-style overlay: mass per log(bp) versus size."""
    dists = list(dists)
    fig, ax = plt.subplots(figsize=size)
    for color, dist in zip(_lane_colors(len(dists)), dists):
        s, mass, mol = dist.sorted_arrays()
        y = mol if molar else mass
        if s.size == 0 or not np.any(y > 0):
            continue
        if normalise:
            y = y / y.max()
        ax.plot(s, y, color=color, lw=1.2, label=dist.label)
    ax.set_xscale("log")
    if dists:
        _size_ticks(ax, min(d.size_min for d in dists), max(d.size_max for d in dists))
    ax.set_xlabel("fragment length (bp)")
    what = "molar" if molar else "mass"
    ax.set_ylabel(f"{what} per log(bp)" + (" (peak = 1)" if normalise else ""))
    ax.set_title("Fragment length distribution per lane")
    if len(dists) <= 32:
        ax.legend(fontsize=7, ncol=2 if len(dists) > 10 else 1, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _prepare(ax)
    return _encode(fig) if png else fig


def figure_ridgeline(
    dists: Iterable[LaneDistribution],
    *,
    png: bool = True,
    size: tuple[float, float] | None = None,
) -> bytes | plt.Figure:
    """Stacked (ridgeline) distributions, one row per lane, peak-normalised."""
    dists = list(dists)
    n = max(1, len(dists))
    if size is None:
        size = (7.8, max(3.2, 0.42 * n + 1.6))
    fig, ax = plt.subplots(figsize=size)
    colors = _lane_colors(n)
    for i, dist in enumerate(dists):
        s, mass, _ = dist.sorted_arrays()
        if s.size == 0 or not np.any(mass > 0):
            continue
        base = float(n - 1 - i)
        y = 0.9 * mass / mass.max()
        ax.fill_between(s, base, base + y, color=colors[i], alpha=0.75, lw=0)
        ax.plot(s, base + y, color="black", lw=0.4, alpha=0.5)
        median = dist.stats.get("median_bp", float("nan"))
        if np.isfinite(median):
            ax.plot([median, median], [base, base + 0.9], color="black", lw=0.6, ls=":")
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels([d.label for d in reversed(dists)], fontsize=7)
    ax.set_xscale("log")
    if dists:
        _size_ticks(ax, min(d.size_min for d in dists), max(d.size_max for d in dists))
    ax.set_xlabel("fragment length (bp)")
    ax.set_title("Fragment length distributions (dotted line = mass median)")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.grid(True, axis="x", alpha=0.25)
    return _encode(fig) if png else fig


def figure_cumulative(
    dists: Iterable[LaneDistribution],
    *,
    png: bool = True,
    size: tuple[float, float] = (6.8, 4.2),
    molar: bool = False,
) -> bytes | plt.Figure:
    """Cumulative mass (or molar) fraction versus size."""
    dists = list(dists)
    fig, ax = plt.subplots(figsize=size)
    for color, dist in zip(_lane_colors(len(dists)), dists):
        s, w_mass, w_mol = dist.sorted_weights()
        weight = w_mol if molar else w_mass
        if s.size == 0 or weight.sum() <= 0:
            continue
        ax.plot(s, np.cumsum(weight) / weight.sum(), color=color, lw=1.3, label=dist.label)
        d50 = dist.stats.get("molar_median_bp" if molar else "median_bp", float("nan"))
        if np.isfinite(d50):
            ax.plot([d50], [0.5], marker="o", ms=3.5, color=color)
    ax.axhline(0.5, color="grey", ls=":", lw=0.8)
    ax.set_xscale("log")
    if dists:
        _size_ticks(ax, min(d.size_min for d in dists), max(d.size_max for d in dists))
    ax.set_xlabel("fragment length (bp)")
    ax.set_ylabel("cumulative molar fraction" if molar else "cumulative mass fraction")
    ax.set_title("Cumulative distribution (dots = D50)")
    if len(dists) <= 32:
        ax.legend(fontsize=7, ncol=2 if len(dists) > 10 else 1, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _prepare(ax)
    return _encode(fig) if png else fig


def figure_heatmap(
    dists: Iterable[LaneDistribution],
    *,
    png: bool = True,
    size: tuple[float, float] | None = None,
    n_bins: int = 80,
    size_min: float | None = None,
    size_max: float | None = None,
) -> bytes | plt.Figure:
    """Lane × size matrix of the per-lane normalised mass (a virtual gel)."""
    dists = list(dists)
    matrix, edges, labels = matrix_for_heatmap(dists, n_bins=n_bins, size_min=size_min, size_max=size_max)
    if size is None:
        size = (9.0, max(4.4, 0.24 * max(1, len(labels)) + 1.5))
    fig, ax = plt.subplots(figsize=size)
    if matrix.size:
        mesh = ax.pcolormesh(edges, np.arange(len(labels) + 1), matrix, cmap="magma", shading="flat")
        fig.colorbar(mesh, ax=ax, label="fraction of lane mass per bin")
        ax.set_xscale("log")
        _size_ticks(ax, float(edges[0]), float(edges[-1]))
    ax.set_ylabel("lane")
    ax.set_yticks(np.arange(len(labels)) + 0.5)
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("fragment length (bp)")
    ax.set_title("Mass distribution by lane")
    return _encode(fig) if png else fig


def figure_size_summary(
    dists: Iterable[LaneDistribution],
    *,
    png: bool = True,
    size: tuple[float, float] = (9.0, 3.6),
) -> bytes | plt.Figure:
    """Per-lane median with D10–D90 range, plus mode and mean."""
    dists = list(dists)
    fig, ax = plt.subplots(figsize=size)
    if not dists:
        return _encode(fig) if png else fig
    x = np.arange(len(dists))
    get = lambda key: np.array([d.stats.get(key, np.nan) for d in dists], dtype=float)  # noqa: E731
    median, d10, d90, mode, mean = get("median_bp"), get("d10_bp"), get("d90_bp"), get("mode_bp"), get("mean_bp")
    ax.errorbar(
        x, median, yerr=[np.clip(median - d10, 0, None), np.clip(d90 - median, 0, None)],
        fmt="o", ms=4, lw=0.9, capsize=2.5, color="tab:blue", label="median, D10–D90",
    )
    ax.plot(x, mode, "s", ms=3.5, color="tab:red", label="mode")
    ax.plot(x, mean, "^", ms=3.5, color="tab:green", label="mean")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([d.label for d in dists], rotation=90, fontsize=7)
    ax.set_ylabel("fragment length (bp)")
    ax.set_title("Size summary per lane (mass weighted)")
    ax.legend(fontsize=8)
    _prepare(ax)
    return _encode(fig) if png else fig


def figure_marker_lane(
    profile_y: np.ndarray,
    signal: np.ndarray,
    bands: Sequence[tuple[float, float, float]] = (),
    *,
    label: str = "marker",
    png: bool = True,
    size: tuple[float, float] = (4.0, 5.0),
    sizes: Sequence[float | None] | None = None,
) -> bytes | plt.Figure:
    """Marker lane profile with the detected bands and their size labels."""
    fig, ax = plt.subplots(figsize=size)
    ax.plot(np.asarray(signal, dtype=float), np.asarray(profile_y, dtype=float), lw=0.8, color="black")
    for i, band in enumerate(bands):
        by, height = float(band[0]), float(band[1])
        ax.plot([height], [by], marker="<", ms=4, color="tab:red")
        if sizes is not None and i < len(sizes) and sizes[i]:
            ax.annotate(f"{int(round(float(sizes[i])))}", (height, by), fontsize=7, xytext=(4, -2), textcoords="offset points")
    ax.invert_yaxis()
    ax.set_xlabel("intensity (background removed)")
    ax.set_ylabel("migration y (px)")
    ax.set_title(f"Marker lane {label}")
    _prepare(ax)
    return _encode(fig) if png else fig
