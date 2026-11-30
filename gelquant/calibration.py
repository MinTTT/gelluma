"""Size (bp) calibration: standard curve from marker bands.

The standard curve maps migration ``y`` (image row in the reference frame of
:class:`~gelquant.profile.WarpField`) to fragment length.  Agarose gels are
roughly linear in ``log(bp)`` versus distance but bend at both ends.

Models (``model=``)
-------------------
``"smooth"``     (default) least-squares cubic regression spline of
                 log10(size) on y with knots every ``knot_spacing`` px.  It
                 follows the bends but not the ±1 px scatter of individual
                 bands, which matters because distributions are divided by the
                 curve's *slope*: an interpolating curve through closely spaced
                 points from several ladders has a jittery slope that shows up
                 as fake peaks.
``"pchip"``      point-to-point monotone interpolation (exact at every band).
``"poly3"``      cubic polynomial.
``"loglinear"``  straight line in log10(size).

Every model is tabulated on a dense grid; outside the marker range the curve
continues linearly with the end slope (extrapolation – the UI warns).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator, make_lsq_spline

EPS = 1e-9
MODELS = ("smooth", "pchip", "poly3", "loglinear")
_GRID_N = 4000


def _aggregate(y: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse repeated sizes (same band in several marker lanes) to medians."""
    unique = np.unique(sizes)
    y_med = np.array([float(np.median(y[sizes == s])) for s in unique], dtype=float)
    keep = np.isfinite(y_med)
    return y_med[keep], unique[keep].astype(float)


def _lsq_spline(y: np.ndarray, logs: np.ndarray, knot_spacing: float):
    """Cubic LSQ spline with as many uniform interior knots as the data allow."""
    y0, y1 = float(y.min()), float(y.max())
    n_int = max(0, int(round((y1 - y0) / max(knot_spacing, 1.0))) - 1)
    n_int = min(n_int, max(0, y.size - 4))
    while n_int >= 0:
        interior = np.linspace(y0, y1, n_int + 2)[1:-1]
        t = np.r_[[y0] * 4, interior, [y1] * 4]
        try:
            spl = make_lsq_spline(y, logs, t, k=3)
        except (ValueError, np.linalg.LinAlgError):
            n_int -= 1
            continue
        grid = np.linspace(y0, y1, 400)
        if np.all(np.diff(spl(grid)) < 0):
            return spl
        n_int -= 1  # not monotone: smoother
    return None


def _pchip_derivative(y: np.ndarray, logs: np.ndarray, f: PchipInterpolator):
    """PCHIP derivative with finite negative end slopes for extrapolation.

    PCHIP may set an endpoint derivative to zero even for strictly monotone
    data.  That is harmless inside the fitted interval but makes inverse
    extrapolation infinite.  Replace only unsafe endpoint values with the
    adjacent secant slope from the aggregated marker points, retaining every
    interior derivative unchanged.
    """
    derivative = f.derivative()
    secants = np.diff(logs) / np.diff(y)
    endpoints = [float(derivative(y[0])), float(derivative(y[-1]))]
    fallbacks = [float(secants[0]), float(secants[-1])]
    tiny = 1e-12 * max(1.0, float(np.max(np.abs(secants))))
    safe_ends: list[float] = []
    for value, fallback in zip(endpoints, fallbacks):
        if (not np.isfinite(value)) or value >= -tiny:
            if not np.isfinite(fallback) or fallback >= -tiny:
                raise ValueError("marker calibration requires finite, strictly decreasing endpoint slopes")
            value = fallback
        safe_ends.append(value)

    def evaluated(v):
        coordinates = np.asarray(v, dtype=float)
        values = np.asarray(derivative(v), dtype=float)
        if values.size:
            values = np.where(coordinates == y[0], safe_ends[0], values)
            values = np.where(coordinates == y[-1], safe_ends[-1], values)
        return values

    return evaluated


def _fit(y_pts: np.ndarray, logs_pts: np.ndarray, model: str, knot_spacing: float):
    """Return ``(callable f(y) -> log10 size, derivative callable, model actually used)``."""
    order = np.argsort(y_pts)
    y, ls = y_pts[order], logs_pts[order]
    if model == "smooth" and y.size >= 5:
        spl = _lsq_spline(y, ls, knot_spacing)
        if spl is not None:
            return spl, spl.derivative(), "smooth"
        model = "pchip"
    if model in ("poly3", "smooth") and y.size >= 4:
        coef = np.polyfit(y, ls, 3)
        grid = np.linspace(y[0], y[-1], 400)
        if np.all(np.diff(np.polyval(coef, grid)) < 0):
            return (lambda v: np.polyval(coef, v)), (lambda v: np.polyval(np.polyder(coef), v)), "poly3"
        model = "pchip"
    if model == "loglinear" or y.size == 2:
        coef = np.polyfit(y, ls, 1)
        return (lambda v: np.polyval(coef, v)), (lambda v: np.full_like(np.asarray(v, float), coef[0])), "loglinear"
    f = PchipInterpolator(y, ls, extrapolate=True)
    return f, _pchip_derivative(y, ls, f), "pchip"


@dataclass
class StandardCurve:
    """Monotone ``y ↔ size`` calibration through labelled marker bands."""

    y: np.ndarray  # ascending migration of the (aggregated) marker sizes
    size: np.ndarray  # matching sizes (descending)
    y_min: float = 0.0
    y_max: float = 0.0
    r2: float = float("nan")
    rmse_log10: float = float("nan")
    n_points: int = 0
    n_lanes: int = 1
    model: str = "smooth"
    per_point: pd.DataFrame = field(default_factory=pd.DataFrame)
    _gy: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    _gl: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    _gd: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_bands(
        cls,
        points: list[tuple[np.ndarray, np.ndarray]] | np.ndarray,
        sizes: np.ndarray | None = None,
        *,
        n_lanes: int = 1,
        model: str = "smooth",
        knot_spacing: float = 60.0,
    ) -> "StandardCurve":
        """Build from ``[(y_lane, sizes_lane), ...]`` or flat ``(y, sizes)``."""
        if model not in MODELS:
            raise ValueError(f"unknown calibration model {model!r}")
        if isinstance(points, np.ndarray):
            pairs = [(np.asarray(points, float).ravel(), np.asarray(sizes, float).ravel())]
        else:
            pairs = [(np.asarray(y, float).ravel(), np.asarray(s, float).ravel()) for y, s in points]
        for lane_y, lane_sizes in pairs:
            if lane_y.size != lane_sizes.size:
                raise ValueError("each marker lane must have equal numbers of migration rows and sizes")
        ys_all = np.concatenate([p[0] for p in pairs]) if pairs else np.zeros(0)
        ss_all = np.concatenate([p[1] for p in pairs]) if pairs else np.zeros(0)
        good = np.isfinite(ys_all) & np.isfinite(ss_all) & (ss_all > 0)
        ys_all, ss_all = ys_all[good], ss_all[good]
        if ys_all.size < 2:
            raise ValueError("need at least two marker bands to build a standard curve")
        y_med, size_med = _aggregate(ys_all, ss_all)
        if y_med.size < 2:
            raise ValueError("marker bands must span at least two distinct sizes")
        order = np.argsort(y_med)
        y_sorted, size_sorted = y_med[order], size_med[order]
        if np.any(np.diff(y_sorted) <= 0):
            raise ValueError("distinct marker sizes must have distinct migration rows")
        if np.any(np.diff(size_sorted) >= 0):
            raise ValueError("marker sizes must strictly decrease as migration rows increase")

        # Fit the model on the aggregated points (one per size, equal weight).
        f, df, used = _fit(y_sorted, np.log10(size_sorted), model, knot_spacing)

        y0, y1 = float(y_sorted[0]), float(y_sorted[-1])
        gy = np.linspace(y0, y1, _GRID_N)
        gl = np.asarray(f(gy), dtype=float)
        gd = np.asarray(df(gy), dtype=float)
        if not np.all(np.diff(gl) < 0):  # last line of defence: point-to-point
            f, df, used = _fit(y_sorted, np.log10(size_sorted), "pchip", knot_spacing)
            gl, gd = np.asarray(f(gy), float), np.asarray(df(gy), float)

        curve = cls(
            y=y_sorted, size=size_sorted, y_min=y0, y_max=y1, n_points=int(ys_all.size), n_lanes=int(n_lanes),
            model=used, _gy=gy, _gl=gl, _gd=gd,
        )
        pred = np.log10(curve.size_at(ys_all))
        resid = np.log10(ss_all) - pred
        ss_tot = float(np.sum((np.log10(ss_all) - np.log10(ss_all).mean()) ** 2))
        curve.r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else float("nan")
        curve.rmse_log10 = float(np.sqrt(np.mean(resid**2)))
        curve.per_point = pd.DataFrame(
            {"y": ys_all, "size_bp": ss_all, "size_fit_bp": 10**pred, "residual_log10": resid}
        )
        return curve

    # ---------------------------------------------------------------- mapping
    def _log_at(self, y: np.ndarray) -> np.ndarray:
        gy, gl = self._gy, self._gl
        out = np.interp(y, gy, gl)
        lo, hi = y < gy[0], y > gy[-1]
        if lo.any():
            out[lo] = gl[0] + self._gd[0] * (y[lo] - gy[0])
        if hi.any():
            out[hi] = gl[-1] + self._gd[-1] * (y[hi] - gy[-1])
        return out

    def size_at(self, y: np.ndarray | float) -> np.ndarray:
        """Fragment length (bp) at migration coordinate ``y``."""
        y_arr = np.atleast_1d(np.asarray(y, dtype=float))
        out = np.power(10.0, self._log_at(y_arr))
        return out if np.ndim(y) else out[0]

    def y_for_size(self, size: np.ndarray | float) -> np.ndarray:
        """Migration coordinate of a fragment length."""
        ls = np.log10(np.clip(np.atleast_1d(np.asarray(size, dtype=float)), 1e-3, None))
        gy, gl = self._gy[::-1], self._gl[::-1]  # increasing log size
        out = np.interp(ls, gl, gy)
        lo, hi = ls < gl[0], ls > gl[-1]
        if lo.any():  # smaller than the smallest marker: below the bottom band
            out[lo] = gy[0] + (ls[lo] - gl[0]) / self._gd[-1]
        if hi.any():
            out[hi] = gy[-1] + (ls[hi] - gl[-1]) / self._gd[0]
        return out if np.ndim(size) else out[0]

    def in_range(self, y: np.ndarray | float) -> np.ndarray:
        y_arr = np.asarray(y, dtype=float)
        return (y_arr >= self.y_min) & (y_arr <= self.y_max)

    # -------------------------------------------------------------- derivative
    def dlog_size_dy(self, y: np.ndarray | float) -> np.ndarray:
        """``d(log10 size)/d(y)`` (negative: larger fragments migrate less)."""
        y_arr = np.atleast_1d(np.asarray(y, dtype=float))
        out = np.interp(y_arr, self._gy, self._gd)  # held constant outside (linear extrapolation)
        return out if np.ndim(y) else out[0]

    def d_size_dy(self, y: np.ndarray | float) -> np.ndarray:
        """``d(size)/d(y)`` in bp per pixel."""
        y_arr = np.atleast_1d(np.asarray(y, dtype=float))
        out = self.size_at(y_arr) * np.log(10.0) * self.dlog_size_dy(y_arr)
        return out if np.ndim(y) else out[0]

    # ---------------------------------------------------------------- summary
    @property
    def size_range(self) -> tuple[float, float]:
        return float(self.size.min()), float(self.size.max())

    @property
    def span_px(self) -> float:
        return float(self.y_max - self.y_min)

    def grid(self, n: int = 200) -> np.ndarray:
        return np.linspace(self.y_min, self.y_max, max(2, int(n)))

    def summary(self) -> dict[str, float | int | str]:
        return {
            "model": self.model,
            "n_bands": int(self.n_points),
            "n_marker_lanes": int(self.n_lanes),
            "size_min_bp": float(self.size.min()),
            "size_max_bp": float(self.size.max()),
            "y_min": float(self.y_min),
            "y_max": float(self.y_max),
            "span_px": float(self.span_px),
            "r2_log_size": float(self.r2),
            "rmse_log10": float(self.rmse_log10),
        }

    def to_frame(self, n: int = 200) -> pd.DataFrame:
        """The fitted curve, tabulated (for export)."""
        g = self.grid(n)
        return pd.DataFrame({"y": g, "size_bp": self.size_at(g), "dlog10size_dy": self.dlog_size_dy(g)})


def _enforce_decreasing(values: np.ndarray) -> np.ndarray:
    """Make ``values`` strictly decreasing without reordering (mislabelled bands)."""
    out = np.array(values, dtype=float, copy=True)
    floor = max(1.0, float(np.nanmin(out)) * 0.5)
    for k in range(1, out.size):
        if not np.isfinite(out[k]) or out[k] >= out[k - 1]:
            out[k] = max(floor, out[k - 1] * (1.0 - 1e-3))
        if out[k] <= 0:
            out[k] = floor
    return out


def suggest_analysis_window(curve: StandardCurve, margin: float = 0.10) -> tuple[float, float]:
    """The calibrated span trimmed by ``margin`` (fraction of its log range)."""
    lo, hi = curve.size_range
    log_lo, log_hi = np.log10(lo), np.log10(hi)
    pad = margin * (log_hi - log_lo)
    return float(10 ** (log_lo + pad)), float(10 ** (log_hi - pad))
