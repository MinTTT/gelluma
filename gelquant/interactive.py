"""Interactive Plotly figures for the Streamlit front-end.

Kept separate from :mod:`gelquant.plotting` (static Matplotlib for exports) so
that the core package does not depend on Plotly.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import plotly.graph_objects as go

from .calibration import StandardCurve
from .distribution import LaneDistribution

_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf", "#393b79", "#ad494a", "#637939", "#7b4173", "#3182bd", "#e6550d",
    "#31a354", "#756bb1", "#636363", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#1b9e77",
    "#d95f02", "#7570b3",
]
_SIZE_TICKS = [25, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000, 1500, 2000, 3000, 5000, 10000, 20000]


def _log_axis(fig: go.Figure, lo: float, hi: float) -> None:
    ticks = [t for t in _SIZE_TICKS if lo * 0.98 <= t <= hi * 1.02]
    fig.update_xaxes(type="log", tickvals=ticks or None, ticktext=[str(t) for t in ticks] or None)


def gel_figure(
    rgb: np.ndarray,
    lanes: Sequence = (),
    *,
    bands: dict[int, Sequence] | None = None,
    height: int = 640,
    title: str = "",
    negative: bool = False,
) -> go.Figure:
    """The gel as a zoomable image with lane centres and labelled marker bands."""
    import base64
    import io

    from PIL import Image

    h, w = rgb.shape[:2]
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb)).save(buffer, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    fig = go.Figure(go.Image(source=uri, hovertemplate="x=%{x}<br>y=%{y}<extra></extra>"))
    marker_color = "#d97706" if negative else "#ffb000"
    sample_color = "#0077cc" if negative else "#00c8ff"
    empty_color = "#64748b" if negative else "#6b8794"
    band_color = "#dc2626" if negative else "#ff4b4b"
    band_text = "#ffffff" if negative else "#ff8080"
    band_bg = "rgba(185,28,28,0.78)" if negative else "rgba(0,0,0,0.45)"
    label_bg = "rgba(255,255,255,0.82)" if negative else "rgba(0,0,0,0.55)"
    for lane in lanes:
        color = marker_color if lane.is_marker else (empty_color if lane.is_empty else sample_color)
        fig.add_shape(
            type="line", x0=lane.x_center, x1=lane.x_center, y0=0, y1=h,
            line=dict(color=color, width=1.2 if negative else 1, dash="dot" if not lane.is_marker else "solid"),
            opacity=0.8 if negative else 0.7,
        )
        fig.add_annotation(
            x=lane.x_center, y=6, text=lane.label, showarrow=False, yanchor="top",
            font=dict(size=10, color=color), bgcolor=label_bg,
        )
        for band in (bands or {}).get(lane.lane_id, []):
            fig.add_shape(
                type="line", x0=lane.x_center - lane.half_width, x1=lane.x_center + lane.half_width,
                y0=band.y, y1=band.y, line=dict(color=band_color, width=1.6 if negative else 1.5),
            )
            if band.size:
                fig.add_annotation(
                    x=lane.x_center + lane.half_width + 2, y=band.y, text=f"{int(round(band.size))}",
                    showarrow=False, xanchor="left", font=dict(size=9, color=band_text),
                    bgcolor=band_bg,
                )
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=30 if title else 4, b=0), dragmode="zoom")
    if title:
        fig.update_layout(title=dict(text=title))
    fig.update_xaxes(showgrid=False, range=[0, w])
    fig.update_yaxes(showgrid=False, range=[h, 0], scaleanchor="x")
    return fig


def marker_profile_figure(
    y: np.ndarray,
    signal: np.ndarray,
    bands: Sequence = (),
    *,
    label: str = "",
    height: int = 330,
) -> go.Figure:
    """Marker lane profile (migration on x) – click a point to add a band."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y, y=signal, mode="lines+markers", name="profile",
            marker=dict(size=4, opacity=0.0), line=dict(color="#333", width=1.2),
            hovertemplate="y=%{x:.0f}px<br>signal=%{y:.0f}<extra>click to add band</extra>",
        )
    )
    if bands:
        fig.add_trace(
            go.Scatter(
                x=[b.y for b in bands], y=[b.height for b in bands], mode="markers+text", name="bands",
                marker=dict(symbol="triangle-down", size=10, color="#d62728"),
                text=[f"{int(round(b.size))}" if b.size else "?" for b in bands],
                textposition="top center", textfont=dict(size=10, color="#d62728"),
                hovertemplate="band y=%{x:.1f}px<br>%{text} bp<extra></extra>",
            )
        )
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
        title=dict(text=f"Lane {label}: click the profile to add a band", font=dict(size=13)),
        clickmode="event+select", dragmode="zoom",
    )
    fig.update_xaxes(title="migration y (px) →")
    fig.update_yaxes(title="intensity")
    return fig


def calibration_figure(curve: StandardCurve, *, height: int = 380) -> go.Figure:
    grid = curve.grid(300)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve.size_at(grid), y=grid, mode="lines", name="standard curve", line=dict(width=2)))
    pts = curve.per_point
    if not pts.empty:
        fig.add_trace(
            go.Scatter(
                x=pts["size_bp"], y=pts["y"], mode="markers", name="marker bands",
                marker=dict(size=8, color="#d62728", line=dict(color="white", width=1)),
                customdata=np.stack([pts["size_fit_bp"], 100 * (10 ** pts["residual_log10"] - 1)], axis=1),
                hovertemplate="%{x:.0f} bp at y=%{y:.1f}<br>fit %{customdata[0]:.0f} bp (%{customdata[1]:+.1f}%)<extra></extra>",
            )
        )
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      title=f"Standard curve · R² = {curve.r2:.4f} · n = {curve.n_points}")
    _log_axis(fig, float(curve.size.min()), float(curve.size.max()))
    fig.update_xaxes(title="fragment length (bp)")
    fig.update_yaxes(title="migration y (px, reference frame)", autorange="reversed")
    return fig


def distribution_figure(
    dists: Iterable[LaneDistribution],
    *,
    molar: bool = False,
    normalise: bool = True,
    cumulative: bool = False,
    regions: Sequence[tuple[str, float, float]] = (),
    height: int = 460,
) -> go.Figure:
    dists = list(dists)
    fig = go.Figure()
    region_fills = [
        "rgba(31,119,180,0.08)",
        "rgba(44,160,44,0.08)",
        "rgba(255,127,14,0.08)",
        "rgba(148,103,189,0.08)",
        "rgba(214,39,40,0.08)",
    ]
    for idx, (_, lo, hi) in enumerate(regions):
        # Shapes on a log axis take *log10* coordinates; passing raw bp values
        # would place the rectangle at 10**lo and blow out the autorange.
        x0 = float(np.log10(max(lo, 1e-3)))
        x1 = float(np.log10(max(hi, lo * 1.001)))
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor=region_fills[idx % len(region_fills)],
            line=dict(color="rgba(100,116,139,0.45)", width=1, dash="dot"),
            layer="below",
            annotation_text=f"{int(round(lo))}–{int(round(hi))} bp",
            annotation_position="top left",
            annotation=dict(font=dict(size=10, color="#475569")),
        )
    has_samples = any(not d.is_marker for d in dists)
    for i, dist in enumerate(dists):
        color = _PALETTE[i % len(_PALETTE)]
        if cumulative:
            s, w_mass, w_mol = dist.sorted_weights()
            weight = w_mol if molar else w_mass
            if weight.sum() <= 0:
                continue
            yv = np.cumsum(weight) / weight.sum()
        else:
            s, mass, mol = dist.sorted_arrays()
            yv = mol if molar else mass
            if not np.any(yv > 0):
                continue
            if normalise:
                yv = yv / yv.max()
        name = f"{dist.label} (marker)" if dist.is_marker else dist.label
        dash = "dash" if (dist.is_marker and has_samples) else "solid"
        fig.add_trace(
            go.Scatter(
                x=s, y=yv, mode="lines", name=name, line=dict(color=color, width=1.6, dash=dash),
                hovertemplate=f"{name}<br>%{{x:.0f}} bp<br>%{{y:.3g}}<extra></extra>",
            )
        )
    if dists:
        win_lo = min(d.size_min for d in dists)
        win_hi = max(d.size_max for d in dists)
        _log_axis(fig, win_lo, win_hi)
        # Fix the axis to the analysis window so From/To changes are visible
        # and the region rectangles cannot stretch the autorange.
        fig.update_xaxes(range=[float(np.log10(max(win_lo, 1e-3))), float(np.log10(max(win_hi, win_lo * 1.001)))])
    what = "molar" if molar else "mass"
    ytitle = f"cumulative {what} fraction" if cumulative else f"{what} per log(bp)" + (" (peak = 1)" if normalise else "")
    hovermode = "x unified" if len(dists) <= 10 else "closest"
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), hovermode=hovermode,
                      legend=dict(font=dict(size=10)))
    fig.update_xaxes(title="fragment length (bp)")
    fig.update_yaxes(title=ytitle)
    return fig
