"""The measurement pipeline, independent of any user interface.

Typical use::

    from gelquant import io_image, preprocess, lanes, pipeline

    gel = io_image.load_image("gel.tif")
    prep = preprocess.prepare_plane(gel.view())
    found, comb, _ = lanes.detect_lanes(prep.raw_plane)
    specs = {1: pipeline.MarkerSpec(1, ladder="trans2k_plus_1kb_mix"),
             25: pipeline.MarkerSpec(25, ladder="trans2k_plus_1kb_mix")}
    cal = pipeline.calibrate(prep.raw_plane, found, specs, pitch=comb.pitch)
    dists, warnings = pipeline.analyse(
        prep.raw_plane, found, cal, pitch=comb.pitch, size_range=(150, 3000)
    )

All functions take the *polarity-normalised, not background-subtracted*
plane (``PreparedImage.raw_plane``): marker bands are found on a rolling-
background profile, sample lanes are quantified with a lateral (inter-lane)
background that preserves smears.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from . import distribution, markers, profile
from .calibration import StandardCurve
from .distribution import LaneDistribution
from .lanes import Lane
from .markers import LADDER_BY_KEY, LADDER_PRESETS, DetectedBand
from .profile import LaneProfile, WarpField


# --------------------------------------------------------------------------- #
# Marker specification
# --------------------------------------------------------------------------- #
@dataclass
class MarkerSpec:
    """How one marker lane is labelled.

    ``ladder`` is a preset key or a tuple of keys (a mixed ladder: the union
    of their sizes).  ``sizes`` overrides the preset with custom sizes.
    ``manual_bands`` – ``[(y, size_or_None), ...]`` – replaces automatic band
    detection entirely (hand-labelled lane).
    """

    lane_id: int
    ladder: str | tuple[str, ...] | None = None
    sizes: tuple[float, ...] | None = None
    manual_bands: list[tuple[float, float | None]] | None = None

    def ladder_sizes(self) -> tuple[float, ...]:
        if self.sizes:
            return tuple(sorted((float(s) for s in self.sizes), reverse=True))
        return tuple(float(s) for s in markers.ladder_sizes(self.ladder))

    def ladder_name(self) -> str:
        if self.sizes:
            return "custom"
        if isinstance(self.ladder, str):
            preset = LADDER_BY_KEY.get(self.ladder)
            return preset.name if preset else self.ladder
        if self.ladder:
            return " + ".join(LADDER_BY_KEY[k].name.split(" – ")[0] for k in self.ladder if k in LADDER_BY_KEY)
        return "unlabelled"

    def to_dict(self) -> dict:
        return {
            "lane_id": int(self.lane_id),
            "ladder": list(self.ladder) if isinstance(self.ladder, tuple) else self.ladder,
            "sizes": list(self.sizes) if self.sizes else None,
            "manual_bands": [[float(y), (None if s is None else float(s))] for y, s in self.manual_bands]
            if self.manual_bands
            else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MarkerSpec":
        ladder = data.get("ladder")
        if isinstance(ladder, list):
            ladder = tuple(ladder)
        manual = data.get("manual_bands")
        return cls(
            lane_id=int(data["lane_id"]),
            ladder=ladder,
            sizes=tuple(data["sizes"]) if data.get("sizes") else None,
            manual_bands=[(float(y), None if s is None else float(s)) for y, s in manual] if manual else None,
        )


@dataclass
class DetectionSettings:
    """Knobs for profile extraction and band detection."""

    reduce: str = "mean"
    band_prominence: float = 0.08
    band_min_distance: int = 6
    smooth_sigma: float = 1.2
    background: str = "lateral"  # for sample lanes: "lateral", "rolling" or "none"
    #: rows that may contain bands (below the wells, above the gel's bottom
    #: edge); ``None`` = the whole image.  See :func:`band_y_range`.
    y_range: tuple[int, int] | None = None


def band_y_range(plane: np.ndarray, well_rows: tuple[int, int] | None = None) -> tuple[int, int]:
    """Rows in which fragments can be found: between the wells and the gel's bottom edge.

    The well row and the slab edge both produce sharp intensity steps that a
    peak detector would otherwise report as bands.
    """
    from .preprocess import detect_gel_bounds

    plane = np.asarray(plane, dtype=np.float32)
    h = plane.shape[0]
    bounds = detect_gel_bounds(plane)
    top = int(well_rows[1]) + max(4, int(0.01 * h)) if well_rows else bounds.top + int(0.03 * h)
    bottom = bounds.bottom - int(0.03 * h)
    if bottom - top < 0.2 * h:  # implausible -> keep everything
        return 0, h
    return max(0, top), min(h, bottom)


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #
def lane_half_width(lane: Lane) -> int:
    return max(2, int(round(lane.width / 2.0)))


def marker_profile(plane: np.ndarray, lane: Lane, settings: DetectionSettings | None = None) -> LaneProfile:
    """Profile for band detection (rolling background: sharp peaks only)."""
    s = settings or DetectionSettings()
    return profile.extract_profile(
        plane, lane.x_center, lane_half_width(lane), reduce=s.reduce, smooth_sigma=s.smooth_sigma,
        background="rolling", lane_id=lane.lane_id, label=lane.label, y_range=s.y_range,
    )


def sample_profile(
    plane: np.ndarray,
    lane: Lane,
    pitch: float,
    settings: DetectionSettings | None = None,
    saturation_level: float | None = None,
) -> LaneProfile:
    """Profile for quantification (lateral background keeps smears intact)."""
    s = settings or DetectionSettings()
    gap_half = max(1, int(round(max(2.0, (pitch - lane.width) / 2.0) * 0.5)))
    return profile.extract_profile(
        plane, lane.x_center, lane_half_width(lane), reduce=s.reduce, smooth_sigma=s.smooth_sigma,
        background=s.background, gap_offset=pitch / 2.0, gap_half_width=gap_half,
        lane_id=lane.lane_id, label=lane.label, saturation_level=saturation_level, y_range=s.y_range,
    )


# --------------------------------------------------------------------------- #
# Marker lanes
# --------------------------------------------------------------------------- #
def detect_marker_bands(prof: LaneProfile, spec: MarkerSpec, settings: DetectionSettings | None = None) -> list[DetectedBand]:
    s = settings or DetectionSettings()
    if spec.manual_bands:
        out = []
        for i, (y, size) in enumerate(sorted(spec.manual_bands, key=lambda b: b[0])):
            idx = int(np.clip(round(y - prof.y[0]), 0, prof.signal.size - 1))
            out.append(DetectedBand(index=i, y=float(y), height=float(prof.signal[idx]), prominence=0.0, width=0.0,
                                    size=None if size is None or not np.isfinite(size) else float(size)))
        return out
    raw = markers.detect_bands(prof, prominence_fraction=s.band_prominence, min_distance=s.band_min_distance)
    return markers.assign_sizes(raw, spec.ladder_sizes())


def snap_to_peak(prof: LaneProfile, y: float, radius: int = 4) -> float:
    """Move a clicked position to the local maximum of the profile."""
    idx = int(np.clip(round(y - prof.y[0]), 0, prof.signal.size - 1))
    a, b = max(0, idx - radius), min(prof.signal.size, idx + radius + 1)
    k = a + int(np.argmax(prof.signal[a:b]))
    if 0 < k < prof.signal.size - 1:
        y0, y1, y2 = prof.signal[k - 1], prof.signal[k], prof.signal[k + 1]
        d = y0 - 2 * y1 + y2
        if abs(d) > 1e-12:
            return float(prof.y[k] + np.clip(0.5 * (y0 - y2) / d, -0.5, 0.5))
    return float(prof.y[k])


def guess_marker_lanes(
    plane: np.ndarray,
    lanes: Sequence[Lane],
    min_bands: int = 5,
    max_markers: int = 4,
    settings: DetectionSettings | None = None,
) -> list[int]:
    """Lanes that look like ladders: many sharp, well separated, strong bands.

    Band strength is judged against the strongest lane of the gel so that the
    noise of an empty lane never counts as "many bands".
    """
    profs = [(lane, marker_profile(plane, lane, settings)) for lane in lanes]
    if not profs:
        return []
    global_peak = max(float(p.signal.max()) for _, p in profs)
    scores = []
    for lane, prof in profs:
        bands = markers.detect_bands(
            prof, prominence_fraction=0.1, min_prominence=0.04 * global_peak, min_distance=5
        )
        sharp = [b for b in bands if b[3] <= 9.0]
        scores.append((len(sharp), lane.lane_id))
    picked = [lane_id for n, lane_id in sorted(scores, reverse=True) if n >= min_bands][:max_markers]
    return sorted(picked)


@dataclass
class LadderMatch:
    key: str
    name: str
    n_sizes: int
    n_labelled: int
    score: float  # lower is better: fit error + penalties for unexplained bands / unused sizes
    metric: str
    fit_error: float = float("nan")  # the error term alone (log10 size, or px)
    n_unexplained: int = 0  # detected bands the ladder leaves unlabelled
    n_unused: int = 0  # ladder sizes without a band (faint, merged or run off)

    @property
    def size_error_pct(self) -> float:
        """RMS size error in % (only meaningful for the calibration metric)."""
        return float(100.0 * (10.0**self.fit_error - 1.0)) if np.isfinite(self.fit_error) else float("nan")


def identify_ladder(
    bands: Sequence[DetectedBand],
    *,
    curve: StandardCurve | None = None,
    warp: WarpField | None = None,
    x: float | None = None,
    candidates: Iterable[str] | None = None,
) -> list[LadderMatch]:
    """Rank ladder presets by how well they explain a lane's bands.

    With a calibration from *other* marker lanes the score is the RMS size
    error (log10) between the sizes the calibration predicts for the bands
    and the sizes the preset would assign.  Without one, it is the
    smoothness of migration versus log(size) (px), which still separates
    ladders with different size ratios.
    """
    ys = np.array([b.y for b in bands], dtype=float)
    if ys.size < 3:
        return []
    keys = list(candidates) if candidates is not None else [p.key for p in LADDER_PRESETS if p.key != "custom"]
    mixes = {k: markers.ladder_sizes(k) for k in keys}
    out: list[LadderMatch] = []
    predicted = None
    if curve is not None:
        y_ref = warp.forward(x, ys) if (warp is not None and x is not None) else ys
        predicted = np.log10(curve.size_at(y_ref))
    for key, sizes in mixes.items():
        if len(sizes) < 3:
            continue
        labels = markers.best_size_assignment(ys, sizes)
        ok = np.array([lab is not None for lab in labels])
        if ok.sum() < 3:
            continue
        lab = np.array([v for v in labels if v is not None], dtype=float)
        if predicted is not None:
            fit = float(np.sqrt(np.mean((predicted[ok] - np.log10(lab)) ** 2)))
            metric = "rms log10 size error vs calibration + count penalty"
            per_band, per_size = 0.02, 0.004  # ≈ 4.7 % and 0.9 % size error
        else:
            fit = markers._smoothness_cost(ys[ok], lab)
            metric = "smoothness residual (px) + count penalty"
            per_band, per_size = 1.0, 0.2
        # Additive penalties: a ladder that leaves detected bands unexplained is
        # unlikely; unused sizes are common (faint, merged or run-off bands).
        # A multiplicative factor would vanish whenever the fit error is ~0.
        n_unexplained = int((~ok).sum())
        n_unused = int(len(sizes) - ok.sum())
        score = fit + per_band * n_unexplained + per_size * n_unused
        preset = LADDER_BY_KEY.get(key)
        out.append(LadderMatch(key, preset.name if preset else key, len(sizes), int(ok.sum()), score, metric,
                               fit_error=fit, n_unexplained=n_unexplained, n_unused=n_unused))
    out.sort(key=lambda m: m.score)
    return out


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
@dataclass
class Calibration:
    bands: dict[int, list[DetectedBand]] = field(default_factory=dict)
    profiles: dict[int, LaneProfile] = field(default_factory=dict)
    warp: WarpField = field(default_factory=WarpField.identity_field)
    curve: StandardCurve | None = None
    tilt: dict | None = None
    match_modes: dict[int, str] = field(default_factory=dict)
    pairs: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    reference_lane: int | None = None
    warnings: list[str] = field(default_factory=list)

    def bands_frame(self, lanes: Sequence[Lane]) -> pd.DataFrame:
        """Every marker band, original and corrected position, size label."""
        by_id = {lane.lane_id: lane for lane in lanes}
        rows = []
        for lane_id, blist in self.bands.items():
            lane = by_id.get(lane_id)
            x = lane.x_center if lane else float("nan")
            for b in blist:
                y_ref = float(self.warp.forward(x, np.array([b.y]))[0]) if lane else float("nan")
                rows.append({
                    "lane": lane.label if lane else f"L{lane_id}",
                    "lane_id": lane_id,
                    "band": b.index + 1,
                    "y": round(b.y, 2),
                    "y_reference": round(y_ref, 2),
                    "size_bp": None if b.size is None else int(round(b.size)),
                    "size_fit_bp": round(float(self.curve.size_at(y_ref)), 1) if (self.curve and b.size) else None,
                    "height": round(b.height, 1),
                    "match": self.match_modes.get(lane_id, ""),
                })
        return pd.DataFrame(rows)


def calibrate(
    plane: np.ndarray,
    lanes: Sequence[Lane],
    specs: dict[int, MarkerSpec],
    *,
    pitch: float,
    settings: DetectionSettings | None = None,
    reference_lane: int | None = None,
    warp_mode: str = "affine",
    trim_extremes: bool = False,
    curve_model: str = "smooth",
) -> Calibration:
    """Detect & label marker bands, align marker lanes, fit the standard curve."""
    del pitch  # marker profiles do not need the gap geometry
    s = settings or DetectionSettings()
    cal = Calibration()
    marker_lanes = sorted((lane for lane in lanes if lane.lane_id in specs), key=lambda lane: lane.x_center)
    if not marker_lanes:
        cal.warnings.append("No marker lanes: flag at least one lane as a marker.")
        return cal

    for lane in marker_lanes:
        prof = marker_profile(plane, lane, s)
        cal.profiles[lane.lane_id] = prof
        cal.bands[lane.lane_id] = detect_marker_bands(prof, specs[lane.lane_id], s)
        n_lab = sum(1 for b in cal.bands[lane.lane_id] if b.size)
        n_tot = len(cal.bands[lane.lane_id])
        n_ladder = len(specs[lane.lane_id].ladder_sizes())
        if n_tot and n_ladder and n_tot != n_ladder and not specs[lane.lane_id].manual_bands:
            if n_lab:
                detail = f"labels were fitted to the smoothest plausible match ({n_lab} labelled)"
            else:
                detail = "the count mismatch was too ambiguous for automatic size assignment; label bands manually"
            cal.warnings.append(
                f"{lane.label}: {n_tot} bands detected, ladder has {n_ladder} sizes – {detail}. "
                "Check them in the band table."
            )

    labelled = {lid: sum(1 for b in bl if b.size) for lid, bl in cal.bands.items()}
    if reference_lane is None or reference_lane not in cal.bands:
        reference_lane = max(marker_lanes, key=lambda lane: (labelled[lane.lane_id], -lane.x_center)).lane_id
    cal.reference_lane = reference_lane

    xs = [lane.x_center for lane in marker_lanes]
    band_lists = [cal.bands[lane.lane_id] for lane in marker_lanes]
    ref_pos = [lane.lane_id for lane in marker_lanes].index(reference_lane)

    # ---- horizontal correction from ≥ 2 marker lanes ----------------------
    if len(marker_lanes) >= 2:
        cal.tilt = markers.marker_tilt(xs, band_lists, ref_pos)
        matches, pairs, modes = markers.match_marker_lanes(xs, band_lists, ref_pos)
        for lane, p, m in zip(marker_lanes, pairs, modes):
            cal.pairs[lane.lane_id] = p
            cal.match_modes[lane.lane_id] = m
            if m == "incompatible sizes":
                cal.warnings.append(
                    f"{lane.label}: incompatible labelled size sets and fewer than two common labels with the "
                    "reference lane – not used for positional correction. Check the ladder or label bands manually."
                )
            elif m == "duplicate sizes":
                cal.warnings.append(
                    f"{lane.label}: duplicate size labels in this lane or the reference lane – not used for "
                    "correction. Each fragment size must identify at most one band per lane."
                )
        ref_y = np.array([b.y for b in band_lists[ref_pos]], dtype=float)
        if warp_mode != "off" and matches:
            usable = []
            for (x, y_this, y_ref), lane in zip(matches, [ln for i, ln in enumerate(marker_lanes) if i != ref_pos]):
                if y_this.size < 1:
                    cal.warnings.append(f"{lane.label}: no band in common with the reference lane – not used for correction.")
                    continue
                if warp_mode == "shift" or y_this.size < 3:
                    shift = float(np.median(y_ref - y_this))
                    usable.append((x, y_this, y_this + shift))
                else:
                    usable.append((x, y_this, y_ref))
            cal.warp = WarpField.from_marker_matches(xs[ref_pos], usable, ref_y=ref_y)
    else:
        cal.match_modes[reference_lane] = "reference"

    # ---- standard curve -----------------------------------------------------
    all_sizes = sorted({float(b.size) for bl in band_lists for b in bl if b.size})
    lo, hi = -np.inf, np.inf
    if trim_extremes and len(all_sizes) > 4:
        lo, hi = all_sizes[1], all_sizes[-2]
    points = []
    for lane, bl in zip(marker_lanes, band_lists):
        lab = [b for b in bl if b.size and lo <= b.size <= hi]
        if not lab:
            continue
        ys = np.array([b.y for b in lab], dtype=float)
        sizes = np.array([b.size for b in lab], dtype=float)
        points.append((cal.warp.forward(lane.x_center, ys), sizes))
    n_points = sum(p[1].size for p in points)
    if n_points < 2:
        cal.warnings.append("Not enough labelled marker bands for a size calibration.")
        return cal
    try:
        cal.curve = StandardCurve.from_bands(points, n_lanes=len(points), model=curve_model)
    except ValueError as exc:
        cal.warnings.append(f"Standard curve failed: {exc}")
        return cal
    if np.isfinite(cal.curve.r2) and cal.curve.r2 < 0.98:
        cal.warnings.append(f"Standard curve R² = {cal.curve.r2:.4f}: check the band size labels.")
    if cal.curve.y.size == 2:
        cal.warnings.append(
            "Provisional calibration: only two distinct aggregated marker positions define a log-linear curve; "
            "band labels and curve shape cannot be validated. Add more marker bands for quantitative sizing."
        )
    if np.isfinite(cal.curve.rmse_log10) and cal.curve.rmse_log10 > 0.02:
        cal.warnings.append(
            f"Marker bands deviate from the common curve by {100 * (10 ** cal.curve.rmse_log10 - 1):.1f}% (RMS) – "
            "a mislabelled band or a lane that the correction cannot align."
        )
    return cal


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def analyse(
    plane: np.ndarray,
    lanes: Sequence[Lane],
    cal: Calibration,
    *,
    pitch: float,
    size_range: tuple[float, float],
    settings: DetectionSettings | None = None,
    n_bins: int = 60,
    bin_mode: str = "log",
    bin_width: float = 25.0,
    size_bins: list[tuple[str, float, float]] | None = None,
    include_markers: bool = False,
    saturation_level: float | None = None,
) -> tuple[list[LaneDistribution], list[str]]:
    """Fragment-length distribution of every sample lane."""
    if cal.curve is None:
        return [], ["No size calibration."]
    s = settings or DetectionSettings()
    warnings: list[str] = []
    out: list[LaneDistribution] = []
    for lane in lanes:
        is_marker = lane.lane_id in cal.bands
        if lane.is_empty or (is_marker and not include_markers):
            continue
        prof = sample_profile(plane, lane, pitch, s, saturation_level=saturation_level)
        try:
            dist = distribution.analyse_lane(
                prof, cal.curve, cal.warp, size_range=size_range, n_bins=n_bins, bin_mode=bin_mode,
                bin_width=bin_width, size_bins=size_bins,
            )
        except ValueError as exc:
            warnings.append(f"{lane.label}: {exc}")
            continue
        dist.is_marker = is_marker
        if np.isfinite(lane.signal_ratio) and lane.signal_ratio < 1.15:
            dist.quality.append("weak lane (≈ background between lanes)")
        out.append(dist)
    lo, hi = cal.curve.size_range
    if size_range[0] < lo * 0.98 or size_range[1] > hi * 1.02:
        warnings.append(
            f"Analysis window {size_range[0]:.0f}–{size_range[1]:.0f} bp extends beyond the calibrated range "
            f"{lo:.0f}–{hi:.0f} bp: sizes outside it are extrapolated."
        )
    return out, warnings
