"""Gel channel ("lane") detection.

Lanes are the vertical channels of a gel.  They are cast on a regular pitch by
the comb, so detection is framed as fitting a *lattice* (pitch + phase) rather
than as picking intensity peaks, which keeps empty lanes on the grid and stops
weak smears from spawning spurious lanes.

Detection strategy
------------------
1. **Well row.**  Every lane has a well, even an empty one, and the well row
   is by far the most periodic structure in a gel image.  It is located by the
   spectral peakiness of the horizontal-gradient profile of row blocks in the
   upper part of the image.
2. **Pitch.**  The *signed* horizontal autocorrelation of the well strip (or,
   without visible wells, of the band region) peaks at the lane pitch: at a lag
   of one pitch every well lands on the next well, at half a pitch it lands on
   a gap.  Intensity-only 1-D profiles, in contrast, have strong harmonics
   (two well edges per lane) that alias the pitch.
3. **Phase.**  The strip is folded modulo the pitch into a one-period
   template; lanes are its centre of left/right symmetry (the gap between
   lanes is the other symmetry centre and is rejected because it is flat).
4. **Per-lane refinement.**  Every lattice point is cross-correlated with the
   template; points at the ends that do not look like a well (gel border,
   scanner surround) are dropped, interior points are always kept.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

EDGE_MARGIN = 3  # px trimmed from both sides (scanner / gel border artefacts)


@dataclass
class Lane:
    """One gel channel."""

    lane_id: int
    x_center: float
    width: int
    label: str = ""
    is_marker: bool = False
    is_empty: bool = False
    relative_signal: float = 0.0
    x_refined: bool = True
    #: band-region signal of the lane divided by the signal between lanes;
    #: ~1 means "no more DNA than the background" (empty or very faint lane).
    signal_ratio: float = float("nan")

    @property
    def half_width(self) -> int:
        return max(1, int(round(self.width / 2.0)))


@dataclass
class LaneComb:
    """Fitted lattice parameters."""

    pitch: float
    offset: float
    score: float
    x_min: float
    x_max: float
    source: str = "bands"  # "wells", "bands" or "manual"
    well_rows: tuple[int, int] | None = None

    def positions(self, n_lanes: int | None = None) -> np.ndarray:
        if n_lanes is None:
            if self.pitch <= 0:
                return np.array([self.offset])
            n_lanes = int(np.floor((self.x_max - self.offset) / self.pitch + 1e-6)) + 1
        return self.offset + self.pitch * np.arange(max(1, int(n_lanes)))


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #
def column_band_profile(
    plane: np.ndarray,
    percentile: float = 20.0,
    smooth_sigma: float = 2.0,
    y_range: tuple[float, float] = (0.25, 0.92),
    log: bool = True,
) -> np.ndarray:
    """Per-column band *energy* in the band region.

    Per column the local baseline (``percentile`` over the migration axis) is
    subtracted and the remaining signal averaged over the rows, so the profile
    responds to discrete bands (marker lanes) and broad smears (sample lanes)
    alike.  The optional log transform compresses the dynamic range between
    saturated marker lanes and faint sample lanes for display.
    """
    plane = np.asarray(plane, dtype=np.float32)
    h, w = plane.shape
    y0 = int(np.clip(round(h * y_range[0]), 0, h - 1))
    y1 = int(np.clip(round(h * y_range[1]), y0 + 1, h))
    region = plane[y0:y1]
    baseline = np.percentile(region, float(np.clip(percentile, 0.0, 60.0)), axis=0)
    energy = np.mean(np.clip(region - baseline[None, :], 0.0, None), axis=0)
    if smooth_sigma > 0:
        energy = ndi.gaussian_filter1d(energy, smooth_sigma)
    energy = np.clip(energy.astype(np.float64), 0.0, None)
    if log:
        base = max(float(np.percentile(energy, 10)), 1e-6)
        energy = np.log1p(energy / base)
    return energy


def _spectral_peak(profile: np.ndarray, period_lo: float, period_hi: float) -> tuple[float, float]:
    """Return ``(peak_to_median_power, period)`` of the strongest periodicity."""
    p = np.asarray(profile, dtype=float)
    if p.size < 16:
        return 0.0, float("nan")
    p = p - ndi.uniform_filter1d(p, max(3, int(period_hi * 1.5) | 1), mode="nearest")
    p = p * np.hanning(p.size)
    power = np.abs(np.fft.rfft(p)) ** 2
    freq = np.fft.rfftfreq(p.size)
    sel = (freq >= 1.0 / max(period_hi, 2.0)) & (freq <= 1.0 / max(period_lo, 2.0))
    if sel.sum() < 3:
        return 0.0, float("nan")
    i = int(np.argmax(power[sel]))
    med = float(np.median(power[sel])) + 1e-12
    return float(power[sel][i] / med), float(1.0 / freq[sel][i])


def find_well_row(
    plane: np.ndarray,
    pitch_range: tuple[float, float] = (16.0, 110.0),
    search: tuple[float, float] = (0.0, 0.5),
    block: int = 16,
    stride: int = 4,
    min_snr: float = 20.0,
) -> tuple[int, int, float] | None:
    """Locate the row of wells as the most horizontally periodic row block.

    Returns ``(y0, y1, snr)`` or ``None`` when no convincingly periodic row
    exists (e.g. a gel image cropped below the wells).
    """
    plane = np.asarray(plane, dtype=np.float32)
    h, w = plane.shape
    if h < 2 * block or w < 64:
        return None
    gx = np.abs(ndi.sobel(ndi.gaussian_filter(plane, 1.0), axis=1))
    margin = max(4, int(0.015 * w))
    # Well edges come in pairs, so allow the half-pitch harmonic too.
    lo, hi = max(4.0, pitch_range[0] / 2.0), float(pitch_range[1])
    y_start = int(h * search[0])
    y_stop = max(y_start + 1, int(h * search[1]) - block)
    rows: list[tuple[int, float]] = []
    for y in range(y_start, y_stop, max(1, stride)):
        snr, _ = _spectral_peak(gx[y : y + block, margin : w - margin].mean(axis=0), lo, hi)
        rows.append((y, snr))
    if not rows:
        return None
    best_y, best_snr = max(rows, key=lambda r: r[1])
    if best_snr < min_snr:
        return None
    # Grow the strip over contiguous neighbouring blocks that are still periodic.
    keep = [y for y, snr in rows if snr >= 0.4 * best_snr and abs(y - best_y) <= 3 * block]
    y0 = int(min(keep))
    y1 = int(min(h, max(keep) + block))
    return y0, y1, float(best_snr)


def estimate_pitch(
    strip: np.ndarray,
    pitch_range: tuple[float, float] = (16.0, 110.0),
) -> tuple[float, np.ndarray, np.ndarray]:
    """Lane pitch from the signed horizontal autocorrelation of a strip.

    Returns ``(pitch, lags, autocorrelation)``.  The *smallest* lag whose
    autocorrelation peak reaches 70 % of the strongest peak is chosen, which
    picks the fundamental rather than one of its multiples.
    """
    strip = np.asarray(strip, dtype=np.float64)
    if strip.ndim == 1:
        strip = strip[None, :]
    w = strip.shape[1]
    lo = max(3, int(np.floor(pitch_range[0])))
    hi = min(int(np.ceil(pitch_range[1])), w // 2)
    if hi <= lo + 2:
        raise ValueError("image is too narrow for the requested pitch range")
    size = max(5, int(2.5 * pitch_range[1]) | 1)
    hp = strip - ndi.uniform_filter1d(strip, size=size, axis=1, mode="nearest")
    hp -= hp.mean(axis=1, keepdims=True)
    denom = float((hp**2).sum()) / w
    if denom <= 0:
        raise ValueError("strip has no contrast")
    all_lags = np.arange(1, hi + 1)
    ac_all = np.array([(hp[:, :-k] * hp[:, k:]).sum() / (w - k) for k in all_lags]) / denom
    # Peaks only count after the first minimum: right after lag 0 a broad lane
    # still overlaps itself and noise wiggles there would masquerade as peaks.
    first_min = next(
        (i for i in range(1, ac_all.size - 1) if ac_all[i] <= ac_all[i - 1] and ac_all[i] <= ac_all[i + 1]),
        0,
    )
    start = max(first_min, lo - 1)
    lags = all_lags[start:]
    ac = ac_all[start:]

    peaks = [i for i in range(1, ac.size - 1) if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0]
    if not peaks:
        i_best = int(np.argmax(ac))
    else:
        top = max(ac[i] for i in peaks)
        i_best = min(i for i in peaks if ac[i] >= 0.7 * top)
    pitch = float(lags[i_best])
    if 0 < i_best < ac.size - 1:
        y0, y1, y2 = ac[i_best - 1], ac[i_best], ac[i_best + 1]
        denom2 = y0 - 2.0 * y1 + y2
        if abs(denom2) > 1e-12:
            pitch += float(np.clip(0.5 * (y0 - y2) / denom2, -0.5, 0.5))
    return pitch, lags, ac


def _highpass(strip: np.ndarray, pitch: float) -> np.ndarray:
    strip = np.asarray(strip, dtype=np.float64)
    size = max(5, int(2.5 * pitch) | 1)
    return strip - ndi.uniform_filter1d(strip, size=size, axis=1, mode="nearest")


def symmetry_phases(strip: np.ndarray, pitch: float, centre_x: float | None = None, periods: int = 4) -> tuple[float, float]:
    """The two left/right symmetry centres of the strip folded modulo ``pitch``.

    A periodic row of symmetric objects (wells, lanes) has two symmetry centres
    per period: the object and the gap between objects.  Folding is restricted
    to ``periods`` periods either side of ``centre_x`` so that a small pitch
    error does not smear the folded template.  Returns absolute x positions of
    both centres (the caller decides which one is the lane).
    """
    hp = _highpass(strip, pitch)
    if hp.ndim == 1:
        hp = hp[None, :]
    _, w = hp.shape
    cx = w / 2.0 if centre_x is None else float(centre_x)
    a = int(max(0, round(cx - periods * pitch)))
    b = int(min(w, round(cx + periods * pitch)))
    if b - a < 2 * pitch:
        a, b = 0, w
    x = np.arange(a, b)
    sub = hp[:, a:b]
    nb = max(8, int(round(pitch)))
    phase = ((x - a) % pitch) / pitch
    bins = np.minimum((phase * nb).astype(int), nb - 1)
    counts = np.bincount(bins, minlength=nb).astype(float)
    counts[counts == 0] = 1.0
    template = np.stack([np.bincount(bins, weights=row, minlength=nb) / counts for row in sub])
    template -= template.mean()
    half = nb // 2
    sym = np.zeros(nb)
    for c in range(nb):
        left = template[:, [(c - d) % nb for d in range(1, half)]]
        right = template[:, [(c + d) % nb for d in range(1, half)]]
        sym[c] = float((left * right).sum())
    c1 = int(np.argmax(sym))
    opposite = [(c1 + half + d) % nb for d in range(-max(1, nb // 8), max(1, nb // 8) + 1)]
    c2 = max(opposite, key=lambda c: sym[c])
    to_x = lambda c: a + (c + 0.5) * pitch / nb  # noqa: E731 - tiny local helper
    return float(to_x(c1)), float(to_x(c2))


def _fit_line(index: np.ndarray, x: np.ndarray, weight_ok: np.ndarray) -> tuple[float, float] | None:
    """Robust ``x = offset + pitch * index`` fit (iterative outlier rejection)."""
    keep = weight_ok.copy()
    if keep.sum() < 2:
        return None
    pitch = offset = 0.0
    for _ in range(5):
        if keep.sum() < 2:
            return None
        pitch, offset = np.polyfit(index[keep], x[keep], 1)
        resid = x - (offset + pitch * index)
        mad = float(np.median(np.abs(resid[keep] - np.median(resid[keep])))) * 1.4826
        new_keep = weight_ok & (np.abs(resid) <= max(2.0, 3.0 * mad))
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return float(pitch), float(offset)


def refine_with_template(
    strip: np.ndarray,
    positions: np.ndarray,
    pitch: float,
    max_shift: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Align every lattice point to the mean lane template.

    Returns ``(centres, correlation)``; ``correlation`` is the Pearson
    correlation of each lane window with the template (``nan`` when the
    window does not fit in the strip).
    """
    hp = _highpass(strip, pitch)
    if hp.ndim == 1:
        hp = hp[None, :]
    w = hp.shape[1]
    half = max(3, int(round(pitch / 2.0)))
    shift_cap = int(round(max_shift if max_shift is not None else max(2.0, pitch * 0.15)))

    def window(x: float) -> np.ndarray | None:
        a = int(round(x)) - half
        b = int(round(x)) + half + 1
        if a < 0 or b > w:
            return None
        return hp[:, a:b]

    windows = [window(p) for p in positions]
    valid = [win for win in windows if win is not None]
    if not valid:
        return np.asarray(positions, dtype=float), np.full(len(positions), np.nan)
    template = np.mean(valid, axis=0)
    # Symmetrise: lanes are left/right symmetric, which removes any bias the
    # lattice phase may have left in the average.
    template = 0.5 * (template + template[:, ::-1])
    t = template - template.mean()
    t_norm = float(np.sqrt((t**2).sum())) or 1.0

    centres = np.asarray(positions, dtype=float).copy()
    corr = np.full(len(positions), np.nan)
    for i, p in enumerate(positions):
        scores = []
        shifts = list(range(-shift_cap, shift_cap + 1))
        for s in shifts:
            win = window(p + s)
            if win is None:
                scores.append(-np.inf)
                continue
            v = win - win.mean()
            v_norm = float(np.sqrt((v**2).sum())) or 1.0
            scores.append(float((v * t).sum() / (v_norm * t_norm)))
        scores_arr = np.asarray(scores)
        if not np.isfinite(scores_arr).any():
            continue
        k = int(np.argmax(scores_arr))
        best = float(shifts[k])
        if 0 < k < len(shifts) - 1 and np.isfinite(scores_arr[k - 1]) and np.isfinite(scores_arr[k + 1]):
            y0, y1, y2 = scores_arr[k - 1], scores_arr[k], scores_arr[k + 1]
            d = y0 - 2.0 * y1 + y2
            if abs(d) > 1e-12:
                best += float(np.clip(0.5 * (y0 - y2) / d, -0.5, 0.5))
        centres[i] = float(p) + best
        corr[i] = float(scores_arr[k])
    return centres, corr


def refine_lane_centers(
    plane: np.ndarray,
    positions: np.ndarray,
    pitch: float,
    profile: np.ndarray | None = None,
    max_shift: float = 6.0,
    power: float = 2.0,
    min_relative_signal: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Snap positions to the local band-energy centroid (lanes with signal only)."""
    plane = np.asarray(plane, dtype=np.float32)
    positions = np.asarray(positions, dtype=float)
    if profile is None:
        profile = column_band_profile(plane, log=False)
    profile = np.asarray(profile, dtype=float)
    w = profile.size
    work = np.clip(profile - np.percentile(profile, 10), 0.0, None)
    peak = float(work.max()) if work.size else 0.0
    if peak <= 0:
        return positions.copy(), np.zeros(positions.size, dtype=bool)
    half = max(2, int(round(pitch * 0.22)))
    cap = min(max_shift, half)
    centers = positions.copy()
    refined = np.zeros(positions.size, dtype=bool)
    for i, x0 in enumerate(positions):
        a = int(np.clip(round(x0) - half, 0, w - 1))
        b = int(np.clip(round(x0) + half + 1, a + 1, w))
        seg = work[a:b]
        if seg.size == 0 or seg.max() <= min_relative_signal * peak:
            continue
        weights = np.power(seg, power)
        if weights.sum() <= 0:
            continue
        xs = np.arange(a, b, dtype=float)
        shift = float((weights * xs).sum() / weights.sum() - x0)
        centers[i] = x0 + float(np.clip(shift, -cap, cap))
        refined[i] = True
    return centers, refined


def well_offsets(
    plane: np.ndarray,
    centres: np.ndarray,
    well_rows: tuple[int, int],
    pitch: float,
    max_shift: int = 10,
) -> np.ndarray:
    """Vertical offset (px) of every lane's well relative to the median well.

    Each lane's vertical profile through the well strip is cross-correlated
    with the median profile; the sub-pixel lag is the well's offset.  A linear
    trend of these offsets against ``x`` is the gel rotation.
    """
    plane = np.asarray(plane, dtype=np.float32)
    h, w = plane.shape
    y0 = int(max(0, well_rows[0] - max_shift - 4))
    y1 = int(min(h, well_rows[1] + max_shift + 4))
    half = max(2, int(round(pitch * 0.3)))
    profiles = []
    for c in centres:
        a = int(max(0, round(c) - half))
        b = int(min(w, round(c) + half + 1))
        prof = plane[y0:y1, a:b].mean(axis=1).astype(float)
        prof = prof - ndi.uniform_filter1d(prof, 15, mode="nearest")
        profiles.append(prof)
    profiles_arr = np.asarray(profiles)
    reference = np.median(profiles_arr, axis=0)
    offsets = np.full(len(centres), np.nan)
    n = reference.size
    core = slice(max_shift, n - max_shift)
    ref_core = reference[core] - reference[core].mean()
    ref_norm = float(np.sqrt((ref_core**2).sum())) or 1.0
    for i, prof in enumerate(profiles_arr):
        scores = []
        for s in range(-max_shift, max_shift + 1):
            seg = prof[max_shift + s : n - max_shift + s]
            seg = seg - seg.mean()
            scores.append(float((seg * ref_core).sum() / ((float(np.sqrt((seg**2).sum())) or 1.0) * ref_norm)))
        sc = np.asarray(scores)
        k = int(np.argmax(sc))
        if sc[k] < 0.5:
            continue
        best = float(k - max_shift)
        if 0 < k < sc.size - 1:
            d = sc[k - 1] - 2 * sc[k] + sc[k + 1]
            if abs(d) > 1e-12:
                best += float(np.clip(0.5 * (sc[k - 1] - sc[k + 1]) / d, -0.5, 0.5))
        offsets[i] = best
    return offsets


def _trim_ends(keep_score: np.ndarray, threshold: float) -> tuple[int, int]:
    """Indices ``[a, b)`` after dropping weak lattice points from both ends."""
    a, b = 0, keep_score.size
    while a < b and not (np.isfinite(keep_score[a]) and keep_score[a] >= threshold):
        a += 1
    while b > a and not (np.isfinite(keep_score[b - 1]) and keep_score[b - 1] >= threshold):
        b -= 1
    return a, b


def find_lane_comb(
    plane: np.ndarray,
    pitch_range: tuple[float, float] = (16.0, 110.0),
    band_rows: tuple[float, float] = (0.25, 0.92),
    edge_margin: int = EDGE_MARGIN,
    use_wells: bool = True,
) -> tuple[LaneComb, np.ndarray, np.ndarray]:
    """Fit the lane lattice; returns ``(comb, centres, lane_scores)``.

    ``lane_scores`` is the template correlation of each lane (wells) or its
    band energy relative to the strongest lane (band fallback).
    """
    plane = np.asarray(plane, dtype=np.float32)
    h, w = plane.shape
    well = find_well_row(plane, pitch_range) if use_wells else None
    if well is not None:
        y0, y1, snr = well
        strip = plane[y0:y1]
        source = "wells"
    else:
        y0, y1 = int(h * band_rows[0]), int(h * band_rows[1])
        strip = plane[y0:y1]
        source = "bands"

    pitch, _, ac = estimate_pitch(strip, pitch_range)

    # Phase: of the two symmetry centres, lanes carry DNA and gaps do not.
    energy = column_band_profile(plane, y_range=band_rows, log=False)
    cand = symmetry_phases(strip, pitch, centre_x=w / 2.0)

    def lattice_from(x0: float, p: float) -> np.ndarray:
        first = x0
        while first - p >= edge_margin:
            first -= p
        while first < edge_margin:
            first += p
        n_pts = int(np.floor((w - 1 - edge_margin - first) / p)) + 1
        return first + p * np.arange(max(1, n_pts))

    def band_level(points: np.ndarray, p: float) -> float:
        half_w = max(1, int(round(p * 0.15)))
        vals = [
            energy[int(max(0, round(c) - half_w)) : int(min(w, round(c) + half_w + 1))].mean()
            for c in points
            if 0 <= c < w
        ]
        return float(np.mean(vals)) if vals else 0.0

    levels = [band_level(lattice_from(c, pitch), pitch) for c in cand]
    phase = cand[int(np.argmax(levels))]
    lattice = lattice_from(phase, pitch)

    # Iterate: align every lattice point to the lane template, then re-fit the
    # lattice through the aligned points.  The first pass tolerates the drift
    # caused by the integer-resolution pitch estimate.
    centres, corr = lattice, np.full(lattice.size, np.nan)
    for cap in (0.3 * pitch, 0.15 * pitch, 0.1 * pitch):
        centres, corr = refine_with_template(strip, lattice, pitch, max_shift=max(2.0, cap))
        good = np.isfinite(corr)
        if good.sum() >= 2:
            ok = good & (corr >= max(0.2, 0.5 * float(np.median(corr[good]))))
            index = np.round((lattice - lattice[0]) / pitch).astype(float)
            fit = _fit_line(index, centres, ok)
            if fit is not None and pitch_range[0] * 0.8 <= fit[0] <= pitch_range[1] * 1.2:
                pitch, offset0 = fit
                lattice = lattice_from(offset0, pitch)
    centres, corr = refine_with_template(strip, lattice, pitch, max_shift=max(2.0, 0.08 * pitch))
    if source == "wells":
        good = corr[np.isfinite(corr)]
        median = float(np.median(good)) if good.size else 0.0
        a, b = _trim_ends(corr, max(0.25, 0.45 * median))
        scores = corr
    else:
        half = max(1, int(round(pitch * 0.25)))
        lane_e = np.array(
            [energy[int(max(0, round(c) - half)) : int(min(w, round(c) + half + 1))].mean() for c in centres]
        )
        rel = lane_e / lane_e.max() if lane_e.max() > 0 else lane_e
        a, b = _trim_ends(rel, 0.08)
        scores = rel
    if b <= a:  # nothing passed: keep the lattice as is
        a, b = 0, centres.size
    centres = centres[a:b]
    scores = scores[a:b]
    comb = LaneComb(
        pitch=float(pitch),
        offset=float(centres[0]),
        score=float(np.nanmax(ac)) if ac.size else float("nan"),
        x_min=float(centres[0]),
        x_max=float(centres[-1]),
        source=source,
        well_rows=(int(y0), int(y1)) if source == "wells" else None,
    )
    return comb, centres, scores


def detect_lanes(
    plane: np.ndarray,
    *,
    pitch_range: tuple[float, float] = (16.0, 110.0),
    pitch: float | None = None,
    offset: float | None = None,
    n_lanes: int | None = None,
    band_rows: tuple[float, float] = (0.25, 0.92),
    refine: bool = True,
    use_wells: bool = True,
    edge_margin: int = EDGE_MARGIN,
    profile_percentile: float | None = None,  # kept for backwards compatibility
) -> tuple[list[Lane], LaneComb, np.ndarray]:
    """Detect the lanes and return ``(lanes, comb, column_profile)``.

    Explicit ``pitch``/``offset``/``n_lanes`` overrides from the user bypass
    the automatic lattice fit.
    """
    del profile_percentile
    plane = np.asarray(plane, dtype=np.float32)
    if plane.ndim != 2:
        raise ValueError("expected a 2-D plane")
    h, w = plane.shape
    profile = column_band_profile(plane, y_range=band_rows, log=True)

    if pitch is None:
        comb, centres, _ = find_lane_comb(
            plane, pitch_range=pitch_range, band_rows=band_rows, edge_margin=edge_margin, use_wells=use_wells
        )
    else:
        p = float(pitch)
        if n_lanes is not None:
            n = int(max(1, n_lanes))
            off = float(offset if offset is not None else (w - p * (n - 1)) / 2.0)
        else:
            off = float(offset if offset is not None else edge_margin + p / 2.0)
            n = int(np.floor((w - 1 - edge_margin - off) / p)) + 1
        centres = off + p * np.arange(max(1, n))
        centres = centres[(centres >= 0) & (centres <= w - 1)]
        comb = LaneComb(
            pitch=p,
            offset=float(off),
            score=float("nan"),
            x_min=float(centres.min()),
            x_max=float(centres.max()),
            source="manual",
        )

    refined = np.zeros(centres.size, dtype=bool)
    if refine:
        linear = column_band_profile(plane, y_range=band_rows, log=False)
        centres, refined = refine_lane_centers(
            plane, centres, comb.pitch, profile=linear, max_shift=max(2.0, 0.12 * comb.pitch)
        )

    # Relative band energy per lane (vs. the strongest lane) and an "empty"
    # flag comparing each lane to the background between lanes.
    linear = column_band_profile(plane, y_range=band_rows, log=False)
    half = max(1, int(round(comb.pitch * 0.25)))

    def mean_at(x: float) -> float:
        a = int(np.clip(round(x) - half, 0, w - 1))
        b = int(np.clip(round(x) + half + 1, a + 1, w))
        return float(linear[a:b].mean())

    lane_e = np.array([mean_at(c) for c in centres])
    gaps = 0.5 * (centres[:-1] + centres[1:]) if centres.size > 1 else np.array([])
    gap_level = float(np.median([mean_at(g) for g in gaps])) if gaps.size else 0.0
    peak = float(lane_e.max()) if lane_e.size else 0.0
    rel = lane_e / peak if peak > 0 else np.zeros_like(lane_e)
    ratio = lane_e / gap_level if gap_level > 0 else np.full_like(lane_e, np.nan)

    # Faint smears and genuinely empty lanes both sit at ratio ~1 on real gels,
    # so lanes are never excluded automatically; only lanes with essentially no
    # signal at all (synthetic / heavily cropped images) are pre-flagged.
    width = int(max(3, round(comb.pitch * 0.55)))
    lanes: list[Lane] = []
    for i, (c, r, q) in enumerate(zip(centres, rel, ratio)):
        lanes.append(
            Lane(
                lane_id=i + 1,
                x_center=float(c),
                width=width,
                label=f"L{i + 1}",
                relative_signal=float(r),
                x_refined=bool(refined[i]),
                is_empty=bool(r < 0.01),
                signal_ratio=float(q),
            )
        )
    return lanes, comb, profile


# --------------------------------------------------------------------------- #
# Table round-trips (used by the Streamlit editor and the report)
# --------------------------------------------------------------------------- #
LANE_COLUMNS = ["lane", "label", "x_center", "width", "marker", "empty", "relative_signal", "signal_ratio"]


def lanes_to_frame(lanes: Iterable[Lane]) -> pd.DataFrame:
    rows = []
    for lane in lanes:
        rows.append(
            {
                "lane": int(lane.lane_id),
                "label": lane.label or f"L{lane.lane_id}",
                "x_center": round(float(lane.x_center), 1),
                "width": int(lane.width),
                "marker": bool(lane.is_marker),
                "empty": bool(lane.is_empty),
                "relative_signal": round(float(lane.relative_signal), 3),
                "signal_ratio": round(float(lane.signal_ratio), 2) if np.isfinite(lane.signal_ratio) else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=LANE_COLUMNS)


def frame_to_lanes(frame: pd.DataFrame) -> list[Lane]:
    """Rebuild lanes from an edited table (keeps order, renumbers new rows)."""
    lanes: list[Lane] = []
    used_ids: set[int] = set()
    for i, row in frame.reset_index(drop=True).iterrows():
        x = row.get("x_center")
        try:
            x = float(x)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(x):
            continue
        lane_id = row.get("lane")
        try:
            lane_id = int(lane_id)
        except (TypeError, ValueError):
            lane_id = None
        if lane_id is None or lane_id in used_ids:
            lane_id = max(used_ids | {len(frame)}) + 1 if used_ids else i + 1
        used_ids.add(lane_id)
        width_raw = row.get("width")
        try:
            width = int(width_raw) if width_raw is not None and np.isfinite(float(width_raw)) else 24
        except (TypeError, ValueError):
            width = 24
        rel = row.get("relative_signal", 0.0)
        try:
            rel = float(rel) if rel is not None and np.isfinite(float(rel)) else 0.0
        except (TypeError, ValueError):
            rel = 0.0
        label = row.get("label")
        ratio_raw = row.get("signal_ratio", np.nan)
        try:
            ratio = float(ratio_raw)
        except (TypeError, ValueError):
            ratio = float("nan")
        lanes.append(
            Lane(
                lane_id=lane_id,
                x_center=x,
                width=max(3, width),
                label=str(label) if isinstance(label, str) and label.strip() else f"L{lane_id}",
                is_marker=bool(row.get("marker", False)) if row.get("marker") is not None else False,
                is_empty=bool(row.get("empty", False)) if row.get("empty") is not None else False,
                relative_signal=rel,
                signal_ratio=ratio,
            )
        )
    return lanes


def summarise_lanes(lanes: Iterable[Lane]) -> dict[str, int]:
    lanes = list(lanes)
    return {
        "n_lanes": len(lanes),
        "n_markers": sum(1 for lane in lanes if lane.is_marker),
        "n_empty": sum(1 for lane in lanes if lane.is_empty),
        "n_samples": sum(1 for lane in lanes if not lane.is_marker),
    }
