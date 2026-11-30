"""Marker (ladder) lanes: band detection and size labelling.

The app must work with any ladder, so instead of hard-coding one standard we
ship a small catalogue of published ladders *and* let the user type the band
sizes in.  Band sizes are assigned from the top of the lane downwards (largest
fragment first), which is how every commercial ladder is documented.

Preset provenance is recorded in :attr:`LadderPreset.source`; presets marked
``verified=True`` were checked against the manufacturer's current document,
the others against commonly cited product values and should be double-checked
before publication-quality use.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths

from .profile import LaneProfile


@dataclass(frozen=True)
class LadderPreset:
    """A published DNA ladder definition."""

    key: str
    name: str
    sizes: tuple[int, ...]
    source: str = ""
    verified: bool = False
    note: str = ""

    @property
    def n_bands(self) -> int:
        return len(self.sizes)

    def as_text(self) -> str:
        return ", ".join(str(s) for s in self.sizes)


#: Presets ordered from most to least commonly used in NGS library QC.
LADDER_PRESETS: tuple[LadderPreset, ...] = (
    LadderPreset(
        key="trans_1kb_plus",
        name="TransGen 1Kb Plus DNA Ladder – 17 bands",
        sizes=(10000, 8000, 6000, 5000, 4000, 3000, 2000, 1500, 1000, 800, 700, 600, 500, 400, 300, 200, 100),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="2000 bp is the reference band. Recommended for 1.0 % agarose.",
    ),
    LadderPreset(
        key="trans_1kb",
        name="TransGen 1Kb DNA Ladder – 8 bands",
        sizes=(10000, 8000, 6000, 5000, 4000, 3000, 2000, 1000),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="4000 bp is the reference band. Recommended for 1.0 % agarose.",
    ),
    LadderPreset(
        key="trans2k_plus_1kb_mix",
        name="TransGen Trans2K + 1Kb DNA Ladder (mixed) – 12 bands",
        sizes=(10000, 8000, 6000, 5000, 4000, 3000, 2000, 1000, 750, 500, 250, 100),
        source="Union of TransGen Trans2K and 1Kb DNA Ladder, product card V1-202008 (supplied by the user)",
        verified=True,
        note="Mixed ladder used for the bundled example (outer lanes). 2000 and 1000 bp are present in both "
        "ladders and therefore brighter.",
    ),
    LadderPreset(
        key="trans2k_plus_ii",
        name="TransGen Trans2K Plus II – 9 bands",
        sizes=(8000, 5000, 3000, 2000, 1000, 750, 500, 250, 100),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="750 bp is the reference band. Recommended for 1.5 % agarose.",
    ),
    LadderPreset(
        key="trans2k_plus",
        name="TransGen Trans2K Plus – 8 bands",
        sizes=(5000, 3000, 2000, 1000, 750, 500, 250, 100),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="750 bp is the reference band. Recommended for 1.5 % agarose.",
    ),
    LadderPreset(
        key="trans2k",
        name="TransGen Trans2K – 6 bands",
        sizes=(2000, 1000, 750, 500, 250, 100),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="750 bp is the reference band. Recommended for 1.5 % agarose.",
    ),
    LadderPreset(
        key="trans_100bp",
        name="TransGen 100bp DNA Ladder – 11 bands",
        sizes=(1500, 1000, 900, 800, 700, 600, 500, 400, 300, 200, 100),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="500 bp is the reference band. Recommended for 2.0 % agarose.",
    ),
    LadderPreset(
        key="trans_100bp_plus_ii",
        name="TransGen 100bp Plus II – 14 bands",
        sizes=(5000, 3000, 2000, 1500, 1000, 900, 800, 700, 600, 500, 400, 300, 200, 100),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="400 bp is the reference band. Recommended for 2.0 % agarose.",
    ),
    LadderPreset(
        key="trans_100bp_plus",
        name="TransGen 100bp Plus – 12 bands",
        sizes=(1500, 1200, 1000, 900, 800, 700, 600, 500, 400, 300, 200, 100),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="500 bp is the reference band. Recommended for 2.0 % agarose.",
    ),
    LadderPreset(
        key="generuler_1kb",
        name="GeneRuler 1 kb Ladder (Thermo SM0313/14) – 14 bands",
        sizes=(10000, 8000, 6000, 5000, 4000, 3500, 3000, 2500, 2000, 1500, 1000, 750, 500, 250),
        source="https://assets.fishersci.com/TFS-Assets/LSG/manuals/MAN0013007_GeneRuler_1kb_DNALadder_RTU_50ug_UG.pdf",
        verified=True,
        note="Bands 750 bp and 250 bp are often run off / not loaded – the top 12 bands alone fit a 1 % gel.",
    ),
    LadderPreset(
        key="generuler_1kb_plus",
        name="GeneRuler 1 kb Plus (Thermo SM1331) – 15 bands",
        sizes=(20000, 10000, 7000, 5000, 4000, 3000, 2000, 1500, 1000, 700, 500, 400, 300, 200, 75),
        source="http://assets.thermofisher.com/TFS-Assets/LSG/manuals/MAN0013047_GeneRuler_1kb_Plus_DNALadder_250ug_UG.pdf",
        verified=True,
    ),
    LadderPreset(
        key="generuler_100bp_plus",
        name="GeneRuler 100 bp Plus (Thermo SM0321) – 14 bands",
        sizes=(3000, 2000, 1500, 1200, 1000, 900, 800, 700, 600, 500, 400, 300, 200, 100),
        source="https://assets.thermofisher.com/TFS-Assets/LSG/manuals/MAN0013008_GeneRuler_100bp_Plus_DNALadder_50ug_UG.pdf",
        verified=True,
    ),
    LadderPreset(
        key="neb_100bp",
        name="NEB 100 bp Ladder (N3231) – 13 bands",
        sizes=(1517, 1200, 1000, 900, 800, 700, 600, 517, 500, 400, 300, 200, 100),
        source="https://intl.neb.com/en/products/n3231-100-bp-dna-ladder",
        verified=True,
        note="500/517 bp appear as a doublet.",
    ),
    LadderPreset(
        key="neb_1kb_plus",
        name="NEB 1 kb Plus (N0550) – 15 bands",
        sizes=(10002, 8000, 6000, 5000, 4000, 3000, 2000, 1500, 1000, 700, 500, 400, 300, 200, 100),
        source="https://www.uoftmedstore.com/pdfs/1530730453.pdf",
        verified=True,
        note="Top band is 10 002 bp (not 10 000).",
    ),
    LadderPreset(
        key="ogene_100bp_mix",
        name="O'GeneRuler 100 bp Mix (Thermo SM1173) – 21 bands",
        sizes=(10000, 8000, 6000, 5000, 4000, 3500, 3000, 2500, 2000, 1500, 1200, 1000,
               900, 800, 700, 600, 500, 400, 300, 200, 100),
        source="https://assets.fishersci.com/TFS-Assets/LSG/manuals/MAN0013034_OGeneRuler_DNALadder_RTU_UG.pdf",
        verified=True,
    ),
    LadderPreset(
        key="generuler_50bp",
        name="GeneRuler 50 bp (Thermo SM0373) – 13 bands",
        sizes=(1000, 900, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50),
        source="https://www.thermofisher.cn/order/catalog/product/cn/en/SM0373",
        verified=True,
    ),
    LadderPreset(
        key="trans5k",
        name="TransGen Trans5K – 8 bands",
        sizes=(5000, 3000, 2000, 1500, 1000, 800, 500, 300),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="1500 bp is the reference band. Recommended for 1.5 % agarose.",
    ),
    LadderPreset(
        key="trans8k",
        name="TransGen Trans8K – 6 bands",
        sizes=(8000, 5000, 3000, 1500, 1000, 500),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="3000 bp is the reference band. Recommended for 1.0 % agarose.",
    ),
    LadderPreset(
        key="trans15k",
        name="TransGen Trans15K – 8 bands",
        sizes=(15000, 10000, 7500, 5000, 3000, 1500, 1000, 500),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="5000 bp is the reference band. Recommended for 0.8 % agarose.",
    ),
    LadderPreset(
        key="trans_marker_i",
        name="TransGen Trans DNA Marker I – 7 bands",
        sizes=(700, 600, 500, 400, 300, 200, 100),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="Pre-mixed with 30–70 ng per band for mass estimation; 2.0 % agarose.",
    ),
    LadderPreset(
        key="trans_marker_ii",
        name="TransGen Trans DNA Marker II – 7 bands",
        sizes=(1500, 900, 700, 500, 400, 200, 100),
        source="TransGen product card V1-202008 (supplied by the user)",
        verified=True,
        note="500 bp is the reference band (125 ng); 2.0 % agarose.",
    ),
    LadderPreset(
        key="dl2000",
        name="DL2000 (Takara) – 6 bands",
        sizes=(2000, 1000, 750, 500, 250, 100),
        source="Takara 3427A product sheet",
        verified=False,
        note="Verify against the batch datasheet.",
    ),
    LadderPreset(
        key="custom",
        name="Custom / type sizes below",
        sizes=(),
        source="",
        verified=True,
        note="Enter sizes top-to-bottom (largest first) in the text box or the band table.",
    ),
)

LADDER_BY_KEY: dict[str, LadderPreset] = {p.key: p for p in LADDER_PRESETS}


def presets_matching_band_count(n_bands: int) -> list[LadderPreset]:
    """Presets whose band count equals ``n_bands`` (excluding the custom entry)."""
    return [p for p in LADDER_PRESETS if p.n_bands == int(n_bands) and p.key != "custom"]


def presets_with_at_least(n_bands: int) -> list[LadderPreset]:
    """Presets that contain at least ``n_bands`` entries (extra small fragments may have run off)."""
    return [p for p in LADDER_PRESETS if p.n_bands >= int(n_bands) and p.key != "custom"]


def combine_ladders(*keys: str) -> tuple[int, ...]:
    """Union of several presets' sizes, largest first (for mixed ladders)."""
    sizes: set[int] = set()
    for key in keys:
        preset = LADDER_BY_KEY.get(key)
        if preset is not None:
            sizes.update(int(s) for s in preset.sizes)
    return tuple(sorted(sizes, reverse=True))


def ladder_sizes(spec: str | list[str] | tuple[str, ...] | None) -> tuple[int, ...]:
    """Sizes for a preset key, a list of keys (mixed ladder) or ``None``."""
    if spec is None:
        return ()
    if isinstance(spec, str):
        preset = LADDER_BY_KEY.get(spec)
        return tuple(preset.sizes) if preset else ()
    return combine_ladders(*spec)


def parse_sizes(text: str) -> tuple[int, ...]:
    """Parse a user string such as ``"10000, 5000 2000;1000"`` into sizes."""
    cleaned = text.replace(";", " ").replace(",", " ").replace("\t", " ").replace("\n", " ")
    sizes: list[int] = []
    for token in cleaned.split():
        token = token.strip("bpBP ")
        if not token:
            continue
        try:
            value = float(token)
        except ValueError:
            continue
        if value > 0:
            sizes.append(int(round(value)))
    return tuple(sizes)


# --------------------------------------------------------------------------- #
# Band detection
# --------------------------------------------------------------------------- #
@dataclass
class DetectedBand:
    """One band found in a marker lane profile."""

    index: int
    y: float
    height: float
    prominence: float
    width: float
    size: float | None = None

    def as_row(self) -> dict[str, float | int | None]:
        return {
            "band": self.index + 1,
            "y": round(float(self.y), 1),
            "size_bp": None if self.size is None else int(round(self.size)),
            "height": round(float(self.height), 1),
            "prominence": round(float(self.prominence), 1),
            "width_px": round(float(self.width), 1),
        }


def detect_bands(
    profile: LaneProfile | np.ndarray,
    *,
    y: np.ndarray | None = None,
    prominence_fraction: float = 0.08,
    min_prominence: float | None = None,
    min_distance: int = 6,
    min_snr: float = 4.0,
    smooth_sigma: float = 0.0,
) -> list[tuple[float, float, float, float]]:
    """Find bands in a profile.

    Returns a list of ``(y, height, prominence, width)`` sorted top to bottom.
    ``prominence_fraction`` is relative to the strongest band, so the detector
    adapts to strongly loaded and faintly loaded marker lanes alike.
    """
    if isinstance(profile, LaneProfile):
        signal = np.asarray(profile.signal, dtype=float)
        y = np.asarray(profile.y, dtype=float)
        noise = profile.noise
    else:
        signal = np.asarray(profile, dtype=float)
        y = np.arange(signal.size, dtype=float) if y is None else np.asarray(y, dtype=float)
        from .profile import estimate_noise

        noise = estimate_noise(signal)
    if signal.size != y.size:
        raise ValueError("profile and y must have the same length")
    if signal.size < 3 or not np.isfinite(signal).all():
        return []

    work = signal.copy()
    if smooth_sigma > 0:
        from scipy import ndimage as ndi

        work = ndi.gaussian_filter1d(work, smooth_sigma)
    work = np.clip(work - np.percentile(work, 20), 0.0, None)
    peak = float(work.max())
    if peak <= 0:
        return []

    threshold = max(
        float(prominence_fraction) * peak,
        float(min_prominence) if min_prominence is not None else 0.0,
        float(min_snr) * float(noise),
        1e-9,
    )
    idx, props = find_peaks(work, distance=max(1, int(min_distance)), prominence=threshold)
    if idx.size == 0:
        return []
    widths = peak_widths(work, idx, rel_height=0.5)[0]
    bands = [
        (float(y[i]), float(work[i]), float(props["prominences"][k]), float(widths[k]))
        for k, i in enumerate(idx)
    ]
    bands.sort(key=lambda b: b[0])
    return bands


def assign_sizes(
    bands: list[tuple[float, float, float, float]],
    sizes: tuple[int, ...] | list[int] | None,
    *,
    reference_curve=None,  # StandardCurve | None (avoid circular import)
    tolerance: float = 0.35,
) -> list[DetectedBand]:
    """Attach expected sizes to detected bands.

    Two strategies are supported:

    * **rank based** – sizes are taken from the ladder list top to bottom when
      the number of detected bands matches the ladder length;
    * **curve based** – when a reference curve exists, each band is matched to
      the nearest expected migration position, tolerating missing or extra
      bands (and reporting ``size=None`` for unmatched bands).

    When neither is possible, a bounded smoothness search handles small count
    mismatches.  Dangerously ambiguous mismatches are left unlabelled and a
    warning is raised by the caller.
    """
    detected = [
        DetectedBand(index=i, y=b[0], height=b[1], prominence=b[2], width=b[3]) for i, b in enumerate(bands)
    ]
    sizes_list = list(sizes or [])
    if not detected or not sizes_list:
        return detected

    if reference_curve is not None:
        expected_y = np.array([float(reference_curve.y_for_size(s)) for s in sizes_list], dtype=float)
        if np.isfinite(expected_y).all():
            for band in detected:
                d = np.abs(expected_y - band.y)
                k = int(np.argmin(d))
                if d[k] <= max(6.0, tolerance * abs(expected_y[k] - band.y) + 6.0):
                    band.size = float(sizes_list[k])
            return detected

    sizes_sorted = sorted((float(s) for s in sizes_list), reverse=True)
    labels = best_size_assignment([b.y for b in detected], sizes_sorted, strength=[b.prominence for b in detected])
    for band, size in zip(detected, labels):
        band.size = size
    return detected


def _smoothness_cost(y: np.ndarray, sizes: np.ndarray) -> float:
    """RMS residual (px) of a quadratic fit of migration vs log10(size)."""
    if y.size < 3:
        return 0.0
    lx = np.log10(sizes)
    deg = 2 if y.size >= 5 else 1
    coef = np.polyfit(lx, y, deg)
    resid = y - np.polyval(coef, lx)
    # Migration must decrease with size: penalise non-monotone fits heavily.
    order_penalty = 0.0 if np.all(np.diff(y) > 0) else 1e6
    return float(np.sqrt(np.mean(resid**2))) + order_penalty


def best_size_assignment(
    band_y: list[float] | np.ndarray,
    sizes: list[float] | tuple[float, ...],
    max_mismatch: int = 4,
    strength: list[float] | np.ndarray | None = None,
) -> list[float | None]:
    """Label bands (top→bottom) with ladder sizes (largest first).

    With equal counts the labels follow the rank order.  When the counts
    differ (a faint band was missed, an artefact was detected, small
    fragments ran off the gel) every way of skipping up to ``max_mismatch``
    ladder sizes or detected bands is scored by how smooth the resulting
    migration-vs-log(size) relation is, and the smoothest is used.  When
    ``strength`` (band prominence) is given, leaving a *strong* band
    unlabelled is penalised, so weak artefacts are dropped first.  If the
    count mismatch exceeds ``max_mismatch`` or unequal counts leave fewer
    than three bands or ladder sizes on either side, all labels are left as
    ``None`` rather than guessing from the largest sizes.  Unlabelled bands
    get ``None``.
    """
    from itertools import combinations

    y = np.asarray(band_y, dtype=float)
    if strength is not None and len(strength) == y.size and np.max(strength) > 0:
        rel_strength = np.asarray(strength, dtype=float) / float(np.max(strength))
    else:
        rel_strength = np.zeros(y.size)
    s = np.asarray(sorted((float(v) for v in sizes), reverse=True), dtype=float)
    n, m = y.size, s.size
    if n == 0 or m == 0:
        return [None] * n
    if n == m:
        return [float(v) for v in s]
    diff = abs(n - m)
    if diff > max_mismatch or min(n, m) < 3:
        # Too ambiguous for a defensible automatic assignment.
        return [None] * n
    best_cost = np.inf
    best: list[float | None] = [None] * n
    if m > n:  # ladder sizes not seen in the lane
        for keep in combinations(range(m), n):
            cost = _smoothness_cost(y, s[list(keep)])
            if cost < best_cost - 1e-9:
                best_cost = cost
                best = [float(s[k]) for k in keep]
    else:  # extra detected bands that are not ladder bands
        for keep in combinations(range(n), m):
            dropped = [k for k in range(n) if k not in keep]
            cost = _smoothness_cost(y[list(keep)], s) + 3.0 * float(rel_strength[dropped].sum())
            if cost < best_cost - 1e-9:
                best_cost = cost
                labels: list[float | None] = [None] * n
                for k, size in zip(keep, s):
                    labels[k] = float(size)
                best = labels
    return best


def bands_to_frame(bands: list[DetectedBand], lane_label: str = "") -> pd.DataFrame:
    rows = []
    for band in bands:
        row = band.as_row()
        if lane_label:
            row["lane"] = lane_label
        rows.append(row)
    columns = ["band", "y", "size_bp", "height", "prominence", "width_px"]
    if lane_label:
        columns = ["lane"] + columns
    return pd.DataFrame(rows, columns=columns)


def frame_to_sizes(frame: pd.DataFrame) -> tuple[int, ...]:
    """Read back the (possibly user-edited) sizes in migration order."""
    if frame is None or frame.empty:
        return ()
    column = "size_bp" if "size_bp" in frame.columns else "size"
    values: list[int] = []
    for value in frame[column]:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number) and number > 0:
            values.append(int(round(number)))
    return tuple(values)


def _pairs_for(bands: list[DetectedBand], ref_bands: list[DetectedBand]) -> tuple[list[tuple[int, int]], str]:
    """Band correspondence between a lane and the reference lane.

    Bands are matched by their labelled size when both lanes carry at least
    two common labels – this is what makes lanes with *different* ladders
    usable for the correction.  Otherwise the band sequences are aligned in
    migration order only when their labelled size sets are identical (or one
    lane is unlabelled).  Different labelled sets with fewer than two common
    labels are left unmatched rather than pairing different fragment sizes.
    """
    from .profile import align_band_sequences

    ref_sizes = [int(round(b.size)) for b in ref_bands if b.size]
    band_sizes = [int(round(b.size)) for b in bands if b.size]
    if len(ref_sizes) != len(set(ref_sizes)) or len(band_sizes) != len(set(band_sizes)):
        return [], "duplicate sizes"
    ref_by_size = {int(round(b.size)): k for k, b in enumerate(ref_bands) if b.size}
    labelled_sizes = set(band_sizes)
    common = [(k, ref_by_size[int(round(b.size))]) for k, b in enumerate(bands) if b.size and int(round(b.size)) in ref_by_size]
    if len(common) >= 2:
        return common, "size"
    if labelled_sizes and ref_by_size and labelled_sizes != set(ref_by_size):
        return [], "incompatible sizes"
    pairs = align_band_sequences(
        np.array([b.y for b in bands], dtype=float), np.array([b.y for b in ref_bands], dtype=float)
    )
    return pairs, "position"


def match_marker_lanes(
    xs: list[float],
    band_lists: list[list[DetectedBand]],
    reference_index: int = 0,
) -> tuple[list[tuple[float, np.ndarray, np.ndarray]], list[list[tuple[int, int]]], list[str]]:
    """Match the bands of every marker lane against the reference lane.

    Returns ``(matches, index_pairs, modes)``: ``matches`` holds
    ``(x, y_this_lane, y_reference)`` for every non-reference lane (input of
    :meth:`WarpField.from_marker_matches`), ``index_pairs`` the band index
    correspondence per lane and ``modes`` whether each lane was matched by
    ``"size"`` label or by ``"position"``.
    """
    if not xs or len(xs) != len(band_lists):
        return [], [], []
    ref_i = int(np.clip(reference_index, 0, len(xs) - 1))
    ref_bands = band_lists[ref_i]
    matches: list[tuple[float, np.ndarray, np.ndarray]] = []
    pairs_all: list[list[tuple[int, int]]] = []
    modes: list[str] = []
    for i, (x, bands) in enumerate(zip(xs, band_lists)):
        if i == ref_i:
            pairs_all.append([(k, k) for k in range(len(ref_bands))])
            modes.append("reference")
            continue
        pairs, mode = _pairs_for(bands, ref_bands)
        pairs_all.append(pairs)
        modes.append(mode)
        if pairs:
            this_sel = np.array([bands[a].y for a, _ in pairs], dtype=float)
            ref_sel = np.array([ref_bands[b].y for _, b in pairs], dtype=float)
            matches.append((float(x), this_sel, ref_sel))
    return matches, pairs_all, modes


def band_groups(
    xs: list[float],
    band_lists: list[list[DetectedBand]],
    reference_index: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group corresponding bands across marker lanes as ``(x, y)`` arrays.

    Each group is one physical fragment size seen in several lanes; on a level
    gel each group lies on a horizontal line.
    """
    _, pairs_all, _ = match_marker_lanes(xs, band_lists, reference_index)
    if not pairs_all:
        return []
    ref_i = int(np.clip(reference_index, 0, len(xs) - 1))
    groups: dict[int, tuple[list[float], list[float]]] = {}
    for i, (x, bands, pairs) in enumerate(zip(xs, band_lists, pairs_all)):
        for a, b in pairs:
            if a >= len(bands):
                continue
            gx, gy = groups.setdefault(b, ([], []))
            gx.append(float(x))
            gy.append(float(bands[a].y))
    del ref_i
    return [(np.array(gx), np.array(gy)) for gx, gy in groups.values() if len(gx) >= 2]


def marker_tilt(
    xs: list[float],
    band_lists: list[list[DetectedBand]],
    reference_index: int = 0,
) -> dict[str, float] | None:
    """Gel rotation measured from corresponding bands of ≥ 2 marker lanes.

    Returns ``{"angle_deg", "slope", "rmse_px", "n_points", "n_groups",
    "span_px"}`` where ``angle_deg`` is the CCW correction for
    :func:`gelquant.preprocess.rotate`, or ``None`` when fewer than two marker
    lanes share bands.
    """
    from .preprocess import correction_angle_from_slope, pooled_slope

    groups = band_groups(xs, band_lists, reference_index)
    if not groups:
        return None
    slope, rmse, n = pooled_slope(groups)
    if not np.isfinite(slope):
        return None
    span = float(max(xs) - min(xs)) if xs else 0.0
    return {
        "angle_deg": correction_angle_from_slope(slope),
        "slope": float(slope),
        "rmse_px": float(rmse),
        "n_points": int(n),
        "n_groups": len(groups),
        "span_px": span,
    }
