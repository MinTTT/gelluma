"""End-to-end accuracy tests: synthetic gels with known fragment sizes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gelquant import distribution, io_image, lanes, markers, pipeline, preprocess
from tests.synthetic import make_gel

LADDER = (10000, 5000, 3000, 2000, 1500, 1000, 700, 500, 300, 200, 100)
EXAMPLE = Path(__file__).resolve().parents[1] / "example" / "ngs_library_gel.tif"


def _synthetic(rotation: float = 0.0):
    gel = make_gel(
        n_lanes=12,
        width=700,
        pitch=50.0,
        first_center=80.0,
        marker_lanes=(1, 12),
        marker_sizes=LADDER,
        smear_lanes={
            3: {"bands": [(1500, 900.0), (400, 900.0)]},
            6: {"sizes": (250.0, 700.0), "intensity": 700.0},
        },
    )
    image = preprocess.rotate(gel["image"], rotation) if rotation else gel["image"]
    return gel, image


def _calibrated(image):
    found, comb, _ = lanes.detect_lanes(image)
    ds = pipeline.DetectionSettings(y_range=pipeline.band_y_range(image, comb.well_rows))
    specs = {1: pipeline.MarkerSpec(1, sizes=LADDER), 12: pipeline.MarkerSpec(12, sizes=LADDER)}
    cal = pipeline.calibrate(image, found, specs, pitch=comb.pitch, settings=ds)
    return found, comb, ds, cal


def test_marker_bands_are_labelled_correctly():
    _, image = _synthetic()
    found, comb, ds, cal = _calibrated(image)
    assert len(found) == 12
    for lane_id in (1, 12):
        sizes = [b.size for b in cal.bands[lane_id]]
        assert sizes == [float(s) for s in LADDER]
    assert cal.curve is not None and cal.curve.r2 > 0.999


def test_known_band_sizes_are_recovered():
    _, image = _synthetic()
    found, comb, ds, cal = _calibrated(image)
    dists, _ = pipeline.analyse(image, found, cal, pitch=comb.pitch, size_range=(1000, 2500), settings=ds)
    lane3 = next(d for d in dists if d.lane_id == 3)
    assert lane3.stats["mode_bp"] == pytest.approx(1500, rel=0.04)
    dists, _ = pipeline.analyse(image, found, cal, pitch=comb.pitch, size_range=(250, 700), settings=ds)
    lane3 = next(d for d in dists if d.lane_id == 3)
    assert lane3.stats["mode_bp"] == pytest.approx(400, rel=0.04)


def test_smear_median_is_recovered():
    _, image = _synthetic()
    found, comb, ds, cal = _calibrated(image)
    dists, _ = pipeline.analyse(image, found, cal, pitch=comb.pitch, size_range=(150, 1200), settings=ds)
    smear = next(d for d in dists if d.lane_id == 6)
    # symmetric hump in migration between 250 and 700 bp -> median at the
    # geometric middle of the interval (the synthetic gel is log-linear)
    assert smear.stats["median_bp"] == pytest.approx(np.sqrt(250 * 700), rel=0.06)
    assert smear.stats["d10_bp"] > 240 and smear.stats["d90_bp"] < 720
    # number-average length is below the mass-average length
    assert smear.stats["molar_mean_bp"] < smear.stats["mean_bp"]


@pytest.mark.parametrize("rotation", [-0.6, 0.4])
def test_marker_tilt_measures_rotation(rotation):
    _, image = _synthetic(rotation)
    found, comb, ds, cal = _calibrated(image)
    assert cal.tilt is not None
    assert cal.tilt["angle_deg"] == pytest.approx(-rotation, abs=0.08)
    # levelling the gel with that angle removes the tilt
    leveled = preprocess.rotate(image, cal.tilt["angle_deg"])
    _, _, _, cal2 = _calibrated(leveled)
    assert abs(cal2.tilt["angle_deg"]) < 0.08


def test_warp_corrects_tilt_for_sizing():
    _, image = _synthetic(0.6)
    found, comb, ds, cal = _calibrated(image)
    dists, _ = pipeline.analyse(image, found, cal, pitch=comb.pitch, size_range=(1000, 2500), settings=ds)
    lane3 = next(d for d in dists if d.lane_id == 3)
    assert lane3.stats["mode_bp"] == pytest.approx(1500, rel=0.05)


def test_best_size_assignment_skips_artefact_and_missing_band():
    sizes = (1000, 700, 500, 300, 200, 100)
    y = np.array([100.0, 131.0, 160.0, 204.0, 239.0])  # 200 bp band missing
    labels = markers.best_size_assignment(y, sizes)
    assert labels == [1000.0, 700.0, 500.0, 300.0, 100.0] or labels[:4] == [1000.0, 700.0, 500.0, 300.0]
    y2 = np.array([40.0, 100.0, 131.0, 160.0, 204.0, 230.0, 260.0])  # artefact at 40
    labels2 = markers.best_size_assignment(y2, sizes, strength=[0.1, 1, 1, 1, 1, 1, 1])
    assert labels2[0] is None
    assert labels2[1:] == [float(s) for s in sizes]


def test_mixed_ladder_union():
    sizes = markers.ladder_sizes(("trans2k", "trans_1kb"))
    assert sizes == markers.LADDER_BY_KEY["trans2k_plus_1kb_mix"].sizes


def test_identify_ladder_prefers_matching_preset():
    true_sizes = markers.LADDER_BY_KEY["trans_100bp"].sizes
    y = 100 + 180 * (np.log10(3000) - np.log10(np.array(true_sizes)))
    bands = [markers.DetectedBand(i, float(v), 1.0, 1.0, 3.0) for i, v in enumerate(y)]
    from gelquant.calibration import StandardCurve

    grid = np.array([10000, 3000, 1000, 500, 300, 100], dtype=float)
    curve = StandardCurve.from_bands(100 + 180 * (np.log10(3000) - np.log10(grid)), grid)
    ranked = pipeline.identify_ladder(bands, curve=curve)
    assert ranked[0].key == "trans_100bp"


@pytest.mark.skipif(not EXAMPLE.exists(), reason="example image not available")
def test_example_gel_mixed_ladder_calibration():
    plane = io_image.load_image(EXAMPLE).view()
    found, comb, _ = lanes.detect_lanes(plane)
    ds = pipeline.DetectionSettings(y_range=pipeline.band_y_range(plane, comb.well_rows))
    assert pipeline.guess_marker_lanes(plane, found, settings=ds) == [1, 18, 25]
    specs = {k: pipeline.MarkerSpec(k, ladder="trans2k_plus_1kb_mix") for k in (1, 25)}
    cal = pipeline.calibrate(plane, found, specs, pitch=comb.pitch, settings=ds)
    expected = [float(s) for s in markers.LADDER_BY_KEY["trans2k_plus_1kb_mix"].sizes]
    assert [b.size for b in cal.bands[1]] == expected
    assert [b.size for b in cal.bands[25]] == expected
    assert cal.curve.r2 > 0.999
    # the gel is rotated by ~0.27 deg (right side higher)
    assert cal.tilt["angle_deg"] == pytest.approx(-0.27, abs=0.06)
    dists, warnings = pipeline.analyse(plane, found, cal, pitch=comb.pitch, size_range=(120, 3000), settings=ds)
    by_id = {d.lane_id: d for d in dists}
    for lane_id in (3, 5, 7):  # the three strongly loaded libraries
        assert 250 < by_id[lane_id].stats["median_bp"] < 700
    assert 18 in by_id and 1 not in by_id  # lane 18 is a sample unless flagged as a marker
    summary = distribution.distributions_to_frame(dists)
    assert len(summary) == 23  # 25 lanes minus the two marker lanes


def test_distribution_figure_log_axis_range_and_region_shapes():
    """The plot must follow the From/To window; region rects use log10 coords."""
    pytest.importorskip("plotly")
    from gelquant import interactive

    _, image = _synthetic()
    found, comb, ds, cal = _calibrated(image)
    dists, _ = pipeline.analyse(image, found, cal, pitch=comb.pitch, size_range=(300, 2000), settings=ds)
    regions = [("a", 300.0, 500.0), ("b", 500.0, 1500.0)]
    fig = interactive.distribution_figure(dists, regions=regions)
    assert fig.layout.xaxis.type == "log"
    assert fig.layout.xaxis.range == pytest.approx([np.log10(300), np.log10(2000)])
    rects = [s for s in fig.layout.shapes if s.type == "rect"]
    assert len(rects) == 2
    # log-axis shapes take log10 coordinates, not raw bp
    assert rects[0].x0 == pytest.approx(np.log10(300))
    assert rects[0].x1 == pytest.approx(np.log10(500))
    assert rects[1].x0 == pytest.approx(np.log10(500))
    assert rects[1].x1 == pytest.approx(np.log10(1500))


def test_parse_regions_and_region_mole_ratio():
    # Unit-aware parsing: semicolons, bp, kb, commas
    parsed = distribution.parse_size_bins("100-150; 150-1000bp")
    assert parsed == [("100_150", 100.0, 150.0), ("150_1000", 150.0, 1000.0)]
    parsed_kb = distribution.parse_size_bins("100bp-0.15kb, 150-1kb")
    assert parsed_kb == [("100_150", 100.0, 150.0), ("150_1000", 150.0, 1000.0)]

    # Known two-band lane: 1500 bp and 400 bp with equal intensity (equal mass).
    # Since molecules = mass / length, the 400 bp band has 1500/400 = 3.75x as
    # many molecules as the 1500 bp band -> ~78.9% vs ~21.1% molar share.
    _, image = _synthetic()
    found, comb, ds, cal = _calibrated(image)
    dists, _ = pipeline.analyse(image, found, cal, pitch=comb.pitch, size_range=(200, 2500), settings=ds)
    lane3 = [next(d for d in dists if d.lane_id == 3)]
    regions = distribution.parse_size_bins("250-700bp; 1000-2200bp")
    df = distribution.analyse_regions(lane3, regions)
    assert len(df) == 2
    r_low = df.iloc[0]
    r_hi = df.iloc[1]
    assert r_low["mean_bp"] == pytest.approx(400.0, rel=0.06)
    assert r_hi["mean_bp"] == pytest.approx(1500.0, rel=0.06)
    assert r_low["molar_mean_bp"] == pytest.approx(400.0, rel=0.06)
    assert r_hi["molar_mean_bp"] == pytest.approx(1500.0, rel=0.06)
    # 400 bp band should have a much higher mole % than mass % (~79% vs ~50%)
    assert r_low["molar_pct"] > r_low["mass_pct"] + 15.0
    assert r_low["region_molar_pct"] + r_hi["region_molar_pct"] == pytest.approx(100.0, abs=0.1)
    assert r_low["molar_pct"] / r_hi["molar_pct"] == pytest.approx(1500.0 / 400.0, rel=0.25)
