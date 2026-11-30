"""Focused regressions for numerical and scientific-validity audit findings."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pytest

from gelquant import distribution, io_image, markers, pipeline, report
from gelquant.calibration import StandardCurve
from gelquant.lanes import Lane
from gelquant.profile import LaneProfile, WarpField, resample_profile_mass


def _unit_profile(n_rows: int = 201) -> LaneProfile:
    y = np.arange(n_rows, dtype=float)
    signal = np.zeros(n_rows, dtype=float)
    signal[50] = 1.0
    return LaneProfile(
        lane_id=1,
        x_center=0.0,
        y=y,
        signal=signal,
        raw=signal.copy(),
        noise=1.0,
        window=1,
    )


@pytest.mark.parametrize("warp_a, warp_b", [(0.0, 1.0), (0.0, 2.0), (0.0, 0.5), (0.5, 0.5)])
def test_distribution_conserves_localized_mass_under_affine_warp(warp_a: float, warp_b: float):
    curve = StandardCurve.from_bands(
        np.array([0.0, 200.0]), np.array([10000.0, 100.0]), model="loglinear"
    )
    prof = _unit_profile()
    warp = (
        WarpField.identity_field()
        if warp_a == 0.0 and warp_b == 1.0
        else WarpField(lanes=[(0.0, warp_a, warp_b, 3)], identity=False)
    )
    result = distribution.analyse_lane(
        prof, curve, warp, size_range=(100.0, 10000.0)
    )

    # A single original row carries unit mass.  Pixel-overlap integration must
    # preserve it through compression, expansion, and a subpixel-shifted warp.
    assert result.total_signal == pytest.approx(1.0)


def test_mass_resampler_preserves_identity_and_partial_boundary_overlap():
    prof = LaneProfile(
        1, 0.0, np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0]),
        np.zeros(3), 1.0, 1,
    )
    assert resample_profile_mass(prof, WarpField.identity_field(), prof.y) == pytest.approx(prof.signal)

    edge = LaneProfile(1, 0.0, np.array([0.0]), np.array([2.0]), np.array([2.0]), 1.0, 1)
    # Target footprint [-0.25, 0.75] overlaps three quarters of source pixel
    # [-0.5, 0.5], so it receives 0.75 of its mass.
    assert resample_profile_mass(edge, WarpField.identity_field(), np.array([0.25])) == pytest.approx([1.5])


def test_mass_resampler_rejects_zero_warp_scale():
    warp = WarpField(lanes=[(0.0, 0.0, 0.0, 3)], identity=False)
    with pytest.raises(ValueError, match="non-zero"):
        resample_profile_mass(_unit_profile(), warp, np.array([49.0, 50.0, 51.0]))


# This valid monotone case made PCHIP choose a zero first endpoint derivative,
# which previously produced flat size extrapolation and an infinite inverse.
PCHIP_Y = np.array([33.64343993341012, 112.69788157282215, 143.714169672695])
PCHIP_SIZES = np.array([52600.19290542263, 26222.73092854938, 637.1624645952765])


@pytest.mark.parametrize("model", ["pchip", "smooth"])
def test_pchip_endpoint_fallback_allows_finite_extrapolation(model: str):
    curve = StandardCurve.from_bands(PCHIP_Y, PCHIP_SIZES, model=model)

    assert curve.model == "pchip"
    assert np.isfinite(curve._gd).all()
    assert curve._gd[0] < 0.0 and curve._gd[-1] < 0.0
    assert np.all(np.diff(curve._gl) < 0.0)

    outside_y = np.array([PCHIP_Y[0] - 10.0, PCHIP_Y[-1] + 10.0])
    outside_sizes = np.asarray(curve.size_at(outside_y))
    assert np.isfinite(outside_sizes).all()
    assert outside_sizes[0] > PCHIP_SIZES[0]
    assert outside_sizes[1] < PCHIP_SIZES[-1]

    requested = np.array([100000.0, 100.0])
    extrapolated_y = np.asarray(curve.y_for_size(requested))
    assert np.isfinite(extrapolated_y).all()
    assert extrapolated_y[0] < PCHIP_Y[0]
    assert extrapolated_y[1] > PCHIP_Y[-1]
    assert np.asarray(curve.size_at(extrapolated_y)) == pytest.approx(requested)


def test_calibration_rejects_nonmonotone_sizes_instead_of_rewriting():
    with pytest.raises(ValueError, match="strictly decrease"):
        StandardCurve.from_bands(
            np.array([0.0, 10.0, 20.0]),
            np.array([1000.0, 1200.0, 900.0]),
            model="pchip",
        )


def test_calibration_rejects_duplicate_rows_for_distinct_sizes():
    with pytest.raises(ValueError, match="distinct migration rows"):
        StandardCurve.from_bands(
            np.array([0.0, 10.0, 10.0]),
            np.array([1000.0, 900.0, 800.0]),
            model="pchip",
        )


def test_calibration_rejects_each_lane_with_mismatched_row_and_size_counts():
    # Total rows and sizes both equal three; only per-lane validation catches
    # the opposing length errors before concatenation.
    points = [
        (np.array([0.0, 10.0]), np.array([1000.0])),
        (np.array([20.0]), np.array([900.0, 800.0])),
    ]
    with pytest.raises(ValueError, match="equal numbers"):
        StandardCurve.from_bands(points)


def test_detect_bands_estimates_noise_for_ndarray_input():
    signal = np.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0])
    bands = markers.detect_bands(signal, min_distance=2)
    assert [band[0] for band in bands] == [3.0, 7.0]


def test_colour_stack_max_reduces_frames_and_channels():
    data = np.zeros((2, 4, 5, 3), dtype=np.float32)
    data[0, 1, 2, 1] = 20.0
    data[1, 1, 2, 2] = 30.0
    data[1, 3, 4, 0] = 40.0
    gel = io_image.GelImage(data, 8, "colour-stack", is_stack=True, orig_dtype="uint8")

    result = gel.stack_max()
    assert result.shape == (4, 5)
    assert result[1, 2] == 30.0
    assert result[3, 4] == 40.0


@dataclass
class _NonFinitePayload:
    scalar: float
    values: np.ndarray


def test_to_json_is_strict_and_recursively_maps_nonfinite_to_null():
    payload = {
        "python_nan": float("nan"),
        "numpy_inf": np.float64(np.inf),
        "nested": [{"negative_inf": float("-inf")}, np.array([np.nan, np.inf, 1.0])],
        "dataclass": _NonFinitePayload(float("nan"), np.array([-np.inf, 2.0])),
    }
    encoded = report.to_json(payload)

    def reject_constant(value: str):
        raise AssertionError(f"non-standard JSON constant: {value}")

    decoded = json.loads(encoded, parse_constant=reject_constant)
    assert decoded["python_nan"] is None
    assert decoded["numpy_inf"] is None
    assert decoded["nested"][0]["negative_inf"] is None
    assert decoded["nested"][1] == [None, None, 1.0]
    assert decoded["dataclass"] == {"scalar": None, "values": [None, 2.0]}


def test_ambiguous_band_count_mismatches_are_left_unlabelled():
    bands = [(100.0, 10.0, 10.0, 2.0), (200.0, 9.0, 9.0, 2.0)]
    detected = markers.assign_sizes(bands, tuple(range(12000, 1000, -1000)))
    assert [band.size for band in detected] == [None, None]

    # A small numerical mismatch is still ambiguous with only two bands.
    assert markers.best_size_assignment([100.0, 200.0], [1000.0, 500.0, 100.0]) == [None, None]
    for band_y, sizes in (
        ([100.0, 200.0, 300.0], [1000.0, 100.0]),
        ([100.0, 200.0], [1000.0]),
        ([100.0, 200.0, 300.0], [1000.0]),
    ):
        assert markers.best_size_assignment(band_y, sizes) == [None] * len(band_y)

    # Equal-count two-point rank labelling remains deliberate API behavior.
    assert markers.best_size_assignment([100.0, 200.0], [1000.0, 100.0]) == [1000.0, 100.0]


def test_incompatible_labelled_ladders_do_not_use_position_pairing():
    plane = np.zeros((360, 120), dtype=np.float32)
    lanes = [Lane(1, 30.0, 10, "reference"), Lane(2, 80.0, 10, "other")]
    specs = {
        1: pipeline.MarkerSpec(1, manual_bands=[(100.0, 1000.0), (200.0, 700.0), (300.0, 100.0)]),
        2: pipeline.MarkerSpec(2, manual_bands=[(110.0, 900.0), (210.0, 100.0)]),
    }

    cal = pipeline.calibrate(plane, lanes, specs, pitch=50.0)
    assert cal.curve is not None
    assert cal.match_modes[2] == "incompatible sizes"
    assert cal.pairs[2] == []
    assert any("incompatible labelled size sets" in warning for warning in cal.warnings)


def test_two_point_calibration_is_explicitly_provisional():
    plane = np.zeros((360, 120), dtype=np.float32)
    lanes = [Lane(1, 60.0, 10, "reference")]
    specs = {1: pipeline.MarkerSpec(1, manual_bands=[(100.0, 1000.0), (300.0, 100.0)])}

    cal = pipeline.calibrate(plane, lanes, specs, pitch=50.0)
    assert cal.curve is not None and cal.curve.model == "loglinear"
    assert any("Provisional calibration" in warning for warning in cal.warnings)


def test_duplicate_marker_sizes_cannot_pair_to_one_reference_band():
    plane = np.zeros((360, 120), dtype=np.float32)
    lanes = [Lane(1, 30.0, 10, "reference"), Lane(2, 80.0, 10, "duplicate")]
    specs = {
        1: pipeline.MarkerSpec(1, manual_bands=[(100.0, 1000.0), (200.0, 500.0)]),
        2: pipeline.MarkerSpec(
            2, manual_bands=[(110.0, 1000.0), (120.0, 1000.0), (210.0, 500.0)]
        ),
    }

    cal = pipeline.calibrate(plane, lanes, specs, pitch=50.0, reference_lane=1)
    assert cal.curve is not None
    assert cal.match_modes[2] == "duplicate sizes"
    assert cal.pairs[2] == []
    assert any("duplicate size labels" in warning for warning in cal.warnings)


def test_repeated_two_size_ladders_still_emit_provisional_warning():
    plane = np.zeros((360, 120), dtype=np.float32)
    lanes = [Lane(1, 30.0, 10, "reference"), Lane(2, 80.0, 10, "second")]
    specs = {
        1: pipeline.MarkerSpec(1, manual_bands=[(100.0, 1000.0), (300.0, 100.0)]),
        2: pipeline.MarkerSpec(2, manual_bands=[(110.0, 1000.0), (310.0, 100.0)]),
    }

    cal = pipeline.calibrate(plane, lanes, specs, pitch=50.0)
    assert cal.curve is not None
    assert cal.curve.n_points == 4  # raw count must not hide aggregation
    assert cal.curve.y.size == 2
    assert any("Provisional calibration" in warning for warning in cal.warnings)
