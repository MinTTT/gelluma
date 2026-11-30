"""Tests for image IO, preprocessing and lane detection."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from gelquant import io_image, lanes, preprocess, profile
from tests.synthetic import make_gel


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def test_example_tiff_loads():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "example" / "ngs_library_gel.tif"
    if not path.exists():
        pytest.skip("example image not available")
    gel = io_image.load_image(path)
    assert gel.data.ndim == 2
    assert gel.height == 788 and gel.width == 1342
    assert gel.bit_depth == 16
    assert gel.saturation_level() == 4095.0
    assert 0.0 <= gel.saturation_fraction() <= 1.0
    assert gel.name.endswith(".tif")


def test_load_from_bytes_and_rgb():
    arr = np.zeros((40, 60, 3), dtype=np.uint8)
    arr[10:20, 5:15] = (255, 0, 0)
    buffer = io.BytesIO()
    Image.fromarray(arr).save(buffer, format="PNG")
    gel = io_image.load_image(buffer.getvalue(), name="rgb.png")
    assert gel.is_multichannel and gel.n_channels == 3
    assert gel.height == 40 and gel.width == 60
    plane = gel.view(channel=0)
    assert plane.shape == (40, 60)
    assert plane.max() == pytest.approx(255.0)


def test_crop():
    gel = io_image.load_image(_png_bytes(np.arange(100, dtype=np.uint16).reshape(10, 10) * 500))
    cropped = io_image.crop_image(gel, 2, 8, 3, 9)
    assert cropped.data.shape == (6, 6)
    assert cropped.data[0, 0] == pytest.approx(2 * 10 * 500 + 3 * 500)


def _png_bytes(arr: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(arr).save(buffer, format="PNG")
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def test_polarity_detection_inverts_dark_bands():
    yy, xx = np.mgrid[0:80, 0:100].astype(np.float32)
    plane = 2000.0 + np.zeros_like(xx)
    plane[30:40, :] = 200.0  # dark band on a bright background
    sign, inverted = preprocess.ensure_bright_bands(plane)
    assert inverted
    assert sign[35, 50] > sign[5, 50]


def test_polarity_detection_keeps_bright_bands():
    yy, xx = np.mgrid[0:80, 0:100].astype(np.float32)
    plane = 300.0 + np.zeros_like(xx)
    plane[30:40, :] = 3000.0
    sign, inverted = preprocess.ensure_bright_bands(plane)
    assert not inverted
    assert sign[35, 50] > sign[5, 50]


def test_rotate_preserves_shape():
    plane = np.zeros((50, 70), dtype=np.float32)
    plane[20:30, 30:40] = 1.0
    out = preprocess.rotate(plane, 1.5)
    assert out.shape == plane.shape
    assert out.sum() > 0


def test_detect_gel_bounds_finds_slab():
    gel = make_gel(n_lanes=6, width=400, height=300, marker_lanes=(1, 6))
    bounds = preprocess.detect_gel_bounds(gel["image"])
    assert bounds.top < 120
    assert bounds.bottom > 250
    assert bounds.left < 60
    assert bounds.right > 340


@pytest.mark.parametrize("applied", [-1.0, -0.4, 0.5, 1.2])
def test_estimate_tilt_recovers_known_rotation(applied):
    gel = make_gel(n_lanes=12, width=900)
    tilted = preprocess.rotate(gel["image"], applied)
    b = preprocess.detect_gel_bounds(tilted)
    inner = tilted[b.top + 10 : b.bottom - 10, b.left + 10 : b.right - 10]
    angle, slopes, votes = preprocess.estimate_tilt_angle(inner)
    # the estimate is the correction, i.e. it undoes the applied rotation
    assert angle == pytest.approx(-applied, abs=0.1)
    assert votes.max() > 0 and slopes.shape == votes.shape


def test_rotate_sign_convention():
    img = np.zeros((200, 400), np.float32)
    img[100, 50:350] = 1000.0
    out = preprocess.rotate(img, 2.0)
    # positive angle = counter-clockwise on screen: the right end moves up
    assert np.argmax(out[:, 320]) < np.argmax(out[:, 80])
    assert preprocess.correction_angle_from_slope(np.tan(np.radians(2.0))) == pytest.approx(2.0)


def test_pooled_slope_shares_slope_between_groups():
    x = np.array([0.0, 500.0, 1000.0])
    groups = [(x, 100 + 0.005 * x), (x, 300 + 0.005 * x), (x, 450 + 0.005 * x + np.array([0.0, 0.2, 0.0]))]
    slope, rmse, n = preprocess.pooled_slope(groups)
    assert slope == pytest.approx(0.005, abs=2e-4)
    assert n == 9 and rmse < 0.2


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #
def test_extract_profile_finds_band():
    from tests.synthetic import size_to_y

    gel = make_gel(n_lanes=5, width=300, marker_lanes=(1,))
    plane = gel["image"]
    prof = profile.extract_profile(plane, gel["lanes"][0], 6)
    assert prof.signal.max() > 100
    # every marker band must appear in the profile near its expected row
    expected = size_to_y(gel["marker_sizes"])
    peak = float(prof.signal.max())
    for y in expected:
        yi = int(round(y - prof.y[0]))
        window = prof.signal[max(0, yi - 4) : yi + 5]
        assert window.max() > 0.5 * peak


def test_align_band_sequences_handles_missing_band():
    a = np.array([100.0, 200.0, 300.0, 400.0])
    b = np.array([98.0, 297.0, 398.0])  # middle band missing
    pairs = profile.align_band_sequences(a, b)
    assert (0, 0) in pairs and (3, 2) in pairs
    assert len(pairs) == 3


def test_fit_affine_recovers_shift():
    y_from = np.array([100.0, 200.0, 300.0, 400.0])
    y_to = y_from + 7.0
    a, b, n = profile.fit_affine(y_from, y_to)
    assert a == pytest.approx(7.0, abs=1e-6)
    assert b == pytest.approx(1.0, abs=1e-6)
    assert n == 4


# --------------------------------------------------------------------------- #
# Lanes
# --------------------------------------------------------------------------- #
def test_lane_detection_recovers_synthetic_lattice():
    gel = make_gel(n_lanes=25, pitch=48.0, first_center=90.0, width=1320)
    lanes_found, comb, colprofile = lanes.detect_lanes(gel["image"])
    assert comb.source == "wells"
    assert abs(comb.pitch - 48.0) < 0.3
    assert len(lanes_found) == 25
    truth = np.array(gel["lanes"])
    found = np.array([lane.x_center for lane in lanes_found])
    assert np.allclose(found, truth, atol=2.0)


def test_lane_detection_without_wells_uses_bands():
    gel = make_gel(n_lanes=10, pitch=50.0, first_center=80.0, width=600, marker_lanes=(1, 5, 10),
                   smear_lanes={k: {"sizes": (200.0, 900.0)} for k in (2, 3, 4, 6, 7, 8, 9)})
    cropped = gel["image"][110:]  # cut off the wells
    for use_wells in (False, True):  # explicit band fallback, then the default path
        lanes_found, comb, _ = lanes.detect_lanes(cropped, use_wells=use_wells)
        if not use_wells:
            assert comb.source == "bands"
        assert abs(comb.pitch - 50.0) < 1.0
        found = np.array([lane.x_center for lane in lanes_found])
        assert len(found) == 10
        assert np.allclose(found, gel["lanes"], atol=3.0)


def test_example_gel_lanes():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "example" / "ngs_library_gel.tif"
    if not path.exists():
        pytest.skip("example image not available")
    plane = io_image.load_image(path).view()
    lanes_found, comb, _ = lanes.detect_lanes(plane)
    assert len(lanes_found) == 25
    assert comb.pitch == pytest.approx(48.6, abs=0.4)
    # the three ladders sit at ~86, ~911 and ~1250 px
    xs = {lane.lane_id: lane.x_center for lane in lanes_found}
    assert xs[1] == pytest.approx(86, abs=4)
    assert xs[18] == pytest.approx(911, abs=4)
    assert xs[25] == pytest.approx(1250, abs=4)


def test_lane_detection_custom_pitch():
    gel = make_gel(n_lanes=16, pitch=60.0, first_center=70.0, width=1000)
    lanes_found, comb, _ = lanes.detect_lanes(gel["image"], pitch=60.0, offset=70.0, n_lanes=16)
    assert len(lanes_found) == 16
    assert comb.pitch == 60.0
    assert lanes_found[0].x_center == pytest.approx(70.0, abs=1.0)


def test_signal_ratio_separates_loaded_and_empty_lanes():
    gel = make_gel(n_lanes=10, width=560, marker_lanes=(1,), smear_lanes={2: {"sizes": (200.0, 600.0)}})
    lanes_found, _, _ = lanes.detect_lanes(gel["image"])
    by_id = {lane.lane_id: lane for lane in lanes_found}
    assert by_id[1].relative_signal > 0.5
    assert by_id[1].signal_ratio > 3.0 and by_id[2].signal_ratio > 3.0
    empty = [lane.signal_ratio for lane in lanes_found if lane.lane_id > 2]
    assert max(empty) < 1.6


def test_lane_table_roundtrip():
    gel = make_gel(n_lanes=8, width=480)
    lanes_found, _, _ = lanes.detect_lanes(gel["image"])
    frame = lanes.lanes_to_frame(lanes_found)
    restored = lanes.frame_to_lanes(frame)
    assert len(restored) == len(lanes_found)
    assert restored[0].x_center == pytest.approx(lanes_found[0].x_center, abs=0.1)
    assert lanes.summarise_lanes(restored)["n_lanes"] == 8
