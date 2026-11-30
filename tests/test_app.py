"""Headless smoke tests of the Streamlit app (streamlit.testing.AppTest)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "example" / "ngs_library_gel.tif"
pytestmark = pytest.mark.skipif(not EXAMPLE.exists(), reason="example image not available")


def _app() -> AppTest:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_example_loads_with_markers_and_calibration():
    at = _app()
    state = at.session_state
    assert len(state["lanes_df"]) == 25
    assert state["marker_ids"] == [1, 18, 25]
    assert state["ladder_1"] == ["trans2k_plus_1kb_mix"]
    assert state["ladder_25"] == ["trans2k_plus_1kb_mix"]
    # lane 18 carries a different ladder: identified against the outer ladders
    assert state["ladder_18"] == ["trans_100bp"]
    assert not [w.value for w in at.error]
    assert any("R²" in c.value for c in at.caption)


def test_level_gel_from_markers_and_export():
    at = _app()
    level = [b for b in at.button if b.label.startswith("Level the gel")]
    assert level, "expected a 'Level the gel' button (gel is tilted by ~0.27°)"
    level[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["angle"] == pytest.approx(-0.27, abs=0.06)
    # markers survive the re-detection after rotation
    assert at.session_state["marker_ids"] == [1, 18, 25]
    assert at.session_state["ladder_18"] == ["trans_100bp"]
    export = [b for b in at.button if b.label == "Prepare export files"]
    export[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    files = at.session_state["export"]
    assert files and files["zip"][:2] == b"PK" and b"<html" in files["html"][:200]


def test_changing_a_ladder_and_marker_flags():
    at = _app()
    at.multiselect(key="ladder_18").set_value(["trans_100bp_plus"]).run()
    assert not at.exception, [e.value for e in at.exception]
    # the 100bp Plus ladder has a 1200 bp band that lane 18 lacks -> labels are refitted, app keeps running
    assert any("bands detected" in w.value for w in at.warning)
    outer = [b for b in at.button if b.label == "Outer lanes are markers"]
    outer[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["marker_ids"] == [1, 25]


def test_negative_display_does_not_affect_analysis():
    at = _app()
    lanes_before = at.session_state["lanes_df"]["x_center"].tolist()
    markers_before = list(at.session_state["marker_ids"])
    captions_before = [c.value for c in at.caption if "R²" in c.value]
    assert at.session_state["display_invert"] is False

    at.toggle(key="display_invert").set_value(True).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["display_invert"] is True
    assert at.session_state["lanes_df"]["x_center"].tolist() == lanes_before
    assert list(at.session_state["marker_ids"]) == markers_before
    assert [c.value for c in at.caption if "R²" in c.value] == captions_before
    assert not [w.value for w in at.error]


def test_distribution_display_buttons_and_regions():
    at = _app()
    # Default: only strong sample lanes (non-weak, non-marker)
    default_shown = list(at.session_state["dist_shown"])
    assert default_shown
    assert all(lid not in (1, 18, 25) for lid in default_shown)

    # Display all sample lanes -> 22 sample lanes (25 total minus 3 markers)
    all_samples = [b for b in at.button if b.label == "Display all sample lanes"]
    assert all_samples
    all_samples[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.session_state["dist_shown"]) == 22
    assert all(lid not in (1, 18, 25) for lid in at.session_state["dist_shown"])

    # Display marker lanes -> [1, 18, 25] even though include_markers is False
    assert at.session_state["include_markers"] is False
    show_markers = [b for b in at.button if b.label == "Display marker lanes"]
    assert show_markers
    show_markers[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["dist_shown"] == [1, 18, 25]

    # Samples + markers -> all 25 lanes
    both = [b for b in at.button if b.label == "Samples + markers"]
    both[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.session_state["dist_shown"]) == 25

    # Strong sample lanes -> back to default strong samples
    strong = [b for b in at.button if b.label == "Strong sample lanes"]
    strong[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["dist_shown"] == default_shown

    # Region ranges input with semicolons and 'bp' suffix works end-to-end
    at.text_input(key="size_bins_text").set_value("100-150; 150-1000bp").run()
    assert not at.exception, [e.value for e in at.exception]
    region_tables = [df.value for df in at.dataframe if "region_molar_pct" in df.value.columns]
    assert len(region_tables) == 1
    rdf = region_tables[0]
    assert set(rdf["region"]) == {"100–150 bp", "150–1000 bp"}
    assert len(rdf) == 2 * len(default_shown)
    assert rdf["mean_bp"].notna().any()
    assert rdf["molar_mean_bp"].notna().any()
    assert rdf["molar_pct"].ge(0).all()

    # Clear lanes -> empty list, no errors, stays empty on subsequent run
    clear = [b for b in at.button if b.label == "Clear lanes"]
    assert clear
    clear[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["dist_shown"] == []
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["dist_shown"] == []


def test_auto_window_from_samples():
    at = _app()
    assert at.session_state["size_min"] == pytest.approx(100.0)
    assert at.session_state["size_max"] == pytest.approx(10000.0)
    auto = [b for b in at.button if b.label == "Auto from samples"]
    assert auto, "expected the 'Auto from samples' button"
    auto[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    lo = at.session_state["size_min"]
    hi = at.session_state["size_max"]
    # strong sample lanes: pooled D10 ~ 218, D90 ~ 821 -> ~175 / ~950 with margin
    assert 120.0 <= lo <= 300.0
    assert 700.0 <= hi <= 1500.0
    assert lo < hi
    # the window is used for the analysis: a second click is stable
    auto[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["size_min"] == pytest.approx(lo)
    assert at.session_state["size_max"] == pytest.approx(hi)
