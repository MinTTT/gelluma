"""GelLuma – fragment-length distributions from agarose gel images.

Run with::

    streamlit run app.py

Workflow (one tab per step)

1. **Lanes**        – gel channels found from the well row (lattice fit), editable table
2. **Markers**      – ladder lanes: automatic band detection, per-lane ladder (or mixed
                      ladders / custom sizes), click-to-add bands, editable size labels
3. **Calibration**  – horizontal correction from ≥ 2 marker lanes (rotation + per-lane
                      warp) and the size standard curve
4. **Distribution** – fragment-length distribution of every sample lane
5. **Export**       – CSV tables, figures, an HTML report and re-loadable settings

All numerical work lives in the :mod:`gelquant` package (tested in ``tests/``).
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

import gelquant
from gelquant import calibration, distribution, interactive, io_image, lanes as lanes_mod, markers, overlay
from gelquant import pipeline, plotting, preprocess, report
from gelquant.lanes import Lane
from gelquant.markers import LADDER_BY_KEY, LADDER_PRESETS
from gelquant.pipeline import Calibration, DetectionSettings, MarkerSpec

APP_DIR = Path(__file__).resolve().parent
EXAMPLE = APP_DIR / "example" / "ngs_library_gel.tif"
#: Ladder loaded in the outer lanes of the bundled example (Trans2K + 1Kb DNA Ladder).
DEFAULT_LADDER = "trans2k_plus_1kb_mix"
PRESET_KEYS = [p.key for p in LADDER_PRESETS if p.key != "custom"]
LANE_COLUMNS = ["lane", "label", "x_center", "width", "marker", "empty", "relative_signal", "signal_ratio"]

st.set_page_config(page_title="GelLuma · gel image quantification", page_icon="🧬", layout="wide")
S = st.session_state


# =========================================================================== #
# State
# =========================================================================== #
DEFAULTS: dict[str, Any] = {
    "source": "example",
    "custom_path": "",
    "polarity": "auto",
    "display_invert": False,
    "angle": 0.0,
    "crop": None,
    "channel": 0,
    "frame": 0,
    "gamma": 1.0,
    "lattice_mode": "auto",
    "manual_pitch": 48.0,
    "manual_offset": 60.0,
    "manual_count": 12,
    "lanes_df": None,
    "lanes_sig": None,
    "comb": None,
    "lanes_version": 0,
    "marker_ids": [],
    "manual_bands": {},
    "band_version": {},
    "default_ladder": DEFAULT_LADDER,
    "band_prominence": 0.08,
    "band_min_distance": 6,
    "reduce": "mean",
    "ref_lane": "auto",
    "warp_mode": "affine",
    "trim_extremes": False,
    "curve_model": "smooth",
    "size_min": None,
    "size_max": None,
    "n_bins": 60,
    "bin_mode": "log",
    "bin_width": 25.0,
    "size_bins_text": "100-150; 150-1000",
    "shade_regions": True,
    "region_only_plotted": True,
    "include_markers": False,
    "dist_weight": "mass",
    "dist_normalise": True,
    "dist_shown": None,
    "dist_shown_sig": None,
    "notes": [],
    "export": None,
    "auto_labels": {},
}


def init_state() -> None:
    for key, value in DEFAULTS.items():
        if key not in S:
            S[key] = value.copy() if isinstance(value, (dict, list)) else value
    # Widgets insist on consistent numeric types (restored JSON may hold ints).
    for key, value in DEFAULTS.items():
        if isinstance(value, float) and S.get(key) is not None:
            S[key] = float(S[key])
        elif isinstance(value, int) and not isinstance(value, bool) and S.get(key) is not None:
            S[key] = int(S[key])
    for key in ("size_min", "size_max"):
        if S.get(key) is not None:
            S[key] = float(S[key])
    S.angle = float(np.clip(S.angle, -5.0, 5.0))


def note(message: str) -> None:
    if message not in S.notes:
        S.notes.append(message)


def invert_flag() -> bool | None:
    return {"auto": None, "bright": False, "dark": True}[S.polarity]


def crop_tuple() -> tuple[int, int, int, int] | None:
    c = S.crop
    return (int(c["top"]), int(c["bottom"]), int(c["left"]), int(c["right"])) if c else None


def lattice_override() -> tuple[float, float, int] | None:
    if S.lattice_mode == "manual":
        return float(S.manual_pitch), float(S.manual_offset), int(S.manual_count)
    return None


def image_source() -> tuple[bytes | None, str, str]:
    """``(raw_bytes, source_key, display_name)`` of the selected image."""
    if S.source == "upload":
        blob = S.get("upload_blob")
        return (blob["bytes"], "upload:" + blob["name"], blob["name"]) if blob else (None, "", "")
    path = str(EXAMPLE) if S.source == "example" else str(S.custom_path or "")
    if not path or not os.path.isfile(path):
        return None, "", ""
    return None, path, os.path.basename(path)


# =========================================================================== #
# Cached heavy steps
# =========================================================================== #
@st.cache_data(show_spinner="Loading image…", max_entries=4)
def load_gel(key: str, raw: bytes | None, name: str) -> io_image.GelImage:
    return io_image.load_image(raw if raw is not None else key, name=name)


@st.cache_data(show_spinner="Preparing image…", max_entries=8)
def prepare(key: str, raw: bytes | None, name: str, channel: int, frame: int,
            invert: bool | None, crop: tuple | None, angle: float) -> dict[str, Any]:
    gel = load_gel(key, raw, name)
    plane = gel.view(channel=channel, frame=frame)
    bounds = preprocess.GelBounds(*crop) if crop else preprocess.GelBounds(0, plane.shape[0], 0, plane.shape[1])
    prep = preprocess.prepare_plane(plane, invert=invert, angle=angle, crop=bounds,
                                    background_size=max(31, int(min(bounds.height, bounds.width) * 0.08) | 1))
    return {"raw": prep.raw_plane, "flat": prep.plane, "inverted": prep.inverted,
            "saturation": None if prep.inverted else gel.saturation_level()}


@st.cache_data(show_spinner="Detecting lanes…", max_entries=8)
def detect(key: str, raw: bytes | None, name: str, channel: int, frame: int, invert: bool | None,
           crop: tuple | None, angle: float, lattice: tuple | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    plane = prepare(key, raw, name, channel, frame, invert, crop, angle)["raw"]
    if lattice is None:
        found, comb, _ = lanes_mod.detect_lanes(plane)
    else:
        found, comb, _ = lanes_mod.detect_lanes(plane, pitch=lattice[0], offset=lattice[1], n_lanes=lattice[2])
    y_range = pipeline.band_y_range(plane, comb.well_rows)
    info = {"pitch": float(comb.pitch), "offset": float(comb.offset), "n": len(found), "source": comb.source,
            "well_rows": comb.well_rows, "y_range": y_range}
    return lanes_mod.lanes_to_frame(found), info


@st.cache_data(show_spinner=False, max_entries=4)
def gel_rgb(plane: np.ndarray, gamma: float, negative: bool = False) -> np.ndarray:
    return overlay.base_image(plane, gamma=gamma, invert=negative)


# =========================================================================== #
# Lanes and markers
# =========================================================================== #
def current_lanes() -> list[Lane]:
    if S.lanes_df is None or S.lanes_df.empty:
        return []
    found = lanes_mod.frame_to_lanes(S.lanes_df)
    ids = set(S.marker_ids)
    for lane in found:
        lane.is_marker = lane.lane_id in ids
    return found


def detection_settings() -> DetectionSettings:
    y_range = tuple(S.comb["y_range"]) if S.comb else None
    return DetectionSettings(reduce=S.reduce, band_prominence=float(S.band_prominence),
                             band_min_distance=int(S.band_min_distance), y_range=y_range)


def ladder_value(lane_id: int) -> str | tuple[str, ...] | None:
    chosen = list(S.get(f"ladder_{lane_id}", []) or [])
    if not chosen:
        return None
    return chosen[0] if len(chosen) == 1 else tuple(chosen)


def marker_specs() -> dict[int, MarkerSpec]:
    specs = {}
    for lane_id in S.marker_ids:
        custom = markers.parse_sizes(S.get(f"custom_{lane_id}", "") or "")
        manual = S.manual_bands.get(lane_id)
        specs[lane_id] = MarkerSpec(
            lane_id, ladder=ladder_value(lane_id), sizes=tuple(float(s) for s in custom) if len(custom) >= 2 else None,
            manual_bands=[tuple(b) for b in manual] if manual else None,
        )
    return specs


def bump_bands(lane_id: int) -> None:
    S.band_version[lane_id] = S.band_version.get(lane_id, 0) + 1


def set_ladder(lane_id: int, keys: list[str]) -> None:
    S[f"ladder_{lane_id}"] = list(keys)


def auto_label_markers(plane: np.ndarray, found: list[Lane], ids: list[int], pitch: float) -> None:
    """Default ladder for every marker lane; lanes whose band count does not fit
    it are identified against the calibration built from the lanes that do."""
    ds = detection_settings()
    by_id = {lane.lane_id: lane for lane in found}
    default = S.default_ladder
    n_default = len(markers.ladder_sizes(default))
    counts, bands = {}, {}
    for lane_id in ids:
        prof = pipeline.marker_profile(plane, by_id[lane_id], ds)
        raw = markers.detect_bands(prof, prominence_fraction=ds.band_prominence, min_distance=ds.band_min_distance)
        counts[lane_id] = len(raw)
        bands[lane_id] = markers.assign_sizes(raw, ())
    consistent = [lid for lid in ids if counts[lid] == n_default]
    S.auto_labels = {}
    for lane_id in ids:
        set_ladder(lane_id, [default])
        S.manual_bands.pop(lane_id, None)
        S[f"custom_{lane_id}"] = ""
        bump_bands(lane_id)
    if not consistent:
        return
    cal = pipeline.calibrate(plane, found, {lid: MarkerSpec(lid, ladder=default) for lid in consistent},
                             pitch=pitch, settings=ds)
    if cal.curve is None:
        return
    for lane_id in ids:
        if lane_id in consistent:
            continue
        ranked = pipeline.identify_ladder(bands[lane_id], curve=cal.curve, warp=cal.warp, x=by_id[lane_id].x_center)
        if ranked and ranked[0].score < 0.03:
            best = ranked[0]
            set_ladder(lane_id, [best.key])
            runner = ranked[1] if len(ranked) > 1 else None
            close = runner is not None and runner.score < 1.3 * best.score + 0.003
            S.auto_labels[lane_id] = (
                f"{by_id[lane_id].label}: {counts[lane_id]} bands – identified as **{best.name}** "
                f"({best.size_error_pct:.1f}% RMS size error against the other marker lanes"
                + (f"; close runner-up: {runner.name}" if close else "")
                + "). Please confirm."
            )


def remap_markers(old_df: pd.DataFrame | None, new_df: pd.DataFrame, pitch: float) -> None:
    """Carry marker flags and ladder choices over to re-detected lanes (by x)."""
    if old_df is None or old_df.empty or not S.marker_ids:
        return
    old_x = dict(zip(old_df["lane"].astype(int), old_df["x_center"].astype(float)))
    new_ids, carried = [], {}
    for old_id in S.marker_ids:
        if old_id not in old_x:
            continue
        dx = (new_df["x_center"] - old_x[old_id]).abs()
        k = int(dx.idxmin())
        if dx[k] <= pitch / 2:
            new_id = int(new_df.loc[k, "lane"])
            new_ids.append(new_id)
            carried[new_id] = (S.get(f"ladder_{old_id}", []), S.get(f"custom_{old_id}", ""))
    for old_id in S.marker_ids:
        S.pop(f"ladder_{old_id}", None)
        S.pop(f"custom_{old_id}", None)
    for new_id, (ladder, custom) in carried.items():
        S[f"ladder_{new_id}"] = list(ladder)
        S[f"custom_{new_id}"] = custom
    if S.manual_bands:
        note("Hand-placed marker bands were reset because the image geometry changed.")
    S.manual_bands = {}
    S.marker_ids = sorted(set(new_ids))


def ensure_lanes(key: str, raw: bytes | None, name: str, plane: np.ndarray) -> None:
    sig = (key, name, int(S.channel), int(S.frame), invert_flag(), crop_tuple(), round(float(S.angle), 4),
           lattice_override())
    if S.lanes_sig == sig and S.lanes_df is not None:
        return
    first = S.lanes_df is None
    new_df, info = detect(key, raw, name, int(S.channel), int(S.frame), invert_flag(), crop_tuple(),
                          float(S.angle), lattice_override())
    if S.pop("_keep_lanes", False) and S.lanes_df is not None:
        S.comb, S.lanes_sig = info, sig
        S.lanes_version += 1
        return
    if not first:
        remap_markers(S.lanes_df, new_df, info["pitch"])
    S.lanes_df = new_df
    S.comb = info
    S.lanes_sig = sig
    S.lanes_version += 1
    S.export = None
    if first:
        found = current_lanes()
        ids = pipeline.guess_marker_lanes(plane, found, settings=detection_settings())
        S.marker_ids = ids
        if ids:
            auto_label_markers(plane, current_lanes(), ids, info["pitch"])


# =========================================================================== #
# Callbacks (run before the script, so they may set widget state)
# =========================================================================== #
def cb_source_changed() -> None:
    for key in ("lanes_df", "lanes_sig", "comb", "crop"):
        S[key] = None
    for lane_id in S.get("marker_ids", []):
        S.pop(f"ladder_{lane_id}", None)
        S.pop(f"custom_{lane_id}", None)
    for key in ("crop_top", "crop_bottom", "crop_left", "crop_right"):
        S.pop(key, None)
    S.marker_ids, S.manual_bands, S.notes, S.export, S.auto_labels = [], {}, [], None, {}
    S.dist_shown = S.dist_shown_sig = None
    S.angle, S.channel, S.frame = 0.0, 0, 0
    S.size_min = S.size_max = None


def cb_display_changed() -> None:
    S.export = None


def cb_set_dist_shown(ids: list[int]) -> None:
    S.dist_shown = list(ids)
    S.dist_shown_sig = None


def _nice_floor(x: float) -> float:
    step = 5.0 if x < 100 else 25.0 if x < 1000 else 100.0
    return float(np.floor(x / step) * step)


def _nice_ceil(x: float) -> float:
    step = 5.0 if x < 100 else 25.0 if x < 1000 else 100.0
    return float(np.ceil(x / step) * step)


def cb_auto_window(plane: np.ndarray, found: list[Lane], cal: Calibration, pitch: float) -> None:
    """Set From/To from the sample lanes' pooled D10–D90 over the full calibrated range."""
    if cal.curve is None:
        return
    full = cal.curve.size_range
    dists, _ = pipeline.analyse(plane, found, cal, pitch=pitch, size_range=full,
                                settings=detection_settings(), include_markers=False)
    good = [d for d in dists if not d.is_marker and not d.quality] or [d for d in dists if not d.is_marker]
    if not good:
        return
    d10 = float(np.nanmin([d.stats.get("d10_bp", np.nan) for d in good]))
    d90 = float(np.nanmax([d.stats.get("d90_bp", np.nan) for d in good]))
    if not (np.isfinite(d10) and np.isfinite(d90) and d90 > d10):
        return
    lo = max(full[0], d10 * 0.85)
    hi = min(full[1], d90 * 1.15)
    S.size_min = max(1.0, _nice_floor(lo))
    S.size_max = float(_nice_ceil(hi))
    S.export = None
    note(f"Analysis window set from {len(good)} sample lanes: {S.size_min:.0f}–{S.size_max:.0f} bp "
         f"(pooled D10 {d10:.0f} / D90 {d90:.0f} ± 15%).")


def cb_level_by(delta: float) -> None:
    S.angle = float(np.clip(round(float(S.angle) + float(delta), 3), -5.0, 5.0))
    note(f"Gel rotated by {delta:+.3f}° (total {S.angle:+.3f}°); lanes re-detected, markers kept.")


def cb_auto_bounds(key: str, raw: bytes | None, name: str) -> None:
    plane = load_gel(key, raw, name).view(channel=int(S.channel), frame=int(S.frame))
    b = preprocess.detect_gel_bounds(plane)
    S.crop = {"top": b.top, "bottom": b.bottom, "left": b.left, "right": b.right}
    S.crop_top, S.crop_bottom, S.crop_left, S.crop_right = b.top, b.bottom, b.left, b.right


def cb_apply_crop() -> None:
    S.crop = {"top": int(S.crop_top), "bottom": int(S.crop_bottom), "left": int(S.crop_left), "right": int(S.crop_right)}


def cb_clear_crop() -> None:
    S.crop = None


def cb_redetect() -> None:
    S.lanes_sig = None


def cb_set_markers(ids: list[int]) -> None:
    S.marker_ids = sorted(set(int(i) for i in ids))
    for lane_id in S.marker_ids:
        if not S.get(f"ladder_{lane_id}"):
            S[f"ladder_{lane_id}"] = [S.default_ladder]
    S.lanes_version += 1


def cb_use_ladder(lane_id: int, key: str) -> None:
    S[f"ladder_{lane_id}"] = [key]
    S[f"custom_{lane_id}"] = ""
    S.manual_bands.pop(lane_id, None)
    bump_bands(lane_id)


def cb_reset_bands(lane_id: int) -> None:
    S.manual_bands.pop(lane_id, None)
    bump_bands(lane_id)


def cb_relabel(lane_id: int) -> None:
    """Re-assign ladder sizes to the hand-placed band positions."""
    bands = S.manual_bands.get(lane_id) or []
    spec = marker_specs().get(lane_id)
    if not bands or spec is None:
        return
    ys = sorted(float(y) for y, _ in bands)
    labels = markers.best_size_assignment(ys, spec.ladder_sizes()) if spec.ladder_sizes() else [None] * len(ys)
    S.manual_bands[lane_id] = [(y, s) for y, s in zip(ys, labels)]
    bump_bands(lane_id)


def cb_load_settings() -> None:
    upload = S.get("settings_upload")
    if upload is None:
        return
    try:
        data = json.loads(upload.getvalue().decode("utf-8"))
    except Exception as exc:  # pragma: no cover - UI feedback
        note(f"Could not read the settings file: {exc}")
        return
    for key in ("polarity", "display_invert", "gamma", "angle", "crop", "channel", "frame", "lattice_mode", "manual_pitch", "manual_offset",
                "manual_count", "default_ladder", "band_prominence", "band_min_distance", "reduce", "warp_mode",
                "trim_extremes", "curve_model", "size_min", "size_max", "n_bins", "bin_mode", "bin_width", "size_bins_text",
                "shade_regions", "include_markers"):
        if key in data:
            S[key] = data[key]
    if data.get("lanes"):
        S.lanes_df = pd.DataFrame(data["lanes"])[LANE_COLUMNS[:6]].assign(relative_signal=np.nan, signal_ratio=np.nan)
        S.lanes_sig = None
        S["_keep_lanes"] = True  # ensure_lanes keeps the restored table
    S.marker_ids = [int(i) for i in data.get("marker_lanes", [])]
    S.manual_bands = {}
    for spec in data.get("markers", []):
        ms = MarkerSpec.from_dict(spec)
        ladder = ms.ladder
        S[f"ladder_{ms.lane_id}"] = [] if ladder is None else ([ladder] if isinstance(ladder, str) else list(ladder))
        S[f"custom_{ms.lane_id}"] = ", ".join(str(int(s)) for s in ms.sizes) if ms.sizes else ""
        if ms.manual_bands:
            S.manual_bands[ms.lane_id] = ms.manual_bands
        bump_bands(ms.lane_id)
    S.lanes_version += 1
    note("Settings restored from file.")


# =========================================================================== #
# Sidebar
# =========================================================================== #
def render_sidebar() -> tuple[bytes | None, str, str]:
    with st.sidebar:
        st.title("🧬 GelLuma")
        st.caption(f"Gel image quantification · gelquant {gelquant.__version__}")
        st.radio("Gel image", ["example", "upload", "path"], key="source", on_change=cb_source_changed,
                 format_func={"example": "Bundled example", "upload": "Upload a file", "path": "Local path"}.get)
        if S.source == "upload":
            up = st.file_uploader("TIFF / PNG / JPG", type=["tif", "tiff", "png", "jpg", "jpeg", "bmp"])
            if up is not None:
                blob = up.getvalue()
                old = S.get("upload_blob")
                if old is None or old["name"] != up.name or old["size"] != len(blob):
                    S.upload_blob = {"bytes": blob, "name": up.name, "size": len(blob)}
                    cb_source_changed()
        elif S.source == "path":
            st.text_input("Path to the image file", key="custom_path", on_change=cb_source_changed)
        raw, key, name = image_source()
        if not name:
            st.info("Choose a gel image to start.")
            return raw, key, name
        gel = load_gel(key, raw, name)
        st.caption(f"{name} · {gel.height}×{gel.width} px · {gel.bit_depth}-bit · "
                   f"{100 * gel.saturation_fraction():.2f}% saturated")
        if gel.n_frames > 1:
            st.number_input("Page", 0, gel.n_frames - 1, step=1, key="frame")
        if gel.is_multichannel:
            st.selectbox("Channel", list(range(gel.n_channels)), key="channel", format_func=lambda c: f"channel {c}")

        st.subheader("Display")
        st.toggle(
            "Negative display (dark bands)",
            key="display_invert",
            on_change=cb_display_changed,
            help="Invert contrast for viewing and the exported annotated gel only. "
                 "Lane detection and quantification always run on the raw image.",
        )
        st.slider(
            "Display gamma", 0.3, 2.5, step=0.05, key="gamma", on_change=cb_display_changed,
            help="Adjusts viewing contrast only; does not affect quantification.",
        )

        st.subheader("Geometry")
        st.slider("Rotation (° counter-clockwise)", -5.0, 5.0, step=0.01, key="angle",
                  help="Use **Calibration → Level the gel** to set this from the marker lanes.")
        with st.expander("Crop", expanded=S.crop is not None):
            for k, v in (("crop_top", 0), ("crop_bottom", gel.height), ("crop_left", 0), ("crop_right", gel.width)):
                if k not in S:
                    S[k] = (S.crop or {}).get(k.split("_")[1], v)
            c1, c2 = st.columns(2)
            c1.number_input("top", 0, gel.height - 2, step=1, key="crop_top")
            c2.number_input("bottom", 1, gel.height, step=1, key="crop_bottom")
            c1.number_input("left", 0, gel.width - 2, step=1, key="crop_left")
            c2.number_input("right", 1, gel.width, step=1, key="crop_right")
            b1, b2, b3 = st.columns(3)
            b1.button("Auto", on_click=cb_auto_bounds, args=(key, raw, name), help="Trim the scanner surround")
            b2.button("Apply", on_click=cb_apply_crop)
            b3.button("Clear", on_click=cb_clear_crop)
        with st.expander("Raw image polarity (advanced)", expanded=False):
            st.radio(
                "Raw file bands",
                ["auto", "bright", "dark"],
                key="polarity",
                horizontal=True,
                format_func={"auto": "auto", "bright": "bright", "dark": "dark (stain)"}.get,
                help="Analysis auto-detects polarity from the raw image. Only override this if a "
                     "bright-field / Coomassie stain is misdetected; use Negative display above to invert the view.",
            )

        st.subheader("Settings")
        st.download_button("💾 Save settings (JSON)", report.to_json(settings_payload()).encode("utf-8"),
                           file_name="gelluma_settings.json", mime="application/json", width="stretch")
        st.file_uploader("Restore settings", type=["json"], key="settings_upload")
        st.button("Apply restored settings", on_click=cb_load_settings, width="stretch",
                  disabled=S.get("settings_upload") is None)
        if st.button("Reset everything", width="stretch"):
            S.clear()
            st.rerun()
    return raw, key, name


# =========================================================================== #
# Tabs
# =========================================================================== #
def render_lanes(plane: np.ndarray, rgb: np.ndarray, cal: Calibration) -> None:
    found = current_lanes()
    comb = S.comb or {}
    c = st.columns(4)
    c[0].metric("Lanes", len(found))
    c[1].metric("Lane pitch", f"{comb.get('pitch', 0):.2f} px")
    c[2].metric("Found from", {"wells": "well row", "bands": "band region", "manual": "manual lattice"}.get(comb.get("source"), "–"))
    c[3].metric("Marker lanes", ", ".join(lane.label for lane in found if lane.is_marker) or "none")

    st.plotly_chart(interactive.gel_figure(rgb, found, bands=cal.bands, negative=bool(S.display_invert)),
                    width="stretch", key="gel_lanes", config={"displaylogo": False})
    st.caption("Orange = marker lanes, blue = samples. Red ticks = marker bands with their size. "
               "Zoom with the mouse; hover shows pixel coordinates (useful for adding lanes by hand).")

    b = st.columns([1, 1, 1, 2])
    b[0].button("Suggest markers", on_click=lambda: cb_set_markers(pipeline.guess_marker_lanes(plane, current_lanes(), settings=detection_settings())),
                help="Lanes with many sharp, strong bands")
    b[1].button("Outer lanes are markers", on_click=lambda: cb_set_markers([found[0].lane_id, found[-1].lane_id] if found else []))
    b[2].button("No markers", on_click=lambda: cb_set_markers([]))

    st.markdown("**Lane table** – tick `marker` for ladder lanes, tick `empty` to exclude a lane, edit `x_center`/`width` "
                "to move or resize the measurement window, add rows for missed lanes.")
    table = S.lanes_df.copy()
    table["marker"] = table["lane"].astype(int).isin(S.marker_ids)
    edited = st.data_editor(
        table, key=f"lane_editor_{S.lanes_version}", num_rows="dynamic", hide_index=True, width="stretch",
        column_config={
            "lane": st.column_config.NumberColumn("lane", disabled=True, width="small"),
            "label": st.column_config.TextColumn("label", width="small"),
            "x_center": st.column_config.NumberColumn("x centre (px)", format="%.1f", min_value=0.0),
            "width": st.column_config.NumberColumn("window (px)", min_value=3, max_value=200, step=1),
            "marker": st.column_config.CheckboxColumn("marker"),
            "empty": st.column_config.CheckboxColumn("empty / exclude"),
            "relative_signal": st.column_config.ProgressColumn("signal vs strongest", min_value=0.0, max_value=1.0, format="%.2f"),
            "signal_ratio": st.column_config.NumberColumn("lane / gap", format="%.2f",
                                                          help="≈1: no more DNA than the gel between lanes"),
        },
    )
    if _table_changed(table, edited, ["label", "x_center", "width", "marker", "empty"]):
        edited = edited.reset_index(drop=True)
        missing = edited["lane"].isna()
        if missing.any():
            start = int(np.nanmax(edited["lane"].to_numpy(dtype=float))) if (~missing).any() else 0
            edited.loc[missing, "lane"] = np.arange(start + 1, start + 1 + int(missing.sum()))
        edited["lane"] = edited["lane"].astype(int)
        edited["marker"] = edited["marker"].fillna(False).astype(bool)
        edited["empty"] = edited["empty"].fillna(False).astype(bool)
        new_markers = edited.loc[edited["marker"], "lane"].astype(int).tolist()
        S.lanes_df = edited.sort_values("x_center").reset_index(drop=True)
        cb_set_markers(new_markers)
        st.rerun()

    with st.expander("Lane lattice (override automatic detection)"):
        st.radio("Lattice", ["auto", "manual"], key="lattice_mode", horizontal=True,
                 format_func={"auto": "automatic (well row / bands)", "manual": "manual pitch & offset"}.get)
        if S.lattice_mode == "manual":
            m = st.columns(3)
            m[0].number_input("pitch (px)", 4.0, 500.0, step=0.1, key="manual_pitch")
            m[1].number_input("first lane x (px)", 0.0, float(plane.shape[1]), step=0.5, key="manual_offset")
            m[2].number_input("number of lanes", 1, 200, step=1, key="manual_count")
        st.button("Re-detect lanes", on_click=cb_redetect)


def _table_changed(before: pd.DataFrame, after: pd.DataFrame, cols: list[str]) -> bool:
    if len(before) != len(after):
        return True
    a = before[cols].reset_index(drop=True)
    b = after[cols].reset_index(drop=True)
    for col in cols:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(x):
            if not np.allclose(x.to_numpy(float), y.to_numpy(float), equal_nan=True, atol=1e-6):
                return True
        elif not (x.astype(str).values == y.astype(str).values).all():
            return True
    return False


def render_markers(plane: np.ndarray, found: list[Lane], cal: Calibration) -> None:
    marker_lanes = [lane for lane in found if lane.is_marker]
    if not marker_lanes:
        st.info("No marker lanes yet – tick `marker` in the lane table (tab **Lanes**) or press *Suggest markers*.")
        return
    c = st.columns([2.2, 1, 1, 1.2])
    c[0].selectbox("Default ladder for new marker lanes", PRESET_KEYS, key="default_ladder",
                   format_func=lambda k: LADDER_BY_KEY[k].name)
    c[1].slider("Band prominence", 0.01, 0.6, step=0.01, key="band_prominence",
                help="Fraction of the strongest band a peak must reach to count as a band")
    c[2].slider("Min. band spacing (px)", 2, 30, step=1, key="band_min_distance")
    c[3].button("Auto-label all markers", width="stretch",
                on_click=lambda: auto_label_markers(plane, current_lanes(), list(S.marker_ids), S.comb["pitch"]),
                help="Default ladder everywhere; lanes with a different band count are identified against the others")
    for message in S.auto_labels.values():
        st.info(message)

    specs = marker_specs()
    for lane in sorted(marker_lanes, key=lambda ln: ln.x_center):
        bands = cal.bands.get(lane.lane_id, [])
        spec = specs[lane.lane_id]
        n_lab = sum(1 for b in bands if b.size)
        with st.container(border=True):
            h = st.columns([1.2, 2.6, 2.2])
            h[0].markdown(f"#### {lane.label}\nx = {lane.x_center:.0f} px · {len(bands)} bands · {n_lab} labelled"
                          + (" · ✋ hand-edited" if spec.manual_bands else ""))
            h[1].multiselect("Ladder (several = mixed ladder)", PRESET_KEYS, key=f"ladder_{lane.lane_id}",
                             format_func=lambda k: LADDER_BY_KEY[k].name, on_change=cb_reset_bands, args=(lane.lane_id,))
            h[2].text_input("…or custom sizes, largest first", key=f"custom_{lane.lane_id}", placeholder="e.g. 3000, 1500, 1000, 500",
                            on_change=cb_reset_bands, args=(lane.lane_id,))
            sizes = spec.ladder_sizes()
            if sizes:
                st.caption("Sizes: " + ", ".join(str(int(s)) for s in sizes) + f"  ({len(sizes)} bands)")

            ranked = pipeline.identify_ladder(
                bands, curve=_curve_without(cal, lane.lane_id, plane, found), warp=cal.warp, x=lane.x_center
            ) if len(bands) >= 3 else []
            if ranked:
                with st.expander("Which ladder is this? (ranked by fit)", expanded=False):
                    st.caption(ranked[0].metric + " – lower is better")
                    by_cal = ranked[0].metric.startswith("rms")
                    for m in ranked[:5]:
                        r = st.columns([3.4, 1.6, 1.6, 0.8])
                        r[0].markdown(f"{m.name}")
                        r[1].markdown(f"score `{m.score:.3f}`" + (f" · {m.size_error_pct:.1f}% size error" if by_cal else ""))
                        r[2].markdown(f"{m.n_labelled} labelled · {m.n_unexplained} unexplained · {m.n_unused} unused")
                        r[3].button("Use", key=f"use_{lane.lane_id}_{m.key}", on_click=cb_use_ladder, args=(lane.lane_id, m.key))

            prof = cal.profiles.get(lane.lane_id)
            left, right = st.columns([1.5, 1])
            ver = S.band_version.get(lane.lane_id, 0)
            if prof is not None:
                with left:
                    event = st.plotly_chart(
                        interactive.marker_profile_figure(prof.y, prof.signal, bands, label=lane.label),
                        on_select="rerun", selection_mode="points", key=f"prof_{lane.lane_id}_{ver}",
                        width="stretch", config={"displaylogo": False},
                    )
                    points = (event or {}).get("selection", {}).get("points", []) if event else []
                    if points:
                        y_click = float(points[0]["x"])
                        y_new = pipeline.snap_to_peak(prof, y_click)
                        current = S.manual_bands.get(lane.lane_id) or [(b.y, b.size) for b in bands]
                        if all(abs(y_new - y) > 1.5 for y, _ in current):
                            S.manual_bands[lane.lane_id] = sorted(current + [(y_new, None)], key=lambda t: t[0])
                        bump_bands(lane.lane_id)
                        st.rerun()
            with right:
                frame = pd.DataFrame({"y": [round(b.y, 1) for b in bands],
                                      "size_bp": [None if b.size is None else float(b.size) for b in bands]})
                edited = st.data_editor(
                    frame, key=f"bands_{lane.lane_id}_{ver}", num_rows="dynamic", hide_index=True, width="stretch",
                    column_config={"y": st.column_config.NumberColumn("y (px)", format="%.1f"),
                                   "size_bp": st.column_config.NumberColumn("size (bp)", min_value=1.0, format="%.0f")},
                )
                if _table_changed(frame, edited, ["y", "size_bp"]):
                    rows = edited.dropna(subset=["y"])
                    S.manual_bands[lane.lane_id] = sorted(
                        ((float(r.y), None if pd.isna(r.size_bp) else float(r.size_bp)) for r in rows.itertuples()),
                        key=lambda t: t[0])
                    bump_bands(lane.lane_id)
                    st.rerun()
                b1, b2 = st.columns(2)
                b1.button("Label from ladder", key=f"relabel_{lane.lane_id}", on_click=cb_relabel, args=(lane.lane_id,),
                          disabled=not spec.manual_bands, help="Assign the ladder sizes to the current band positions")
                b2.button("Automatic bands", key=f"auto_{lane.lane_id}", on_click=cb_reset_bands, args=(lane.lane_id,),
                          disabled=not spec.manual_bands, help="Discard hand edits")
            st.caption("Click the profile to add a band (snaps to the local peak) · edit sizes or delete rows in the table.")


@st.cache_data(show_spinner=False, max_entries=32)
def _loo_curve_cached(key: tuple, plane: np.ndarray, lanes_records: tuple, specs_json: str, pitch: float,
                      ds_json: str) -> Any:
    found = lanes_mod.frame_to_lanes(pd.DataFrame(list(lanes_records), columns=LANE_COLUMNS))
    specs = {int(k): MarkerSpec.from_dict(v) for k, v in json.loads(specs_json).items()}
    ds = DetectionSettings(**json.loads(ds_json))
    cal = pipeline.calibrate(plane, found, specs, pitch=pitch, settings=ds)
    return cal.curve


def _curve_without(cal: Calibration, lane_id: int, plane: np.ndarray, found: list[Lane]):
    """Calibration from the *other* marker lanes (to judge this lane's ladder)."""
    others = {k: v for k, v in marker_specs().items() if k != lane_id}
    if not others:
        return None
    ds = detection_settings()
    ds_json = json.dumps({"reduce": ds.reduce, "band_prominence": ds.band_prominence,
                          "band_min_distance": ds.band_min_distance, "y_range": ds.y_range})
    records = tuple(tuple(r) for r in lanes_mod.lanes_to_frame(found)[LANE_COLUMNS].itertuples(index=False))
    specs_json = json.dumps({k: v.to_dict() for k, v in others.items()}, sort_keys=True)
    return _loo_curve_cached((S.lanes_sig, lane_id), plane, records, specs_json, float(S.comb["pitch"]), ds_json)


def render_calibration(plane: np.ndarray, found: list[Lane], cal: Calibration) -> None:
    marker_lanes = [lane for lane in found if lane.is_marker]
    if not marker_lanes:
        st.info("Flag marker lanes first.")
        return
    c = st.columns([1.2, 1.3, 1.2, 1])
    options = ["auto"] + [lane.lane_id for lane in marker_lanes]
    if S.ref_lane not in options:
        S.ref_lane = "auto"
    c[0].selectbox("Reference marker lane", options, key="ref_lane",
                   format_func=lambda v: "automatic (most labelled bands)" if v == "auto" else f"L{v}")
    c[1].radio("Correction between marker lanes", ["affine", "shift", "off"], key="warp_mode", horizontal=True,
               format_func={"affine": "shift + scale", "shift": "shift", "off": "off"}.get)
    c[2].selectbox("Standard curve model", list(calibration.MODELS), key="curve_model",
                   format_func={"smooth": "smoothing spline (recommended)", "pchip": "point-to-point (PCHIP)",
                                "poly3": "cubic polynomial", "loglinear": "log-linear"}.get,
                   help="Distributions are divided by the curve's slope, so a smooth curve avoids artificial "
                        "peaks; point-to-point passes exactly through every band.")
    c[3].checkbox("Ignore outermost ladder bands", key="trim_extremes",
                  help="Drop the largest and smallest size from the standard curve")

    st.markdown("##### Horizontal correction")
    t1, t2 = st.columns([1.3, 1])
    with t1:
        if cal.tilt:
            tilt = cal.tilt
            m = st.columns(3)
            m[0].metric("Tilt from markers", f"{tilt['angle_deg']:+.3f}°", help="Correction (counter-clockwise rotation) that "
                        "puts equal-size bands of all marker lanes on one horizontal line")
            m[1].metric("Residual", f"{tilt['rmse_px']:.2f} px", help="RMS deviation of matched bands from horizontal lines")
            m[2].metric("Matched bands", f"{tilt['n_points']} in {tilt['n_groups']} sizes")
            if abs(tilt["angle_deg"]) >= 0.02:
                st.button(f"Level the gel: rotate by {tilt['angle_deg']:+.3f}°", type="primary",
                          on_click=cb_level_by, args=(tilt["angle_deg"],))
            else:
                st.success("Gel is level (marker bands are horizontal).")
        elif len(marker_lanes) == 1:
            st.info("One marker lane: the rotation cannot be measured from markers. "
                    "The well-row estimate (right) can level the gel instead.")
        else:
            st.warning("Marker lanes share no labelled sizes – label the bands to measure the tilt.")
    with t2:
        well_angle = _well_tilt(plane, found)
        if well_angle is not None:
            st.metric("Tilt from well row", f"{well_angle:+.3f}°", help="Independent estimate from the vertical position of every well")
            if not cal.tilt and abs(well_angle) >= 0.02:
                st.button(f"Level using the wells ({well_angle:+.3f}°)", on_click=cb_level_by, args=(well_angle,))
    if cal.warp is not None and not cal.warp.identity:
        def nearest_label(x: float) -> str:
            return min(marker_lanes, key=lambda ln: abs(ln.x_center - x)).label

        rows = [{"lane": nearest_label(x), "x": round(x, 1), "shift a (px)": round(a, 2), "scale b": round(b, 4),
                 "bands": n} for (x, a, b, n) in cal.warp.lanes]
        st.caption("Residual per-lane correction y_ref = a + b·y (e.g. 'smile'), interpolated linearly between marker lanes:")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="content")

    st.markdown("##### Size calibration")
    if cal.curve is None:
        st.warning("No standard curve yet – check that the marker bands carry size labels (tab **Markers**).")
    else:
        m = st.columns(4)
        m[0].metric("Calibrated range", f"{cal.curve.size.min():.0f}–{cal.curve.size.max():.0f} bp")
        m[1].metric("Bands used", f"{cal.curve.n_points} from {cal.curve.n_lanes} lane(s)")
        m[2].metric("R² (log size)", f"{cal.curve.r2:.5f}")
        m[3].metric("Size error (RMS)", f"{100 * (10 ** cal.curve.rmse_log10 - 1):.2f} %")
        l, r = st.columns([1.2, 1])
        l.plotly_chart(interactive.calibration_figure(cal.curve), width="stretch", config={"displaylogo": False})
        table = cal.bands_frame(found)
        if not table.empty:
            table["error_%"] = (100 * (table["size_fit_bp"] / table["size_bp"] - 1)).round(2)
            r.dataframe(table.drop(columns=["lane_id"]), hide_index=True, width="stretch", height=380)
    for w in cal.warnings:
        st.warning(w)


@st.cache_data(show_spinner=False, max_entries=8)
def _well_tilt_cached(sig: Any, plane: np.ndarray, xs: tuple[float, ...], well_rows: tuple[int, int], pitch: float) -> float | None:
    offsets = lanes_mod.well_offsets(plane, np.array(xs), well_rows, pitch)
    slope, rmse, n = preprocess.pooled_slope([(np.array(xs), offsets)])
    if not np.isfinite(slope) or n < 4:
        return None
    return preprocess.correction_angle_from_slope(slope)


def _well_tilt(plane: np.ndarray, found: list[Lane]) -> float | None:
    comb = S.comb or {}
    if not comb.get("well_rows") or len(found) < 4:
        return None
    return _well_tilt_cached(S.lanes_sig, plane, tuple(lane.x_center for lane in found), tuple(comb["well_rows"]),
                             float(comb["pitch"]))


def analysis_window(cal: Calibration) -> tuple[float, float]:
    lo, hi = cal.curve.size_range
    if S.size_min is None or S.size_max is None:
        S.size_min, S.size_max = float(lo), float(hi)
    return float(S.size_min), float(S.size_max)


def render_distribution(plane: np.ndarray, found: list[Lane], cal: Calibration, all_dists: list, warnings: list[str]) -> None:
    if cal.curve is None:
        st.info("A size calibration is needed first (tabs **Markers** → **Calibration**).")
        return
    lo, hi = cal.curve.size_range
    pitch = float(S.comb["pitch"]) if S.comb else 40.0
    c = st.columns([0.85, 0.85, 0.62, 0.9, 1.75])
    c[0].number_input("From (bp)", 1.0, 100000.0, step=10.0, key="size_min")
    c[1].number_input("To (bp)", 2.0, 100000.0, step=50.0, key="size_max")
    c[2].button("Auto from samples", on_click=cb_auto_window, args=(plane, found, cal, pitch), width="stretch",
                help="Set From/To from the sample lanes' pooled D10–D90 (computed over the full calibrated range), "
                     "with a 15% margin.")
    c[3].selectbox("Weighting", ["mass", "molar"], key="dist_weight",
                   help="mass: relative DNA mass from stain signal; molar: relative molecule number (mass / length). Absolute concentrations require an external standard.")
    c[4].text_input(
        "Region ranges (bp)",
        key="size_bins_text",
        placeholder="e.g. 100-150; 150-1000bp",
        help="Semicolon or comma separated ranges (bp or kb), e.g. 100-150; 150-1000bp. "
             "Calculates average size, mass %, and mole ratio for each region.",
    )
    c2 = st.columns([1.0, 1.0, 1.3, 0.9, 1.1])
    c2[0].checkbox("Normalise curves to peak", key="dist_normalise")
    c2[1].checkbox("Shade regions on plot", key="shade_regions")
    c2[2].checkbox(
        "Include markers in summary & export",
        key="include_markers",
        help="Include marker lanes in the Lane summary table and exported files. "
             "Marker lanes can always be plotted with the buttons below.",
    )
    c2[3].selectbox("Histogram bins", ["log", "linear"], key="bin_mode")
    if S.bin_mode == "linear":
        c2[4].number_input("bin width (bp)", 1.0, 1000.0, step=5.0, key="bin_width")
    else:
        c2[4].slider("number of bins", 10, 200, step=5, key="n_bins")
    st.caption(f"Calibrated range {lo:.0f}–{hi:.0f} bp. From/To set the analysis and plot window; "
               "**Auto from samples** derives it from the sample lanes' sizes. Mass and molar results are relative; "
               "absolute concentrations require an external standard.")
    for w in warnings:
        st.warning(w)
    if not all_dists:
        st.info("No lanes to analyse.")
        return

    by_id = {d.lane_id: d for d in all_dists}
    all_ids = [d.lane_id for d in all_dists]
    sample_ids = [d.lane_id for d in all_dists if not d.is_marker]
    marker_ids = [d.lane_id for d in all_dists if d.is_marker]
    strong_ids = [d.lane_id for d in all_dists if not d.is_marker and not d.quality] or sample_ids

    sig = (tuple(all_ids), tuple(marker_ids))
    if S.dist_shown is None:
        # Never initialised (or reset): start from the strong sample lanes.
        S.dist_shown = list(strong_ids)
        S.dist_shown_sig = sig
    elif S.dist_shown_sig != sig:
        # Lanes changed: keep the user's selection where possible. An empty
        # list is a deliberate "Clear lanes" and must stay empty.
        S.dist_shown = [lid for lid in S.dist_shown if lid in by_id]
        S.dist_shown_sig = sig
    else:
        S.dist_shown = [lid for lid in S.dist_shown if lid in by_id]

    b = st.columns([1.3, 1.2, 1.1, 1.2, 0.6])
    b[0].button("Display all sample lanes", on_click=cb_set_dist_shown, args=(sample_ids,),
                disabled=not sample_ids, width="stretch")
    b[1].button("Display marker lanes", on_click=cb_set_dist_shown, args=(marker_ids,),
                disabled=not marker_ids, width="stretch")
    b[2].button("Strong sample lanes", on_click=cb_set_dist_shown, args=(strong_ids,),
                disabled=not strong_ids, width="stretch")
    b[3].button("Samples + markers", on_click=cb_set_dist_shown, args=(all_ids,), width="stretch")
    b[4].button("Clear lanes", on_click=cb_set_dist_shown, args=([],), width="stretch")

    shown_ids = st.multiselect(
        "Lanes in the plots",
        all_ids,
        key="dist_shown",
        format_func=lambda lid: f"{by_id[lid].label} (marker)" if by_id[lid].is_marker else by_id[lid].label,
    )
    sel = [by_id[lid] for lid in shown_ids if lid in by_id]
    regions = distribution.parse_size_bins(S.size_bins_text or "")
    plot_regions = regions if S.shade_regions else ()
    molar = S.dist_weight == "molar"
    if not sel:
        st.info("Select one or more lanes above (or click a display button) to plot distributions.")
    else:
        t1, t2, t3 = st.tabs(["Distribution", "Cumulative", "Virtual gel & ridgeline"])
        t1.plotly_chart(
            interactive.distribution_figure(sel, molar=molar, normalise=bool(S.dist_normalise), regions=plot_regions),
            width="stretch", config={"displaylogo": False},
        )
        t2.plotly_chart(
            interactive.distribution_figure(sel, molar=molar, cumulative=True, regions=plot_regions),
            width="stretch", config={"displaylogo": False},
        )
        with t3:
            if st.toggle("Render static figures", value=False, key="render_static"):
                a, b_col = st.columns(2)
                a.image(plotting.figure_heatmap(sel, size_min=S.size_min, size_max=S.size_max), width="stretch")
                b_col.image(plotting.figure_ridgeline(sel), width="stretch")

    summary_dists = [d for d in all_dists if S.include_markers or not d.is_marker]

    st.markdown("##### Region analysis")
    if not regions:
        if (S.size_bins_text or "").strip():
            st.warning("Could not parse region ranges – use e.g. `100-150; 150-1000bp`.")
        else:
            st.info("Enter one or more size ranges above (e.g. `100-150; 150-1000bp`) to compute region average size and mole ratio.")
    else:
        win_lo, win_hi = float(S.size_min), float(S.size_max)
        clipped = [f"{int(round(r_lo))}–{int(round(r_hi))} bp" for _, r_lo, r_hi in regions if r_lo < win_lo or r_hi > win_hi]
        if clipped:
            st.caption(f"Note: region(s) {', '.join(clipped)} extend outside the analysis window ({win_lo:.0f}–{win_hi:.0f} bp) "
                       "and only include signal inside the window.")
        rc1, rc2 = st.columns([2.2, 1])
        rc1.checkbox("Show only plotted lanes in region table", key="region_only_plotted")
        region_targets = sel if (S.region_only_plotted and sel) else summary_dists
        region_df = distribution.analyse_regions(region_targets, regions)
        rc2.download_button(
            "Download region_analysis.csv",
            report.csv_bytes(region_df),
            file_name="region_analysis.csv",
            mime="text/csv",
            width="stretch",
            disabled=region_df.empty,
        )
        display_cols = ["lane", "label", "region", "mean_bp", "molar_mean_bp", "median_bp", "mode_bp",
                        "molar_pct", "region_molar_pct", "mass_pct", "signal"]
        st.dataframe(
            region_df[display_cols],
            hide_index=True,
            width="stretch",
            column_config={
                "mean_bp": st.column_config.NumberColumn("Avg size (bp)", format="%.1f",
                                                         help="Mass-weighted average fragment size in the region"),
                "molar_mean_bp": st.column_config.NumberColumn("Molar avg (bp)", format="%.1f",
                                                               help="Number-weighted average size (mass / moles; used for nM conversion)"),
                "median_bp": st.column_config.NumberColumn("Median (bp)", format="%.1f"),
                "mode_bp": st.column_config.NumberColumn("Peak (bp)", format="%.1f"),
                "molar_pct": st.column_config.NumberColumn("Mole % (lane)", format="%.2f%%",
                                                           help="Percentage of all molecules in the lane falling inside this region"),
                "region_molar_pct": st.column_config.NumberColumn("Mole ratio % (regions)", format="%.2f%%",
                                                                  help="Molar share among the defined regions (sums to 100% for non-overlapping regions)"),
                "mass_pct": st.column_config.NumberColumn("Mass % (lane)", format="%.2f%%",
                                                          help="Percentage of lane DNA mass inside this region"),
                "signal": st.column_config.NumberColumn("Signal", format="%.1f"),
            },
        )
        st.caption(
            "**Avg size** = mass-weighted mean bp; **Molar avg** = molecule-weighted mean bp (harmonic mean); "
            "**Mole % (lane)** = region molecules / total lane molecules; "
            "**Mole ratio % (regions)** = region molecules / sum across defined regions."
        )

    st.markdown("##### Lane summary")
    summary = summary_table(summary_dists)
    st.dataframe(summary, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(c, format="%.0f") for c in summary.columns if c.endswith("_bp")})
    st.caption("Sizes in bp, mass-weighted unless prefixed `molar_`; D10/D90 = 10th/90th percentile; "
               "`pct_a_b` = % of lane mass between a and b bp; `signal` = integrated intensity in the window.")


def summary_table(dists: list) -> pd.DataFrame:
    frame = distribution.distributions_to_frame(dists)
    if frame.empty:
        return frame
    quality = {d.lane_id: "; ".join(d.quality) for d in dists}
    frame = frame.rename(columns={"total_signal": "signal"})
    keep = ["lane", "label", "mode_bp", "median_bp", "mean_bp", "d10_bp", "d90_bp", "molar_mean_bp", "molar_median_bp"]
    keep += [c for c in frame.columns if c.startswith("pct_")] + ["signal", "saturated_pct"]
    frame = frame[[c for c in keep if c in frame.columns]].copy()
    frame["quality"] = frame["lane"].map(quality)
    return frame


def render_export(gel: io_image.GelImage, rgb: np.ndarray, found: list[Lane], cal: Calibration, dists: list) -> None:
    if not dists:
        st.info("Nothing to export yet – the analysis needs a calibration and sample lanes.")
        return
    if st.button("Prepare export files", type="primary"):
        with st.spinner("Rendering figures…"):
            palette = overlay.PALETTE_NEGATIVE if S.display_invert else overlay.PALETTE
            img = overlay.with_lanes(rgb, found, show_labels=True, label_every=1, palette=palette)
            for lane in found:
                if lane.lane_id in cal.bands:
                    img = overlay.with_marker_bands(img, lane_x=lane.x_center, half_width=lane.half_width,
                                                    bands=cal.bands[lane.lane_id], colour=palette.band)
            buffer = io.BytesIO()
            from PIL import Image

            Image.fromarray(img).save(buffer, format="PNG")
            figures = {
                "distribution": plotting.figure_profile_overlay(dists),
                "ridgeline": plotting.figure_ridgeline(dists),
                "cumulative": plotting.figure_cumulative(dists),
                "virtual_gel": plotting.figure_heatmap(dists, size_min=S.size_min, size_max=S.size_max),
                "size_summary": plotting.figure_size_summary(dists),
                "standard_curve": plotting.figure_calibration(cal.curve),
            }
            summary = summary_table(dists)
            regions = distribution.parse_size_bins(S.size_bins_text or "")
            region_df = distribution.analyse_regions(dists, regions)
            config = settings_payload()
            bands = cal.bands_frame(found)
            S.export = {
                "summary": report.csv_bytes(summary),
                "regions": report.csv_bytes(region_df) if not region_df.empty else b"",
                "zip": report.build_zip(
                    summary=summary, marker_bands=bands, curve=cal.curve,
                    long_table=distribution.profile_long_frame(dists), bins=distribution.bin_frame(dists),
                    regions=region_df,
                    image_png=buffer.getvalue(), extra_figures=figures, config=config, readme=readme(gel, cal),
                ),
                "html": report.findings_report_html(
                    title=f"Gel quantification – {gel.name}", summary=summary, regions=region_df, curve=cal.curve,
                    warp_summary={**(cal.warp.summary() if cal.warp else {}),
                                  **({f"tilt_{k}": v for k, v in cal.tilt.items()} if cal.tilt else {}),
                                  "rotation_applied_deg": float(S.angle)},
                    image_png=buffer.getvalue(), figures=figures, config=config, notes=cal.warnings + S.notes,
                ).encode("utf-8"),
                "png": buffer.getvalue(),
            }
    if S.export:
        has_regions = bool(S.export.get("regions"))
        c = st.columns(5 if has_regions else 4)
        c[0].download_button("📦 All results (.zip)", S.export["zip"], "gelluma_results.zip", "application/zip", width="stretch")
        c[1].download_button("📄 HTML report", S.export["html"], "gelluma_report.html", "text/html", width="stretch")
        c[2].download_button("lane_summary.csv", S.export["summary"], "lane_summary.csv", "text/csv", width="stretch")
        if has_regions:
            c[3].download_button("region_analysis.csv", S.export["regions"], "region_analysis.csv", "text/csv", width="stretch")
            c[4].download_button("annotated_gel.png", S.export["png"], "annotated_gel.png", "image/png", width="stretch")
        else:
            c[3].download_button("annotated_gel.png", S.export["png"], "annotated_gel.png", "image/png", width="stretch")
        st.image(S.export["png"], caption="Annotated gel", width="stretch")
        st.caption("The ZIP contains lane_summary.csv, region_analysis.csv, size_distribution_long.csv, size_bins.csv, "
                   "marker_bands.csv, standard_curve.csv, all figures and settings.json (re-loadable from the sidebar).")


def settings_payload() -> dict[str, Any]:
    keys = ["source", "polarity", "display_invert", "gamma", "angle", "crop", "channel", "frame", "lattice_mode",
            "manual_pitch", "manual_offset", "manual_count", "default_ladder", "band_prominence", "band_min_distance",
            "reduce", "warp_mode", "trim_extremes", "curve_model", "size_min", "size_max", "n_bins", "bin_mode",
            "bin_width", "size_bins_text", "shade_regions", "include_markers"]
    payload: dict[str, Any] = {k: S.get(k) for k in keys}
    payload["image"] = image_source()[2]
    payload["lanes"] = S.lanes_df[LANE_COLUMNS[:6]].to_dict(orient="records") if S.get("lanes_df") is not None else []
    payload["marker_lanes"] = list(S.get("marker_ids", []))
    payload["markers"] = [spec.to_dict() for spec in marker_specs().values()] if "marker_ids" in S else []
    payload["gelquant_version"] = gelquant.__version__
    return payload


def readme(gel: io_image.GelImage, cal: Calibration) -> str:
    lines = [
        "Gel image quantification – fragment length distribution", f"gelquant {gelquant.__version__}", "",
        f"image: {gel.name} ({gel.height} x {gel.width}, {gel.bit_depth}-bit)",
        f"rotation applied: {S.angle:+.3f} deg; crop: {S.crop}",
        f"marker lanes: {', '.join(f'L{i}: {s.ladder_name()}' for i, s in marker_specs().items())}",
    ]
    if cal.curve is not None:
        lines.append(f"calibration: {cal.curve.size.min():.0f}-{cal.curve.size.max():.0f} bp, R2 {cal.curve.r2:.5f}, "
                     f"RMS size error {100 * (10 ** cal.curve.rmse_log10 - 1):.2f}%")
    if cal.tilt:
        lines.append(f"residual tilt from markers: {cal.tilt['angle_deg']:+.3f} deg")
    lines += [
        f"analysis window: {S.size_min:.0f}-{S.size_max:.0f} bp", "",
        "Method: lanes are found from the well row (lattice fit); marker bands on a rolling-background profile;",
        "marker lanes are aligned to a reference marker by matching equal-size bands (per-lane y_ref = a + b*y,",
        "interpolated in x); the standard curve is a monotone smoothing spline of log10(size) vs corrected migration;",
        "sample lanes use a lateral (inter-lane) background so smears are preserved. Distributions are reported",
        "per log10(bp) (electropherogram style); statistics are mass-weighted (stain ~ relative DNA mass) and",
        "molar-weighted (mass / length). Absolute concentrations require an external standard.",
    ]
    return "\n".join(lines) + "\n"


# =========================================================================== #
# Main
# =========================================================================== #
def main() -> None:
    init_state()
    raw, key, name = render_sidebar()
    if not name:
        st.title("GelLuma")
        st.caption("From agarose gel images to calibrated DNA fragment-length distributions.")
        st.write("Load a gel image in the sidebar.")
        return
    gel = load_gel(key, raw, name)
    prep = prepare(key, raw, name, int(S.channel), int(S.frame), invert_flag(), crop_tuple(), float(S.angle))
    plane = prep["raw"]
    try:
        ensure_lanes(key, raw, name, plane)
    except ValueError as exc:
        st.error(f"Lane detection failed: {exc}. Try a manual lattice (tab Lanes) or a crop.")
        S.lanes_df = pd.DataFrame(columns=LANE_COLUMNS)
        S.comb = {"pitch": float(S.manual_pitch), "offset": 0.0, "n": 0, "source": "manual", "well_rows": None,
                  "y_range": None}
    found = current_lanes()
    pitch = float(S.comb["pitch"]) if S.comb else 40.0
    rgb = gel_rgb(plane, float(S.gamma), bool(S.display_invert))

    specs = marker_specs()
    ref = None if S.ref_lane == "auto" else int(S.ref_lane)
    cal = pipeline.calibrate(plane, found, specs, pitch=pitch, settings=detection_settings(), reference_lane=ref,
                             warp_mode=S.warp_mode, trim_extremes=bool(S.trim_extremes),
                             curve_model=S.curve_model) if specs else Calibration()
    all_dists, dist_warnings = [], []
    if cal.curve is not None:
        lo, hi = analysis_window(cal)
        if hi > lo:
            all_dists, dist_warnings = pipeline.analyse(
                plane, found, cal, pitch=pitch, size_range=(lo, hi), settings=detection_settings(),
                n_bins=int(S.n_bins), bin_mode=S.bin_mode, bin_width=float(S.bin_width),
                size_bins=distribution.parse_size_bins(S.size_bins_text or ""), include_markers=True,
                saturation_level=prep["saturation"],
            )
        else:
            dist_warnings = ["The upper size limit must be larger than the lower one."]
    export_dists = [d for d in all_dists if S.include_markers or not d.is_marker]

    st.title("GelLuma")
    st.caption("From agarose gel images to calibrated DNA fragment-length distributions.")
    status = [f"**{len(found)} lanes**", f"markers: {', '.join(f'L{i}' for i in S.marker_ids) or '–'}"]
    if cal.curve is not None:
        status.append(f"calibration {cal.curve.size.min():.0f}–{cal.curve.size.max():.0f} bp (R² {cal.curve.r2:.4f})")
    if cal.tilt:
        status.append(f"residual tilt {cal.tilt['angle_deg']:+.2f}°")
    status.append(f"rotation applied {float(S.angle):+.2f}°")
    st.caption(" · ".join(status))
    if S.notes:
        with st.expander(f"Notes ({len(S.notes)})"):
            for message in S.notes:
                st.write("• " + message)
            if st.button("Clear notes"):
                S.notes = []
                st.rerun()

    tabs = st.tabs(["1 · Lanes", "2 · Markers", "3 · Calibration", "4 · Distribution", "5 · Export"])
    with tabs[0]:
        render_lanes(plane, rgb, cal)
    with tabs[1]:
        render_markers(plane, found, cal)
    with tabs[2]:
        render_calibration(plane, found, cal)
    with tabs[3]:
        render_distribution(plane, found, cal, all_dists, dist_warnings)
    with tabs[4]:
        render_export(gel, rgb, found, cal, export_dists)


main()
