"""Exports: tidy CSV tables, a JSON provenance record and a findings report.

The report embeds the annotated image and plots so a single file can be handed
to a colleague (``report.html``), while the CSVs stay machine-readable.
"""

from __future__ import annotations

import base64
import datetime as _dt
import html
import io
import json
import zipfile
from dataclasses import asdict, is_dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .calibration import StandardCurve
from .distribution import LaneDistribution, bin_frame, distributions_to_frame, profile_long_frame
from .markers import DetectedBand

__all__ = [
    "json_default",
    "to_json",
    "csv_bytes",
    "summary_frame",
    "marker_frame",
    "build_zip",
    "findings_report_html",
]


def _json_safe(value: Any) -> Any:
    """Recursively convert values to strict JSON, mapping non-finite floats to null."""
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    if isinstance(value, pd.DataFrame):
        return _json_safe(value.to_dict(orient="records"))
    if isinstance(value, pd.Series):
        return _json_safe(value.to_dict())
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    return str(value)


def json_default(value: Any) -> Any:
    """JSON encoder for numpy scalars, arrays and dataclasses."""
    return _json_safe(value)


def to_json(payload: dict[str, Any], *, indent: int = 2) -> str:
    return json.dumps(_json_safe(payload), default=json_default, indent=indent, ensure_ascii=False, allow_nan=False)


def csv_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8-sig")


def summary_frame(dists: Iterable[LaneDistribution]) -> pd.DataFrame:
    return distributions_to_frame(list(dists))


def marker_frame(bands_by_lane: dict[str, list[DetectedBand]]) -> pd.DataFrame:
    frames = []
    for label, bands in bands_by_lane.items():
        for band in bands:
            row = band.as_row()
            row["lane"] = label
            frames.append(row)
    if not frames:
        return pd.DataFrame(
            columns=["lane", "band", "y", "size_bp", "height", "prominence", "width_px"]
        )
    frame = pd.DataFrame(frames)
    columns = ["lane", "band", "y", "size_bp", "height", "prominence", "width_px"]
    return frame[[c for c in columns if c in frame.columns]]


def build_zip(
    *,
    summary: pd.DataFrame,
    marker_bands: pd.DataFrame | None = None,
    curve: StandardCurve | None = None,
    long_table: pd.DataFrame | None = None,
    bins: pd.DataFrame | None = None,
    regions: pd.DataFrame | None = None,
    image_png: bytes | None = None,
    extra_figures: dict[str, bytes] | None = None,
    config: dict[str, Any] | None = None,
    readme: str = "",
) -> bytes:
    """Bundle every result into a single zip archive."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("lane_summary.csv", csv_bytes(summary))
        if regions is not None and not regions.empty:
            zf.writestr("region_analysis.csv", csv_bytes(regions))
        if marker_bands is not None and not marker_bands.empty:
            zf.writestr("marker_bands.csv", csv_bytes(marker_bands))
        if curve is not None:
            zf.writestr("standard_curve.csv", csv_bytes(curve.to_frame()))
        if long_table is not None and not long_table.empty:
            zf.writestr("size_distribution_long.csv", csv_bytes(long_table))
        if bins is not None and not bins.empty:
            zf.writestr("size_bins.csv", csv_bytes(bins))
        if image_png:
            zf.writestr("annotated_gel.png", image_png)
        for name, data in (extra_figures or {}).items():
            if data:
                zf.writestr(f"figure_{name}.png", data)
        if config is not None:
            zf.writestr("settings.json", to_json(config).encode("utf-8"))
        if readme:
            zf.writestr("README.txt", readme.encode("utf-8"))
    return buffer.getvalue()


def _img_tag(data: bytes, alt: str) -> str:
    if not data:
        return ""
    encoded = base64.b64encode(data).decode("ascii")
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{encoded}" />'


def findings_report_html(
    *,
    title: str,
    summary: pd.DataFrame,
    regions: pd.DataFrame | None = None,
    curve: StandardCurve | None = None,
    warp_summary: dict[str, Any] | None = None,
    image_png: bytes | None = None,
    figures: dict[str, bytes] | None = None,
    config: dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> str:
    """Self-contained HTML report with the tables, figures and settings."""
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    tables: list[str] = []
    if summary is not None and not summary.empty:
        tables.append("<h2>Lane summary</h2>" + summary.to_html(index=False, border=0, float_format=lambda v: f"{v:.3g}"))
    if regions is not None and not regions.empty:
        tables.append("<h2>Region analysis</h2>" + regions.to_html(index=False, border=0, float_format=lambda v: f"{v:.3g}"))
    curve_rows = ""
    if curve is not None:
        meta = curve.summary()
        curve_rows = "".join(
            f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(round(v, 4) if isinstance(v, float) else v))}</td></tr>"
            for k, v in meta.items()
        )
        tables.append(f"<h2>Standard curve</h2><table class='kv'>{curve_rows}</table>")
    if warp_summary:
        warp_rows = "".join(
            f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(round(v, 3) if isinstance(v, float) else v))}</td></tr>"
            for k, v in warp_summary.items()
        )
        tables.append(f"<h2>Horizontal correction (marker lanes)</h2><table class='kv'>{warp_rows}</table>")
    figure_html = "".join(
        f"<figure>{_img_tag(data, name)}<figcaption>{html.escape(name.replace('_', ' '))}</figcaption></figure>"
        for name, data in (figures or {}).items()
        if data
    )
    note_html = ""
    if notes:
        note_html = "<h2>Notes</h2><ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in notes) + "</ul>"
    settings_html = ""
    if config is not None:
        settings_html = (
            "<details><summary>Analysis settings (JSON)</summary><pre>"
            + html.escape(to_json(config))
            + "</pre></details>"
        )
    image_html = _img_tag(image_png, "annotated gel") if image_png else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" /><title>{html.escape(title)}</title>
<style>
 body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 2rem auto; max-width: 1100px; color:#1c1c1e; }}
 h1 {{ font-size: 1.5rem; margin-bottom: .2rem; }}
 .sub {{ color:#6b7280; margin-bottom: 1.4rem; }}
 h2 {{ font-size: 1.1rem; margin-top: 1.8rem; border-bottom: 1px solid #e5e7eb; padding-bottom: .2rem; }}
 table {{ border-collapse: collapse; font-size: .82rem; margin: .6rem 0; }}
 th, td {{ border-bottom: 1px solid #e5e7eb; padding: .25rem .5rem; text-align: right; }}
 th {{ background:#f9fafb; }}
 table.kv th {{ text-align:left; width: 14rem; }}
 img {{ max-width: 100%; border: 1px solid #e5e7eb; }}
 figure {{ margin: 1rem 0; }}
 figcaption {{ font-size: .78rem; color:#6b7280; }}
 pre {{ background:#f9fafb; padding: .8rem; font-size: .75rem; overflow-x:auto; }}
 ul {{ font-size: .9rem; }}
</style></head><body>
<h1>{html.escape(title)}</h1>
<div class="sub">Generated {stamp} · GelLuma</div>
{image_html}
{note_html}
{figure_html}
{''.join(tables)}
{settings_html}
</body></html>"""
