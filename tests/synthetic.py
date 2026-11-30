"""Shared test helpers: a synthetic gel with known fragment sizes."""

from __future__ import annotations

import numpy as np


def size_to_y(sizes, *, top: float = 120.0, bottom: float = 620.0, smin: float = 100.0, smax: float = 10000.0):
    """Simple monotone calibration used to *generate* the synthetic gel."""
    log_s = np.log10(np.asarray(sizes, dtype=float))
    frac = (np.log10(smax) - log_s) / (np.log10(smax) - np.log10(smin))
    return top + frac * (bottom - top)


def make_gel(
    *,
    height: int = 760,
    width: int = 1250,
    n_lanes: int = 25,
    pitch: float = 48.0,
    first_center: float = 90.0,
    marker_lanes: tuple[int, ...] = (1, 25),
    marker_sizes: tuple[float, ...] = (10000, 8000, 6000, 5000, 4000, 3000, 2500, 2000, 1500, 1000, 750, 500),
    tilt_px: float = 0.0,
    smear_lanes: dict[int, dict] | None = None,
    noise: float = 6.0,
    saturation: float = 4095.0,
    seed: int = 7,
) -> dict:
    """Render a synthetic fluorescence gel.

    Marker lanes get thin saturated bands; ``smear_lanes`` maps a lane number to
    ``{"sizes": (lo, hi), "intensity": float, "width": float}`` for a broad
    smear, or ``{"bands": [(size, intensity), ...]}`` for discrete bands.
    Returns the image plus the ground-truth geometry.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    img = np.full((height, width), 400.0, dtype=np.float32)

    top, bottom = 70, height - 40
    slab = np.zeros_like(img)
    slab[top:bottom, 30 : width - 30] = 1.0
    img += 60.0 * slab
    img += 25.0 * np.cos((xx / width) * np.pi) * slab

    # Well row: darker ovals just below the gel edge (well above the first band).
    for lane in range(n_lanes):
        cx = first_center + lane * pitch
        for dy in range(-9, 10):
            y = 88 + dy + tilt_px * (cx - first_center) / max(1.0, width)
            half = 13.0 * np.sqrt(max(0.0, 1.0 - (dy / 9.5) ** 2))
            x0, x1 = int(max(0, cx - half)), int(min(width, cx + half))
            if x1 > x0:
                img[int(y), x0:x1] -= 90.0

    smear_lanes = smear_lanes or {}
    truth_lanes: dict[int, dict] = {}
    for lane in range(n_lanes):
        cx = first_center + lane * pitch
        lane_no = lane + 1
        tilt = tilt_px * (cx - first_center) / max(1.0, width)
        col_profile = np.zeros(height, dtype=np.float32)
        if lane_no in marker_lanes:
            for size in marker_sizes:
                y = size_to_y([size])[0] + tilt
                col_profile += 2600.0 * np.exp(-0.5 * ((np.arange(height) - y) / 2.6) ** 2)
            truth_lanes[lane_no] = {"kind": "marker", "sizes": tuple(marker_sizes)}
        elif lane_no in smear_lanes:
            spec = smear_lanes[lane_no]
            if "bands" in spec:
                for size, amp in spec["bands"]:
                    y = size_to_y([size])[0] + tilt
                    sigma = float(spec.get("width", 3.0))
                    col_profile += float(amp) * np.exp(-0.5 * ((np.arange(height) - y) / sigma) ** 2)
                truth_lanes[lane_no] = {"kind": "bands", "bands": tuple(spec["bands"])}
            else:
                lo, hi = spec["sizes"]
                # large fragments migrate less: y(hi) < y(lo)
                y_top, y_bottom = size_to_y([hi])[0] + tilt, size_to_y([lo])[0] + tilt
                y0, y1 = int(max(0, round(y_top))), int(min(height, round(y_bottom)))
                if y1 > y0:
                    ramp = np.sin(np.linspace(0.05, 0.95, y1 - y0) * np.pi) ** 0.7
                    col_profile[y0:y1] += float(spec.get("intensity", 900.0)) * ramp
                truth_lanes[lane_no] = {"kind": "smear", "sizes": spec["sizes"]}
        half = max(3.0, 0.30 * pitch)
        shape = np.clip(1.0 - (np.abs(xx - cx) / half) ** 6, 0.0, None)
        img += col_profile[:, None] * shape

    img += rng.normal(0.0, noise, img.shape)
    img = np.clip(img, 0.0, saturation)
    return {
        "image": img.astype(np.float32),
        "lanes": [first_center + i * pitch for i in range(n_lanes)],
        "pitch": pitch,
        "marker_lanes": marker_lanes,
        "marker_sizes": marker_sizes,
        "truth_lanes": truth_lanes,
        "tilt_px": tilt_px,
    }
