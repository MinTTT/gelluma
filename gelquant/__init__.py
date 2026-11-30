"""gelquant – quantitative analysis of agarose gel images (fragment-length distributions).

Every step is a plain function so it can be tested and scripted without the
Streamlit front-end:

``io_image``      read TIFF / PNG / JPEG gels (8/16-bit, mono or colour, multi-page)
``preprocess``    polarity, crop, rotation, tilt estimation
``lanes``         gel channel detection (well-row lattice fit, band fallback)
``profile``       lane intensity profiles (rolling or lateral background), marker warp
``markers``       ladder presets, band detection, size labelling, marker matching & tilt
``calibration``   size (bp) versus migration standard curve (monotone PCHIP)
``distribution``  fragment-length distributions and summary statistics
``pipeline``      the end-to-end measurement (calibrate → analyse)
``overlay``       annotated RGB renderings
``plotting``      static Matplotlib figures for reports
``interactive``   Plotly figures for the app (imported on demand: needs plotly)
``report``        CSV / JSON / ZIP / HTML exports
"""

from __future__ import annotations

__version__ = "1.1.0"

from . import (  # noqa: F401
    calibration,
    distribution,
    io_image,
    lanes,
    markers,
    overlay,
    pipeline,
    preprocess,
    profile,
    report,
)

__all__ = [
    "__version__",
    "calibration",
    "distribution",
    "io_image",
    "lanes",
    "markers",
    "overlay",
    "pipeline",
    "preprocess",
    "profile",
    "report",
]
