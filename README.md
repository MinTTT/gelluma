# GelLuma

**From agarose gel images to calibrated DNA fragment-length distributions.**

[![Tests](https://github.com/MinTTT/gelluma/actions/workflows/tests.yml/badge.svg)](https://github.com/MinTTT/gelluma/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-ff4b4b.svg)](https://streamlit.io/)

GelLuma is an interactive, open-source gel-image quantification app for DNA samples such as NGS libraries. It detects lanes and ladder bands, corrects gel tilt and migration distortion, builds a size standard curve, and turns each sample lane into a mass- or molar-weighted fragment-length distribution.

The repository contains both the **Streamlit app** and the UI-independent **`gelquant` Python package** for scripted analysis.

## Application overview

### Lane detection and marker assignment

![GelLuma lane detection and marker assignment](docs/images/app-overview.png)

Automatic well-row lane detection, editable lane geometry, marker-lane highlighting, and labelled ladder bands.

### Fragment-length distribution analysis

![GelLuma fragment-length distribution analysis](docs/images/distribution-analysis.png)

Interactive per-lane distributions with mass/molar weighting, adjustable analysis windows, selectable lanes, shaded size regions, and region-level statistics. The same tab also provides cumulative distributions and virtual-gel/ridgeline views.

## Main functions

| Step | Function |
| --- | --- |
| **1 · Lanes** | Detect regularly spaced lanes from the well row, with a band-region fallback when wells are not visible. Edit lane positions and widths, add missing lanes, exclude empty lanes, or provide a manual lane lattice. |
| **2 · Markers** | Suggest ladder lanes, detect and label bands, choose preset/mixed/custom ladders, identify an unknown ladder against other marker lanes, and manually add, remove, snap, or relabel bands. |
| **3 · Calibration** | Estimate gel tilt from marker bands or wells, level the image, correct residual “smile” with an interpolated per-lane warp, and fit a smoothing-spline, PCHIP, cubic, or log-linear size curve. |
| **4 · Distribution** | Quantify sample profiles with lateral inter-lane background subtraction, map migration to fragment length, and calculate mass/molar distributions, mean/median/mode, D10/D90, size bins, and custom-region mole ratios. |
| **5 · Export** | Download tidy CSV tables, publication figures, an annotated gel, a self-contained HTML report, a complete ZIP archive, and re-loadable JSON analysis settings. |

### Additional capabilities

- TIFF, PNG, JPEG, and BMP input; mono/RGB, 8/16-bit, multi-channel, and multi-page images.
- Automatic raw-image polarity handling, independent display inversion/gamma, cropping, rotation, and 12-/14-/16-bit saturation checks.
- Interactive Plotly charts plus static distribution, cumulative, virtual-gel, ridgeline, size-summary, and calibration figures.
- Quality warnings for weak lanes, low signal, saturation, inconsistent ladder labels, poor calibration, and extrapolation.
- Display controls do not alter quantification; analysis settings and exports preserve provenance.

## Quick start

GelLuma is tested with **Python 3.11** and requires Python **3.10 or newer**.

```bash
git clone https://github.com/MinTTT/gelluma.git
cd gelluma
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install and run:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally <http://localhost:8501>). The bundled example loads automatically; use the sidebar to upload your own image instead.

> GelLuma is designed for local, single-user analysis. If you deploy it on a shared server, add appropriate authentication, upload/resource limits, and access controls. The optional **Local path** source reads image paths on the server, not on a visitor's computer.

## Example data

`example/ngs_library_gel.tif` is a 1342 × 788 px, 16-bit agarose-gel image acquired on a Bio-Rad Gel Doc XR+ (12-bit data in a 16-bit container). It contains 25 lanes and loads as the default example.

- Lanes **1 and 25**: TransGen **Trans2K + 1Kb DNA Ladder** mix (12 sizes from 100 to 10,000 bp).
- Lane **18**: automatically identified as TransGen **100 bp DNA Ladder**; unmark it if it should instead be treated as a sample.
- The example has approximately **−0.27° residual marker tilt**, which can be corrected in **Calibration → Level the gel**.

The published TIFF is a pixel-identical copy of the source image with acquisition timestamps and nonessential instrument/software metadata removed.

## How quantification works

1. **Prepare the image.** Raw bands are normalized to bright-on-dark polarity. Crop and rotation define the analysis geometry; display gamma and negative-display settings affect viewing only.
2. **Extract profiles.** Marker bands are detected on a rolling-background profile. Samples use lateral background estimated from gel between lanes so broad smears are not mistaken for background.
3. **Correct migration.** Equal-size bands across marker lanes estimate rotation and residual per-lane displacement/scale. Corrections are interpolated across the gel.
4. **Fit size versus migration.** The default curve is a monotone-constrained least-squares cubic spline of `log10(size_bp)` against corrected row position.
5. **Convert intensity to distributions.** Signal is integrated by calibrated size. The local calibration Jacobian converts mass per pixel row to density per `log10(bp)`, avoiding distorted peak heights on a logarithmic size axis. Non-unit geometric warps use overlap-conservative pixel integration so narrow bands and integrated mass are preserved under compression, expansion, and subpixel shifts.
6. **Report mass and molar views.** Stain signal approximates DNA **mass**. Relative molecule number is proportional to **mass / fragment length**; region analysis can therefore compare molar shares as well as mass percentages.

All numerical operations are available without Streamlit through `gelquant`.

## Python API

The following reproduces the main workflow on the bundled example:

```python
from gelquant import io_image, lanes, pipeline, preprocess

# Load and polarity-normalize without background-subtracting the sample signal.
gel = io_image.load_image("example/ngs_library_gel.tif")
prep = preprocess.prepare_plane(gel.view())
plane = prep.raw_plane

# Detect lanes and define the rows in which bands may occur.
found, comb, _ = lanes.detect_lanes(plane)
settings = pipeline.DetectionSettings(
    y_range=pipeline.band_y_range(plane, comb.well_rows)
)

# Calibrate with the two outer marker lanes.
specs = {
    lane_id: pipeline.MarkerSpec(lane_id, ladder="trans2k_plus_1kb_mix")
    for lane_id in (1, 25)
}
calibration = pipeline.calibrate(
    plane, found, specs, pitch=comb.pitch, settings=settings
)

# Exclude marker lanes (the default) and measure samples between 150 and 3000 bp.
distributions, warnings = pipeline.analyse(
    plane,
    found,
    calibration,
    pitch=comb.pitch,
    size_range=(150, 3000),
    settings=settings,
    saturation_level=None if prep.inverted else gel.saturation_level(),
)

for lane in distributions:
    print(lane.label, lane.stats["median_bp"], lane.quality)
```

See `gelquant/pipeline.py` and the tests for lower-level calibration, ladder-matching, region-analysis, and export APIs.

## Tests and validation

```bash
python -m pytest tests -q
```

The test suite includes:

- synthetic gels with known band sizes, smears, lane geometry, and rotations;
- real-example lane, marker, ladder, calibration, and distribution checks;
- mass/molar region calculations, logarithmic plot coordinates, and warp mass conservation;
- calibration extrapolation and invalid-geometry regression tests;
- headless Streamlit workflow tests, including levelling, display controls, analysis windows, and ZIP/HTML export.

A GitHub Actions workflow runs the suite on Python 3.11. See [docs/RELEASE_AUDIT.md](docs/RELEASE_AUDIT.md) for the first public-release audit, including numerical fixes, validation results, and remaining scientific limitations. Tests validate software behavior and selected synthetic/reference cases; they do not replace laboratory validation for a new gel type or imaging protocol.

## Project layout

```text
app.py                       Streamlit interface
gelquant/
  io_image.py                Image loading, channels/frames, saturation
  preprocess.py              Polarity, crop, rotation, tilt estimation
  lanes.py                   Well-row/band lane detection and lane tables
  profile.py                 Lane profiles, background models, warp field
  markers.py                 Ladder presets, bands, labels, marker matching
  calibration.py             Migration-to-size standard curves
  distribution.py            Mass/molar distributions and region statistics
  pipeline.py                End-to-end calibrate() and analyse() APIs
  interactive.py             Interactive Plotly figures
  plotting.py                Static report figures
  overlay.py                 Annotated gel rendering
  report.py                  CSV, JSON, ZIP, and HTML reports
tests/                       Unit, integration, numerical, and app tests
example/                     Metadata-sanitized example gel
docs/images/                 Documentation screenshots
```

## Interpretation and limitations

- **Research use only.** Review automatically detected lanes, bands, labels, and quality warnings before using results.
- **Relative, not absolute, quantification.** Exported signal/mass/molar values are derived from pixel intensity and fragment length. Absolute ng, nM, or library concentration requires an external mass/concentration measurement or an appropriate calibrated standard.
- **Stay inside the ladder range where possible.** Sizes beyond the outer marker bands are extrapolated and carry additional uncertainty; GelLuma warns when the analysis window does this.
- **Avoid saturation.** Saturated pixels under-report signal. Meaningful comparisons also assume suitable staining, imaging linearity, and comparable acquisition conditions.
- **Check ladder definitions.** Verify presets against the manufacturer and lot datasheet. The DL2000 preset is marked *not verified*; TransGen presets were transcribed from TransGen product card V1-202008.
- **Resolve ambiguous markers manually.** When band counts are too different for reliable automatic assignment, GelLuma leaves labels unset rather than guessing. Two-point calibrations are usable but provisional because curve shape and labels cannot be independently validated.
- **Use non-overlapping regions for region shares.** Overlapping custom ranges can count the same molecules in more than one region.
- **One gel is not a universal validation.** Different stains, gel percentages, running conditions, ladders, and imaging systems need fit-for-purpose verification.

## Contributing

Issues and pull requests are welcome. For code changes, run the full test suite and include a reproducible synthetic or appropriately shareable example for numerical fixes. Do not upload private sample information or identifying image metadata.

## License

Released under the [MIT License](LICENSE).
