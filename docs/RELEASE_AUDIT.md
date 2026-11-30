# Release audit — GelLuma 1.1.0

Date: 2026-12-01
Scope: numerical correctness, software release hygiene, reproducibility, documentation, and the bundled public example.

## Validation result

- **Primary test environment:** Python 3.11.13 with Streamlit 1.55.0, NumPy 2.1.0, SciPy 1.16.0, pandas 2.3.0.
- **Clean installation environment:** Python 3.11.13 with current compatible package versions in the ranges declared by `requirements.txt` (Streamlit 1.67.0, NumPy 2.4.6, SciPy 1.17.1).
- **Test result:** 59 passed, 0 failed, 0 skipped in both environments.
- **Live application check:** bundled example loads without exceptions; 25 lanes, marker lanes L1/L18/L25, and a 100–10,000 bp calibration with R² = 0.9999 are detected.
- **Python compile check:** all application, package, and test files compile successfully.
- **Dependency audit:** `pip-audit` reported no known vulnerabilities in the declared requirements.
- **Repository hygiene:** cache artifacts and virtual environments excluded; no API keys or credentials found; example TIFF metadata stripped and pixel identity verified.
- **Release verdict:** approved for a public research-use release with the limitations below; an independent final adversarial review found no remaining high- or medium-severity blocker in the audited numerical scope.

## Audit findings resolved

| Severity | Finding | Resolution |
| --- | --- | --- |
| High | Non-unit marker warps changed integrated profile mass, and point interpolation could drop or duplicate narrow bands. | Profiles are now overlap-conservatively regridded through pixel-footprint integration under the affine warp; unit localized mass is preserved for compression, expansion, and subpixel shifts. |
| High | A valid monotone PCHIP fit could have a zero endpoint derivative, producing flat forward extrapolation and infinite inverse extrapolation. | Unsafe endpoint derivatives now fall back to finite adjacent secants; the original failing case and extrapolation round-trip are regression-tested. |
| High | Inconsistent marker geometry could silently rewrite ladder sizes. | Duplicate rows and non-monotone size-versus-migration input now raise `ValueError`; the pipeline reports them instead of producing an altered calibration. |
| Medium | Public ndarray input to band detection raised `UnboundLocalError`. | A robust ndarray noise estimate is used; regression-tested. |
| Medium | Colour image stacks computed saturation over the wrong axis shape. | `(frame, y, x, channel)` stacks now reduce over frames and channels; regression-tested. |
| Low | JSON settings could contain bare `NaN`/`Infinity`. | Export now recursively sanitizes Python/NumPy values to strict JSON (`null` for non-finite numbers) and rejects non-standard constants. |
| High scientific validity | Large marker-band count mismatches received arbitrary largest-ladder labels. | Dangerous mismatches are now left unlabelled and flagged for manual labelling. |
| High scientific validity | Different labelled ladders with too few common labels could be position-paired across incompatible sizes. | Such lanes are explicitly marked “incompatible sizes” and excluded from correction, with a calibration warning. |
| Medium | Calibration arrays with unequal migration/size counts within a lane could be silently concatenated when total lengths happened to match. | Each marker lane is length-validated before concatenation and incompatible input raises `ValueError`. |
| Medium | Extra detected bands matched to one or two ladder sizes could receive arbitrary labels. | Any unequal-count assignment with fewer than three retained points is left unlabelled for manual review. |
| Medium | Duplicate size labels could pair multiple bands to one reference band. | Duplicate-labelled lanes are rejected with an explicit warning and excluded from correction. |
| Medium scientific validity | Two-point calibration looked fully validated. | It is now explicitly labelled provisional based on the effective aggregated curve; labels and curve shape cannot be independently checked. |

## Residual limitations and release boundaries

- Quantities are relative stain-derived mass and molecule distributions. Absolute ng/nM requires an external concentration or mass standard.
- Results outside the outer marker bands remain extrapolations and require caution.
- Saturation, uneven staining/imaging, non-linear acquisition response, and ladder definition errors remain measurement risks.
- The synthetic accuracy tests intentionally use known ideal geometry; the bundled real gel exercises the end-to-end UI workflow, but does not validate every laboratory condition.
- Automatic detections remain suggestions. Markers, ambiguous assignments, calibration diagnostics, and quality warnings require user review.
- The app is intended for local/single-user analysis. Shared deployment requires authentication and resource controls.

See the README for the full scientific interpretation guidance.
