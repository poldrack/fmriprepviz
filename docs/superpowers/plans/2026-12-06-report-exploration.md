# Report Exploration Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans; execute natively in this session.

**Goal:** BIDS-like QC artifacts, full numerical provenance, image outlier ranking and offline linked slice exploration.
**Architecture:** Central output naming and provenance modules; shared ranking records; compressed canonical volume bundle plus separate browser math/UI modules. Existing scoring remains unchanged.
**Tech Stack:** Existing scientific Python stack, gzip/base64, plain canvas JavaScript, built-in browser DecompressionStream.
**Spec:** docs/superpowers/specs/2026-12-06-report-exploration-design.md (approved by user).

## Global Constraints
- uv run for local commands; pytest RED-GREEN-Refactor; commit tests before implementation.
- No code/imports in __init__.py; short modular functions; no external viewer dependencies.
- Default cortex mask remains; full opt-in remains. Preserve old output files.
- Output matrix, ranks and report must come from identical result records.

## Review Focus
- Aggregated runs/sessions must not acquire misleading filename entities.
- Diagonal/self entries must not dilute per-image average differences.
- Cropping/orientation must retain world coordinates, physical aspect and mask alignment.
- Pair changes while decompression is pending must not display stale arrays.
- JSON must include resolved defaults, input fingerprints and no binary assets/nonfinite numbers.

### Task 1: Naming, rankings, provenance
Files: outputs.py, provenance.py, comparison.py; test_outputs.py, test_provenance.py, test_comparison.py.
Interfaces: output_paths(refs, output=None, output_dir=None, movie_format=None, mask_mode='cortex', compare=False) -> OutputPaths; rank_images(correlations) -> sorted image records; comparison_records(refs,result) -> JSON-safe numeric analysis; write_run_record(path,refs,parameters,outputs,analysis,ribbon_path=None,argv=None).
- [x] Tests for shared entity order, omissions, overrides/conflicts, average rankings with ties/two images, JSON precision/fingerprints and absent comparisons.
- [x] Observe RED; commit tests.
- [x] Implement central names and strict JSON provenance with schema/version/input identities.
- [x] Run tests and commit implementation.

### Task 2: Offline volume data and browser math
Files: comparison_volumes.py, slice_math.js, tests/test_comparison_volumes.py, tests/test_slice_math.py.
Interfaces: build_volume_bundle(refs,masks,result,count,upsample=True) -> dictionary with shape/affine/masks/unique compressed standardized volumes and full-mask difference limit.
- [x] Test gzip float32/uint8 round trips, selected-image uniqueness, crop affine, flipped/permuted anisotropic grids, full-mask display limit and clipping independence.
- [x] Test JS index/coordinate conversions and plane mapping via node subprocess where available.
- [x] Observe RED and commit tests; implement normalized volume packing and pure browser geometry helpers.
- [x] Verify tests pass.

### Task 3: Integrated report and linked viewer
Files: comparison_report.py, comparison_render.py, comparison_template.html, comparison_viewer.js; report/render tests.
- [x] Test BIDS filenames, image TSV/rank equality, shared full-volume color limits, embedded offline assets and safe labels.
- [x] Observe RED and commit tests.
- [x] Add image ranking table and offline 3x3 canvas viewer. Sliders/clicks/wheel/keys update shared voxel position, with physical aspect and RAS coordinates; reset initial slices; preserve position on pair changes; A/B blink at current position.
- [x] Decode only active image pair with bounded cache; handle async changes and unsupported decompression with visible fallback.
- [x] Keep static overviews; expose report numerical metadata without embedded bytes for run JSON.
- [x] Run report tests and browser interaction checks.

### Task 4: CLI and complete run records
Files: cli.py, render.py, montage.py, README.md; CLI/montage/distribution tests.
- [x] Update expectations for approved automatic output naming; test output-dir/format conflicts and exact -o movie override, always-on JSON, no-comparison runs, movie/montage metadata and comparison ranks.
- [x] Observe RED and commit tests.
- [x] Centralize output paths, retain source args, collect frame windows during rendering, montage metadata from generated PNGs, attach comparison data and emit JSON after success.
- [x] Document new commands and artifact names.
- [x] Run full suite, build wheel and verify assets.
- [x] Independent final review; regression-fix material findings.
- [x] Generate subject 07 outputs with new names in /Volumes/extdata1/NSD/qc, validate JSON/report/TSV agreement, inspect offline viewer, record runtime and HTML size.

## Execution record
- User approved full design and selected offline viewer for top-ranked pairs.

- Naming/provenance, volume geometry, report integration and CLI tests all followed RED and test commits before implementation.
- Independent review found stale canvases during decoding, hidden overview blink, and inconsistent oblique-grid masking. All addressed; regression tests added for stale panels and oblique B-minus-A consistency.
- Full suite: 151 passed, 2 skipped. Wheel contains HTML and both JavaScript assets. Synthetic offline browser loaded 9 canvases and correct rank rows; sliders and keyboard update linked coordinates.

- Installed-wheel uvx smoke run generated movie, report, TSVs and JSON successfully. Browser tests additionally verified click/reset, decode failure hides stale panels, recovery, overview blink opening, and unsupported decompression fallback.
- Subject 07 regenerated successfully: 240 images, 28,680 pairs, 427,647 cortical voxels; scoring 70.3 s; generation before provenance 483.4 s. Offline report 33.85 MiB; JSON 7.30 MiB. All image/pair TSV values agree with JSON; HTML ranks and full matrix agree; all 240 movie windows match all three montages. Highest mean distance: ses-nsd12/run-01, 0.11715295433416159.
- Automatic approval review blocked sending the real embedded neuroimaging report to the external browser connector. No real-data browser inspection was attempted after that rejection; synthetic browser validation and local real-data numerical checks completed instead.
- Independent follow-up review verified all fixes and found no remaining material issue.
