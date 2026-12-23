# Spatial Pair Comparison Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement task-by-task. User approved the design; proceed in this session.

**Goal:** Rank spatially different BOLD pairs and explain them in an offline report.
**Architecture:** Independent scoring, rendering, and HTML/report modules; CLI orchestrates them. Rank full-mask standardized vectors with blockwise correlation; render only the top N.
**Tech Stack:** Existing NumPy, nibabel, nilearn, matplotlib, Pillow; plain HTML/JavaScript.
**Spec:** docs/superpowers/specs/2026-12-06-spatial-pair-comparison-design.md

## Global Constraints
- All local commands use uv run; no new dependencies or __init__.py code.
- Commit failing pytest tests before implementation.
- Preserve previous authorized uncommitted contrast/label work.
- Fixed 3D pial mask, 1-r ranking, no per-pair remasking or extra registration.
- Default outputs unchanged unless --compare-pairs N is provided.

## Review Focus
- Nearly identical images: stable correlations, finite scores, deterministic ties.
- Missing coverage: retain zeros in the fixed mask, including visualization.
- Long or hostile labels: safe HTML/JSON and complete exported identifiers.
- Failed image loading: temporary storage cleaned and no comparison outputs.
- Large run counts: bounded voxel blocks, top-N render only, accurate timings/storage.

### Task 1: Scoring
Files: src/fmriprepviz/comparison.py; tests/test_comparison.py.
Interfaces: PairScore(left, right, correlation), distance property; ComparisonResult(correlations, pairs, means, scales, temporary_bytes, elapsed_seconds); compare_images(refs, masks, upsample=True, block_size=8192, temp_dir=None).
- [x] Write tests: known identical/orthogonal/inverted vectors (r=1,0,-1), positive gain/offset invariance, local dropout/displacement, finite/constant errors, unique sorted pairs, fixed coverage, block agreement with np.corrcoef, temporary cleanup on success/error.
- [x] Run pytest tests/test_comparison.py; observe RED; commit tests.
- [x] Implement per-volume resampling and standardization, float32 temporary memmap and float64 blockwise Gram accumulation, normalized correlations, ranked unordered pairs.
- [x] Run targeted tests and commit implementation.

### Task 2: Pair visualization and report
Files: src/fmriprepviz/comparison_render.py, comparison_report.py, comparison_template.html; tests/test_comparison_render.py, test_comparison_report.py.
Interfaces: select_difference_cuts(difference, mask, affine) -> dict of mode:[coordinate]; prepare_pair(refs, masks, result, pair, upsample=True) -> PairImages(a,b,difference,cuts); render_comparisons(...) -> list of embedded overview/blink PNG payloads and metadata; write_comparison_report(refs,masks,result,output,count,upsample=True) -> (html_path,tsv_path).
- [x] Write tests for signed standardized maps, maximal slice energy, coverage zeros, common scale/geometry, finite zero-difference display, output assets, labels, escaping, ranked TSV and N capping.
- [x] Observe RED and commit tests before implementation.
- [x] Implement standardized volume rendering and three-orientation triptychs; shared symmetric 98th-percentile display window, grayscale [-2,2], contours, colorbar and coordinates; reuse existing plotting for A/B blink.
- [x] Implement HTML heatmap with hover identifiers/session boundaries, ranked pair selector, A/B blink with timer controls; embed all images/data, no remote assets.
- [x] Run targeted tests and commit implementation.

### Task 3: CLI and validation
Files: src/fmriprepviz/cli.py; tests/test_cli.py; README.md.
- [x] Write tests for opt-in outputs, --no-html distinction, bad N/single input, default behavior, report naming.
- [x] Observe RED and commit tests.
- [x] Add --compare-pairs N; validate before output; score before writing outputs; emit report paths and resource stats. Document interpretation and commands.
- [x] Run full pytest suite and verify CLI help/build with uv.
- [x] Fresh reviewer checks implementation against approved spec; address material findings with regression tests.
- [x] Run subject 07's 240 references, verify 28,680 TSV pairs and top five report; inspect browser and scientific panels; record runtime/temp bytes.

## Execution record
- Design approved by user: “sounds good”.
- Execute in existing workspace to preserve the user's active checkout and previous changes.

- Scoring tests RED on missing module, then 12 passed; render/report tests RED on missing modules, then 18 passed.
- CLI and identical-image fallback tests observed RED before implementation; full suite GREEN.
- Wheel validation caught ignored HTML template; pytest RED committed before .gitignore exception; rebuilt wheel passes.
- Fresh review found no blocking defects. Added fractional-grid interpolation and permuted anisotropic-grid checks; both pass. Documented zero-difference display fallback.
- Final validation: 131 passed, 1 skipped with built-wheel validation enabled. Installed wheel generated a comparison report via uvx from outside the checkout. Browser navigation, blinking, hover and escaping verified.
- NSD subject 07: 240 inputs, 28,680 unique unordered pairs, top five visualized. Scoring 70.49 s; total 90.56 s; temporary vectors 816.4 MiB, cleaned. Highest distance 0.153098 (nsd07/run-04 vs nsd12/run-01).
- User steering resolved: old uvx tool environment regenerated unlabeled montages. Restored all three labeled/contrast-correct PNGs; verified uncached uvx builds use current source. README documents --no-cache for local-checkout runs (refresh/reinstall/cache-clean alone did not update this existing environment).

## Cortical-default follow-up (2026-12-06)
- User requested cortical-ribbon-only comparison by default, with full-mask CLI opt-in.
- Committed seven observed failing mask/CLI/report tests before implementation.
- Default mode cortex selects pial minus white (ribbon labels 3/42); --comparison-mask full restores the previous mask.
- Selected mask drives scores, normalization, informative cuts, displayed difference colors and their scale. A/B retains anatomical context. HTML and TSV store mask mode/count.
- Full suite with wheel asset check: 136 passed, 1 skipped. Real subject mask matches labels 3/42 exactly (427,647 voxels).
- Regenerated and browser-verified subject-07 report/TSV: 28,680 cortical scores, top five panels. Top pair nsd07/run-01 vs nsd10/run-08 (r=0.823822). Scoring 70.16 s; total 90.86 s; temporary storage 391.5 MiB, removed.
