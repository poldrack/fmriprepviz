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
- [ ] Write tests: known identical/orthogonal/inverted vectors (r=1,0,-1), positive gain/offset invariance, local dropout/displacement, finite/constant errors, unique sorted pairs, fixed coverage, block agreement with np.corrcoef, temporary cleanup on success/error.
- [ ] Run pytest tests/test_comparison.py; observe RED; commit tests.
- [ ] Implement per-volume resampling and standardization, float32 temporary memmap and float64 blockwise Gram accumulation, normalized correlations, ranked unordered pairs.
- [ ] Run targeted tests and commit implementation.

### Task 2: Pair visualization and report
Files: src/fmriprepviz/comparison_render.py, comparison_report.py, comparison_template.html; tests/test_comparison_render.py, test_comparison_report.py.
Interfaces: select_difference_cuts(difference, mask, affine) -> dict of mode:[coordinate]; prepare_pair(refs, masks, result, pair, upsample=True) -> PairImages(a,b,difference,cuts); render_comparisons(...) -> list of embedded overview/blink PNG payloads and metadata; write_comparison_report(refs,masks,result,output,count,upsample=True) -> (html_path,tsv_path).
- [ ] Write tests for signed standardized maps, maximal slice energy, coverage zeros, common scale/geometry, finite zero-difference display, output assets, labels, escaping, ranked TSV and N capping.
- [ ] Observe RED and commit tests before implementation.
- [ ] Implement standardized volume rendering and three-orientation triptychs; shared symmetric 98th-percentile display window, grayscale [-2,2], contours, colorbar and coordinates; reuse existing plotting for A/B blink.
- [ ] Implement HTML heatmap with hover identifiers/session boundaries, ranked pair selector, A/B blink with timer controls; embed all images/data, no remote assets.
- [ ] Run targeted tests and commit implementation.

### Task 3: CLI and validation
Files: src/fmriprepviz/cli.py; tests/test_cli.py; README.md.
- [ ] Write tests for opt-in outputs, --no-html distinction, bad N/single input, default behavior, report naming.
- [ ] Observe RED and commit tests.
- [ ] Add --compare-pairs N; validate before output; score before writing outputs; emit report paths and resource stats. Document interpretation and commands.
- [ ] Run full pytest suite and verify CLI help/build with uv.
- [ ] Fresh reviewer checks implementation against approved spec; address material findings with regression tests.
- [ ] Run subject 07's 240 references, verify 28,680 TSV pairs and top five report; inspect browser and scientific panels; record runtime/temp bytes.

## Execution record
- Design approved by user: “sounds good”.
- Execute in existing workspace to preserve the user's active checkout and previous changes.
