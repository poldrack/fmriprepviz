# Spatial-pattern pair comparisons

## Intent and scope

The user wants to identify the most different pairs of BOLD reference images
and see how they differ. They selected spatial-pattern differences as the
starting point. The following implementation choices were approved by the user on 2026-12-06. Build on the existing single-subject space-T1w workflow, original
3D inputs, fixed anatomical grid, and FreeSurfer pial/white masks.

## Approaches

1. Pearson correlation distance within a fixed brain mask (recommended):
   removes uniform offsets and positive intensity scaling, gives a simple
   pair ranking, and connects directly to standardized difference maps.
2. Gradient-based comparison: emphasizes edges and alignment but can overlook
   broad signal changes and adds choices about smoothing and gradient scale.

Use correlation distance for the first version. Do not combine metrics or
introduce a learned similarity model. This is a QC ranking, not a diagnosis
of the cause of a difference.

## CLI and outputs

Add optional `--compare-pairs N`, where N is a positive integer. Without it,
existing outputs and behavior are unchanged. It compares all inputs selected
by the existing subject/session/task/run filters; it does not require unique
session/run cells or `--montages`.

For `-o qc.gif --compare-pairs 5`, also write:
- `qc_comparisons.html`: self-contained report, all-pair heatmap, ranked top
  five pairs, pair selection, three-orientation A/B/difference panels, and an
  A/B blink control.
- `qc_pairs.tsv`: all unique unordered pairs, descending score, identifiers,
  source paths, correlation, and distance.

The comparison report is explicit output of `--compare-pairs`, even when
`--no-html` disables the existing movie viewer. Cap N at the available number
of pairs. Reject fewer than two selected images and nonpositive N with clear
messages before writing outputs. Existing GIF, viewer, and montage rendering
retain their current behavior.

## Ranking definition

Resample each original BOLD reference onto the same native pial anatomical
grid, using the existing linear/nearest interpolation choice. Use every voxel
inside the fixed 3D pial mask; no extra registration, smoothing, per-image
mask, cropping, or intensity clipping for scoring.

For each image, subtract its within-mask mean and divide by its within-mask
population standard deviation. For each unordered pair, compute Pearson r
and distance 1-r. Rank descending by distance, with ties broken by the existing
stable input ordering. Exclude the diagonal and never repeat reversed pairs.
Global positive gain/offset alone must produce distance approximately zero.
The mean squared standardized difference equals twice the distance.

Retain resampling fill zeros inside the mask, so coverage loss is not silently
removed by a pair-specific intersection. Report this choice; the score can
reflect differences in field of view as well as pattern changes. Abort the
comparison with named offending inputs if a masked vector contains nonfinite
values or has zero variance. Do not invent a correlation for constant data.
Clamp floating-point roundoff in correlations to [-1, 1].

Use a temporary on-disk array of masked vectors and blockwise pairwise dot
products/moments so RAM does not grow with image count times full volume size.
Only one full source/resampled volume and bounded voxel blocks need be resident.
Clean temporary files on success and failure. Never modify source images.

## Visualization

Each selected pair is clearly labeled with subject, session, task, run, and
other distinguishing BIDS entities, its rank, r, and 1-r.

For each orientation, show three aligned panels:

    Image A                  Image B                  B minus A
    [standardized BOLD]       [standardized BOLD]       [signed color map]

Use the same full-volume standardization as the ranking. A and B share a
fixed grayscale window of -2 to +2 standard deviations. The signed difference
is B minus A in those standardized units, with a diverging map centered at
zero and a labeled colorbar. Use one symmetric difference window across the
selected pairs, based on the 98th percentile of absolute displayed differences;
label clipping explicitly. These are display limits only.

Choose one informative slice per orientation, separately for each pair:
maximize the sum of squared standardized differences inside the mask on that
slice. Resolve ties deterministically. Print the cut coordinates. Explain
that these are selected slices and the ranking uses the full 3D mask. Render
A, B, and difference on identical grids and spatial extents; fixed white/pial
contours aid alignment. Mask the difference outside the pial mask.

The report initially opens the highest-ranked pair. A dropdown/list switches
among the top N pairs. Blink alternates A/B at identical coordinates and
contrast. The heatmap covers all inputs in discovery order, with readable
identifiers on hover, a color scale, and visual session boundaries. The ranked
list, rather than arbitrary heatmap cells, selects the rendered pairs.
Keep duplicate appearances of an outlying image: do not silently diversify
the mathematically top pairs.

## Engineering and validation

Use small functions and separate scoring, rendering, and report modules.
Reuse the installed NumPy, nibabel, nilearn, matplotlib, and Pillow stack;
embed report assets and JavaScript with no external services or dependencies.
Keep all __init__.py files empty. Use uv for every local command.

Follow pytest RED-GREEN-Refactor; commit failing tests before implementation.
Test gain/offset invariance, analytically known correlations, localized dropout
and displacement, fixed-mask coverage loss, all-pair counts and ordering,
constant/nonfinite inputs, interpolation, temporary-file cleanup, and block
results against a small independently computed reference. Test signed map
values, informative slice selection, shared geometry/scales, identifiers,
HTML escaping, report assets/controls, and CLI behavior. Use real synthetic
images rather than mocked scoring/rendering. Run the complete test suite.

Validate on the user's 240-run NSD subject 07 dataset: expect 28,680 unordered
pairs, inspect the top five comparisons, and generate the new report/TSV in
/Volumes/extdata1/NSD/qc. Report runtime and temporary storage usage. Existing
uncommitted contrast/label changes belong to previous authorized work and must
be preserved.

## Mask selection update (approved user request, 2026-12-06)

Comparison defaults to cortical ribbon voxels (ribbon.mgz labels 3 and 42),
computed as the filled pial mask minus its white interior. `--comparison-mask
full` restores labels 2/3/41/42. Compute means, standard deviations, correlations,
cut-selection energy and difference display limits only within the selected
mask. Difference colors are restricted to that mask; A/B retain full anatomical
context using the selected mask's intensity standardization. Report mode and
voxel count in both HTML and TSV. This supersedes full-pial-mask scoring above.
An empty selected mask is an error; no automatic fallback to the other mode.
