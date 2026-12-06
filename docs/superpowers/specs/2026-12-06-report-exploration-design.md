# BIDS-like outputs, image rankings, provenance, and offline slice exploration

## Intent and decisions

Extend fmriprepviz QC outputs with descriptive filenames, an image-level outlier
ranking, a machine-readable record, and whole-brain exploration of selected
pairs. Keep cortical-ribbon comparison as the default; full-mask opt-in remains.
The user selected "Top-ranked pairs in an offline report (recommended)" over
an arbitrary-pair local-server viewer. Other details below are proposed for
approval. Preserve numerical pair scoring and current montage labels/contrast.

## Approaches

1. Offline report with embedded volumes for the top N pairs (selected): opens
   as one HTML file, needs no server or network, but increases report size.
2. Local-server viewer for arbitrary pairs: can load any of the 240 volumes
   on demand, but requires a running process and access to original files.

Do not embed every input volume or pre-render every slice. Embed each unique
selected image once and render slices from numeric arrays in the browser.
On the current NSD report, five pairs involve six unique images.

## Output names and CLI

Construct a shared entity prefix from actual selected input files, in BIDS
entity order. Always include sub and space-T1w; retain ses, task, acq, ce, rec,
dir, run, echo and part only when every selected input has the same value.
Never assign a single session/run to a report aggregating several. Use BIDS
style entities and desc values, with custom QC suffixes: this is BIDS-like
naming, not a claim that every QC artifact has a standardized BIDS suffix.

For subject 07's full NSD selection, P = sub-07_task-nsdcore_space-T1w:

| Output | Filename |
| --- | --- |
| Movie | P_desc-registration_movie.gif (or .mp4) |
| Movie viewer | P_desc-registration_report.html |
| Sagittal montage | P_desc-sagittal_montage.png |
| Coronal montage | P_desc-coronal_montage.png |
| Axial montage | P_desc-axial_montage.png |
| Cortical comparison report | P_desc-cortexComparison_report.html |
| Pair scores | P_desc-cortexPairwise_scores.tsv |
| Image average scores | P_desc-cortexImages_scores.tsv |
| Run record | P_desc-cortexQC_metrics.json |

Use full in place of cortex for comparison-related names in full-mask mode.
Without comparison, the run record is P_desc-registrationQC_metrics.json.

Add --output-dir (default current directory) and --movie-format gif|mp4
(default gif). Keep -o/--output as an explicit movie-path override for backward
compatibility; if supplied, related artifacts go in its parent directory and
use automatic BIDS-like names. Reject conflicting output-directory/format
options when they disagree with an explicit -o rather than silently ignoring
them. Old filenames are not silently renamed or removed; new runs write new
names. Record exact filters and inputs in JSON because a filename cannot fully
encode arbitrary multi-session/run selections.

## Per-image average difference

For image i among n inputs, compute sum(1-r[i,j], j != i)/(n-1). Exclude the
diagonal and use all other selected images, not just the top pairs. Sort
descending with stable input order for ties. Show a ranked, scrollable table
with subject/session/task/run identifiers, mean distance, and comparison count.
Include all images in the table, TSV and JSON; initially show the highest rows.
This is an average dissimilarity ranking, not a claim of image quality or cause.
The existing unique unordered pair ranking remains available.

## JSON record

Always save one readable UTF-8 JSON record, including when comparison is off.
Use an explicit SchemaVersion. Include:
- GeneratedBy: package/Python/dependency versions, code revision and dirty state
  when available, generation timestamp.
- Parameters: raw invocation when available, all parsed CLI options including
  defaults, resolved paths/filters, interpolation, mask choice, scoring/block
  settings, requested and effective pair count, all rendering/window settings.
- Inputs: stable IDs, paths, complete BIDS entities, sizes, modification times,
  SHA-256 hashes, image shapes/affines; source ribbon and its identity.
- Analysis: input order, frame labels/cuts/intensity windows; montage cell layout,
  missing cells and windows; selected mask labels/count; per-image normalization
  means and standard deviations; complete distance matrix; complete pair and
  per-image rankings referencing stable input IDs; display cuts/color limits;
  coordinate convention and viewer grid metadata; runtime/storage statistics.
- Outputs: artifact roles and actual paths. Use null or absent comparison data
  when comparison is disabled, not fabricated values.

Do not copy base64 images or embedded volumes into the JSON. Store full numeric
precision and reject nonfinite JSON numbers. HTML and TSV rankings are derived
from the same result objects as JSON, so they cannot diverge independently.
Explicitly distinguish requested settings from effective/resolved values.

## Offline whole-brain viewer

Retain the static informative-slice overview as a useful initial summary.
Add a linked 3-by-3 canvas view: columns sagittal/coronal/axial, rows A/B/B-A.
Each column has a slice slider and millimetre coordinate readout. Clicking any
panel moves the crosshair and the other two slice positions. Mouse wheel/arrow
controls step the selected plane. A/B blinking works at the current position.
A reset button restores the selected pair's automatic informative slices.
Keep the explored world coordinate when switching pairs; reset is explicit.
Initialize the first pair at its automatic informative cuts.

Explore the whole brain at the anatomical display resolution. Reorder onto a
shared axis-aligned RAS grid; crop only exterior padding using one shared pial
bounding box, preserving its affine/world coordinates. Do not spatially
downsample or quantify differences from rendered pixels. Provide unambiguous
orientation labels and world coordinates. A/B show anatomical context using
the scoring mask's normalization; difference colors apply only within the
selected mask. Fixed white/pial contours and crosshairs remain aligned.

Embed gzip-compressed little-endian float32 arrays for each unique selected
image and binary masks (pial, white, selected comparison mask) with shared
shape, affine, byte order and array-order metadata. Decode in the browser;
use a bounded cache for the active pair and release unused decoded arrays.
All JavaScript and data live in the report; no CDN, server or external fetch.
Target modern browsers with built-in gzip decompression; display an actionable
message and retain static overviews if interactive decoding is unavailable.

Scores retain existing precision and native-grid calculation. Float32 packing
is for display; do not recompute rankings in JavaScript. Difference values are
computed as B minus A from the same normalized values as scoring. Use one
symmetric 98th-percentile difference window across the full selected mask of
the top pairs (rather than only three slices), with a documented zero-difference
fallback. User navigation does not change that window or the ranking. A/B retain
the shared -2 to +2 SD window. Colorbars explicitly disclose display clipping.

## Validation and delivery

Use uv for commands; keep __init__.py empty; write small modular functions.
Use pytest RED-GREEN-Refactor and commit failing tests before implementation.
Test common-entity naming, multi-session omission, exact overrides/conflicts,
average scores excluding diagonal, two-image/tied cases, JSON round-trip and
rank equality, source provenance, and no-comparison runs.

Use asymmetric phantoms with permuted/flipped affines and anisotropic voxels
to verify coordinate conversion, slice direction, crosshair correspondence,
mask/contour alignment, signed difference values, and edge slices. Test binary
round-trips and clipped-display independence from scores. Exercise browser
slider/click navigation, pair switching, reset, blinking, unsupported-decoder
fallback and safe labels. Verify offline operation and wheel asset inclusion.

Run the full suite. Generate BIDS-like outputs for subject 07 in the existing
QC directory, without deleting prior outputs. Inspect the updated rankings,
JSON and interactive viewer; report generation time and HTML size.
