# fmriprepviz

Build a flipbook movie from an fMRIPrep subject's `space-T1w` BOLD reference
images, with the cortical ribbon overlaid in red, to assess BOLD-to-anatomical
registration across sessions.

Every frame shows the same anatomical cuts and the same red contours, so
anything that appears to move as the movie plays is misregistration.

## Requirements

- fMRIPrep run with `T1w` among its `--output-spaces`
- `ffmpeg` on `PATH`, only if you want MP4 output

Optionally, a FreeSurfer subject directory can be provided to supplement or
override the cortical ribbon source; see "Where the contours come from" below.
Pair comparison (`--compare-pairs`) is the one feature that requires it.

## Run with uvx

Run directly from GitHub without cloning or installing the command on your PATH:

```bash
uvx --from git+https://github.com/poldrack/fmriprepviz.git fmriprepviz /path/to/fmriprep --subject 01 -o qc.gif
```

Or run from a local checkout:

```bash
uvx --no-cache --from . fmriprepviz --help
uvx --no-cache --from . fmriprepviz /path/to/fmriprep --subject 01 -o qc.gif
```

When running from another directory, replace `.` with the absolute path to the
checkout. `--no-cache` ensures a development checkout is rebuilt rather than
running an older cached tool environment; it also reinstalls dependencies.
For frequent development runs, prefer `uv run --project /path/to/fmriprepviz
fmriprepviz ...`. `uvx` builds the package and installs its Python dependencies in an
isolated cached environment. All options below also work with `uvx`.
MP4 output still requires `ffmpeg` on `PATH`.

## Install

For development, clone the repository and run:

```bash
uv sync
```

To just get the `fmriprepviz` command on your PATH:

```bash
uv tool install .
```

## Which directory do I point it at?

The positional argument is the **fMRIPrep output directory** — the one that
directly contains `sub-<label>/`, alongside `dataset_description.json`. It is
not a parent directory holding `fmriprep/` and `freesurfer/` side by side.

The tool works with fMRIPrep's own cortical ribbon if available. Optionally, a
FreeSurfer subject directory can be supplied to provide the ribbon source. How
you pass it depends on your layout.

**Layout A — FreeSurfer inside the fMRIPrep output.** This is what fMRIPrep
writes by default, and `--fs-dir` is not needed:

```
derivatives/fmriprep/          <- point at this
├── dataset_description.json
├── sub-01/
│   └── ses-01/func/sub-01_ses-01_task-rest_run-1_space-T1w_boldref.nii.gz
└── sourcedata/freesurfer/
    └── sub-01/mri/ribbon.mgz
```

```bash
uv run fmriprepviz derivatives/fmriprep --subject 01 -o qc.gif
```

**Layout B — FreeSurfer as a sibling.** Common when FreeSurfer was run
separately, or when fMRIPrep was given precomputed anatomical derivatives.
Here `--fs-dir` is required, and it points at the **subject** directory, not at
the FreeSurfer root:

```
derivatives/out/
├── fmriprep/                  <- point the positional argument at this
│   ├── dataset_description.json
│   └── sub-01/...
└── freesurfer/
    └── sub-01/                <- point --fs-dir at this
        └── mri/ribbon.mgz
```

```bash
uv run fmriprepviz derivatives/out/fmriprep \
  --subject 01 \
  --fs-dir derivatives/out/freesurfer/sub-01 \
  -o qc.gif
```

The tool searches for the cortical ribbon in the order described in "Where the
contours come from" below. If all sources fail it reports what was tried.

## Use

```bash
uv run fmriprepviz /path/to/fmriprep --subject 01 -o qc.gif
```

This writes `qc.gif` and a self-contained BIDS-named HTML viewer with a frame slider,
prev/next buttons, play/pause and arrow-key stepping.

Useful options:

| Option | Purpose |
|---|---|
| `--ses 01 02` | restrict to these sessions |
| `--task rest` | restrict to this task |
| `--run 1` | restrict to this run |
| `--order task` | group by task, acquisition and run, then step through sessions for each matching run (default: `session`, which groups by session, task, acquisition and run) |
| `--ribbon PATH` | cortical ribbon mask (binary or float) already in the T1w space |
| `--fs-dir PATH` | FreeSurfer **subject** directory (the one containing `mri/ribbon.mgz`). Specifies an explicit path; alone selects the FreeSurfer path. |
| `--fs-to-t1w-xfm PATH` | `from-fsnative_to-T1w` transform to move FreeSurfer's ribbon into the T1w space. Alone selects the FreeSurfer path with auto-discovered FreeSurfer directory; with `--fs-dir`, uses that directory. |
| `--n-cuts 7` | cuts per orientation (default 1). One cut per orientation gives three large slices through the centre of the brain, side by side. Higher values give more coverage in smaller panels, stacked one row per orientation. |
| `--display-mode z` | orientations to show, letters from `x`, `y`, `z` |
| `--cut-coords -20 0 20` | explicit cuts in mm; needs a single `--display-mode` |
| `--fps 2` | playback speed |
| `--output-dir PATH` | directory for automatically named outputs |
| `--movie-format mp4` | MP4 instead of the default GIF |
| `--no-html` | skip the viewer |
| `--no-upsample` | nearest-neighbour (blocky) resampling instead of linear; the display grid stays pinned either way |

`-o qc.mp4` produces MP4 instead of GIF.

## Where the contours come from

The red contours trace the cortical ribbon. The ribbon is resolved in this
order:

1. `--ribbon PATH`, if given — any binary or float mask already in the T1w
   space
2. `--fs-dir` or `--fs-to-t1w-xfm`, if either is given — FreeSurfer's
   `mri/ribbon.mgz`, moved into the T1w space
3. fMRIPrep's own `*_desc-ribbon_mask.nii.gz`, which is already in the T1w
   space
4. FreeSurfer's `mri/ribbon.mgz`, moved into the T1w space using the
   `*_from-fsnative_to-T1w_mode-image_xfm.txt` transform fMRIPrep writes

Step 4 matters when `recon-all` ran outside fMRIPrep, as with
`--fs-subjects-dir`. FreeSurfer's conformed space is then a different physical
space from fMRIPrep's T1w reference — on one real dataset, a 6° rotation and an
18.6 mm translation apart. Without the transform the contours land on the wrong
tissue and nothing reports an error, which for a registration QC tool is worse
than crashing.

A single contour is drawn, not two: the ribbon is cortical gray matter, so the
inner edge of its 0.5 level set is the white surface and the outer edge is the
pial.

## Session-by-run montages

Add `--montages` to generate three PNGs from the original BOLD references:

```bash
uv run fmriprepviz /path/to/fmriprep --subject 07 --task nsdcore \
  --montages -o qc.gif
```

Alongside the movie and viewer, this writes `sub-07_task-nsdcore_space-T1w_desc-sagittal_montage.png`,
and matching coronal and axial PNGs. Sessions are rows and runs are columns,
naturally sorted; absent runs are marked `missing`. Each tile also includes a
small subject/session/run label so it remains identifiable when zoomed in. Each cell must contain
one image: use the existing filters to select a task if tasks share run
numbers. Multiple acquisitions or echoes within a cell are rejected.

Montages always show one central anatomical slice per orientation, independent
of the movie's `--n-cuts`, `--display-mode`, and `--cut-coords`. Red contours
trace the same T1w-space cortical ribbon as the movie, so its inner edge is the
white surface and its outer edge the pial. All cells share the anatomical grid,
physical scale, and a tight crop around the ribbon with one voxel of
padding. Tissue outside that crop is omitted. Coronal and axial views show
left on the left; sagittal views show posterior on the left.

Each montage cell uses **the same intensity scaling as its corresponding GIF
frame**: the 2nd and 98th percentiles inside the 3D cortical ribbon mask after
resampling onto the anatomical grid. All three orientations for a given run
share that run's window. This enhances local contrast; absolute brightness
between runs is not preserved. The per-cell limits are stored in PNG metadata,
and the scaling method is printed in each image.
`--no-upsample` selects nearest-neighbour spatial resampling rather than
linear interpolation, for both the movie and montages.

## Find the most different spatial patterns

Add `--compare-pairs 5` to rank all unique image pairs and inspect the five
most different:

```bash
uv run fmriprepviz /path/to/fmriprep --subject 07 --compare-pairs 5 -o qc.gif
```

This also writes `sub-07_space-T1w_desc-cortexComparison_report.html`,
`sub-07_space-T1w_desc-cortexPairwise_scores.tsv`, and
`sub-07_space-T1w_desc-cortexImages_scores.tsv` (plus any shared input entities). The self-contained
report includes an all-pair heatmap, ranked pair selector, A/B blink control,
and aligned A / B / signed-difference panels. The TSV contains every unordered
pair, full identifiers, source paths, correlations, and distances. Existing
filters select which inputs are compared. `--no-html` only suppresses the movie
viewer; an explicitly requested comparison report is still written.

By default, comparisons use only the **cortical ribbon**: the same T1w-space
mask the contours are drawn from, between the white and pial surfaces. To use
the filled pial mask instead (labels `2`, `3`, `41`, `42` of FreeSurfer's
`ribbon.mgz`, including interior tissue and CSF), add `--comparison-mask full`:

```bash
uv run fmriprepviz /path/to/fmriprep --subject 07 --compare-pairs 5 --comparison-mask full -o qc.gif
```

The filled mask exists only in FreeSurfer's `ribbon.mgz`. It is moved into the
T1w space with the same `from-fsnative_to-T1w` transform as the ribbon and
resampled onto the ribbon's grid, so it stays aligned when `recon-all` ran
outside fMRIPrep. Both modes need it — `full` to score, `cortex` to give the
A/B panels their anatomical context — so `--compare-pairs` requires a
FreeSurfer subject directory (found automatically, or named with `--fs-dir`)
even when the ribbon itself comes from fMRIPrep. The movie and montages do not.

The HTML report and TSV record the mask mode and voxel count. This setting
controls scoring, intensity standardization, informative slice selection,
and difference-map display. The A/B panels retain anatomical context.

Pairs are ranked by **1 − Pearson spatial correlation** across the selected
fixed 3D mask after anatomical-grid resampling. Each image is standardized by
its within-mask mean and population standard deviation, so uniform positive
intensity scaling and offsets do not affect ranking. No extra registration,
smoothing, or per-pair remasking is performed. Coverage loss stays in the
comparison as resampling fill zeros. Nonfinite or constant masked images
produce a clear error rather than an undefined score.

Each orientation shows the slice with the largest summed squared standardized
difference; ties favor the center of the brain. A/B share a −2 to +2 SD window.
Difference maps show B minus A, with a symmetric color window shared across
the selected pairs, based on the 98th percentile of absolute differences
throughout their full selected 3D masks. Display clipping does not change scores. A high score identifies
pattern changes, not their cause; repeat appearances of an outlying run are
retained. Temporary vectors are stored on disk and removed after scoring;
working memory is bounded by voxel blocks rather than all full volumes.

## Output names and reproducibility

Omit `-o` to use automatic BIDS-like names. `--output-dir PATH` selects the
output directory (default: current directory); `--movie-format mp4` selects MP4.
Names contain only BIDS entities shared by every selected input, followed by
`space-T1w`, a `desc-` label, and the artifact suffix. These are QC names, not
an assertion of a standardized BIDS derivative schema. `-o` still overrides the
exact movie path; companion files retain automatic names in its parent directory.
Conflicting explicit directory or format options are rejected. Older outputs
are left in place.

Every run saves a `*_desc-registrationQC_metrics.json`, or
`*_desc-cortexQC_metrics.json` when comparing (use `fullQC` for the full mask).
This records requested and effective parameters, the files each mask was built
from, source hashes and geometry,
software versions, frame windows and cuts, montage layouts, and output paths.
Comparison records include the complete distance matrix, pair rankings, image
rankings, normalization parameters, and viewer geometry without image payloads.

The comparison report lists images by their **mean 1 − r against every other
selected image**, excluding self-comparisons. The image TSV exports this table.

The offline report embeds full-resolution volumes for the top-ranked pairs.
Click any sagittal, coronal, or axial slice to move linked crosshairs; use the
sliders, mouse wheel, or arrow keys to step through the brain. Coordinates stay
fixed when switching pairs. Reset returns to the automatically selected
informative slices. A/B blink uses the current coordinates. The signed B − A
map uses the same fixed scale throughout the brain. Only outer empty padding
is cropped; the data are not downsampled. The viewer needs a browser supporting
`DecompressionStream`; the static informative-slice overview remains available
otherwise. No server, CDN, or network connection is required. More top pairs
can increase report size substantially; decoded volumes are limited to the
active pair.

## Scope

Only `space-T1w` boldrefs are supported. The cortical ribbon exists solely in
the subject's native anatomical space, so template spaces such as
`MNI152NLin2009cAsym` would require warping the ribbon, which this tool does
not do.

## Development

```bash
uv run pytest
```
