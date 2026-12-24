"""Command-line entry point for fmriprepviz."""

from __future__ import annotations

import argparse
import json
import time
from PIL import Image
import sys
from pathlib import Path

import nibabel as nib
from nibabel.filebasedimages import ImageFileError
from nilearn.image.resampling import BoundingBoxError

from fmriprepviz.comparison import compare_images
from fmriprepviz.comparison_report import write_comparison_report
from fmriprepviz.cuts import DEFAULT_N_CUTS, select_cuts
from fmriprepviz.discovery import (
    DEFAULT_ORDER,
    SORT_ENTITIES_BY_ORDER,
    NoBoldRefsError,
    find_boldrefs,
)
from fmriprepviz.montage import montage_grid, write_montages
from fmriprepviz.movie import DEFAULT_FPS, FFmpegNotFoundError, write_movie
from fmriprepviz.render import NO_OVERLAP_MESSAGE, NoMaskOverlapError, render_frame
from fmriprepviz.ribbon import (
    BrainMasks,
    freesurfer_sources,
    load_filled_mask,
    load_ribbon_mask,
)
from fmriprepviz.viewer import write_html
from fmriprepviz.outputs import output_paths
from fmriprepviz.provenance import write_run_record

DEFAULT_DISPLAY_MODE = "xyz"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fmriprepviz",
        description=(
            "Build a flipbook movie of a subject's space-T1w BOLD reference "
            "images with the FreeSurfer white and pial surfaces overlaid in "
            "red, for assessing registration across sessions."
        ),
    )
    parser.add_argument("derivatives", type=Path, help="fMRIPrep derivatives root")
    parser.add_argument("--subject", required=True, help="subject label, without 'sub-'")
    parser.add_argument("--ses", nargs="+", help="restrict to these session labels")
    parser.add_argument("--task", nargs="+", help="restrict to these task labels")
    parser.add_argument("--run", nargs="+", help="restrict to these run labels")
    parser.add_argument(
        "--order", choices=tuple(SORT_ENTITIES_BY_ORDER), default=DEFAULT_ORDER,
        help=(
            "frame order: session first, or task/acquisition/run then session "
            "for comparing matching runs across sessions (default: session)"
        ),
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="exact movie path override; companions retain automatic BIDS-like names",
    )
    parser.add_argument("--output-dir", type=Path, help="output directory (default: current directory)")
    parser.add_argument("--movie-format", choices=("gif", "mp4"), help="movie format (default: gif)")
    parser.add_argument(
        "--fps", type=int, default=DEFAULT_FPS, help="frames per second"
    )
    parser.add_argument(
        "--n-cuts", type=int, default=DEFAULT_N_CUTS,
        help="number of cuts per orientation",
    )
    parser.add_argument(
        "--display-mode", default=DEFAULT_DISPLAY_MODE,
        help="orientations to show, as letters from x, y, z (default: xyz)",
    )
    parser.add_argument(
        "--cut-coords", nargs="+", type=float,
        help="explicit cut coordinates in mm; requires a single --display-mode",
    )
    parser.add_argument(
        "--fs-dir", type=Path,
        help="FreeSurfer subject directory containing mri/ribbon.mgz",
    )
    parser.add_argument(
        "--ribbon", type=Path,
        help=(
            "explicit cortical ribbon mask, already in the T1w space; "
            "overrides all automatic discovery"
        ),
    )
    parser.add_argument(
        "--fs-to-t1w-xfm", type=Path,
        help=(
            "fsnative-to-T1w transform (ITK .txt) to place FreeSurfer's "
            "ribbon.mgz in the T1w space; implies the FreeSurfer path"
        ),
    )
    parser.add_argument(
        "--montages", action="store_true",
        help="also write three session-by-run PNG montages with the same per-frame contrast as the movie",
    )
    parser.add_argument(
        "--compare-pairs", type=int, metavar="N",
        help="rank all spatial-pattern pairs and visualize the top N in a separate HTML report",
    )
    parser.add_argument(
        "--comparison-mask", choices=("cortex", "full"), default="cortex",
        help="comparison voxels: cortical ribbon (default) or full filled pial mask",
    )
    parser.add_argument(
        "--no-html", action="store_true", help="skip the HTML viewer"
    )
    parser.add_argument(
        "--no-upsample", action="store_true",
        help=(
            "show BOLD with nearest-neighbour (blocky, no interpolation) "
            "resampling instead of smooth linear resampling; the display "
            "grid is still pinned to the anatomy either way"
        ),
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args, list(sys.argv[1:] if argv is None else argv))
    except BoundingBoxError:
        # Must precede ValueError: BoundingBoxError subclasses it, and Python
        # matches except clauses in order, so the general clause below would
        # otherwise catch it first and print nilearn's raw wording instead.
        print(f"error: {NO_OVERLAP_MESSAGE}", file=sys.stderr)
        return 1
    except (RuntimeError, OSError, ValueError, ImageFileError) as error:
        # Every project-specific exception (NoBoldRefsError,
        # FreeSurferNotFoundError, FFmpegNotFoundError, NoMaskOverlapError,
        # ...) already subclasses RuntimeError, so this single clause covers
        # them along with: a plain RuntimeError such as movie.py's own
        # ffmpeg-failure message; OSError, for an unwritable -o location;
        # and nibabel's ImageFileError, for a truncated or corrupt boldref.
        print(f"error: {error}", file=sys.stderr)
        return 1


def _run(args, argv=None) -> int:
    started = time.perf_counter()
    _validate_fps(args.fps)
    if args.compare_pairs is not None and args.compare_pairs <= 0:
        raise ValueError("--compare-pairs must be positive.")
    refs = find_boldrefs(
        args.derivatives, args.subject, ses=args.ses, task=args.task, run=args.run,
        order=args.order,
    )
    if args.compare_pairs is not None and len(refs) < 2:
        raise ValueError("Pair comparison requires at least two BOLD references.")
    if args.montages:
        montage_grid(refs)
    if len(refs) == 1:
        print(
            "warning: only one frame was found, so the movie cannot show "
            "cross-session drift.",
            file=sys.stderr,
        )
    paths = output_paths(refs, output=args.output, output_dir=args.output_dir,
                         movie_format=args.movie_format, mask_mode=args.comparison_mask,
                         compare=args.compare_pairs is not None)
    mask = load_ribbon_mask(
        args.derivatives,
        args.subject,
        ribbon=args.ribbon,
        fs_dir=args.fs_dir,
        xfm=args.fs_to_t1w_xfm,
    )
    brain_masks = _load_brain_masks(args, mask)
    comparison = _compare_inputs(args, refs, brain_masks)
    cuts = _resolve_cuts(args, mask)
    frames, frame_records = _render_frames(refs, mask, cuts, upsample=not args.no_upsample)
    paths.movie.parent.mkdir(parents=True, exist_ok=True)
    write_movie(frames, paths.movie, fps=args.fps)
    outputs = {"movie": paths.movie}
    analysis = dict(frames=frame_records, montages={}, comparison=None)
    _write_companions(args, refs, mask, brain_masks, frames, comparison, paths, outputs, analysis)
    analysis["elapsed_seconds_before_provenance"] = time.perf_counter() - started
    sources = _mask_sources(args, mask, brain_masks)
    parameters = dict(requested=vars(args), effective=dict(
        output_dir=paths.movie.parent.resolve(), movie_format=paths.movie.suffix[1:],
        interpolation="nearest" if args.no_upsample else "linear",
        masks=sources, cuts=cuts, movie_window_percentiles=[2, 98],
        movie_window_mask="cortical ribbon", comparison_mask=args.comparison_mask,
        comparison_metric="1 - Pearson r", standardization_ddof=0,
        scoring_block_size=8192, storage_dtype="float32", accumulation_dtype="float64"))
    outputs["metrics"] = paths.metrics
    outputs = {key: str(path.resolve()) for key, path in outputs.items()}
    write_run_record(paths.metrics, refs, parameters, outputs, analysis,
                     ribbon_path=sources["ribbon"]["source"], argv=argv)
    for path in outputs.values():
        print(f"wrote {path}", file=sys.stderr)
    return 0


def _load_brain_masks(args, mask):
    """Add the filled brain mask, which only pair comparison needs.

    It exists solely in FreeSurfer's ribbon.mgz, so the movie and montages --
    which need the ribbon alone -- keep working without a FreeSurfer directory.
    """
    if args.compare_pairs is None:
        return None
    filled = load_filled_mask(
        args.derivatives, args.subject, reference=mask,
        fs_dir=args.fs_dir, xfm=args.fs_to_t1w_xfm,
    )
    return BrainMasks(ribbon=mask, filled=filled)


def _mask_sources(args, mask, brain_masks) -> dict:
    """The files each mask was built from, for the run record."""
    freesurfer = None
    if brain_masks is not None or mask.get_filename() is None:
        ribbon_path, xfm_path = freesurfer_sources(
            args.derivatives, args.subject, args.fs_dir, args.fs_to_t1w_xfm
        )
        freesurfer = dict(source=str(ribbon_path.resolve()),
                          fs_to_t1w_xfm=str(xfm_path.resolve()))
    # A ribbon read straight from a file is already in the T1w space; one
    # built in memory can only have come through the FreeSurfer path.
    ribbon = freesurfer if mask.get_filename() is None else dict(
        source=str(Path(mask.get_filename()).resolve()), fs_to_t1w_xfm=None)
    return dict(ribbon=ribbon, filled=freesurfer if brain_masks is not None else None)


def _write_companions(args, refs, mask, brain_masks, frames, comparison, paths, outputs, analysis):
    if not args.no_html:
        write_html(frames, [ref.label for ref in refs], paths.movie_html,
                   fps=args.fps, title=f"fmriprepviz sub-{args.subject}")
        outputs["movie_html"] = paths.movie_html
    if args.montages:
        for path in write_montages(refs, mask, paths.movie, upsample=not args.no_upsample):
            with Image.open(path) as image:
                metadata = json.loads(image.info["montage"])
            orientation = metadata["orientation"]
            analysis["montages"][orientation] = metadata
            outputs[f"montage_{orientation}"] = path
    if comparison is not None:
        artifacts = write_comparison_report(
            refs, brain_masks, comparison, paths.movie, args.compare_pairs,
            upsample=not args.no_upsample)
        outputs.update(zip(("comparisons", "pairs", "images"), artifacts.paths))
        analysis["comparison"] = artifacts.analysis


def _compare_inputs(args, refs, masks):
    if args.compare_pairs is None:
        return None
    print(f"comparing {len(refs)} spatial patterns using the {args.comparison_mask} mask",
          file=sys.stderr)
    comparison = compare_images(refs, masks, upsample=not args.no_upsample,
                                mask_mode=args.comparison_mask)
    print(f"ranked {len(comparison.pairs)} pairs in {comparison.elapsed_seconds:.1f}s; "
          f"temporary storage {comparison.temporary_bytes / 1048576:.1f} MiB (removed)",
          file=sys.stderr)
    return comparison


def _validate_fps(fps: int) -> None:
    if fps <= 0:
        raise ValueError(f"--fps must be positive, got {fps}.")


def _resolve_cuts(args, mask) -> dict[str, list[float]]:
    display_modes = tuple(args.display_mode)
    if args.cut_coords is None:
        return select_cuts(
            mask, n_cuts=args.n_cuts, display_modes=display_modes
        )
    if len(display_modes) != 1:
        raise ValueError(
            "--cut-coords applies to one orientation only; pass a single "
            "letter to --display-mode, for example --display-mode z."
        )
    return {display_modes[0]: list(args.cut_coords)}


def _render_frames(refs, mask, cuts, upsample: bool) -> tuple[list[bytes], list[dict]]:
    frames, records = [], []
    for index, ref in enumerate(refs, start=1):
        label = f"{index}/{len(refs)}  {ref.label}"
        print(f"rendering {label}", file=sys.stderr)
        metadata = dict(id=index - 1)
        records.append(metadata)
        frames.append(
            render_frame(
                nib.load(ref.path), mask, cuts, label, upsample=upsample,
                metadata=metadata,
            )
        )
    return frames, records
