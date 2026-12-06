"""BIDS-like artifact names derived from entities shared by selected inputs."""
from dataclasses import dataclass
from pathlib import Path
import re

ENTITY_ORDER = ("sub", "ses", "task", "acq", "ce", "rec", "dir", "run", "echo", "part")


@dataclass(frozen=True)
class OutputPaths:
    movie: Path
    movie_html: Path
    montages: dict[str, Path]
    comparisons: Path
    pairs: Path
    images: Path
    metrics: Path


def common_prefix(refs):
    subjects = {ref.entities.get("sub") for ref in refs}
    if not refs or len(subjects) != 1 or None in subjects:
        raise ValueError("Output naming requires one known subject across all inputs.")
    parts = []
    for key in ENTITY_ORDER:
        values = {ref.entities.get(key) for ref in refs}
        if len(values) == 1 and None not in values:
            value = next(iter(values))
            if not re.fullmatch(r"[A-Za-z0-9]+", value):
                raise ValueError(f"Invalid BIDS entity {key}-{value!r} for output naming.")
            parts.append(f"{key}-{value}")
    return "_".join(parts + ["space-T1w"])


def _location(output, output_dir, movie_format):
    if output is not None:
        output = Path(output)
        extension = output.suffix.lower().lstrip(".")
        if output_dir is not None and Path(output_dir).resolve() != output.parent.resolve():
            raise ValueError("--output-dir conflicts with the explicit --output path.")
        if movie_format is not None and movie_format != extension:
            raise ValueError("--movie-format conflicts with the explicit --output extension.")
        directory, movie_format = output.parent, extension
    else:
        directory, movie_format = Path(output_dir or "."), movie_format or "gif"
    if movie_format not in ("gif", "mp4"):
        raise ValueError("Movie format must be gif or mp4.")
    return directory, movie_format


def output_paths(refs, output=None, output_dir=None, movie_format=None,
                 mask_mode="cortex", compare=False):
    directory, extension = _location(output, output_dir, movie_format)
    prefix = common_prefix(refs)
    def name(description, suffix, ext):
        return directory / f"{prefix}_desc-{description}_{suffix}.{ext}"
    return OutputPaths(
        Path(output) if output is not None else name("registration", "movie", extension),
        name("registration", "report", "html"),
        {mode: name(mode, "montage", "png") for mode in ("sagittal", "coronal", "axial")},
        name(f"{mask_mode}Comparison", "report", "html"),
        name(f"{mask_mode}Pairwise", "scores", "tsv"),
        name(f"{mask_mode}Images", "scores", "tsv"),
        name(f"{mask_mode}QC" if compare else "registrationQC", "metrics", "json"),
    )
