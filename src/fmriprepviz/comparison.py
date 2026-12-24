"""Rank full-volume BOLD spatial patterns using bounded-memory correlations."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import nibabel as nib
import numpy as np

from fmriprepviz.render import _prepare
from fmriprepviz.ribbon import MASK_THRESHOLD


@dataclass(frozen=True)
class PairScore:
    left: int
    right: int
    correlation: float

    @property
    def distance(self):
        return 1.0 - self.correlation


@dataclass(frozen=True)
class ComparisonResult:
    correlations: np.ndarray
    pairs: list[PairScore]
    means: np.ndarray
    scales: np.ndarray
    temporary_bytes: int
    elapsed_seconds: float
    mask_mode: str
    mask_voxels: int


def input_label(ref):
    subject = ref.entities.get("sub")
    return " ".join(part for part in (f"sub-{subject}" if subject else "", ref.label) if part)


def comparison_mask(masks, mode="cortex"):
    """Select the cortical ribbon (cortex) or everything inside the pial (full)."""
    sources = {"cortex": masks.ribbon, "full": masks.filled}
    if mode not in sources:
        raise ValueError(f"Unknown comparison mask {mode!r}; use cortex or full.")
    inside = _foreground(sources[mode])
    if not inside.any():
        raise ValueError(f"The {mode} comparison mask contains no voxels.")
    return inside


def context_mask(masks):
    """Voxels shown in the A/B panels: the whole brain, whatever is scored.

    The ribbon is included explicitly because it can come from fMRIPrep while
    the filled mask comes from FreeSurfer, and a scored voxel must never be
    blanked by a boundary the two derivations drew a fraction apart.
    """
    return _foreground(masks.filled) | _foreground(masks.ribbon)


def _foreground(mask_img):
    return np.asarray(mask_img.dataobj) >= MASK_THRESHOLD


def _standardize(ref, masks, inside, upsample):
    display = _prepare(nib.load(ref.path), masks.ribbon, upsample)
    values = np.asarray(display.dataobj, dtype=np.float64)[inside]
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite brain intensities in {input_label(ref)} ({ref.path}).")
    mean, scale = float(values.mean()), float(values.std())
    if scale == 0 or not np.isfinite(scale):
        raise ValueError(f"Zero or invalid brain variance in {input_label(ref)} ({ref.path}).")
    return (values - mean) / scale, mean, scale


def _fill_vectors(vectors, refs, masks, inside, upsample):
    means, scales = [], []
    for index, ref in enumerate(refs):
        standardized, mean, scale = _standardize(ref, masks, inside, upsample)
        vectors[index] = standardized
        means.append(mean)
        scales.append(scale)
    vectors.flush()
    return np.asarray(means), np.asarray(scales)


def _correlation_matrix(vectors, block_size):
    count, voxels = vectors.shape
    gram = np.zeros((count, count), dtype=np.float64)
    for start in range(0, voxels, block_size):
        block = np.asarray(vectors[:, start:start + block_size], dtype=np.float64)
        gram += block @ block.T
    norms = np.sqrt(np.diag(gram))
    correlations = np.clip(gram / np.outer(norms, norms), -1., 1.)
    np.fill_diagonal(correlations, 1.)
    return correlations


def _rank_pairs(correlations):
    count = len(correlations)
    pairs = [PairScore(i, j, float(correlations[i, j]))
             for i in range(count) for j in range(i + 1, count)]
    return sorted(pairs, key=lambda pair: (-pair.distance, pair.left, pair.right))


def compare_images(refs, masks, upsample=True, block_size=8192, temp_dir=None,
                   mask_mode="cortex"):
    """Compare all unordered pairs on the fixed cortical ribbon by default.

    Temporary float32 standardized vectors live on disk; float64 blockwise
    accumulation bounds working memory and limits rounding error. Fill zeros
    from limited fields of view remain part of the fixed-mask comparison.
    """
    start = perf_counter()
    if len(refs) < 2:
        raise ValueError("Pair comparison requires at least two BOLD references.")
    if block_size <= 0:
        raise ValueError("Comparison block size must be positive.")
    inside = comparison_mask(masks, mask_mode)
    voxels = int(inside.sum())
    shape = (len(refs), voxels)
    with TemporaryDirectory(prefix="fmriprepviz-pairs-", dir=temp_dir) as directory:
        vectors = np.memmap(Path(directory) / "vectors.dat", mode="w+",
                            dtype=np.float32, shape=shape)
        try:
            means, scales = _fill_vectors(vectors, refs, masks, inside, upsample)
            correlations = _correlation_matrix(vectors, block_size)
        finally:
            vectors._mmap.close()
    return ComparisonResult(correlations, _rank_pairs(correlations), means, scales,
                            len(refs) * voxels * 4, perf_counter() - start, mask_mode, voxels)


def rank_images(correlations):
    """Mean distance to every other image, excluding self comparisons."""
    count = len(correlations)
    if count < 2:
        raise ValueError("Image ranking requires at least two images.")
    distances = 1. - correlations
    means = (distances.sum(axis=1) - np.diag(distances)) / (count - 1)
    order = sorted(range(count), key=lambda index: (-means[index], index))
    return [dict(rank=rank, index=index, mean_distance=float(means[index]),
                 comparisons=count - 1) for rank, index in enumerate(order, 1)]
