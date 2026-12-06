"""Portable cropped RAS volumes for offline slice exploration."""
import base64
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib import colormaps
import nibabel as nib
import numpy as np
from nilearn.image import reorder_img

from fmriprepviz.comparison import comparison_mask
from fmriprepviz.montage import _resample
from fmriprepviz.render import _prepare


def pack_array(data, dtype):
    raw = np.asarray(data, dtype=dtype).tobytes(order="F")
    return base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode("ascii")


def _viewer_grid(masks, mode):
    target = reorder_img(masks.pial, resample="nearest", copy_header=True)
    pial = np.asarray(target.dataobj) > 0
    positions = np.argwhere(pial)
    low = np.maximum(positions.min(axis=0) - 1, 0)
    high = np.minimum(positions.max(axis=0) + 2, pial.shape)
    crop = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
    affine = target.affine.copy()
    affine[:3, 3] = nib.affines.apply_affine(target.affine, low)
    selected = nib.Nifti1Image(comparison_mask(masks, mode).astype(np.uint8), masks.pial.affine)
    arrays = dict(pial=pial[crop],
                  white=np.asarray(_resample(masks.white, target, "nearest").dataobj)[crop] > 0,
                  comparison=np.asarray(_resample(selected, target, "nearest").dataobj)[crop] > 0)
    grid = dict(shape=list(arrays["pial"].shape), affine=affine.tolist(),
                order="F", dtype="<f4", mask_dtype="u1", compression="gzip",
                crop_origin_voxel=low.tolist(), orientation="RAS")
    return target, crop, arrays, grid


def _pack_images(refs, masks, result, selected, target, crop, vectors, upsample):
    inside = comparison_mask(masks, result.mask_mode)
    pial = np.asarray(masks.pial.dataobj) > 0
    packed = {}
    for row, index in enumerate(selected):
        display = _prepare(nib.load(refs[index].path), masks.pial, upsample)
        data = (np.asarray(display.dataobj, dtype=float) - result.means[index]) / result.scales[index]
        vectors[row] = data[inside]
        image = nib.Nifti1Image(np.where(pial, data, 0.), masks.pial.affine)
        canonical = np.asarray(_resample(image, target, "linear").dataobj)[crop]
        packed[str(index)] = pack_array(canonical, "<f4")
    return packed


def _difference_window(vectors, pairs, selected, directory):
    lookup = {index: row for row, index in enumerate(selected)}
    size = len(pairs) * vectors.shape[1]
    values = np.memmap(Path(directory) / "differences.dat", mode="w+", dtype="float32", shape=(size,))
    try:
        for row, pair in enumerate(pairs):
            start = row * vectors.shape[1]
            values[start:start + vectors.shape[1]] = np.abs(
                vectors[lookup[pair.right]] - vectors[lookup[pair.left]])
        limit = float(np.percentile(values, 98, overwrite_input=True))
    finally:
        values._mmap.close()
    return limit if limit > 1e-7 else 1.


def build_volume_bundle(refs, masks, result, count, upsample=True):
    if count <= 0:
        raise ValueError("The comparison count must be positive.")
    pairs = result.pairs[:count]
    selected = sorted({index for pair in pairs for index in (pair.left, pair.right)})
    target, crop, arrays, grid = _viewer_grid(masks, result.mask_mode)
    with TemporaryDirectory(prefix="fmriprepviz-viewer-") as directory:
        vectors = np.memmap(Path(directory) / "vectors.dat", mode="w+", dtype="float32",
                            shape=(len(selected), result.mask_voxels))
        try:
            volumes = _pack_images(refs, masks, result, selected, target, crop, vectors, upsample)
            limit = _difference_window(vectors, pairs, selected, directory)
        finally:
            vectors._mmap.close()
    palette = (colormaps["RdBu_r"](np.linspace(0, 1, 256))[:, :3] * 255).round().astype(int).tolist()
    return dict(difference_palette=palette, grid=grid, masks={key: pack_array(value, "u1") for key, value in arrays.items()},
                volumes=volumes, difference_limit=limit,
                temporary_bytes=(len(selected) + len(pairs)) * result.mask_voxels * 4)
