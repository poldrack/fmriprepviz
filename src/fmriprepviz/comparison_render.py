"""Explain ranked pairs with standardized images and signed difference slices."""

from dataclasses import dataclass
import io
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nilearn.image import reorder_img

from fmriprepviz.comparison import comparison_mask, input_label
from fmriprepviz.montage import _resample
from fmriprepviz.render import _prepare

MODES = ("x", "y", "z")
NAMES = ("Sagittal", "Coronal", "Axial")


@dataclass(frozen=True)
class PairImages:
    a: nib.Nifti1Image
    b: nib.Nifti1Image
    difference: nib.Nifti1Image
    cuts: dict
    mask: nib.Nifti1Image


def select_difference_cuts(difference, mask):
    target = reorder_img(mask, resample="nearest", copy_header=True)
    values = np.asarray(_resample(difference, target, "linear").dataobj)
    inside = np.asarray(target.dataobj) > 0
    energy = np.where(inside, values ** 2, 0.)
    cuts = {}
    for axis, mode in enumerate(MODES):
        totals = energy.sum(axis=tuple(i for i in range(3) if i != axis))
        occupied = inside.any(axis=tuple(i for i in range(3) if i != axis))
        candidates = np.flatnonzero(occupied & (totals == totals[occupied].max()))
        center = np.flatnonzero(occupied).mean()
        index = int(candidates[np.argmin(np.abs(candidates - center))])
        voxel = np.zeros(3)
        voxel[axis] = index
        cuts[mode] = [float(nib.affines.apply_affine(target.affine, voxel)[axis])]
    return cuts


def prepare_pair(refs, masks, result, pair, upsample=True):
    inside = comparison_mask(masks, result.mask_mode)
    pial = np.asarray(masks.pial.dataobj) > 0
    mask = nib.Nifti1Image(inside.astype(np.uint8), masks.pial.affine)
    images = []
    for index in (pair.left, pair.right):
        display = _prepare(nib.load(refs[index].path), masks.pial, upsample)
        values = (np.asarray(display.dataobj, dtype=float) - result.means[index]) / result.scales[index]
        images.append(nib.Nifti1Image(np.where(pial, values, 0.), masks.pial.affine))
    # Match the interactive viewer: interpolate A/B onto the RAS display grid
    # before applying the nearest-neighbour comparison mask.
    target = reorder_img(masks.pial, resample="nearest", copy_header=True)
    display_mask = np.asarray(_resample(mask, target, "nearest").dataobj) > 0
    a, b = [np.asarray(_resample(img, target, "linear").dataobj) for img in images]
    difference = nib.Nifti1Image(np.where(display_mask, b - a, 0.), target.affine)
    return PairImages(*images, difference, select_difference_cuts(difference, mask), mask)


def _slice_arrays(prepared, masks):
    target = reorder_img(masks.pial, resample="nearest", copy_header=True)
    volumes = {name: np.asarray(_resample(img, target, "linear").dataobj)
               for name, img in [("a", prepared.a), ("b", prepared.b),
                                 ("difference", prepared.difference)]}
    volumes["pial"] = np.asarray(target.dataobj) > 0
    volumes["comparison"] = np.asarray(_resample(prepared.mask, target, "nearest").dataobj) > 0
    volumes["white"] = np.asarray(_resample(masks.white, target, "nearest").dataobj) > 0
    slices = []
    for axis, mode in enumerate(MODES):
        index = round((prepared.cuts[mode][0] - target.affine[axis, 3]) / target.affine[axis, axis])
        selector = [slice(None)] * 3
        selector[axis] = index
        section = {name: np.rot90(data[tuple(selector)]).copy() for name, data in volumes.items()}
        section["spacing"] = tuple(target.header.get_zooms()[i] for i in range(3) if i != axis)
        slices.append(section)
    return slices


def _draw_slice(axis, section, field, limit):
    mask = section["comparison"] if field == "difference" else section["pial"]
    data = np.ma.masked_where(~mask, section[field])
    height, width = data.shape
    sx, sy = section["spacing"]
    extent = (0, width * sx, 0, height * sy)
    difference = field == "difference"
    artist = axis.imshow(data, origin="upper", extent=extent,
                         cmap="RdBu_r" if difference else "gray",
                         vmin=-limit if difference else -2.,
                         vmax=limit if difference else 2., interpolation="nearest")
    for name in ("white", "pial"):
        mask = section[name]
        if mask.any() and not mask.all():
            axis.contour(mask, levels=[.5], colors="red" if not difference else "#888888",
                         linewidths=.45, origin="upper", extent=extent)
    axis.set_facecolor("black")
    axis.set_xticks([])
    axis.set_yticks([])
    return artist


def _panel_title(mode, name, coordinate, field):
    direction = "P left / A right" if mode == "x" else "L left / R right"
    label = {"a": "A", "b": "B", "difference": "B − A"}[field]
    return f"{label} · {name} {mode}={coordinate:g} mm\n{direction}"


def _render_panel(slices, cuts, fields, title, limit):
    figure, axes = plt.subplots(len(fields), 3, squeeze=False,
                                figsize=(12, 3.5 * len(fields) + 1), dpi=100,
                                facecolor="#111111")
    try:
        for row, field in enumerate(fields):
            for col, (mode, name, section) in enumerate(zip(MODES, NAMES, slices)):
                artist = _draw_slice(axes[row, col], section, field, limit)
                axes[row, col].set_title(_panel_title(mode, name, cuts[mode][0], field),
                                         color="white", fontsize=9)
        figure.suptitle(textwrap.fill(title, 135), color="white", fontsize=10, y=.99)
        figure.subplots_adjust(left=.02, right=.9, top=.84 if len(fields) == 1 else .92,
                               bottom=.06, hspace=.28, wspace=.08)
        if "difference" in fields:
            color_axis = figure.add_axes([.93, .09, .015, .2])
            bar = figure.colorbar(artist, cax=color_axis)
            bar.set_label("B − A (within-mask SD units)", color="white", fontsize=9)
            bar.ax.tick_params(colors="white", labelsize=8)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", facecolor=figure.get_facecolor())
        return buffer.getvalue()
    finally:
        plt.close(figure)


def _collect_views(refs, masks, result, count, upsample):
    views = []
    for pair in result.pairs[:count]:
        prepared = prepare_pair(refs, masks, result, pair, upsample)
        views.append(dict(pair=pair, cuts=prepared.cuts, slices=_slice_arrays(prepared, masks)))
    return views


def render_comparisons(refs, masks, result, count, upsample=True, difference_limit=None):
    if count <= 0:
        raise ValueError("The comparison count must be positive.")
    collected = _collect_views(refs, masks, result, count, upsample)
    values = np.concatenate([np.abs(section["difference"][section["comparison"]])
                             for view in collected for section in view["slices"]])
    limit = difference_limit if difference_limit is not None else (float(np.percentile(values, 98)) if values.size else 0.)
    limit = limit if limit > 1e-7 else 1.
    rendered = []
    for rank, view in enumerate(collected, 1):
        pair = view["pair"]
        title = (f"#{rank} | A: {input_label(refs[pair.left])} | "
                 f"B: {input_label(refs[pair.right])} | r={pair.correlation:.6f}, "
                 f"1-r={pair.distance:.6f}")
        images = {name: _render_panel(view["slices"], view["cuts"], fields, title, limit)
                  for name, fields in [("overview", ("a", "b", "difference")),
                                       ("a", ("a",)), ("b", ("b",))]}
        rendered.append(dict(images, left=pair.left, right=pair.right, rank=rank,
                             correlation=pair.correlation, distance=pair.distance,
                             cuts=view["cuts"], grayscale_limits=[-2., 2.],
                             difference_limits=[-limit, limit]))
    return rendered, limit
