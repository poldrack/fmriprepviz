"""Compact session-by-run montages with the same contrast as GIF frames."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nilearn.image import reorder_img, resample_to_img
from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

from fmriprepviz.outputs import output_paths
from fmriprepviz.render import _prepare, _window
from fmriprepviz.ribbon import MASK_THRESHOLD

ORIENTATIONS = {"x": "sagittal", "y": "coronal", "z": "axial"}
PIXELS_PER_MM = 2
GAP = 2


@dataclass(frozen=True)
class SlicePlane:
    selector: tuple
    ribbon: np.ndarray
    spacing: tuple[float, float]
    coordinate: float

    def extract(self, data):
        return np.rot90(data[self.selector])


def _natural(value):
    return tuple((0, int(s)) if s.isdigit() else (1, s)
                 for s in re.split(r"(\d+)", value))


def montage_grid(refs):
    """Validate a unique image per cell before rendering or writing anything."""
    if not refs:
        raise ValueError("No BOLD references for montages.")
    cells = {}
    for ref in refs:
        key = (ref.entities.get("ses", "none"), ref.entities.get("run", "none"))
        if key in cells:
            raise ValueError(
                f"Ambiguous montage cell ses-{key[0]} run-{key[1]}: "
                f"{cells[key].label!r} and {ref.label!r}. "
                "Use --task/--ses/--run to select unique cells; "
                "multiple acquisitions or echoes per cell are not supported."
            )
        cells[key] = ref
    sessions = sorted({key[0] for key in cells}, key=_natural)
    runs = sorted({key[1] for key in cells}, key=_natural)
    return sessions, runs, cells


def _resample(img, target, interpolation):
    return resample_to_img(img, target, interpolation=interpolation,
                           force_resample=True, copy_header=True)


def _planes(ribbon_mask):
    # Axis-aligned RAS coordinates also handle a T1w grid stored in another
    # voxel order. The ribbon's outer edge is the pial, so its bounding box is
    # the brain's.
    target = reorder_img(ribbon_mask, resample="nearest", copy_header=True)
    ribbon = np.asarray(target.dataobj) >= MASK_THRESHOLD
    occupied = np.argwhere(ribbon)
    if not occupied.size:
        raise ValueError("No anatomy in the ribbon mask for montage cropping.")
    center = np.rint((occupied.min(axis=0) + occupied.max(axis=0)) / 2).astype(int)
    planes = {}
    for axis, mode in enumerate(ORIENTATIONS):
        selector = [slice(None)] * 3
        selector[axis] = int(center[axis])
        section = ribbon[tuple(selector)]
        positions = np.argwhere(section)
        if not positions.size:
            raise ValueError(f"No anatomy at the central {mode} slice.")
        remaining = [i for i in range(3) if i != axis]
        for j, dimension in enumerate(remaining):
            low = max(0, int(positions[:, j].min()) - 1)
            high = min(ribbon.shape[dimension], int(positions[:, j].max()) + 2)
            selector[dimension] = slice(low, high)
        selector = tuple(selector)
        spacing = tuple(float(target.header.get_zooms()[i]) for i in remaining)
        coordinate = float(nib.affines.apply_affine(target.affine, center)[axis])
        planes[mode] = SlicePlane(selector, np.rot90(ribbon[selector]),
                                  spacing, coordinate)
    return target, planes


def _collect_slices(cells, target, planes, upsample, ribbon_mask):
    slices, limits = {}, {}
    for key, ref in cells.items():
        source = nib.load(ref.path)
        # Match the movie's window on its native anatomical grid, before
        # montage cropping or axis reordering can change the distribution.
        display = _prepare(source, ribbon_mask, upsample)
        limits[key] = _window(display, ribbon_mask)
        img = _resample(source, target, "linear" if upsample else "nearest")
        data = np.asarray(img.dataobj)
        slices[key] = {
            mode: plane.extract(data).copy() for mode, plane in planes.items()
        }
    return slices, limits


def _tile(section, plane, limits):
    height, width = section.shape
    sx, sy = plane.spacing
    size = (max(1, round(width * sx * PIXELS_PER_MM)),
            max(1, round(height * sy * PIXELS_PER_MM)))
    figure = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100,
                         facecolor="black")
    try:
        axis = figure.add_axes([0, 0, 1, 1])
        axis.imshow(np.ma.masked_invalid(section), cmap="gray", origin="upper",
                    vmin=limits[0], vmax=limits[1], interpolation="nearest", aspect="auto")
        # The ribbon is a gray-matter sheet, so this one level set traces the
        # white surface along its inner edge and the pial along its outer.
        if plane.ribbon.any() and not plane.ribbon.all():
            axis.contour(plane.ribbon, levels=[MASK_THRESHOLD], colors="red",
                         linewidths=.6)
        axis.set_xlim(-.5, width - .5)
        axis.set_ylim(height - .5, -.5)
        axis.set_axis_off()
        figure.canvas.draw()
        return Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
    finally:
        plt.close(figure)


def _cell_labels(cells, sessions, runs):
    subject = next(iter(cells.values())).entities.get("sub")
    prefix = f"sub-{subject} " if subject else ""
    return {f"{ses}/{run}": f"{prefix}ses-{ses} run-{run}"
            for ses in sessions for run in runs}


def _draw_cell_label(draw, box, label):
    x0, y0, x1, _ = box
    size = 11
    font = ImageFont.load_default(size=size)
    while font.getlength(label) > x1 - x0 - 8 and size > 1:
        size -= 1
        font = ImageFont.load_default(size=size)
    draw.text((x0 + 3, y0 + 3), label, font=font, anchor="lt",
              fill="white", stroke_width=1, stroke_fill="black")


def _compose(mode, plane, slices, sessions, runs, limits, labels):
    tiles = {key: _tile(value[mode], plane, limits[key]) for key, value in slices.items()}
    width, height = next(iter(tiles.values())).size
    font = ImageFont.load_default(size=14)
    row_width = max(round(font.getlength(f"ses-{s}")) for s in sessions) + 8
    column_width = max(width, max(round(font.getlength(f"run-{r}")) for r in runs) + 8)
    header = 50
    title = (f"{ORIENTATIONS[mode]}  {mode}={plane.coordinate:g} mm | "
             "per-frame brain percentiles (2, 98), matching GIF | "
             + ("P left / A right" if mode == "x" else "L left / R right"))
    canvas = Image.new("RGB", (max(row_width + len(runs) * (column_width + GAP),
                                    round(font.getlength(title)) + 8),
                               header + len(sessions) * (height + GAP)), "black")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), title, fill="white", font=font)
    boxes, missing = {}, []
    for col, run in enumerate(runs):
        draw.text((row_width + col * (column_width + GAP), 28), f"run-{run}", font=font)
    for row, ses in enumerate(sessions):
        y = header + row * (height + GAP)
        draw.text((4, y + height // 2), f"ses-{ses}", font=font, anchor="lm")
        for col, run in enumerate(runs):
            x = row_width + col * (column_width + GAP) + (column_width - width) // 2
            key = f"{ses}/{run}"
            boxes[key] = [x, y, x + width, y + height]
            if (ses, run) in tiles:
                canvas.paste(tiles[ses, run], (x, y))
            else:
                missing.append(key)
                draw.text((x + width // 2, y + height // 2), "missing", font=font,
                          fill="gray", anchor="mm")
            _draw_cell_label(draw, boxes[key], labels[key])
    metadata = dict(sessions=sessions, runs=runs, cells=boxes, missing=missing,
                    cell_labels=labels,
                    intensity_limits={f"{ses}/{run}": window
                                      for (ses, run), window in limits.items()},
                    intensity_scaling="per-frame brain percentiles (2, 98)",
                    orientation=ORIENTATIONS[mode],
                    coordinate_mm=plane.coordinate)
    return canvas, metadata


def write_montages(refs, ribbon_mask, output, upsample=True):
    """Write three PNGs next to output using each corresponding GIF window.

    Cropping uses the ribbon's shared bounding box with one voxel of padding
    per slice. Brain-external tissue is intentionally excluded. Only 2D slices
    are retained between volumes, keeping memory independent of volume count.
    """
    sessions, runs, cells = montage_grid(refs)
    target, planes = _planes(ribbon_mask)
    slices, limits = _collect_slices(cells, target, planes, upsample, ribbon_mask)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    labels = _cell_labels(cells, sessions, runs)
    for mode, plane in planes.items():
        canvas, metadata = _compose(mode, plane, slices, sessions, runs, limits, labels)
        path = output_paths(refs, output=output).montages[ORIENTATIONS[mode]]
        info = PngInfo()
        info.add_text("montage", json.dumps(metadata))
        canvas.save(path, pnginfo=info)
        paths.append(path)
    return paths
