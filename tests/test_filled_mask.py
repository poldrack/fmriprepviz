"""The filled brain mask shares the ribbon's space, grid and transform."""

import nibabel as nib
import numpy as np
import pytest

from conftest import PIAL_RADIUS_MM, RIBBON_VOXEL_SIZE, _write_anat, _write_boldrefs
from fmriprepviz.ribbon import (
    MASK_THRESHOLD,
    FreeSurferNotFoundError,
    freesurfer_sources,
    load_filled_mask,
    load_ribbon_mask,
)

TOLERANCE_MM = 2 * RIBBON_VOXEL_SIZE


def _foreground_world(mask_img):
    ijk = np.argwhere(np.asarray(mask_img.dataobj) >= MASK_THRESHOLD)
    return nib.affines.apply_affine(mask_img.affine, ijk)


def test_filled_mask_covers_everything_inside_the_pial(derivatives, ribbon_mask):
    filled = load_filled_mask(derivatives, "01", reference=ribbon_mask)
    radii = np.linalg.norm(_foreground_world(filled), axis=1)
    assert radii.max() < PIAL_RADIUS_MM
    assert radii.max() > PIAL_RADIUS_MM - TOLERANCE_MM
    assert radii.min() < TOLERANCE_MM


def test_filled_mask_follows_the_fsnative_to_t1w_transform(derivatives_misaligned):
    """Read without the transform, the brain would sit 20 mm from the BOLD."""
    ribbon = load_ribbon_mask(derivatives_misaligned, "01")
    filled = load_filled_mask(derivatives_misaligned, "01", reference=ribbon)
    world = _foreground_world(filled)
    assert np.linalg.norm(world.mean(axis=0)) < TOLERANCE_MM
    assert np.linalg.norm(world, axis=1).max() < PIAL_RADIUS_MM + TOLERANCE_MM


def test_filled_mask_lands_on_the_reference_grid(derivatives):
    """A --ribbon on its own grid must still index the same voxels."""
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = -50.0
    reference = nib.Nifti1Image(np.zeros((50, 52, 54), dtype=np.uint8), affine)
    filled = load_filled_mask(derivatives, "01", reference=reference)
    assert filled.shape == reference.shape
    assert np.allclose(filled.affine, reference.affine)
    radii = np.linalg.norm(_foreground_world(filled), axis=1)
    assert PIAL_RADIUS_MM - 4.0 < radii.max() < PIAL_RADIUS_MM + 4.0


def test_filled_mask_contains_the_freesurfer_ribbon(
    derivatives_misaligned_fractional,
):
    root = derivatives_misaligned_fractional
    fs_dir = root / "sourcedata" / "freesurfer" / "sub-01"
    ribbon = load_ribbon_mask(root, "01", fs_dir=fs_dir)
    filled = load_filled_mask(root, "01", reference=ribbon, fs_dir=fs_dir)
    ribbon_data = np.asarray(ribbon.dataobj)
    filled_data = np.asarray(filled.dataobj)
    assert np.all(filled_data >= ribbon_data - 1e-6)
    assert (filled_data >= MASK_THRESHOLD).sum() > (ribbon_data >= MASK_THRESHOLD).sum()


def test_filled_mask_without_freesurfer_is_reported(tmp_path, monkeypatch):
    monkeypatch.delenv("SUBJECTS_DIR", raising=False)
    _write_boldrefs(tmp_path)
    _write_anat(tmp_path)
    ribbon = load_ribbon_mask(tmp_path, "01")
    with pytest.raises(FreeSurferNotFoundError, match="ribbon.mgz"):
        load_filled_mask(tmp_path, "01", reference=ribbon)


def test_freesurfer_sources_name_the_ribbon_and_the_transform(derivatives):
    ribbon_path, xfm_path = freesurfer_sources(derivatives, "01")
    fs_dir = derivatives / "sourcedata" / "freesurfer" / "sub-01"
    assert ribbon_path == fs_dir / "mri" / "ribbon.mgz"
    assert xfm_path.name == "sub-01_from-fsnative_to-T1w_mode-image_xfm.txt"


def test_explicit_transform_is_the_one_reported(derivatives, tmp_path):
    explicit = tmp_path / "custom_xfm.txt"
    _, xfm_path = freesurfer_sources(derivatives, "01", xfm=explicit)
    assert xfm_path == explicit
