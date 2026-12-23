"""Montages match GIF contrast and retain geometry and session/run placement."""
import importlib
import json

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from fmriprepviz.discovery import BoldRef


@pytest.fixture
def montage_module():
    from importlib.util import find_spec
    assert find_spec("fmriprepviz.montage") is not None, "montage feature is missing"
    return importlib.import_module("fmriprepviz.montage")


@pytest.fixture
def montage_inputs(tmp_path):
    shape = (24, 28, 32)
    affine = np.diag([1., 2., 3., 1.])
    pial = np.zeros(shape, dtype=np.uint8)
    pial[6:18, 8:20, 10:22] = 1
    ribbon = pial.copy()
    ribbon[9:15, 11:17, 13:19] = 0
    mask = nib.Nifti1Image(ribbon, affine)
    refs = []
    for ses, run, value in [("10", "10", 200.), ("2", "2", 50.), ("2", "10", 100.)]:
        path = tmp_path / f"ses-{ses}_run-{run}.nii.gz"
        gradient = 1 + np.indices(shape).sum(axis=0) / 100
        data = (pial * gradient * value).astype(np.float32)
        nib.Nifti1Image(data, affine).to_filename(path)
        refs.append(BoldRef(path, {"sub": "01", "ses": ses, "run": run, "task": "rest"}))
    return refs, mask


def test_per_frame_window_matches_gif_and_retains_tight_geometry(
    montage_module, montage_inputs, tmp_path
):
    refs, mask = montage_inputs
    paths = montage_module.write_montages(refs, mask, tmp_path / "qc.gif", upsample=False)
    assert {p.name for p in paths} == {
        "sub-01_task-rest_space-T1w_desc-sagittal_montage.png", "sub-01_task-rest_space-T1w_desc-coronal_montage.png", "sub-01_task-rest_space-T1w_desc-axial_montage.png"
    }
    for path in paths:
        with Image.open(path) as image:
            info = json.loads(image.info["montage"])
            pixels = np.asarray(image.convert("RGB"))
        assert info["sessions"] == ["2", "10"]
        assert info["runs"] == ["2", "10"]
        assert info["intensity_scaling"] == "per-frame brain percentiles (2, 98)"
        for ref in refs:
            data = nib.load(ref.path).get_fdata()
            expected = np.percentile(data[np.asarray(mask.dataobj) > 0], [2, 98])
            key = f"{ref.entities['ses']}/{ref.entities['run']}"
            assert info["intensity_limits"][key] == pytest.approx(expected)
        medians, red_boxes = [], []
        for ses, run in [("2", "2"), ("2", "10"), ("10", "10")]:
            x0, y0, x1, y1 = info["cells"][f"{ses}/{run}"]
            # In-tile labels intentionally cover the top of the anatomy.
            # Compare brightness and contour geometry below that annotation.
            tile = pixels[y0 + 18:y1, x0:x1]
            gray = (tile[..., 0] == tile[..., 1]) & (tile[..., 1] == tile[..., 2])
            medians.append(np.median(tile[..., 0][gray & (tile[..., 0] > 0)]))
            red = (tile[..., 0] > 100) & (tile[..., 1] < 50)
            ys, xs = np.where(red)
            red_boxes.append((xs.min(), ys.min(), xs.max(), ys.max()))
            assert (xs.max() - xs.min()) / tile.shape[1] > .65
            assert (ys.max() - ys.min()) / tile.shape[0] > .65
        assert medians == pytest.approx([medians[0]] * 3, abs=1)
        assert red_boxes[0] == red_boxes[1] == red_boxes[2]
        assert info["missing"] == ["10/2"]
        x0, y0, x1, y1 = info["cells"]["2/2"]
        ratios = {"sub-01_task-rest_space-T1w_desc-sagittal_montage.png": 2/3, "sub-01_task-rest_space-T1w_desc-coronal_montage.png": 1/3, "sub-01_task-rest_space-T1w_desc-axial_montage.png": 1/2}
        assert (x1-x0)/(y1-y0) == pytest.approx(ratios[path.name], abs=.03)


def test_ambiguous_cells_are_rejected_before_writing(montage_module, montage_inputs, tmp_path):
    refs, mask = montage_inputs
    duplicate = BoldRef(refs[0].path, dict(refs[0].entities, task="other"))
    with pytest.raises(ValueError, match="[Aa]mbiguous"):
        montage_module.write_montages(refs + [duplicate], mask, tmp_path / "qc.gif")
    assert not list(tmp_path.glob("*.png"))


def test_empty_inputs_are_rejected(montage_module, montage_inputs, tmp_path):
    _, mask = montage_inputs
    with pytest.raises(ValueError, match="[Nn]o"):
        montage_module.write_montages([], mask, tmp_path / "qc.gif")


def test_nonfinite_and_constant_zero_images_are_handled(montage_module, montage_inputs, tmp_path):
    refs, mask = montage_inputs
    image = nib.load(refs[0].path)
    data = np.zeros(image.shape, dtype=np.float32)
    data[0, 0, 0] = np.nan
    nib.Nifti1Image(data, image.affine).to_filename(refs[0].path)
    paths = montage_module.write_montages(refs[:1], mask, tmp_path / "zero.gif")
    assert len(paths) == 3
    for path in paths:
        with Image.open(path) as result:
            assert result.width > 0 and result.height > 0


@pytest.mark.parametrize("upsample", [True, False])
def test_windows_match_gif_on_the_t1w_grid(
    montage_module, derivatives, ribbon_mask, tmp_path, upsample
):
    """Computing windows on cropped slices or a different grid changes contrast."""
    from fmriprepviz.discovery import find_boldrefs
    from fmriprepviz.render import _prepare, _window

    refs = find_boldrefs(derivatives, "01", task=["rest"], run=["1"])
    paths = montage_module.write_montages(
        refs, ribbon_mask, tmp_path / "qc.gif", upsample=upsample
    )
    for path in paths:
        with Image.open(path) as image:
            info = json.loads(image.info["montage"])
        for ref in refs:
            display = _prepare(nib.load(ref.path), ribbon_mask, upsample)
            expected = _window(display, ribbon_mask)
            key = f"{ref.entities['ses']}/{ref.entities['run']}"
            assert info["intensity_limits"][key] == pytest.approx(expected)


def test_each_tile_has_visible_subject_session_run_label(
    montage_module, montage_inputs, tmp_path
):
    """A cropped cell must remain identifiable, even for a missing run."""
    refs, mask = montage_inputs
    affine = np.diag([5., 5., 5., 1.])
    mask = nib.Nifti1Image(np.asarray(mask.dataobj), affine)
    refs = [BoldRef(ref.path, dict(ref.entities, sub="07")) for ref in refs]
    for ref in refs:
        nib.Nifti1Image(np.zeros(mask.shape, dtype=np.float32), affine).to_filename(ref.path)
    paths = montage_module.write_montages(refs, mask, tmp_path / "labels.gif")
    expected = {
        "2/2": "sub-07 ses-2 run-2",
        "2/10": "sub-07 ses-2 run-10",
        "10/2": "sub-07 ses-10 run-2",
        "10/10": "sub-07 ses-10 run-10",
    }
    for path in paths:
        with Image.open(path) as image:
            info = json.loads(image.info["montage"])
            patches = []
            for key, box in info["cells"].items():
                tile = np.asarray(image.crop(box))
                patch = tile[:18]
                white = (patch[..., 0] > 150) & (patch[..., 1] > 150) & (patch[..., 2] > 150)
                assert white.any(), f"No visible label inside {key}"
                patches.append(patch.tobytes())
            assert len(set(patches)) == 4, "Every tile needs its own identifiers"
            assert info["cell_labels"] == expected


def test_sub_threshold_mask_values_do_not_widen_the_crop(
    montage_module, montage_inputs, tmp_path
):
    """A resampled ribbon is continuous; only its 0.5 level set is anatomy."""
    refs, mask = montage_inputs
    soft = np.asarray(mask.dataobj).astype(np.float32)
    soft[soft == 0] = 0.4
    soft_mask = nib.Nifti1Image(soft, mask.affine)

    def cells(ribbon, name):
        paths = montage_module.write_montages(refs, ribbon, tmp_path / name / "qc.gif")
        boxes = {}
        for path in paths:
            with Image.open(path) as image:
                boxes[path.name] = json.loads(image.info["montage"])["cells"]
        return boxes

    assert cells(soft_mask, "soft") == cells(mask, "binary")
