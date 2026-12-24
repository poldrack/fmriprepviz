import importlib
import io

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from fmriprepviz.comparison import compare_images


@pytest.fixture
def renderer():
    assert importlib.util.find_spec("fmriprepviz.comparison_render"), "pair renderer missing"
    return importlib.import_module("fmriprepviz.comparison_render")


def test_difference_uses_same_standardization_as_ranking(renderer, comparison_inputs):
    a = np.arange(64, dtype=float)
    b = a.copy()
    b[20:30] = 0
    refs, masks = comparison_inputs([a, b])
    result = compare_images(refs, masks)
    prepared = renderer.prepare_pair(refs, masks, result, result.pairs[0])
    expected_a = (a - a.mean()) / a.std()
    expected_b = (b - b.mean()) / b.std()
    np.testing.assert_allclose(prepared.a.get_fdata().ravel(), expected_a, atol=1e-7)
    np.testing.assert_allclose(prepared.b.get_fdata().ravel(), expected_b, atol=1e-7)
    difference = prepared.difference.get_fdata().ravel()
    np.testing.assert_allclose(difference, expected_b - expected_a, atol=1e-7)
    assert np.mean(difference ** 2) == pytest.approx(2 * result.pairs[0].distance)


def test_informative_cuts_maximize_masked_energy_in_world_coordinates(renderer):
    data = np.zeros((5, 6, 7))
    data[2, 3, 4] = 5
    data[0, 0, 0] = 1000  # outside the brain: must not select these cuts
    mask = np.ones(data.shape, dtype=np.uint8)
    mask[0, 0, 0] = 0
    affine = np.diag([-2., 3., 4., 1.])
    affine[:3, 3] = [10, -10, -20]
    cuts = renderer.select_difference_cuts(
        nib.Nifti1Image(data, affine), nib.Nifti1Image(mask, affine)
    )
    assert cuts == {"x": [6.], "y": [-1.], "z": [-4.]}


def test_pair_panels_and_blink_have_shared_geometry_and_finite_zero_window(
    renderer, comparison_inputs
):
    refs, masks = comparison_inputs([np.arange(64), np.arange(64)])
    result = compare_images(refs, masks)
    views, limit = renderer.render_comparisons(refs, masks, result, count=5)
    assert len(views) == 1
    assert np.isfinite(limit) and limit > 0
    view = views[0]
    assert view["grayscale_limits"] == [-2., 2.]
    assert view["difference_limits"] == [-limit, limit]
    sizes = []
    for key in ["overview", "a", "b"]:
        with Image.open(io.BytesIO(view[key])) as image:
            assert image.width >= 600
            sizes.append(image.size)
    assert sizes[1] == sizes[2]
    assert set(view["cuts"]) == {"x", "y", "z"}


def test_shared_difference_scale_across_pairs(renderer, comparison_inputs):
    a = np.arange(64, dtype=float)
    refs, masks = comparison_inputs([a, -a, np.roll(a, 3)])
    result = compare_images(refs, masks)
    views, limit = renderer.render_comparisons(refs, masks, result, count=2)
    assert len(views) == 2
    assert all(v["difference_limits"] == [-limit, limit] for v in views)


def test_identical_images_select_brain_slices_instead_of_empty_edge(renderer):
    data = np.zeros((9, 9, 9))
    mask = np.zeros((9, 9, 9), dtype=np.uint8)
    mask[2:7, 2:7, 2:7] = 1
    cuts = renderer.select_difference_cuts(
        nib.Nifti1Image(data, np.eye(4)), nib.Nifti1Image(mask, np.eye(4))
    )
    assert cuts == {"x": [4.], "y": [4.], "z": [4.]}


def test_permuted_anisotropic_grid_keeps_images_masks_and_spacing_aligned(renderer):
    from fmriprepviz.ribbon import BrainMasks
    grid = np.indices((5, 6, 7))
    data = (grid[0] * 100 + grid[1] * 10 + grid[2]).astype(float)
    affine = np.array([[0., -3, 0, 15], [2, 0, 0, -4], [0, 0, 4, -12], [0, 0, 0, 1]])
    mask = ((grid[0] > 0) & (grid[1] > 0) & (grid[2] > 0)).astype(np.uint8)
    image = nib.Nifti1Image(data, affine)
    mask_image = nib.Nifti1Image(mask, affine)
    prepared = renderer.PairImages(image, image, image, {"x": [6.], "y": [0.], "z": [0.]}, mask_image)
    slices = renderer._slice_arrays(prepared, BrainMasks(mask_image, mask_image))
    canonical = data.transpose(1, 0, 2)[::-1]
    canonical_mask = mask.transpose(1, 0, 2)[::-1] > 0
    for axis, (index, spacing) in enumerate([(2, (2., 4.)), (2, (3., 4.)), (3, (3., 2.))]):
        selector = [slice(None)] * 3
        selector[axis] = index
        expected = np.rot90(canonical[tuple(selector)])
        for field in ("a", "b", "difference"):
            np.testing.assert_allclose(slices[axis][field], expected)
        np.testing.assert_array_equal(slices[axis]["context"], np.rot90(canonical_mask[tuple(selector)]))
        np.testing.assert_array_equal(slices[axis]["ribbon"], slices[axis]["context"])
        assert slices[axis]["spacing"] == spacing


def test_cortical_difference_excludes_interior_and_uses_cortical_standardization(
    renderer, comparison_inputs
):
    from fmriprepviz.ribbon import BrainMasks
    a = np.arange(64, dtype=float) + 1
    b = a.copy()
    b[:32] = 1000 - a[:32]
    b[48:52] = 0
    refs, masks = comparison_inputs([a, b])
    ribbon = np.ones((4, 4, 4), dtype=np.uint8)
    ribbon[:2] = 0
    masks = BrainMasks(nib.Nifti1Image(ribbon, np.eye(4)), masks.filled)
    result = compare_images(refs, masks)
    prepared = renderer.prepare_pair(refs, masks, result, result.pairs[0])
    expected = ((b[32:] - b[32:].mean()) / b[32:].std()
                - (a[32:] - a[32:].mean()) / a[32:].std())
    diff = prepared.difference.get_fdata().ravel()
    np.testing.assert_array_equal(diff[:32], 0)
    np.testing.assert_allclose(diff[32:], expected, atol=1e-7)
    assert np.mean(diff[32:] ** 2) == pytest.approx(2 * result.pairs[0].distance)
    assert prepared.cuts["x"][0] >= 2
    sections = renderer._slice_arrays(prepared, masks)
    for section in sections:
        assert not np.any(section["comparison"] & ~section["ribbon"])
        assert section["context"].all()


def test_rendered_difference_window_can_match_full_volume_viewer(renderer, comparison_inputs):
    refs, masks = comparison_inputs([np.arange(64), -np.arange(64)])
    result = compare_images(refs, masks)
    views, limit = renderer.render_comparisons(refs,masks,result,1,difference_limit=3.25)
    assert limit == 3.25
    assert views[0]["difference_limits"] == [-3.25,3.25]


def test_oblique_static_difference_matches_displayed_b_minus_a(renderer, comparison_inputs):
    from fmriprepviz.ribbon import BrainMasks
    refs, _ = comparison_inputs([np.arange(64), np.arange(64)])
    affine = np.eye(4); affine[0, 1] = .4
    ribbon = np.ones((4,4,4), dtype=np.uint8); ribbon[:2] = 0
    filled = np.ones((4,4,4), dtype=np.uint8)
    masks = BrainMasks(nib.Nifti1Image(ribbon, affine), nib.Nifti1Image(filled, affine))
    for i, ref in enumerate(refs):
        data = np.arange(64, dtype=float).reshape(4,4,4)
        if i: data[:2] += 100
        nib.Nifti1Image(data, affine).to_filename(ref.path)
    result = compare_images(refs, masks)
    prepared = renderer.prepare_pair(refs, masks, result, result.pairs[0])
    for section in renderer._slice_arrays(prepared, masks):
        inside = section["comparison"]
        np.testing.assert_allclose(section["difference"][inside],
                                   (section["b"]-section["a"])[inside], atol=1e-6)
