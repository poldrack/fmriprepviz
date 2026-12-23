"""Full-volume spatial correlation, independently checked with small arrays."""
import importlib

import nibabel as nib
import numpy as np
import pytest

from fmriprepviz.discovery import BoldRef
from fmriprepviz.ribbon import BrainMasks


@pytest.fixture
def comparison():
    assert importlib.util.find_spec("fmriprepviz.comparison"), "comparison feature missing"
    return importlib.import_module("fmriprepviz.comparison")




def test_analytical_correlations_and_unique_ranked_pairs(comparison, comparison_inputs):
    a = np.tile([-1., 1.], 32)
    b = np.tile([-1., -1., 1., 1.], 16)
    refs, masks = comparison_inputs([a, 7 * a + 100, b, -a])
    result = comparison.compare_images(refs, masks, block_size=7)
    expected = [[1, 1, 0, -1], [1, 1, 0, -1], [0, 0, 1, 0], [-1, -1, 0, 1]]
    np.testing.assert_allclose(result.correlations, expected, atol=1e-7)
    assert [(p.left, p.right) for p in result.pairs] == [
        (0, 3), (1, 3), (0, 2), (1, 2), (2, 3), (0, 1)
    ]
    assert [p.distance for p in result.pairs] == pytest.approx([2, 2, 1, 1, 1, 0])
    assert result.temporary_bytes == 4 * 64 * 4


@pytest.mark.parametrize("block_size", [1, 13, 1000])
def test_block_scores_match_independent_reference(comparison, comparison_inputs, block_size):
    rng = np.random.default_rng(17)
    vectors = rng.normal(size=(5, 64)).astype(np.float32)
    refs, masks = comparison_inputs(vectors)
    result = comparison.compare_images(refs, masks, block_size=block_size)
    np.testing.assert_allclose(result.correlations, np.corrcoef(vectors), atol=1e-7)
    np.testing.assert_allclose(result.means, vectors.mean(axis=1, dtype=np.float64))
    np.testing.assert_allclose(result.scales, vectors.std(axis=1, dtype=np.float64))


def test_dropout_and_displacement_change_spatial_scores(comparison, comparison_inputs):
    a = np.arange(64, dtype=float).reshape(4, 4, 4) + 10
    dropout = a.copy()
    dropout[1:3, 1:3] = 0
    shifted = np.roll(a, 1, axis=0)
    refs, masks = comparison_inputs([a, a * 3 + 200, dropout, shifted])
    result = comparison.compare_images(refs, masks)
    assert result.correlations[0, 1] == pytest.approx(1)
    assert result.correlations[0, 2] < .95
    assert result.correlations[0, 3] < .95


@pytest.mark.parametrize("upsample", [True, False])
def test_missing_field_of_view_stays_in_fixed_mask(comparison, comparison_inputs, upsample):
    a = np.arange(64, dtype=np.float32).reshape(4, 4, 4) + 1
    refs, masks = comparison_inputs([a, a])
    nib.Nifti1Image(a[:2], np.eye(4)).to_filename(refs[1].path)
    result = comparison.compare_images(refs, masks, upsample=upsample)
    partial = np.zeros_like(a)
    partial[:2] = a[:2]
    expected = np.corrcoef(a.ravel(), partial.ravel())[0, 1]
    assert result.correlations[0, 1] == pytest.approx(expected, abs=1e-7)
    assert expected < .95


@pytest.mark.parametrize("bad", [np.ones(64), np.full(64, np.nan), np.full(64, np.inf)])
def test_unusable_vectors_name_input_and_clean_temporary_files(
    comparison, comparison_inputs, tmp_path, bad
):
    refs, masks = comparison_inputs([np.arange(64), bad])
    cache = tmp_path / "scratch"
    cache.mkdir()
    with pytest.raises(ValueError, match="run-2"):
        comparison.compare_images(refs, masks, temp_dir=cache)
    assert list(cache.iterdir()) == []


def test_temporary_files_cleaned_on_success_and_load_failure(
    comparison, comparison_inputs, tmp_path
):
    refs, masks = comparison_inputs([np.arange(64), np.arange(64)[::-1]])
    cache = tmp_path / "scratch"
    cache.mkdir()
    comparison.compare_images(refs, masks, temp_dir=cache)
    assert list(cache.iterdir()) == []
    refs[1].path.write_bytes(b"not a NIfTI file")
    with pytest.raises(nib.filebasedimages.ImageFileError):
        comparison.compare_images(refs, masks, temp_dir=cache)
    assert list(cache.iterdir()) == []


def test_rejects_insufficient_images_empty_mask_and_invalid_blocks(
    comparison, comparison_inputs
):
    refs, masks = comparison_inputs([np.arange(64), np.arange(64)])
    with pytest.raises(ValueError, match="two"):
        comparison.compare_images(refs[:1], masks)
    with pytest.raises(ValueError, match="block"):
        comparison.compare_images(refs, masks, block_size=0)
    empty = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.uint8), np.eye(4))
    with pytest.raises(ValueError, match="mask"):
        comparison.compare_images(refs, BrainMasks(empty, empty))


@pytest.mark.parametrize("upsample", [True, False])
def test_fractional_grid_uses_requested_interpolation(comparison, comparison_inputs, upsample):
    grid = np.indices((4, 4, 4))
    a = (grid[0] ** 2 + grid[1] * .25 + grid[2] * .125).astype(np.float32)
    refs, masks = comparison_inputs([a, a])
    affine = np.eye(4)
    affine[0, 3] = .5
    nib.Nifti1Image(a, affine).to_filename(refs[1].path)
    expected = np.zeros_like(a)
    expected[1:] = (a[:-1] + a[1:]) / 2 if upsample else a[1:]
    result = comparison.compare_images(refs, masks, upsample=upsample)
    assert result.correlations[0, 1] == pytest.approx(
        np.corrcoef(a.ravel(), expected.ravel())[0, 1], abs=1e-7
    )


@pytest.fixture
def two_tissue_inputs(comparison_inputs):
    a = np.arange(64, dtype=float) + 1
    b = a.copy()
    b[:32] = 1000 - a[:32]
    refs, masks = comparison_inputs([a, b])
    ribbon = np.ones((4, 4, 4), dtype=np.uint8)
    ribbon[:2] = 0
    masks = BrainMasks(nib.Nifti1Image(ribbon, np.eye(4)), masks.filled)
    return refs, masks, a, b


def test_cortical_default_ignores_white_interior_changes(comparison, two_tissue_inputs):
    refs, masks, a, b = two_tissue_inputs
    result = comparison.compare_images(refs, masks)
    assert result.correlations[0, 1] == pytest.approx(1.)
    assert result.means == pytest.approx([a[32:].mean(), b[32:].mean()])
    assert result.scales == pytest.approx([a[32:].std(), b[32:].std()])
    assert result.mask_mode == "cortex"
    assert result.mask_voxels == 32
    assert result.temporary_bytes == 2 * 32 * 4


def test_full_mask_flag_restores_filled_volume_scores(comparison, two_tissue_inputs):
    refs, masks, a, b = two_tissue_inputs
    result = comparison.compare_images(refs, masks, mask_mode="full")
    assert result.correlations[0, 1] == pytest.approx(np.corrcoef(a, b)[0, 1], abs=1e-7)
    assert result.means == pytest.approx([a.mean(), b.mean()])
    assert result.mask_mode == "full"
    assert result.mask_voxels == 64


def test_empty_cortex_and_unknown_mask_rejected(comparison, comparison_inputs):
    refs, masks = comparison_inputs([np.arange(64), -np.arange(64)])
    empty = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.uint8), np.eye(4))
    all_white = BrainMasks(ribbon=empty, filled=masks.filled)
    with pytest.raises(ValueError, match="cortex.*mask|cortical.*mask"):
        comparison.compare_images(refs, all_white)
    assert comparison.compare_images(refs, all_white, mask_mode="full").mask_voxels == 64
    with pytest.raises(ValueError, match="mask"):
        comparison.compare_images(refs, masks, mask_mode="unknown")


def test_image_rankings_exclude_self_and_sort_stably():
    from fmriprepviz.comparison import rank_images
    matrix = np.array([[1., .8, .2], [.8, 1., .4], [.2, .4, 1.]])
    rows = rank_images(matrix)
    assert [r["index"] for r in rows] == [2, 0, 1]
    assert [r["mean_distance"] for r in rows] == pytest.approx([.7, .5, .4])
    assert [r["comparisons"] for r in rows] == [2, 2, 2]
    two = rank_images(np.array([[1., .25], [.25, 1.]]))
    assert [r["index"] for r in two] == [0, 1]
    assert [r["mean_distance"] for r in two] == [.75, .75]
