import base64
import gzip

import nibabel as nib
import numpy as np
import pytest

from fmriprepviz.comparison import compare_images
from fmriprepviz.ribbon import SurfaceMasks


def unpack(payload, shape, dtype):
    return np.frombuffer(gzip.decompress(base64.b64decode(payload)), dtype=dtype).reshape(shape, order="F")


def test_bundle_deduplicates_top_pair_images_and_preserves_full_volume(comparison_inputs):
    from fmriprepviz.comparison_volumes import build_volume_bundle
    vectors = [np.arange(64), -np.arange(64), np.roll(np.arange(64), 5)]
    refs, masks = comparison_inputs(vectors)
    result = compare_images(refs, masks)
    bundle = build_volume_bundle(refs, masks, result, 2)
    selected = {i for p in result.pairs[:2] for i in (p.left, p.right)}
    assert set(bundle["volumes"]) == {str(i) for i in selected}
    assert bundle["grid"]["shape"] == [4, 4, 4]
    assert bundle["grid"]["order"] == "F"
    all_differences = []
    for i in selected:
        data = unpack(bundle["volumes"][str(i)], (4,4,4), "<f4")
        expected = (vectors[i] - np.mean(vectors[i])) / np.std(vectors[i])
        np.testing.assert_allclose(data.ravel(), expected, atol=1e-6)
    for p in result.pairs[:2]:
        a, b = np.asarray(vectors[p.left]), np.asarray(vectors[p.right])
        all_differences.extend(np.abs((b-b.mean())/b.std()-(a-a.mean())/a.std()))
    assert bundle["difference_limit"] == pytest.approx(np.percentile(all_differences,98),abs=1e-6)
    assert np.all(unpack(bundle["masks"]["comparison"], (4,4,4), "u1"))


def test_cropped_permuted_grid_preserves_world_coordinates(tmp_path):
    from fmriprepviz.comparison_volumes import build_volume_bundle
    from fmriprepviz.discovery import BoldRef
    shape = (8, 9, 10)
    grid = np.indices(shape)
    data = (100*grid[0]+10*grid[1]+grid[2]).astype(np.float32)
    affine = np.array([[0.,-3,0,24],[2,0,0,-4],[0,0,4,-12],[0,0,0,1]])
    mask = np.zeros(shape,dtype=np.uint8)
    mask[2:6,2:7,3:8] = 1
    image = nib.Nifti1Image(mask,affine)
    masks = SurfaceMasks(nib.Nifti1Image(np.zeros(shape,dtype=np.uint8),affine),image)
    refs=[]
    for i in range(2):
        path=tmp_path/f"run-{i}.nii.gz"
        nib.Nifti1Image(data,affine).to_filename(path)
        refs.append(BoldRef(path,{"sub":"01","run":str(i)}))
    result=compare_images(refs,masks)
    bundle=build_volume_bundle(refs,masks,result,1)
    volume=unpack(bundle["volumes"]["0"],bundle["grid"]["shape"],"<f4")
    inside=unpack(bundle["masks"]["pial"],volume.shape,"u1") > 0
    coords=np.argwhere(inside)
    world=nib.affines.apply_affine(np.array(bundle["grid"]["affine"]),coords)
    source=nib.affines.apply_affine(np.linalg.inv(affine),world).round().astype(int)
    expected=(data[tuple(source.T)]-result.means[0])/result.scales[0]
    np.testing.assert_allclose(volume[inside],expected,atol=1e-6)
    assert volume.size < data.size
    assert np.all(np.diag(np.array(bundle["grid"]["affine"]))[:3] > 0)
    assert bundle["difference_limit"] == 1.
