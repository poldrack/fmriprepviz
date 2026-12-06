"""Exercise the browser's numeric geometry without a DOM."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed for browser math tests")
def test_browser_index_plane_and_world_conversions():
    script = Path(__file__).parents[1] / "src/fmriprepviz/slice_math.js"
    assert script.exists(), "slice geometry implementation missing"
    source = f"""
require({json.dumps(str(script))});
const m=globalThis.FmriprepSlice;
const shape=[5,6,7], affine=[[2,0,0,-4],[0,3,0,10],[0,0,4,-12],[0,0,0,1]];
const voxel=[2,3,4];
console.log(JSON.stringify({{
 index:m.index(voxel,shape),world:m.toWorld(voxel,affine),
 roundtrip:m.toVoxel(m.toWorld(voxel,affine),affine,shape),
 x:m.pixelToVoxel(0,1,2,voxel,shape),
 y:m.pixelToVoxel(1,1,2,voxel,shape),
 z:m.pixelToVoxel(2,1,2,voxel,shape),
 clamp:m.toVoxel([-999,999,999],affine,shape)
}}));
"""
    output = subprocess.run(["node","-e",source],check=True,capture_output=True,text=True)
    result=json.loads(output.stdout)
    assert result == {"index":137,"world":[0,19,4],"roundtrip":[2,3,4],
                      "x":[2,1,4],"y":[1,3,4],"z":[1,3,4],"clamp":[0,5,6]}
