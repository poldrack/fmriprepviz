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


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed for viewer tests")
def test_viewer_hides_stale_panels_while_loading_and_on_failure():
    script = Path(__file__).parents[1] / "src/fmriprepviz/comparison_viewer.js"
    source = r"""
const assert = require('node:assert/strict');
function element() { return {dataset:{}, hidden:false, attrs:{}, append(){},
 addEventListener(){}, setAttribute(k,v){this.attrs[k]=v;}}; }
const elements = new Map();
global.document = {getElementById(id){if(!elements.has(id))elements.set(id,element());return elements.get(id);},
 createElement:element, addEventListener(){}};
require(SCRIPT);
(async()=>{
 const viewer=createFmriprepViewer({grid:{shape:[1,1,1],affine:[]},
 masks:{context:'bad',ribbon:'bad',comparison:'bad'},volumes:{}},1);
 const pending=viewer.selectPair({left:0,right:1});
 assert.equal(document.getElementById('slice-viewer').hidden,true,'stale pixels visible during load');
 await pending;
 assert.equal(document.getElementById('slice-viewer').hidden,true,'stale pixels visible after failure');
 assert.equal(document.getElementById('slice-viewer').attrs['aria-busy'],'false');
 assert.match(document.getElementById('slice-status').textContent,/Cannot decode/);
})();
""".replace("SCRIPT", json.dumps(str(script)))
    subprocess.run(["node", "-e", source], check=True, capture_output=True, text=True)
