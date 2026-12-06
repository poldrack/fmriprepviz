import csv
import importlib
import json
import re

import numpy as np
import pytest

from fmriprepviz.comparison import compare_images
from fmriprepviz.discovery import BoldRef


@pytest.fixture
def reporter():
    assert importlib.util.find_spec("fmriprepviz.comparison_report"), "comparison report missing"
    return importlib.import_module("fmriprepviz.comparison_report")


def test_report_contains_ranked_pairs_safe_labels_assets_and_all_scores(
    reporter, comparison_inputs, tmp_path
):
    a = np.arange(64, dtype=float)
    refs, masks = comparison_inputs([a, -a, a * 4 + 50])
    refs[0] = BoldRef(refs[0].path, dict(refs[0].entities, task="</script><script>alert(1)</script>"))
    result = compare_images(refs, masks)
    html_path, tsv_path = reporter.write_comparison_report(
        refs, masks, result, tmp_path / "qc.gif", count=2
    )
    assert html_path.name == "qc_comparisons.html"
    assert tsv_path.name == "qc_pairs.tsv"
    text = html_path.read_text()
    assert "</script><script>alert(1)</script>" not in text
    payload = re.search(r'<script id="comparison-data" type="application/json">(.*?)</script>', text, re.S)
    data = json.loads(payload.group(1))
    assert data["mask_mode"] == "cortex"
    assert data["mask_voxels"] == 64
    assert len(data["pairs"]) == 2
    assert data["pair_count"] == 3
    assert len(data["distances"]) == 3
    assert "sub-01" in data["labels"][0]
    assert "alert(1)" in data["labels"][0]
    for view in data["pairs"]:
        for key in ["overview", "a", "b"]:
            assert view[key].startswith("data:image/png;base64,")
    assert 'id="heatmap"' in text
    assert 'id="pair-select"' in text
    assert 'id="blink"' in text
    assert 'src="http' not in text
    with tsv_path.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == 3
    assert all(row["comparison_mask"] == "cortex" for row in rows)
    assert [float(row["distance"]) for row in rows] == pytest.approx([2, 2, 0])
    assert rows[0]["image_a_path"] == str(refs[0].path)
    assert rows[0]["image_b_path"] == str(refs[1].path)


def test_report_rejects_nonpositive_count_before_writing(reporter, comparison_inputs, tmp_path):
    refs, masks = comparison_inputs([np.arange(64), -np.arange(64)])
    result = compare_images(refs, masks)
    output = tmp_path / "new" / "qc.gif"
    with pytest.raises(ValueError, match="positive"):
        reporter.write_comparison_report(refs, masks, result, output, count=0)
    assert not output.parent.exists()
