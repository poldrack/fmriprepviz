import hashlib
import json

import numpy as np
import pytest

from fmriprepviz.comparison import compare_images


def test_record_preserves_parameters_input_identity_and_all_rankings(comparison_inputs, tmp_path):
    from fmriprepviz.provenance import comparison_records, write_run_record
    refs, masks = comparison_inputs([np.arange(64), -np.arange(64), np.arange(64)*2+10])
    result = compare_images(refs, masks)
    analysis = {"comparison": comparison_records(refs, result)}
    path = tmp_path / "record.json"
    params = {"requested": {"fps": 2, "output_dir": tmp_path}, "effective": {"interpolation": "linear"}}
    write_run_record(path, refs, params, {"metrics": path}, analysis, argv=["--subject", "01"])
    data = json.loads(path.read_text())
    assert data["SchemaVersion"] == "1.0"
    assert data["Parameters"]["requested"]["fps"] == 2
    assert data["Parameters"]["effective"]["interpolation"] == "linear"
    assert data["Invocation"] == ["--subject", "01"]
    assert data["Inputs"][0]["sha256"] == hashlib.sha256(refs[0].path.read_bytes()).hexdigest()
    assert data["Inputs"][0]["shape"] == [4, 4, 4]
    assert data["Inputs"][0]["entities"]["sub"] == "01"
    comparison = data["Analysis"]["comparison"]
    assert len(comparison["pair_rankings"]) == 3
    assert len(comparison["image_rankings"]) == 3
    np.testing.assert_allclose(comparison["distance_matrix"], 1-result.correlations)
    assert comparison["mask"]["mode"] == "cortex"
    assert comparison["normalization"]["means"] == result.means.tolist()
    assert data["GeneratedBy"][0]["Name"] == "fmriprepviz"
    assert "base64" not in path.read_text()


def test_noncomparison_record_and_nonfinite_rejection(comparison_inputs, tmp_path):
    from fmriprepviz.provenance import write_run_record
    refs, _ = comparison_inputs([np.arange(64)])
    path = tmp_path / "record.json"
    write_run_record(path, refs, {}, {}, {"comparison": None})
    assert json.loads(path.read_text())["Analysis"]["comparison"] is None
    with pytest.raises(ValueError):
        write_run_record(tmp_path / "bad.json", refs, {}, {}, {"bad": float("nan")})
    assert not (tmp_path / "bad.json").exists()
