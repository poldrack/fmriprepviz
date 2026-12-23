"""Check a built distribution with FMRIPREPVIZ_TEST_WHEEL=/path/to/file.whl."""
import os
import zipfile

import pytest


def test_wheel_includes_offline_report_template():
    path = os.environ.get("FMRIPREPVIZ_TEST_WHEEL")
    if not path:
        pytest.skip("Set FMRIPREPVIZ_TEST_WHEEL to validate a built wheel")
    with zipfile.ZipFile(path) as wheel:
        template = "fmriprepviz/comparison_template.html"
        assert template in wheel.namelist(), "Installed comparison reports need their HTML template"
        assert b"__COMPARISON_DATA__" in wheel.read(template)
        assert wheel.read("fmriprepviz/__init__.py").strip() == b""
