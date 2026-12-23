from pathlib import Path

import pytest

from fmriprepviz.discovery import BoldRef


@pytest.fixture
def refs():
    return [BoldRef(Path(f"run-{run}.nii.gz"), {"sub": "07", "ses": ses,
            "task": "nsdcore", "run": run, "space": "T1w"})
            for ses, run in [("01", "01"), ("02", "02")]]


def test_aggregate_names_only_keep_shared_entities(refs, tmp_path):
    from fmriprepviz.outputs import output_paths
    paths = output_paths(refs, output_dir=tmp_path, compare=True)
    prefix = "sub-07_task-nsdcore_space-T1w"
    assert paths.movie == tmp_path / f"{prefix}_desc-registration_movie.gif"
    assert paths.movie_html.name == f"{prefix}_desc-registration_report.html"
    assert paths.comparisons.name == f"{prefix}_desc-cortexComparison_report.html"
    assert paths.pairs.name == f"{prefix}_desc-cortexPairwise_scores.tsv"
    assert paths.images.name == f"{prefix}_desc-cortexImages_scores.tsv"
    assert paths.metrics.name == f"{prefix}_desc-cortexQC_metrics.json"
    assert paths.montages["axial"].name == f"{prefix}_desc-axial_montage.png"


def test_single_run_entities_and_explicit_movie_override(refs, tmp_path):
    from fmriprepviz.outputs import output_paths
    paths = output_paths(refs[:1], output=tmp_path / "custom.mp4", mask_mode="full", compare=True)
    assert paths.movie.name == "custom.mp4"
    assert paths.comparisons.name == "sub-07_ses-01_task-nsdcore_run-01_space-T1w_desc-fullComparison_report.html"
    assert paths.metrics.name.endswith("_desc-fullQC_metrics.json")
    assert output_paths(refs, output_dir=tmp_path).metrics.name.endswith("_desc-registrationQC_metrics.json")


@pytest.mark.parametrize("extra", [{"output_dir": "elsewhere"}, {"movie_format": "mp4"}])
def test_conflicting_explicit_output_options_rejected(refs, tmp_path, extra):
    from fmriprepviz.outputs import output_paths
    with pytest.raises(ValueError, match="conflict"):
        output_paths(refs, output=tmp_path / "qc.gif", **extra)


def test_matching_explicit_options_and_missing_subject(refs, tmp_path):
    from fmriprepviz.outputs import output_paths
    paths = output_paths(refs, output=tmp_path / "qc.gif", output_dir=tmp_path, movie_format="gif")
    assert paths.movie == tmp_path / "qc.gif"
    with pytest.raises(ValueError, match="subject"):
        output_paths([BoldRef(Path("x"), {"ses": "01"})])
