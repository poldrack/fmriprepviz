"""Strict machine-readable run records without embedded rendering assets."""
import hashlib
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import platform
import subprocess

import nibabel as nib
import numpy as np

from fmriprepviz.comparison import rank_images


def comparison_records(refs, result):
    return dict(
        input_order=list(range(len(refs))),
        mask=dict(mode=result.mask_mode, voxels=result.mask_voxels,
                  ribbon_labels=[3, 42] if result.mask_mode == "cortex" else [2, 3, 41, 42]),
        normalization=dict(means=result.means.tolist(), scales=result.scales.tolist(), ddof=0),
        distance_matrix=(1. - result.correlations).tolist(),
        pair_rankings=[dict(rank=rank, left=p.left, right=p.right,
                            correlation=p.correlation, distance=p.distance)
                       for rank, p in enumerate(result.pairs, 1)],
        image_rankings=rank_images(result.correlations),
        scoring_seconds=result.elapsed_seconds, temporary_bytes=result.temporary_bytes,
    )


def file_identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    stat = path.stat()
    return dict(path=str(path), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                sha256=digest.hexdigest())


def image_identity(path):
    info = file_identity(path)
    image = nib.load(path)
    return dict(info, shape=list(image.shape), affine=image.affine.tolist())


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _code_revision():
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal"],
                               cwd=root, capture_output=True, text=True, check=True).stdout
        return dict(commit=commit, dirty=bool(dirty))
    except (OSError, subprocess.SubprocessError):
        return None


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value).__name__} in run record")


def write_run_record(path, refs, parameters, outputs, analysis, ribbon_path=None, argv=None):
    dependencies = {name: _version(name) for name in
                    ("numpy", "nibabel", "nilearn", "matplotlib", "pillow", "scipy")}
    record = dict(
        SchemaVersion="1.0", GeneratedAt=datetime.now(timezone.utc).isoformat(),
        GeneratedBy=[dict(Name="fmriprepviz", Version=_version("fmriprepviz"),
                          Python=platform.python_version(), Dependencies=dependencies,
                          CodeRevision=_code_revision())],
        Invocation=argv, Parameters=parameters,
        Inputs=[dict(image_identity(ref.path), id=index, entities=ref.entities)
                for index, ref in enumerate(refs)],
        Ribbon=image_identity(ribbon_path) if ribbon_path is not None else None,
        Analysis=analysis, Outputs=outputs,
    )
    encoded = json.dumps(record, indent=2, allow_nan=False, default=_json_value)
    Path(path).write_text(encoded + "\n", encoding="utf-8")
    return record
