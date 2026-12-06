"""Write portable comparison reports and machine-readable ranked scores."""

import base64
import csv
import json
from pathlib import Path
from time import perf_counter

from fmriprepviz.comparison import input_label
from fmriprepviz.comparison_render import render_comparisons


def _encode_views(views):
    for view in views:
        for key in ("overview", "a", "b"):
            view[key] = "data:image/png;base64," + base64.b64encode(view[key]).decode("ascii")
    return views


def _write_scores(refs, result, path):
    fields = ["rank", "image_a", "image_b", "image_a_path", "image_b_path",
              "correlation", "distance", "comparison_mask", "mask_voxels"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(fields)
        for rank, pair in enumerate(result.pairs, 1):
            a, b = refs[pair.left], refs[pair.right]
            writer.writerow([rank, input_label(a), input_label(b), str(a.path), str(b.path),
                             format(pair.correlation, ".17g"), format(pair.distance, ".17g"),
                             result.mask_mode, result.mask_voxels])


def write_comparison_report(refs, masks, result, output, count, upsample=True):
    """Render only the top N; export every unordered pair in the TSV."""
    if count <= 0:
        raise ValueError("The comparison count must be positive.")
    start = perf_counter()
    views, limit = render_comparisons(refs, masks, result, count, upsample)
    payload = dict(mask_mode=result.mask_mode, mask_voxels=result.mask_voxels,
                   labels=[input_label(ref) for ref in refs],
                   sessions=[ref.entities.get("ses", "none") for ref in refs],
                   paths=[str(ref.path) for ref in refs],
                   distances=(1. - result.correlations).tolist(),
                   pairs=_encode_views(views), pair_count=len(result.pairs),
                   difference_limit=limit, scoring_seconds=result.elapsed_seconds,
                   rendering_seconds=perf_counter() - start,
                   temporary_bytes=result.temporary_bytes)
    encoded = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("comparison_template.html").read_text(encoding="utf-8")
    output = Path(output)
    html_path = output.with_name(f"{output.stem}_comparisons.html")
    tsv_path = output.with_name(f"{output.stem}_pairs.tsv")
    output.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(template.replace("__COMPARISON_DATA__", encoded), encoding="utf-8")
    _write_scores(refs, result, tsv_path)
    return html_path, tsv_path
