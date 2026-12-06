"""Write portable comparison reports and machine-readable ranked scores."""

from dataclasses import dataclass
import base64
import csv
import json
from pathlib import Path
from time import perf_counter

from fmriprepviz.comparison import input_label
from fmriprepviz.comparison_render import render_comparisons
from fmriprepviz.comparison_volumes import build_volume_bundle
from fmriprepviz.outputs import output_paths
from fmriprepviz.provenance import comparison_records


@dataclass(frozen=True)
class ComparisonArtifacts:
    paths: tuple[Path, Path, Path]
    analysis: dict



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


def _write_image_scores(refs, records, result, path):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["rank", "image", "image_path", "mean_distance", "comparisons",
                         "comparison_mask", "mask_voxels"])
        for row in records:
            ref = refs[row["index"]]
            writer.writerow([row["rank"], input_label(ref), str(ref.path),
                             format(row["mean_distance"], ".17g"), row["comparisons"],
                             result.mask_mode, result.mask_voxels])


def _report_payload(refs, result, views, bundle, analysis, elapsed):
    return dict(mask_mode=result.mask_mode, mask_voxels=result.mask_voxels,
                labels=[input_label(ref) for ref in refs],
                sessions=[ref.entities.get("ses", "none") for ref in refs],
                paths=[str(ref.path) for ref in refs],
                distances=analysis["distance_matrix"], pairs=_encode_views(views),
                image_rankings=analysis["image_rankings"], pair_count=len(result.pairs),
                difference_limit=bundle["difference_limit"], viewer=bundle,
                scoring_seconds=result.elapsed_seconds, rendering_seconds=elapsed,
                temporary_bytes=result.temporary_bytes)


def _document(payload):
    root = Path(__file__).parent
    template = (root / "comparison_template.html").read_text(encoding="utf-8")
    for marker, filename in [("__SLICE_MATH__", "slice_math.js"),
                             ("__SLICE_VIEWER__", "comparison_viewer.js")]:
        template = template.replace(marker, (root / filename).read_text(encoding="utf-8"))
    encoded = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    return template.replace("__COMPARISON_DATA__", encoded)


def write_comparison_report(refs, masks, result, output, count, upsample=True):
    """Save rankings and a self-contained report; return asset-free numerical metadata."""
    if count <= 0:
        raise ValueError("The comparison count must be positive.")
    start = perf_counter()
    bundle = build_volume_bundle(refs, masks, result, count, upsample)
    views, limit = render_comparisons(refs, masks, result, count, upsample,
                                      difference_limit=bundle["difference_limit"])
    analysis = comparison_records(refs, result)
    analysis.update(
        requested_pair_count=count, effective_pair_count=len(views),
        display=dict(grayscale_limits=[-2., 2.], difference_limits=[-limit, limit],
                     difference_percentile=98, difference_window_scope="full selected mask of top pairs",
                     pairs=[{k: v for k, v in view.items() if k not in ("overview", "a", "b")}
                            for view in views]),
        viewer=dict(grid=bundle["grid"], image_indices=sorted(map(int, bundle["volumes"])),
                    temporary_bytes=bundle["temporary_bytes"]),
        rendering_seconds=perf_counter() - start,
    )
    payload = _report_payload(refs, result, views, bundle, analysis, analysis["rendering_seconds"])
    paths = output_paths(refs, output=output, mask_mode=result.mask_mode, compare=True)
    paths.comparisons.parent.mkdir(parents=True, exist_ok=True)
    paths.comparisons.write_text(_document(payload), encoding="utf-8")
    _write_scores(refs, result, paths.pairs)
    _write_image_scores(refs, analysis["image_rankings"], result, paths.images)
    return ComparisonArtifacts((paths.comparisons, paths.pairs, paths.images), analysis)
