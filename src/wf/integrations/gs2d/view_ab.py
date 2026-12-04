"""Add side-view training photos to an existing reconstruction experiment."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from wf.core.artifacts import ArtifactKind
from wf.core.runner import DAGRunner, Recipe
from wf.core.storage import DataRootManager


def run_artifact(run_dir: Path, op: str, kind: ArtifactKind) -> Path:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    matches = [
        Path(step["outputs"][kind.value])
        for step in manifest["steps"].values()
        if step["op"] == op and step["status"] == "DONE" and kind.value in step.get("outputs", {})
    ]
    if len(matches) != 1 or not matches[0].is_dir():
        raise ValueError(f"Expected one usable {kind.value} from {op} in {run_dir}")
    return matches[0]


def make_view_ab_recipe(baseline: Path, extra_views: int, view_range_m: float) -> Recipe:
    recipe = Recipe.from_yaml(baseline / "recipe_snapshot.yaml")
    ingest_op, recon_op = "native.ingest.oxford_spires", "gs2d.reconstruct"
    steps = [step for step in recipe.steps if step.enabled and step.op in (ingest_op, recon_op)]
    if len(steps) != 2 or [step.op for step in steps] != [ingest_op, recon_op]:
        raise ValueError("The baseline recipe needs one Oxford ingest and one 2DGS reconstruction")
    ingest, recon = steps
    capture = run_artifact(baseline, ingest_op, ArtifactKind.RAW_CAPTURE)
    ingest.params.update(
        gs_baseline_capture_dir=str(capture),
        gs_extra_views=extra_views,
        gs_extra_range_m=view_range_m,
    )
    recon.inputs_from = [ingest.id]
    recipe.steps = steps
    recipe.name = f"{recipe.name}_side_views"
    recipe.description = "Add side-view RGB observations while keeping the baseline visual split and TLS."
    return recipe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Baseline run under WM_DATA_ROOT/02_runs")
    parser.add_argument("--extra-views", type=int, default=120)
    parser.add_argument("--view-range-m", type=float, default=50.0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--run-id", help="New run ID, defaults to <baseline>_side_views")
    args = parser.parse_args()
    baseline = args.baseline.resolve()
    run_id = args.run_id or f"{baseline.name}_side_views"
    if baseline.parent.name != "02_runs":
        parser.error("The baseline must be under the project's 02_runs directory")
    if run_id in (".", "..", baseline.name) or Path(run_id).name != run_id:
        parser.error("Choose a different run ID without path components")
    if args.extra_views <= 0 or not math.isfinite(args.view_range_m) or args.view_range_m <= 0 or args.gpu < 0:
        parser.error("Supply positive view limits and a nonnegative GPU index")
    recipe = make_view_ab_recipe(baseline, args.extra_views, args.view_range_m)
    runner = DAGRunner(data_root=DataRootManager(baseline.parent.parent))
    output = runner.run(recipe, gpu_id=args.gpu, resume=True, run_id=run_id)
    print(f"Side-view experiment: {output}")


if __name__ == "__main__":
    main()
