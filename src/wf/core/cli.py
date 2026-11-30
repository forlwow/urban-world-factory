"""Command-line interface (``wf``) for Urban World Factory."""

from __future__ import annotations

from pathlib import Path

import click

from wf.core.registry import discover_all_ops
from wf.core.runner import DAGRunner, Recipe
from wf.core.storage import DataRootManager
from wf.native.eval.compare_runs import compare_run_dirs


@click.group()
def main() -> None:
    """Urban World Factory (wf) — Artifact-driven, single-GPU DAG pipeline CLI."""


@main.command("init-data-root")
@click.argument("path", required=False, default=None)
def init_data_root(path: str | None) -> None:
    """Initialize the 4-zone output directory structure under $WM_DATA_ROOT."""
    mgr = DataRootManager(path)
    root = mgr.init_layout()
    click.echo(f"Initialized WM_DATA_ROOT at: {root}")


@main.command("list-ops")
def list_ops() -> None:
    """List all registered atomic and cross-layer integrated operators."""
    reg = discover_all_ops()
    specs = reg.list_specs()
    click.echo(f"{'OPERATOR':34s} {'STAGE':12s} {'ENV':18s} {'VRAM':6s} {'CONSUMES -> PRODUCES'}")
    click.echo("-" * 108)
    for s in specs:
        c = ",".join(k.value for k in s.consumes) or "(none)"
        p = ",".join(k.value for k in s.produces) or "(none)"
        tag = f"{s.stage}*" if s.is_integrated else s.stage
        click.echo(f"{s.name:34s} {tag:12s} {s.env_name:18s} {s.max_vram_gb:4.1f}G  {c} -> {p}")


@main.command("validate")
@click.argument("recipe_path", type=click.Path(exists=True, path_type=Path))
def validate_cmd(recipe_path: Path) -> None:
    """Validate a YAML recipe's operators and artifact type wiring."""
    recipe = Recipe.from_yaml(recipe_path)
    runner = DAGRunner()
    ordered = runner.validate(recipe)
    click.echo(f"OK: Recipe '{recipe.name}' valid ({len(ordered)} active steps): {' -> '.join(ordered)}")


@main.command("run")
@click.argument("recipe_path", type=click.Path(exists=True, path_type=Path))
@click.option("--gpu", type=int, default=None, help="Single GPU index (CUDA_VISIBLE_DEVICES).")
@click.option("--resume", is_flag=True, default=False, help="Skip cached steps in existing run.")
@click.option("--run-id", type=str, default=None, help="Explicit run ID under 02_runs/.")
@click.option("--data-root", type=str, default=None, help="Override $WM_DATA_ROOT.")
def run_cmd(
    recipe_path: Path,
    gpu: int | None,
    resume: bool,
    run_id: str | None,
    data_root: str | None,
) -> None:
    """Execute a YAML recipe step-by-step with manifest checkpointing."""
    recipe = Recipe.from_yaml(recipe_path)
    mgr = DataRootManager(data_root)
    runner = DAGRunner(data_root=mgr)
    run_dir = runner.run(
        recipe=recipe,
        recipe_path=recipe_path,
        gpu_id=gpu,
        resume=resume,
        run_id=run_id,
    )
    click.echo(f"Completed run '{run_dir.name}'")
    click.echo(f"  Manifest: {run_dir / 'manifest.json'}")
    click.echo(f"  Report:   {run_dir / 'report'}")


@main.command("compare")
@click.argument("run_dirs", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--out", type=click.Path(path_type=Path), default=None, help="Output Markdown path.")
def compare_cmd(run_dirs: tuple[Path, ...], out: Path | None) -> None:
    """Generate a side-by-side comparison Markdown table across multiple runs."""
    md = compare_run_dirs(list(run_dirs), output_md=out)
    click.echo(md)


if __name__ == "__main__":
    main()
