"""Compare multiple experimental runs side-by-side for A/B library selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_run_summary(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "manifest.json"
    metrics_path = run_dir / "report" / "metrics.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    metrics = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else {}
    )
    steps = manifest.get("steps", {})
    total_sec = sum(float(s.get("elapsed_sec", 0.0)) for s in steps.values() if isinstance(s, dict))
    ops = [s.get("op", "?") for s in steps.values() if isinstance(s, dict) and s.get("status") == "DONE"]
    return {
        "run_id": manifest.get("run_id", run_dir.name),
        "recipe": manifest.get("recipe_name", "unknown"),
        "ops": " -> ".join(ops),
        "elapsed_sec": round(total_sec, 2),
        "total_episodes": metrics.get("total_episodes", "-"),
        "passed_episodes": metrics.get("passed_episodes", "-"),
        "pass_rate": metrics.get("pass_rate", "-"),
    }


def compare_run_dirs(run_dirs: list[Path], output_md: Path | None = None) -> str:
    """Build a Markdown comparison table across multiple ``02_runs/<run_id>`` directories."""
    rows = [_load_run_summary(d) for d in run_dirs]
    lines = [
        "# 多方案 / 多库横向评测对比表",
        "",
        "| Run ID | Recipe | 启用算子链 | 总耗时 (s) | 候选样本 | 通过样本 | 通过率 |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        rate = f"{r['pass_rate'] * 100:.1f}%" if isinstance(r["pass_rate"], float) else str(r["pass_rate"])
        lines.append(
            f"| `{r['run_id']}` | `{r['recipe']}` | `{r['ops']}` | {r['elapsed_sec']} | "
            f"{r['total_episodes']} | {r['passed_episodes']} | **{rate}** |"
        )
    lines.append("")
    md = "\n".join(lines)
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(md, encoding="utf-8")
    return md
