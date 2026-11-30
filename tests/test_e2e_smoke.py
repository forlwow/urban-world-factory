"""End-to-end pure-CPU smoke test for w1_cpu_smoke.yaml, --resume caching, and run comparison."""

import json
from pathlib import Path

from wf.core.runner import DAGRunner, Recipe
from wf.core.storage import DataRootManager, read_episode_qa
from wf.native.eval.compare_runs import compare_run_dirs

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_w1_cpu_smoke_end_to_end_and_resume(tmp_path: Path) -> None:
    data_root = DataRootManager(tmp_path / "wm_data")
    recipe_path = REPO_ROOT / "recipes/w1_cpu_smoke.yaml"
    recipe = Recipe.from_yaml(recipe_path)
    runner = DAGRunner(data_root=data_root)

    # First run: executes all 3 steps
    run_dir = runner.run(recipe, recipe_path=recipe_path, run_id="test_w1_run", resume=False)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["steps"]["mock_sim"]["status"] == "DONE"
    assert manifest["steps"]["pearl_cf"]["status"] == "DONE"
    assert manifest["steps"]["verify_phys"]["status"] == "DONE"
    assert manifest["steps"]["verify_phys"]["resumed_from_cache"] is False

    # Weekly report generated directly under 02_runs/<run_id>/report/
    summary_md = (run_dir / "report" / "summary.md").read_text(encoding="utf-8")
    assert "自动质检周报摘要" in summary_md
    metrics = json.loads((run_dir / "report" / "metrics.json").read_text(encoding="utf-8"))
    # 6 factual (3 clean + 3 faulty) * (1 factual + 2 CF) = 18 episodes:
    # - 3 clean * 3 = 9 pass
    # - capsize & penetration fail in all 3 variants = 6 reject
    # - speed_spike at t=20 fails factual & evasive_left_turn (2 reject),
    #   but emergency_brake freezes XY at t=12 BEFORE the spike, rescuing 1 episode!
    assert metrics["total_episodes"] == 18
    assert metrics["passed_episodes"] == 10
    assert metrics["rejected_episodes"] == 8

    # Verify sidecar qa.json written next to episode telemetry.h5
    cf_art_dir = Path(manifest["steps"]["pearl_cf"]["outputs"]["rollout_episode"])
    qa0 = read_episode_qa(cf_art_dir / "ep_00000")
    assert qa0 is not None and qa0.physics_passed is True
    qa_spike_factual = read_episode_qa(cf_art_dir / "ep_00005")
    qa_spike_brake = read_episode_qa(cf_art_dir / "ep_00005__cf_emergency_brake")
    assert qa_spike_factual is not None and qa_spike_factual.physics_passed is False
    assert qa_spike_brake is not None and qa_spike_brake.physics_passed is True

    # Second run with --resume: every step MUST hit hash cache
    run_dir_2 = runner.run(recipe, recipe_path=recipe_path, run_id="test_w1_run", resume=True)
    assert run_dir_2 == run_dir
    manifest_2 = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    for sid in ["mock_sim", "pearl_cf", "verify_phys"]:
        assert manifest_2["steps"][sid]["resumed_from_cache"] is True

    # Verify cross-run comparison table helper
    md = compare_run_dirs([run_dir])
    assert "test_w1_run" in md
    assert "55.6%" in md
