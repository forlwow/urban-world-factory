"""Tests for operator registry, CPU-safe discovery, and DAG insert/delete/swap/cross-layer wiring."""

from pathlib import Path

import pytest

from wf.core.registry import discover_all_ops
from wf.core.runner import DAGRunner, Recipe, StepConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_discover_all_ops_is_cpu_safe() -> None:
    reg = discover_all_ops()
    names = {s.name for s in reg.list_specs()}
    expected = {
        "native.mock_s10_episode",
        "native.scene.builtin_terrain",
        "native.augment.pearl_cf",
        "native.verify.physics_rules",
        "deeprobotics_s10.rosbag_ingest",
        "deeprobotics_s10.isaac_rollout",
        "deeprobotics_s10.mujoco_rollout",
        "gs2d.reconstruct",
        "pgsr.reconstruct",
        "nvidia_fixer.repair",
        "qwen_vl.verify_batch",
        "omnire.end_to_end",
    }
    assert expected.issubset(names)
    assert reg.get_spec("omnire.end_to_end").is_integrated is True


@pytest.mark.parametrize(
    "relpath",
    [
        "recipes/w1_cpu_smoke.yaml",
        "recipes/w2_s10_isaac_rough.yaml",
        "recipes/w2_s10_mujoco_cpu.yaml",
        "recipes/w2_s10_mujoco_track.yaml",
        "recipes/mvp_s10_static.yaml",
        "recipes/full_verifiable.yaml",
        "recipes/benchmarks/cmp_reconstruct.yaml",
    ],
)
def test_all_shipped_recipes_validate(relpath: str) -> None:
    recipe = Recipe.from_yaml(REPO_ROOT / relpath)
    runner = DAGRunner()
    ordered = runner.validate(recipe)
    assert len(ordered) >= 3


def test_delete_enhance_layer_remains_valid() -> None:
    """Disabling an endomorphic enhance layer (pearl_cf / fixer) must not break DAG wiring."""
    recipe = Recipe.from_yaml(REPO_ROOT / "recipes/full_verifiable.yaml")
    for s in recipe.steps:
        if s.id in {"pearl_cf", "fixer", "verify_vlm"}:
            s.enabled = False
    runner = DAGRunner()
    ordered = runner.validate(recipe)
    assert ordered == ["ingest", "recon", "sim", "verify_phys"]


def test_swap_same_stage_backend_gs2d_to_pgsr() -> None:
    recipe = Recipe.from_yaml(REPO_ROOT / "recipes/mvp_s10_static.yaml")
    for s in recipe.steps:
        if s.id == "recon":
            s.op = "pgsr.reconstruct"
        if s.id == "sim":
            s.op = "deeprobotics_s10.mujoco_rollout"
    runner = DAGRunner()
    assert runner.validate(recipe) == ["ingest", "recon", "sim", "verify_phys"]


def test_invalid_wiring_raises_value_error() -> None:
    bad_recipe = Recipe(
        name="broken",
        steps=[
            StepConfig(id="sim_without_scene", op="deeprobotics_s10.isaac_rollout"),
        ],
    )
    runner = DAGRunner()
    with pytest.raises(ValueError, match="missing artifact kinds"):
        runner.validate(bad_recipe)
