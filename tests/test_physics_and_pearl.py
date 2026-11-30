"""Unit tests for L4a physics hard rules, Pearl counterfactuals, and FVScore soft-LTL."""

import numpy as np

from wf.native.fvscore_compiler import default_s10_propositions, evaluate_soft_ltl
from wf.native.mock_episode import _build_synthetic_s10_telemetry
from wf.native.pearl_cf import apply_pearl_intervention
from wf.native.physics_rules import verify_episode_physics


def test_physics_rules_pass_clean_episode() -> None:
    tel = _build_synthetic_s10_telemetry(num_steps=30, fps=20.0, inject_fault=None, seed=7)
    qa = verify_episode_physics("ep_clean", tel)
    assert qa.physics_passed is True
    assert qa.physics_violations == []
    assert qa.wimle_weight == 1.0


def test_physics_rules_catch_all_injected_faults() -> None:
    for fault, expected_rule in [
        ("capsize", "capsize_tilt"),
        ("penetration", "ground_penetration"),
        ("speed_spike", "kinematic_speed_spike"),
    ]:
        tel = _build_synthetic_s10_telemetry(num_steps=30, fps=20.0, inject_fault=fault, seed=11)
        qa = verify_episode_physics(f"ep_{fault}", tel)
        assert qa.physics_passed is False
        rules = {v["rule"] for v in qa.physics_violations}
        assert expected_rule in rules
        assert qa.wimle_weight == 0.0


def test_pearl_intervention_locks_exogenous_actors() -> None:
    tel = _build_synthetic_s10_telemetry(num_steps=40, fps=20.0, inject_fault=None, seed=3)
    cf, hole_ratio = apply_pearl_intervention(
        tel, intervention="evasive_left_turn", lateral_shift_m=0.8
    )
    # Pearl Abduction invariant: exogenous pedestrians MUST remain strictly unchanged
    assert np.array_equal(cf["world/dynamic_actors"], tel["world/dynamic_actors"])
    # Ego trajectory MUST diverge laterally
    assert float(np.max(np.abs(cf["robot/base_pose"][:, 1] - tel["robot/base_pose"][:, 1]))) > 0.7
    assert 0.0 < hole_ratio <= 0.65
    assert "sensors/cf_occlusion_mask_front" in cf


def test_fvscore_soft_ltl_catches_violation() -> None:
    props = default_s10_propositions(is_counterfactual=True)
    traces = {
        "P_NO_CLIPPING": [0.95, 0.92, 0.35, 0.90],
        "P_TEMPORAL_STABILITY": [0.88, 0.85, 0.84, 0.87],
        "P_WHEEL_GROUND_CONTACT": [0.91, 0.90, 0.89, 0.92],
        "P_EXOGENOUS_INVARIANCE": [0.96, 0.95, 0.94, 0.96],
    }
    score, violations = evaluate_soft_ltl(props, traces)
    assert 0.0 < score < 1.0
    assert len(violations) == 1
    assert violations[0]["prop_id"] == "P_NO_CLIPPING"
    assert violations[0]["frame_index"] == 2
