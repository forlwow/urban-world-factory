import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_training_profiles():
    import yaml

    rl = script("s10_rl")
    assert (
        yaml.safe_load((ROOT / "third_party/manifest.yaml").read_text())["repositories"][
            "rl_training"
        ]["ref"]
        == rl.REV
    )
    args = argparse.Namespace(
        source=ROOT, iterations=2, envs=32, seed=42, resume=None, stage="base"
    )
    base = rl.command(args)
    assert "--resume" not in base and not any(x.startswith("env.") for x in base)
    args.stage = "turn"
    args.resume = "checkpoint.pt"
    cli = rl.command(args)
    assert "--resume" in cli and any("turn_reward:rotation" in x for x in cli)


def test_alternation_and_drag():
    torch = pytest.importorskip("torch")
    from wf.integrations.deeprobotics_s10.ext.turn_reward import turn_score

    force = torch.tensor([[0.0, 0.0, 40.0, 40.0]] * 5)
    z = torch.tensor([[0.06, 0.06, 0.0, 0.0]] * 5)
    prior = torch.tensor([[0.8, 0], [0, 0.8], [0, 0.8], [0, 0.8], [0, 0.8]])
    v = torch.zeros_like(z)
    v[2, 2:] = 0.2
    v[3, :2] = 0.2
    active = torch.tensor([True] * 4 + [False])
    score, history = turn_score(force, z, v, prior, active, 0.02, 0.055)
    assert score[1] > score[0] and score[1] > score[2] and score[1] == score[3]
    assert score[4] == 0 and history[4].sum() == 0


def test_turn_events(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    turn = script("s10_turn_audit").Turn()
    for f in ([0, 40, 40, 0], [40, 0, 0, 40], [0, 40, 40, 0]):
        turn.rows.extend([(np.array(f), np.array(f) * 0.1, np.zeros(4), 0.7, 0.8)] * 30)
    report = turn.report()
    assert report["switches"] == 2
    assert report["lateral_mps"] == pytest.approx([0.1] * 4)


def test_s10_export(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = pytest.importorskip("rsl_rl.models")
    td = pytest.importorskip("tensordict")
    actor = model.MLPModel(
        td.TensorDict({"policy": torch.zeros(1, 57)}, [1]),
        {"actor": ["policy"]},
        "actor",
        16,
        hidden_dims=[512, 256, 128],
        activation="elu",
        distribution_cfg=dict(class_name="GaussianDistribution", init_std=1.0, std_type="log"),
    )
    pt = tmp_path / "model_1.pt"
    torch.save(dict(actor_state_dict=actor.state_dict(), iter=1), pt)
    out = tmp_path / "export"
    script("s10_rl").export(pt, out)
    fixtures = np.load(out / "fixtures.npz")
    with torch.no_grad():
        y = actor(td.TensorDict({"policy": torch.from_numpy(fixtures["obs"])}, [32]))
    np.testing.assert_allclose(y.numpy(), fixtures["actions"], atol=1e-6)


def test_turn_callback_body_order_and_reset():
    from types import SimpleNamespace as NS

    torch = pytest.importorskip("torch")
    from wf.integrations.deeprobotics_s10.ext.turn_reward import rotation

    names = ["fl", "fr", "hl", "hr"]
    robot = NS(
        data=NS(
            body_lin_vel_w=torch.zeros(1, 4, 3),
            body_quat_w=torch.tensor([[[1.0, 0, 0, 0]] * 4]),
            body_pos_w=torch.zeros(1, 4, 3),
        ),
        find_bodies=lambda n: ([names.index(n)], []),
    )
    sensor = NS(
        data=NS(net_forces_w=torch.zeros(1, 4, 3)),
        find_bodies=lambda n: ([names[::-1].index(n)], []),
    )

    class Scene:
        sensors = {"contact": sensor}

        def __getitem__(self, name):
            return robot

    env = NS(
        scene=Scene(),
        command_manager=NS(get_command=lambda name: torch.tensor([[0.0, 0.0, 0.8]])),
        num_envs=1,
        step_dt=0.02,
        episode_length_buf=torch.tensor([5]),
    )

    def step():
        return rotation(
            env,
            "base",
            NS(name="contact"),
            NS(name="robot"),
            ["fl", "hr"],
            ["fr", "hl"],
            0.055,
            0.1,
            0.2,
        )

    sensor.data.net_forces_w[0, [1, 2], 2] = 40
    robot.data.body_pos_w[0, [0, 3], 2] = 0.06
    first = step()
    robot.data.body_pos_w[0, :, 2] = torch.tensor([0.0, 0.06, 0.06, 0.0])
    sensor.data.net_forces_w[0, :, 2] = torch.tensor([40.0, 0.0, 0.0, 40.0])
    assert step() > first
    env.episode_length_buf.zero_()
    assert step() == first


def test_control_replays_budget_and_validates_parent(tmp_path):
    import json

    rl = script("s10_rl")
    a = tmp_path / "rl_0001"
    b = tmp_path / "rl_0002"
    a.mkdir()
    (b / "export").mkdir(parents=True)
    (b / "export/policy.onnx").touch()
    ck = a / "model_4999.pt"
    ck.write_bytes(b"fixture")
    (a / "checkpoint.txt").write_text(str(ck))
    args = argparse.Namespace(
        stage="turn",
        source=ROOT,
        envs=512,
        iterations=234,
        seed=17,
        resume=ck,
        out=tmp_path / "rl_0003",
    )
    meta = dict(cmd=rl.command(args), source=rl.REV, stage="turn", sha256=rl.digest(ck))
    (b / "run.json").write_text(json.dumps(meta))
    args.stage = "control"
    args.envs, args.iterations, args.seed, args.resume = 1, 2, 3, None
    rl.configure_control(args)
    assert (args.envs, args.iterations, args.seed, args.resume) == (512, 234, 17, ck)
    assert rl.command(args) == meta["cmd"][: -len(rl.TURN)]
    args.out.mkdir()
    with pytest.raises(FileExistsError):
        rl.configure_control(args)
    ck.write_bytes(b"changed")
    with pytest.raises(ValueError, match="parent"):
        rl.configure_control(args)


def test_trace_thresholds_and_drift(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    audit = script("s10_turn_audit")
    turn = audit.Turn(trace=True)
    for i in range(60):
        f = np.array([4, 40, 40, 4] if i < 30 or i >= 40 else [40, 4, 4, 40])
        q = np.array([i * 0.003, i * 0.004])
        turn.samples.append((0.61 + i * 0.001, q, 0.0, 0.6, f, 0.2 * f, np.ones(4) * 0.01))
    path = tmp_path / "t.npz"
    metrics = turn.save(path)
    assert metrics["xy_peak_m"] == pytest.approx(0.295)
    assert metrics["slip_distance_m"] == pytest.approx(0.006)
    assert metrics["slip_m_per_rad"] is None
    assert metrics["sensitivity"]["5N_20ms"]["switches"] == 0
    assert metrics["sensitivity"]["5N_10ms"]["switches"] == 2
    assert metrics["sensitivity"]["2N_10ms"]["switches"] == 0
    with np.load(path) as d:
        assert np.allclose(d["clearance_mm"], 10)
        assert np.allclose(d["slip"][0], [0, 0.2, 0.2, 0])
