"""Train the pinned S10 task in a new, isolated run directory or export a checkpoint."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
REV = "704ebfaa9312873f726906ec8b1cd960879a5a6d"
TASK = "Rough-Deeprobotics-S10-v0"
EXPERIMENT = "deeprobotics_s10_rough"
TURN = [
    "env.commands.base_velocity.rel_only_ang_z_envs=0.35",
    "env.rewards.rotation_gait_status.func=wf.integrations.deeprobotics_s10.ext.turn_reward:rotation",
    "env.rewards.rotation_gait_status.weight=3.0",
    "env.rewards.rotation_gait_status.params.target_height=0.055",
    "env.rewards.rotation_gait_status.params.lin_vel_threshold=0.10",
    "env.rewards.rotation_gait_status.params.ang_vel_threshold=0.20",
    "env.rewards.rotation_gait_symmetry.weight=0.0",
    "env.rewards.feet_slide_ang_z_cmd.weight=0.0",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(checkpoint, out):
    import numpy as np
    import onnxruntime as ort
    import torch

    from wf.integrations.deeprobotics_s10.ext import s10_campus_cfg as cfg

    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    sd = ck["actor_state_dict"]
    if any(not k.startswith(("mlp.", "distribution.")) for k in sd):
        raise ValueError("Unexpected actor state or normalization, refusing to export")
    dims = [57, 512, 256, 128, 16]
    layers = []
    for i in range(4):
        layers.append(torch.nn.Linear(dims[i], dims[i + 1]))
        if i < 3:
            layers.append(torch.nn.ELU())
    actor = torch.nn.Sequential(*layers).eval()
    actor.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")}, strict=True)
    sample = torch.randn((32, 57), generator=torch.Generator().manual_seed(42))
    sample[0] = 0
    sample[0, 5] = -1
    with torch.no_grad():
        y = actor(sample).numpy()
    if not np.isfinite(y).all():
        raise ValueError("Non-finite actor output")
    out.mkdir(parents=True, exist_ok=False)
    tmp = out / "unverified.onnx"
    torch.onnx.export(
        actor,
        sample[:1],
        str(tmp),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=17,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
    actual = np.vstack([sess.run(None, {"obs": x[None]})[0] for x in sample.numpy()])
    np.testing.assert_allclose(actual, y, atol=1e-5, rtol=1e-5, equal_nan=False)
    np.savez(out / "fixtures.npz", obs=sample.numpy(), actions=y)
    meta = dict(
        task=TASK,
        checkpoint_sha256=digest(checkpoint),
        iteration=int(ck["iter"]),
        sha256=digest(tmp),
        max_abs_error=float(abs(actual - y).max()),
        period_s=cfg.POLICY_DT_SEC,
        joint_order=cfg.POLICY_JOINT_ORDER,
        action_scale=cfg.S10_ACTION_SCALE_POLICY.tolist(),
        defaults=cfg.S10_DEFAULT_JOINT_POS_POLICY.tolist(),
        observation_normalization=False,
        angular_velocity_scale=cfg.OBS_ANG_VEL_SCALE,
        joint_velocity_scale=cfg.OBS_JOINT_VEL_SCALE,
    )
    (out / "policy.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(out / "policy.onnx")
    print(out / "policy.onnx", meta["max_abs_error"])


def command(args):
    cli = [
        sys.executable,
        str(args.source / "scripts/reinforcement_learning/rsl_rl/train.py"),
        "--task",
        TASK,
        "--headless",
        "--device",
        "cuda:0",
        "--num_envs",
        str(args.envs),
        "--max_iterations",
        str(args.iterations),
        "--seed",
        str(args.seed),
    ]
    if args.resume:
        cli += ["--resume", "--load_run", "wf_input", "--checkpoint", "model_0.pt"]
    if args.stage == "turn":
        cli += TURN
    return cli


def configure_control(args):
    """Replay the actual RL-0002 budget from its parent without turn overrides."""
    runs = args.out.resolve().parent
    turn = runs / "rl_0002"
    meta = json.loads((turn / "run.json").read_text())
    cli = meta["cmd"]
    args.resume = Path((runs / "rl_0001/checkpoint.txt").read_text().strip())
    if meta["stage"] != "turn" or digest(args.resume) != meta["sha256"]:
        raise ValueError("RL-0001 checkpoint differs from RL-0002 parent")
    if meta["source"] != REV or not (turn / "export/policy.onnx").is_file():
        raise ValueError("Expected completed RL-0002 with pinned source")
    for flag, attr in [
        ("--num_envs", "envs"),
        ("--max_iterations", "iterations"),
        ("--seed", "seed"),
    ]:
        setattr(args, attr, int(cli[cli.index(flag) + 1]))
    if cli[2:] != command(argparse.Namespace(**{**vars(args), "stage": "turn"}))[2:]:
        raise ValueError("Unexpected RL-0002 training arguments")
    if args.out.exists():
        raise FileExistsError(args.out)


def train(args):
    if args.stage == "control":
        configure_control(args)
    if min(args.envs, args.iterations) < 1 or min(args.seed, args.gpu) < 0:
        raise ValueError("Check envs, iterations, seed and gpu")
    args.source = args.source.resolve()
    cli = command(args)
    if args.dry_run:
        print(json.dumps(cli))
        return
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")

    def rev(repo):
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    if rev(args.source) != REV or subprocess.check_output(
        ["git", "diff", "HEAD", "--name-only"], cwd=args.source
    ):
        raise ValueError("Expected clean rl_training at " + REV)
    if not (args.source / "deep_robotics_model/S10/urdf/S10.urdf").is_file():
        raise ValueError("Missing S10 URDF. Initialize rl_training submodules.")
    if args.stage == "turn" and not args.resume:
        raise ValueError("Pass --resume with a trained baseline checkpoint")
    root = args.out.resolve()
    logs = root / "logs/rsl_rl" / EXPERIMENT
    root.mkdir(parents=True, exist_ok=False)
    if args.resume:
        seed = logs / "wf_input/model_0.pt"
        seed.parent.mkdir(parents=True)
        shutil.copyfile(args.resume, seed)
    meta = dict(
        cmd=cli,
        source=REV,
        project=rev(ROOT),
        stage=args.stage,
        gpu=args.gpu,
        resume=str(args.resume) if args.resume else None,
        sha256=digest(args.resume) if args.resume else None,
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        device=torch.cuda.get_device_name(0),
        versions={
            k: importlib.metadata.version(k) for k in ("torch", "rsl-rl-lib", "onnxruntime", "onnx")
        },
        model=rev(args.source / "deep_robotics_model"),
    )
    (root / "run.json").write_text(json.dumps(meta, indent=2))
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(args.source / "source/rl_training"), env.get("PYTHONPATH", "")]
    )
    start = time.monotonic()
    with (root / "train.log").open("w") as log:
        with subprocess.Popen(
            cli,
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as proc:
            next_sample = start
            for line in proc.stdout:
                if time.monotonic() >= next_sample and shutil.which("nvidia-smi"):
                    next_sample = time.monotonic() + 30
                    usage = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-compute-apps=pid,used_memory",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    for row in usage.stdout.splitlines():
                        pid, _, mb = row.partition(",")
                        if pid.strip() == str(proc.pid) and mb.strip().isdigit():
                            meta["sampled_peak_mib"] = max(meta.get("sampled_peak_mib", 0), int(mb))

                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise SystemExit(proc.returncode)
    files = [f for f in logs.glob("*/model_*.pt") if f.parent.name != "wf_input"]
    if not files:
        raise RuntimeError(f"No checkpoints in {logs}. Inspect {root / 'train.log'}")
    last = max(files, key=lambda p: int(p.stem.split("_")[-1]))
    if args.stage == "turn" and "turn_reward" not in (last.parent / "params/env.yaml").read_text():
        raise RuntimeError("Turn reward missing from resolved configuration")
    if args.stage == "control" and "turn_reward" in (last.parent / "params/env.yaml").read_text():
        raise RuntimeError("Unexpected turn reward in control")
    elapsed = time.monotonic() - start
    meta.update(
        elapsed_s=elapsed,
        steps_per_s_including_startup=args.envs * args.iterations * 24 / elapsed,
        checkpoint=str(last.relative_to(root)),
    )
    (root / "run.json").write_text(json.dumps(meta, indent=2))
    (root / "checkpoint.txt").write_text(str(last) + "\n")
    export(last, root / "export")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["base", "turn", "control", "export"])
    p.add_argument("--source", type=Path, default=ROOT / "third_party/repos/rl_training")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--iterations", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.stage == "export":
        if not args.resume or args.dry_run:
            p.error("export requires --resume and cannot use --dry-run")
        export(args.resume, args.out)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        os.environ["PYTHONUNBUFFERED"] = "1"
        train(args)
