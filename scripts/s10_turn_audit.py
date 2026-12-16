"""Independent flat-ground S10 benchmark. Run in the MuJoCo environment."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import bench_s10_physics as bench
import numpy as np


def diagonal(load, threshold, duration):
    on = load > threshold
    air = ~on
    a = air[:, 0] & air[:, 3] & on[:, 1] & on[:, 2]
    b = air[:, 1] & air[:, 2] & on[:, 0] & on[:, 3]
    phases = np.where(a, 1, np.where(b, -1, 0))
    edges = np.r_[0, np.flatnonzero(np.diff(phases)) + 1, len(phases)]
    seq = [
        phases[x]
        for x, y in zip(edges[:-1], edges[1:], strict=True)
        if phases[x] and (y - x) * bench.MUJOCO_SIM_DT_SEC >= duration
    ]
    return a, b, int(np.count_nonzero(np.diff(seq)))


class Turn:
    def __init__(self, trace=False):
        self.trace = trace
        self.samples = []
        self.ids = None
        self.rows = []

    def __call__(self, model, data, cmd):
        import mujoco as mj

        if not self.trace and data.time < 0.6:
            return
        if self.ids is None:
            self.ids = [model.body(x + "_wheel").id for x in ("fl", "fr", "hl", "hr")]
            if self.trace:
                self.floor = next(
                    i
                    for i in range(model.ngeom)
                    if model.geom_bodyid[i] == 0 and model.geom_type[i] == mj.mjtGeom.mjGEOM_PLANE
                )
                self.geoms = [
                    [
                        i
                        for i in range(model.ngeom)
                        if model.geom_bodyid[i] == bid
                        and (model.geom_contype[i] or model.geom_conaffinity[i])
                    ]
                    for bid in self.ids
                ]
        # The flat test has a stationary world. Project contact-point velocity
        # onto the wheel axle in the ground plane, excluding forward roll.
        load = np.zeros(4)
        drag = np.zeros(4)
        wrench = np.empty(6)
        vel = np.empty(6)
        for j, c in enumerate(data.contact):
            b1, b2 = map(int, model.geom_bodyid[c.geom])
            if min(b1, b2) != 0 or max(b1, b2) not in self.ids or c.efc_address < 0:
                continue
            b = max(b1, b2)
            i = self.ids.index(b)
            mj.mj_contactForce(model, data, j, wrench)
            mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, b, vel, 0)
            v = vel[3:] + np.cross(vel[:3], c.pos - data.xipos[b])
            axis = data.xmat[b].reshape(3, 3)[:2, 1]
            load[i] += wrench[0]
            drag[i] += wrench[0] * abs(v[:2] @ axis) / max(np.linalg.norm(axis), 1e-8)
        if self.trace:
            clearance = [
                min(mj.mj_geomDistance(model, data, self.floor, g, 2.0, None) for g in group)
                for group in self.geoms
            ]
            self.samples.append(
                (data.time, data.qpos.copy(), data.qvel[5], cmd[2], load, drag, clearance)
            )
        if data.time < 0.6:
            return
        self.rows.append(
            (load, drag, data.xpos[self.ids, 2].copy(), float(data.qvel[5]), float(cmd[2]))
        )

    def save(self, path):
        t, q, w, cmd, load, drag, clearance = map(np.asarray, zip(*self.samples, strict=True))
        on = load > 5
        slip = np.divide(drag, load, out=np.zeros_like(drag), where=on)
        xy = q[:, :2] - q[0, :2]
        np.savez_compressed(
            path,
            t=t,
            q=q,
            yaw=w,
            cmd=cmd,
            load=load,
            slip=slip,
            clearance_mm=1000 * clearance,
            xy=xy,
        )
        use = t >= 0.6
        grid = {}
        for threshold in (2, 5, 10):
            for ms in (5, 10, 20, 40):
                a, b, n = diagonal(load[use], threshold, ms / 1000)
                grid[f"{threshold}N_{ms}ms"] = dict(
                    switches=n, duty=[float(a.mean()), float(b.mean())]
                )
        # Integrated four-wheel mean, zero contribution when unloaded.
        angle = float(np.abs(w[use]).sum() * bench.MUJOCO_SIM_DT_SEC)
        dist = float(slip[use].mean(1).sum() * bench.MUJOCO_SIM_DT_SEC)
        return dict(
            trace=path.name,
            sensitivity=grid,
            xy_peak_m=float(np.linalg.norm(xy, axis=1).max()),
            xy_end_m=float(np.linalg.norm(xy[-1])),
            abs_rotation_rad=angle,
            slip_distance_m=dist,
            slip_m_per_rad=dist / angle if angle > 1e-6 else None,
            clearance_p95_mm=np.percentile(1000 * clearance[use], 95, axis=0).tolist(),
        )

    def report(self):
        load, drag, z, w, cmd = map(np.asarray, zip(*self.rows, strict=True))
        on = load > 5
        air = ~on
        a, b, switches = diagonal(load, 5, 0.02)
        return dict(
            yaw_rate=float(w.mean()),
            yaw_mae=float(abs(w - cmd).mean()),
            unloaded=air.mean(0).tolist(),
            diagonal_duty=[float(a.mean()), float(b.mean())],
            switches=switches,
            lift_p95_mm=(
                (np.percentile(z, 95, axis=0) - np.percentile(z, 5, axis=0)) * 1000
            ).tolist(),
            load_N=load.mean(0).tolist(),
            lateral_mps=[
                float(d / f) if f > 0 else None
                for d, f in zip((drag * on).sum(0), (load * on).sum(0), strict=True)
            ],
        )


def main():
    import onnxruntime as ort

    p = argparse.ArgumentParser()
    p.add_argument("--xml", required=True, type=Path)
    p.add_argument("--policy", required=True, type=Path, action="append")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--speed", nargs="+", type=float, default=[0.6, 0.8, 1.0])
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--traces", action="store_true")
    args = p.parse_args()
    for path in [args.xml, *args.policy]:
        if not path.is_file():
            p.error(f"Missing {path}. Check S10_POLICY_ONNX, S10_MJCF_XML and exports.")
    if args.traces:
        args.out.parent.mkdir(parents=True, exist_ok=False)
    if args.seconds <= 0.7 or min(args.speed) <= 0:
        p.error("provide positive speeds and >0.7 seconds")
    os.environ["S10_MJCF_XML"] = str(args.xml.resolve(strict=True))
    cfg = bench.load_s10_sensor_config(bench.REPO_ROOT / "configs/robots/lynx_s10.yaml")
    results = []
    for policy in args.policy:
        sess = ort.InferenceSession(str(policy), providers=["CPUExecutionProvider"])
        cases = []
        for speed in args.speed:
            for wz in [speed, -speed]:
                turn = Turn(args.traces)
                r = bench.run_scenario(
                    name=f"spin_{wz:+}",
                    scene_graph={"terrain_preset": "mujoco_flat", "extra": {}},
                    scene_dir=None,
                    robot_cfg=cfg,
                    sess=sess,
                    in_name=sess.get_inputs()[0].name,
                    out_name=sess.get_outputs()[0].name,
                    cmd_fn=lambda _, w=wz: [0, 0, w],
                    duration_s=args.seconds,
                    dt_sec=bench.MUJOCO_SIM_DT_SEC,
                    wheel_armature=bench.S10_WHEEL_ARMATURE,
                    terrain_friction=bench.S10_DEFAULT_GROUND_FRICTION,
                    observer=turn,
                )
                r.update(turn.report())
                if args.traces:
                    r.update(turn.save(args.out.parent / f"p{len(results)}_c{len(cases)}.npz"))
                cases.append(r)
                print(policy, wz, r["yaw_rate"], r["diagonal_duty"], r["switches"], flush=True)
        results.append(
            dict(
                policy=str(policy),
                sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),
                cases=cases,
            )
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            dict(
                seconds=args.seconds,
                xml=os.environ["S10_MJCF_XML"],
                xml_sha256=hashlib.sha256(args.xml.read_bytes()).hexdigest(),
                wheels=["FL", "FR", "HL", "HR"],
                results=results,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
