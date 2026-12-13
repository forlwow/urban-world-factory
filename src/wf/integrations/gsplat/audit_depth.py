"""Compare cached raw A/B camera-Z depths against identical TLS rays on CPU."""

import argparse
import json
import tarfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import imageio.v2 as imageio
import numpy as np

from wf.core.artifacts import ArtifactRecord
from wf.core.storage import write_json
from wf.integrations.gsplat.audit_ground import _artifact
from wf.integrations.gsplat.replay import _ground_assets, _project_tls_returns
from wf.native.oxford_spires_lidar import load_json
from wf.native.render_geometry import physics_scene_for_rollout, validate_scene_alignment

CAMERAS = ("cam_front", "third_person")
PREVIEWS = {36, 124, 130, 136, 150, 175, 191, 200, 207, 236, 320, 352}


class Errors:
    """Streaming absolute histogram matches replay._summary, including overflow bin."""

    def __init__(self):
        self.hist = np.zeros(10001, dtype=np.int64)
        self.bias = self.absolute = 0.0
        self.far = self.close = 0

    def add(self, e):
        absolute = np.abs(e)
        bins = np.minimum(absolute / 0.01, 10000).astype(np.int64)
        self.hist += np.bincount(bins, minlength=len(self.hist))
        self.bias += float(e.sum(dtype=np.float64))
        self.absolute += float(absolute.sum(dtype=np.float64))
        self.far += int((e > 0.5).sum())
        self.close += int((e < -0.5).sum())

    def report(self):
        n = int(self.hist.sum())
        if not n:
            return {"rays": 0, "abs_p90_m": None}
        p90 = np.searchsorted(self.hist.cumsum(), np.ceil(0.9 * n))
        return dict(
            rays=n,
            bias_m=self.bias / n,
            mae_m=self.absolute / n,
            abs_p90_m=round(float(p90 + 1) * 0.01, 3),
            too_far_gt_50cm=self.far,
            too_close_gt_50cm=self.close,
        )


def compare(tls, samples, totals):
    z = tls.depth_m
    ground = np.abs(tls.height_above_ground_m) <= 0.15
    near = (z >= 2) & (z <= 8)
    errors = {}
    row = {"reference": int(near.sum())}
    for key, (depth, alpha) in samples.items():
        valid = np.isfinite(depth) & (depth > 0.05) & (alpha >= 0.5)
        e = np.where(valid, depth - z, np.nan)
        errors[key] = e
        covered = e[near & valid]
        totals[key]["all_2_8"].add(covered)
        row[key] = {
            "missing": int((near & ~valid).sum()),
            "bias_m": float(covered.mean()) if covered.size else None,
            "abs_p90_m": float(np.percentile(np.abs(covered), 90)) if covered.size else None,
        }
    shared = np.isfinite(errors["a"]) & np.isfinite(errors["b"])
    masks = {
        "paired_2_8": near,
        "ground_2_8": near & ground,
        "non_ground_2_8": near & ~ground,
        "under_2": z < 2,
        "2_to_4": near & (z < 4),
        "4_to_6": near & (z >= 4) & (z < 6),
        "6_to_8": near & (z >= 6),
        "over_8_to_15": (z > 8) & (z <= 15),
    }
    for name, mask in masks.items():
        paired = shared & mask
        for key, e in errors.items():
            if key in ("a", "b"):
                totals[key][name].add(e[paired])
            if "baseline_b" in errors:
                common = paired & np.isfinite(errors["baseline_b"])
                totals[key]["three_way_" + name].add(e[common])
    return row, errors


def preview(tls, errors, shape):
    u, v = tls.pixels.T
    images = []
    for key in ("a", "b"):
        e = errors[key]
        rgb = np.zeros((*shape, 3), dtype=np.uint8)
        valid = np.isfinite(e)
        rgb[v, u] = [255, 200, 0]
        value = np.minimum(np.abs(e[valid]), 1)
        rgb[v[valid], u[valid]] = (
            np.stack(
                [
                    np.where(e[valid] > 0, value, 0),
                    0.35 * (1 - value),
                    np.where(e[valid] < 0, value, 0),
                ],
                axis=1,
            )
            * 255
        )
        images.append(rgb)
    return np.hstack(images)


def audit_camera(camera, source, saved, k, points, ground, output, log):
    stamps = source["timestamps"][:]
    poses = source[f"cameras/{camera}_c2w"]
    # S10 stores pixel dimensions as floats alongside the optical intrinsics.
    dims = (k["height"], k["width"])
    if not all(float(v).is_integer() and float(v) > 0 for v in dims):
        raise ValueError(f"Invalid pixel dimensions for {camera}: {dims}")
    shape = (int(dims[0]), int(dims[1]))
    intr = [k[name] for name in ("fx", "fy", "cx", "cy")]
    if not len(stamps) or poses.shape != (len(stamps), 4, 4):
        raise ValueError(f"Invalid poses or timestamps for {camera}")
    arrays = {}
    for key, h in saved.items():
        if h.attrs.get("depth_mode") != "camera_z_m" or not np.array_equal(
            stamps, h["timestamps"][:]
        ):
            raise ValueError(f"Depth mode or timestamps differ for {key}")
        arrays[key] = (h[camera]["depth_m"], h[camera]["alpha"])
        if any(x.shape != (len(stamps), *shape) for x in arrays[key]):
            raise ValueError(f"Frame shape mismatch for {key}/{camera}")
    totals = {key: defaultdict(Errors) for key in saved}
    for i in range(len(stamps)):
        tls = _project_tls_returns(points, poses[i], intr, shape[1], shape[0], ground)
        u, v = tls.pixels.T
        samples = {key: (d[i][v, u], a[i][v, u]) for key, (d, a) in arrays.items()}
        row, errors = compare(tls, samples, totals)
        log.write(json.dumps(dict(camera=camera, frame=i, **row), allow_nan=False) + "\n")
        if i in PREVIEWS:
            imageio.imwrite(output / f"{camera}_{i:06d}.png", preview(tls, errors, shape))
        if i % 50 == 0:
            print(camera, i, len(stamps), flush=True)
    return {
        key: {name: stats.report() for name, stats in groups.items()}
        for key, groups in totals.items()
    }


def replay_check(actual, ref, rows, baseline, key):
    """Keep projection drift separate from missing cached depth. Never hide a mismatch."""
    reference = sum(row["reference"] for row in rows)
    missing = sum(row[key]["missing"] for row in rows)
    if reference - missing != actual["rays"]:
        raise ValueError("Depth histogram and per-frame coverage disagree")
    delta = {
        "reference": reference - ref["reference_2_8m"],
        "covered": actual["rays"] - ref["covered_2_8m"],
        "missing": missing - (ref["reference_2_8m"] - ref["covered_2_8m"]),
    }
    changed = []
    for row in rows:
        i = row["frame"]
        if i not in baseline:
            continue
        old = baseline[i]
        dr = row["reference"] - old["reference_2_8m"]
        dm = row[key]["missing"] - (old["reference_2_8m"] - old["covered_2_8m"])
        if dr or dm:
            changed.append(dict(frame=i, reference_delta=dr, missing_delta=dm))
    p90 = actual["abs_p90_m"]
    original = ref["abs_depth_p90_m"]
    exact = not any(delta.values()) and p90 == original and not changed
    return dict(
        status="exact" if exact else "review_required",
        delta=delta,
        reference=reference,
        missing=missing,
        original_p90_m=original,
        actual_p90_m=p90,
        baseline_frames_compared=sum(row["frame"] in baseline for row in rows),
        changed_frames=changed,
    )


def run_audit(run, output, baseline_b=None):
    manifest = load_json(run / "manifest.json")
    rollout = _artifact(run, "rollout", "rollout_episode", "episodes/sim_raw", manifest)
    scene = physics_scene_for_rollout(ArtifactRecord.from_dir(rollout))
    capture, ground = _ground_assets(scene)
    points = np.load(capture / "tls" / "cropped_local.npy").astype(np.float32)
    episode = rollout / "ep_00000"
    intr = load_json(episode / "meta.json")["extra"]["camera_intrinsics"]
    report = {
        "run": run.name,
        "episode": episode.name,
        "legend": "Raw camera Z minus TLS Z (m). Left A, right B. Red far, blue close (saturate at 1m), green aligned, yellow missing, black no TLS. Paired bins require both valid. Ground within 15cm. Absolute P90 uses 1cm upper edges, overflow at 100m.",
        "views": {},
        "checks": {},
        "status": "exact",
    }
    with ExitStack() as stack:
        source = stack.enter_context(h5py.File(episode / "telemetry.h5", "r"))
        log = stack.enter_context((output / "frames.jsonl").open("w"))
        saved = {}
        expected = {}
        baseline = {}
        sources = {"a": (run, "a", manifest), "b": (run, "b", manifest)}
        if baseline_b is not None:
            prior = load_json(baseline_b / "manifest.json")
            old_rollout = _artifact(
                baseline_b, "rollout", "rollout_episode", "episodes/sim_raw", prior
            )
            if old_rollout.resolve() != rollout.resolve():
                raise ValueError("Baseline uses a different rollout")
            sources["baseline_b"] = (baseline_b, "b", prior)
            report["baseline_b"] = baseline_b.name
        for key, (root, group, meta) in sources.items():
            validate_scene_alignment(
                scene, _artifact(root, f"train_{group}", "scene_asset", "scenes", meta)
            )
            folder = root / "report" / "demos" / f"replay_{group}" / episode.name
            saved[key] = stack.enter_context(h5py.File(folder / "background_depth.h5", "r"))
            expected[key] = load_json(folder / "summary.json")["views"]
            baseline[key] = defaultdict(dict)
            original_log = folder / "frames.jsonl"
            if original_log.is_file():
                with original_log.open() as stream:
                    for row in map(json.loads, stream):
                        baseline[key][row["camera"]][row["frame"]] = row
        for camera in CAMERAS:
            view = audit_camera(camera, source, saved, intr[camera], points, ground, output, log)
            report["views"][camera] = view
    with (output / "frames.jsonl").open() as stream:
        rows = defaultdict(list)
        for row in map(json.loads, stream):
            rows[row["camera"]].append(row)
    for camera, view in report["views"].items():
        checks = report["checks"][camera] = {}
        for key, data in view.items():
            actual = data["all_2_8"]
            check = replay_check(
                actual, expected[key][camera], rows[camera], baseline[key][camera], key
            )
            checks[key] = check
            if check["status"] != "exact":
                report["status"] = "review_required"
                print(
                    "WARNING: replay differs",
                    camera,
                    key,
                    check["delta"],
                    "original P90",
                    check["original_p90_m"],
                    flush=True,
                )
            print(camera, key, actual, flush=True)
    if report["status"] != "exact":
        print("Diagnostic only: review summary.json checks before accepting results.", flush=True)
    write_json(output / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline-b", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    name = f"{run.name}_depth_0010"
    dest = run / f"{name}.tar"
    with TemporaryDirectory(dir=run) as tmp:
        output = Path(tmp) / "depth_0010"
        output.mkdir()
        run_audit(run, output, args.baseline_b)
        archive = Path(tmp) / dest.name
        with tarfile.open(archive, "w") as tar:
            tar.add(output, arcname=output.name)
        archive.replace(dest)
    print("Upload", dest)


if __name__ == "__main__":
    main()
