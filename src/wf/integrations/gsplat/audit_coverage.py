"""Estimate source-view support of paired 0006 rays without training or downloading."""

import argparse
import tarfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import imageio.v2 as imageio
import numpy as np

from wf.core.artifacts import ArtifactRecord
from wf.core.storage import write_json
from wf.integrations.gsplat.audit_ground import _artifact
from wf.integrations.gsplat.replay import _ground_assets
from wf.integrations.gsplat.surface_audit import AUDIT_FRAMES
from wf.native.oxford_spires_ingest import _discover_nvs_root_and_load, extract_timestamp_and_cam
from wf.native.oxford_spires_lidar import load_json, timestamp_ns
from wf.native.render_geometry import physics_scene_for_rollout, validate_scene_alignment


def inventory(nvs, entries, alignment):
    """Use the same rectified intrinsics only for matching source camera models."""
    found = _discover_nvs_root_and_load(nvs)
    if not found:
        raise FileNotFoundError(f"Cannot locate calibrated NVS data in {nvs}")
    root, _, originals, _ = found
    sim = alignment["sim3_alignment"]
    rotation = np.asarray(sim["sim3_rotation"])
    local = np.asarray(alignment["T_local_world"])
    used = {(e["camera"], e["timestamp_ns"]): e for e in entries}
    calibration = {}
    missing = set(used)
    pool = []
    counts = Counter()
    for fr in originals:
        cam = extract_timestamp_and_cam(fr.rel_path)[1]
        if cam is None:
            counts["unknown_camera"] += 1
            continue
        key = cam, timestamp_ns(fr.rel_path)
        if key in used:
            e = used[key]
            missing.discard(key)
            calibration[cam, fr.camera_id] = e
            counts[e["split"]] += 1
            continue
        if fr.split != "train":
            counts["excluded_eval"] += 1
            continue
        if not any(
            (root / sub / fr.rel_path).is_file() for sub in ("", "images", "images_train_eval")
        ):
            counts["absent"] += 1
            continue
        pool.append((fr, cam))
    extras = []
    for fr, cam in pool:
        e = calibration.get((cam, fr.camera_id))
        if e is None:
            counts["unmatched_calibration"] += 1
            continue
        pose = fr.c2w_opencv.copy()
        pose[:3, 3] = sim["sim3_scale"] * (rotation @ pose[:3, 3]) + sim["sim3_translation"]
        pose[:3, :3] = rotation @ pose[:3, :3]
        extras.append(
            dict(
                camera=cam,
                source=fr.rel_path,
                c2w=local @ pose,
                intrinsics=e["intrinsics"],
                width=e["width"],
                height=e["height"],
            )
        )
    if len(used) != len(entries):
        raise ValueError("Repeated camera and timestamp in prepared data")
    if missing:
        raise ValueError(f"NVS does not match 0006: {len(missing)} source identities missing")
    return dict(
        nvs_records=len(originals),
        counts=dict(counts),
        extra_candidates=len(extras),
        extra_by_camera=dict(Counter(x["camera"] for x in extras)),
    ), extras


def ground_jacobian(xyz, pose, intr):
    """Local pixels per metre in horizontal world X,Y for rectified images."""
    z = xyz[:, 2]
    return (
        np.asarray(intr[:2])[None, :, None]
        / z[:, None, None]
        * (pose[:2, :2].T[None] - xyz[:, :2, None] / z[:, None, None] * pose[:2, 2])
    )


def sampling_ratio(j, inverse):
    """Least sampled direction of the target-to-photo pixel map."""
    m = j @ inverse
    tr = (m * m).sum(axis=(1, 2))
    det = m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]
    return np.abs(det) / np.sqrt(
        np.maximum(1e-20, (tr + np.sqrt(np.maximum(0, tr * tr - 4 * det * det))) / 2)
    )


def project(points, pose, intr, w, h):
    xyz = (points - pose[:3, 3]) @ pose[:3, :3]
    ids = np.flatnonzero(xyz[:, 2] > 0.25)
    p = xyz[ids]
    uv = np.rint(p[:, :2] / p[:, 2:] * intr[:2] + intr[2:]).astype(np.int32)
    inside = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < w) & (uv[:, 1] < h)
    return ids[inside], uv[inside], p[inside]


def visible(points, cloud, frame):
    """Approximate visibility from a 4 px TLS z-buffer. Never count unsupported cells."""
    pose = np.asarray(frame["c2w"], dtype=np.float32)
    intr = np.asarray(frame["intrinsics"], dtype=np.float32)
    w, h = int(frame["width"]), int(frame["height"])
    ids, uv, p = project(points, pose, intr, w, h)
    if not len(ids):
        return ids, uv, p
    grid = np.full(((h + 3) // 4, (w + 3) // 4), np.inf, dtype=np.float32)
    for start in range(0, len(cloud), 400000):
        _, xy, q = project(cloud[start : start + 400000], pose, intr, w, h)
        np.minimum.at(grid, (xy[:, 1] // 4, xy[:, 0] // 4), q[:, 2])
    z = grid[uv[:, 1] // 4, uv[:, 0] // 4]
    keep = np.abs(z - p[:, 2]) <= 0.10 + 0.025 * p[:, 2]
    return ids[keep], uv[keep], p[keep]


def read_rays(run, source, intrinsics, frames, limit):
    rng = np.random.default_rng(6)
    chunks = []
    for camera in ("cam_front", "third_person"):
        k = intrinsics[camera]
        intr = np.array([k[t] for t in ("fx", "fy", "cx", "cy")])
        for i in frames:
            pose = source[f"cameras/{camera}_c2w"][i]
            path = Path("ep_00000/surface_0011") / f"{camera}_{i:06d}.npz"
            with (
                np.load(run / "report/demos/replay_a" / path) as a,
                np.load(run / "report/demos/replay_b" / path) as b,
            ):
                if not all(np.array_equal(a[key], b[key]) for key in ("pixels", "tls_z", "ground")):
                    raise ValueError(f"Unpaired TLS samples in {path}")
                valid = np.flatnonzero((a["tls_z"] >= 0.5) & (a["tls_z"] <= 8))
                idx = rng.choice(valid, min(limit, len(valid)), replace=False)
                uv = a["pixels"][idx]
                z = a["tls_z"][idx]
                xyz = np.column_stack(((uv - intr[2:]) / intr[:2], np.ones(len(z)))) * z[:, None]
                ray = xyz @ pose[:3, :3].T
                jac = ground_jacobian(xyz, pose, intr)
                row = dict(
                    points=ray + pose[:3, 3],
                    direction=ray / np.linalg.norm(ray, axis=1)[:, None],
                    inverse=np.linalg.pinv(jac),
                    uv=uv,
                    z=z,
                    ground=a["ground"][idx],
                    front=np.full(len(z), camera == "cam_front"),
                    frame=np.full(len(z), i),
                )
                for group, data in (("a", a), ("b", b)):
                    depth = data["expected_z"][idx]
                    row[group] = np.where(
                        (data["alpha"][idx] >= 0.5) & (depth > 0.05), depth - z, np.nan
                    )
                    row[group + "_early"] = data["before"][idx]
                chunks.append(row)
    return {key: np.concatenate([r[key] for r in chunks]) for key in chunks[0]}


def support(rays, cloud, train, extra):
    n = len(rays["z"])
    count = np.zeros(n, int)
    angle = np.full(n, 180.0)
    ratio = np.zeros(n)
    joint = np.zeros(n, bool)
    relaxed = np.zeros(n, bool)
    strict = np.zeros(n, bool)
    best = np.full(n, -1, int)
    best_uv = np.zeros((n, 2), int)
    score = np.full(n, -1.0)
    per_camera = Counter()
    ranking = []
    for j, e in enumerate(train + extra):
        if j == len(train):
            base = dict(
                count=count.copy(),
                angle=angle.copy(),
                ratio=ratio.copy(),
                joint=joint.copy(),
                relaxed=relaxed.copy(),
                strict=strict.copy(),
            )
        if j % 25 == 0:
            print("Source views", j, "/", len(train) + len(extra), flush=True)
        idx, uv, p = visible(rays["points"], cloud, e)
        if not len(idx):
            continue
        pose = np.asarray(e["c2w"])
        vec = rays["points"][idx] - pose[:3, 3]
        dot = (vec * rays["direction"][idx]).sum(axis=1) / np.linalg.norm(vec, axis=1)
        gap = np.degrees(np.arccos(np.clip(dot, -1, 1)))
        scale = sampling_ratio(ground_jacobian(p, pose, e["intrinsics"]), rays["inverse"][idx])
        good = (gap <= 20) & (scale >= 1) & rays["ground"][idx]
        if j < len(train):
            per_camera[e["camera"]] += len(idx)
            quality = np.minimum(scale, 2) * np.exp(-gap / 45)
            win = quality > score[idx]
            chosen = idx[win]
            best[chosen], best_uv[chosen], score[chosen] = j, uv[win], quality[win]
        else:
            ranking.append(
                dict(
                    source=e["source"],
                    hits=len(idx),
                    new_visible=int((base["count"][idx] == 0).sum()),
                    new_front_ground=int((good & ~base["joint"][idx] & rays["front"][idx]).sum()),
                    new_joint_ground=int((good & ~base["joint"][idx]).sum()),
                )
            )
        count[idx] += 1
        angle[idx] = np.minimum(angle[idx], gap)
        ratio[idx] = np.maximum(ratio[idx], scale)
        joint[idx] |= good
        strict[idx] |= good & (gap <= 10)
        relaxed[idx] |= (gap <= 30) & (scale >= 0.5) & rays["ground"][idx]
    combined = dict(
        count=count, angle=angle, ratio=ratio, joint=joint, strict=strict, relaxed=relaxed
    )
    return (base if extra else combined), combined, best, best_uv, dict(per_camera), ranking


def stats(rays, base, combined, mask):
    def fraction(values):
        return round(float(values[mask].mean()), 5)

    def median(values):
        v = values[mask & np.isfinite(values)]
        return float(np.median(v)) if len(v) else None

    result = dict(samples=int(mask.sum()))
    for name, s in (("train", base), ("with_extra", combined)):
        seen = s["count"] > 0
        metrics = dict(
            visible=fraction(seen),
            views_median=median(s["count"]),
            angle_deg_median_visible=median(np.where(seen, s["angle"], np.nan)),
            within_20deg=fraction(s["angle"] <= 20),
        )
        if rays["ground"][mask].all():
            metrics.update(
                sufficient_sampling=fraction(s["ratio"] >= 1),
                joint=fraction(s["joint"]),
                joint_10deg_1px=fraction(s["strict"]),
                joint_30deg_half_px=fraction(s["relaxed"]),
            )
        result[name] = metrics
    for group in ("a", "b"):
        err = rays[group][mask]
        err = err[np.isfinite(err)]
        result[group] = dict(
            covered=len(err),
            mae_m=float(abs(err).mean()) if len(err) else None,
            bias_m=float(err.mean()) if len(err) else None,
            early_alpha=float(rays[group + "_early"][mask].mean()),
        )
    return result


def summarize(rays, base, combined):
    out = {}
    for camera, front in (("front", True), ("third", False)):
        for lo, hi in ((0.5, 2), (2, 4), (4, 8.01)):
            for kind, ground in (("ground", True), ("other", False)):
                mask = (
                    (rays["front"] == front)
                    & (rays["ground"] == ground)
                    & (rays["z"] >= lo)
                    & (rays["z"] < hi)
                )
                if not mask.any():
                    continue
                label = f"{camera}_{kind}_{lo}_{min(hi, 8)}"
                out[label] = stats(rays, base, combined, mask)
                if ground:
                    for key, subset in (("supported", base["joint"]), ("limited", ~base["joint"])):
                        if (mask & subset).any():
                            out[label + "_" + key] = stats(rays, base, combined, mask & subset)
    return out


def gaussian_stats(path, terrain):
    """Characterize vertical thickness in the local Z-up frame, not visibility."""
    if not path.is_file():
        return {"available": False}
    with np.load(path) as data:
        xyz = data["means"]
        height = xyz[:, 2] - terrain.height_at(xyz[:, :2])
        keep = (height >= -0.15) & (height <= 1.0)
        q = data["quats"][keep]
        w, x, y, z = (q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)).T
        vertical = np.column_stack(
            (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
        )
        scales = np.exp(data["scales"][keep])
        thickness = np.linalg.norm(scales * vertical, axis=1)
        alpha = 1 / (1 + np.exp(-data["opacities"][keep].reshape(-1).clip(-60, 60)))
        result = {"available": True, "total": len(xyz)}
        for lo, hi in ((-0.15, 0.15), (0.15, 0.5), (0.5, 1.01)):
            mask = (height[keep] >= lo) & (height[keep] < hi)
            if mask.any():
                result[f"{lo}_{hi}"] = dict(
                    count=int(mask.sum()),
                    vertical_sigma_m_p50_p90=np.percentile(thickness[mask], [50, 90]).tolist(),
                    max_sigma_m_p90=float(np.percentile(scales[mask].max(axis=1), 90)),
                    opacity_median=float(np.median(alpha[mask])),
                )
    return result


def previews(out, rays, train, images, best, uv, base, combined, intrinsics):
    colors = np.zeros((len(best), 3), np.uint8)
    for i in np.unique(best[best >= 0]):
        frame = train[i]
        photo = imageio.imread(images / frame["name"])
        if photo.shape[:2] != (frame["height"], frame["width"]):
            raise ValueError(f"Unexpected rectified image dimensions for {frame['name']}")
        selected = best == i
        x, y = uv[selected].T
        colors[selected] = photo[y, x, :3]
    legend = np.full_like(colors, [211, 66, 62])
    legend[base["count"] > 0] = [235, 164, 48]
    legend[combined["joint"]] = [44, 151, 232]
    legend[base["joint"]] = [29, 195, 122]
    for name, front in (("cam_front", True), ("third_person", False)):
        k = intrinsics[name]
        for i in np.unique(rays["frame"]):
            mask = (rays["front"] == front) & (rays["frame"] == i) & rays["ground"]
            h, w = int(k["height"]), int(k["width"])
            img = np.zeros((h, w * 2, 3), np.uint8)
            x, y = rays["uv"][mask].T
            img[y, x] = colors[mask]
            img[y, x + w] = legend[mask]
            imageio.imwrite(out / f"{name}_{i:06d}.png", img)


def audit(run, out, quick=False):
    manifest = load_json(run / "manifest.json")
    prep = _artifact(run, "prepare", "raw_capture", "raw_captures", manifest)
    rollout = _artifact(run, "rollout", "rollout_episode", "episodes/sim_raw", manifest)
    scene = physics_scene_for_rollout(ArtifactRecord.from_dir(rollout))
    capture, terrain = _ground_assets(scene)
    data = load_json(prep / "frames.json")
    alignment = load_json(prep / "alignment.json")
    images = Path(data["image_root"])
    root = run.parent.parent / "01_artifacts/raw_captures"
    if not images.is_dir():
        images = root / images.parent.name / "images"
    entries = data["frames"]
    train = [e for e in entries if e["split"] == "train"]
    if len(train) != 257 or len(entries) != 277:
        raise ValueError("Expected 0006 split with 257 training and 20 held out images")
    info, extra = inventory(root / "oxford_spires_keble_04_source/nvs_keble_04", entries, alignment)
    print("Local inventory", info, flush=True)
    report = dict(
        inventory=info,
        quick=quick,
        geometry={},
        capture_height_m=alignment.get("camera_height_above_ground_m"),
        sim3_rmse_m=alignment["sim3_alignment"].get("sim3_rmse_m"),
        legend="Left: sparse training photo reprojection. Right: red no confirmed view, orange limited, green supported, blue supported only with extra NVS. Black unsampled. Joint: <=20 degrees and >=1 source pixel/target pixel in both ground directions in one photo.",
    )
    for group in "ab":
        visual = _artifact(run, "train_" + group, "scene_asset", "scenes", manifest)
        validate_scene_alignment(scene, visual)
        report["geometry"][group] = gaussian_stats(visual / "visual/checkpoint.npz", terrain)
    ep = rollout / "ep_00000"
    intrinsics = load_json(ep / "meta.json")["extra"]["camera_intrinsics"]
    frames = (130, 200) if quick else AUDIT_FRAMES
    with h5py.File(ep / "telemetry.h5", "r") as source:
        if len(source["timestamps"]) != 434:
            raise ValueError("Expected 434-frame rollout")
        rays = read_rays(run, source, intrinsics, frames, 4096 if quick else 16384)
    cloud = np.load(capture / "tls/cropped_local.npy", mmap_mode="r").astype(np.float32, copy=False)
    if quick:
        train = train[::12]
        extra = extra[::12]
    base, combined, best, uv, hits, ranking = support(rays, cloud, train, extra)
    report.update(
        frames=list(frames),
        evaluated_train=len(train),
        evaluated_extra=len(extra),
        train_hits_by_camera=hits,
        groups=summarize(rays, base, combined),
    )
    report["by_frame"] = {}
    report["camera_splits"] = {
        cam: dict(Counter(e["split"] for e in entries if e["camera"] == cam))
        for cam in sorted({e["camera"] for e in entries})
    }
    for i in frames:
        mask = (rays["frame"] == i) & rays["front"] & rays["ground"]
        if mask.any():
            report["by_frame"][str(i)] = stats(rays, base, combined, mask)
    previews(out, rays, train, images, best, uv, base, combined, intrinsics)
    write_json(
        out / "extra_candidates.json",
        sorted(
            ranking,
            key=lambda r: (-r["new_front_ground"], -r["new_joint_ground"], -r["new_visible"]),
        ),
    )
    write_json(out / "summary.json", report)
    print("Front ground 2–4 m", report["groups"].get("front_ground_2_4"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--quick", action="store_true", help="Pipeline smoke only, subsamples source views"
    )
    args = parser.parse_args()
    run = args.run_dir.resolve()
    label = "coverage_0012_quick" if args.quick else "coverage_0012"
    dest = run / f"{run.name}_{label}.tar"
    with TemporaryDirectory(dir=run) as tmp:
        out = Path(tmp) / label
        out.mkdir()
        audit(run, out, args.quick)
        archive = Path(tmp) / dest.name
        with tarfile.open(archive, "w") as tar:
            tar.add(out, arcname=label)
        archive.replace(dest)
    print("Upload", dest)


if __name__ == "__main__":
    main()
