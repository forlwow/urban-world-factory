"""0013 diagnostic renders for 0007 A/B. Run in the gsplat environment."""

import argparse
import json
import tarfile
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import imageio.v2 as imageio
import numpy as np

from wf.core.artifacts import ArtifactRecord
from wf.integrations.gsplat.audit_ground import _artifact
from wf.integrations.gsplat.contribution import MASKS, geometry, mobile_free, paired, projected_mask
from wf.integrations.gsplat.replay import _SPLAT_KEYS, _ground_assets, _project_tls_returns
from wf.integrations.gsplat.surface_audit import AUDIT_FRAMES
from wf.native.oxford_spires_lidar import load_json
from wf.native.render_geometry import physics_scene_for_rollout, validate_scene_alignment


def renderer(model, intr, w, h, *, device="cuda"):
    import torch

    from wf.integrations.gsplat.train import camera_matrix, composite_background, render

    splats = {k: torch.as_tensor(model[k], device=device) for k in _SPLAT_KEYS}
    degree = int(model["sh_degree"].item())
    mode = str(model["rasterize_mode"].item())
    bg = str(model["background"].item())
    matrix = torch.tensor(camera_matrix(intr), dtype=torch.float32, device=device)

    @torch.no_grad()
    def draw(pose, mask, cuts):
        active = splats
        if mask is not None:
            opacity = splats["opacities"]
            off = torch.as_tensor(mask, device=device).reshape_as(opacity)
            active = dict(splats, opacities=opacity.masked_fill(off, -torch.inf))
        args = (
            active,
            torch.as_tensor(pose, dtype=torch.float32, device=device),
            matrix,
            w,
            h,
            degree,
        )
        val, alpha, _ = render(*args, rasterize_mode=mode)
        rgb = composite_background(val[0, ..., :3], alpha[0], bg, eval_mode=True)
        rgb = (rgb.clamp(0, 1) * 255).round().byte().cpu().numpy()
        prefixes = {}
        for cut in cuts:
            a = render(*args, rasterize_mode=mode, far=cut, alpha_only=True)[1]
            prefixes[cut] = a[0, ..., 0].cpu().numpy()
        return rgb, val[0, ..., 3].cpu().numpy(), alpha[0, ..., 0].cpu().numpy(), prefixes

    return draw


def supported(ref, h, w):
    import torch

    from wf.integrations.gsplat.free_space import CUTS_M, supported_rays

    pixels = torch.as_tensor(ref.pixels).long()
    target = torch.as_tensor(ref.depth_m).float()
    return {cut: supported_rays(pixels, target, h, w, cut, 40.0).numpy() for cut in CUTS_M}


def measure(ref, base, trial, support):
    u, v = ref.pixels.T

    def samples(result):
        return result[1][v, u], result[2][v, u]

    rows = paired(
        ref.depth_m, abs(ref.height_above_ground_m) <= 0.15, samples(base), samples(trial)
    )
    prefix = {}
    for cut, ok in support.items():
        a, b = (r[3][cut][v[ok], u[ok]] for r in (base, trial))
        stats = {"rays": len(a)}
        if len(a):
            stats.update(base=float(a.mean()), trial=float(b.mean()), drop=float((a - b).mean()))
        prefix[f"{int(cut)}m"] = stats
    return dict(
        depth=rows,
        prefix_alpha=prefix,
        rgb_l1=float(abs(trial[0].astype(np.float32) - base[0]).mean() / 255),
    )


def save_preview(path, base, trial):
    # Fixed display ranges across every ablation. Red = nearer, blue = farther.
    valid = (trial[2] >= 0.5) & (base[2] >= 0.5)
    diff = np.where(valid, trial[1] - base[1], 0)
    depth = np.stack((-diff, np.zeros_like(diff), diff), axis=-1).clip(0, 1)
    depth[(base[2] >= 0.5) & ~valid] = (1, 1, 0)
    early = (base[3][1.0] - trial[3][1.0]).clip(0, 1)
    strip = np.hstack(
        (
            trial[0],
            (depth * 255).astype("u1"),
            np.repeat((early * 255).astype("u1")[..., None], 3, axis=2),
        )
    )
    imageio.imwrite(path, strip, quality=94)


def aggregate(rows):
    """Ray-weighted effects. Never average per-frame percentiles."""
    out = {}
    for name in sorted({r["mask"] for r in rows}):
        group = [r for r in rows if r["mask"] == name]
        depths = [r["depth"]["all_2_8"] for r in group]
        counts = {k: sum(d[k] for d in depths) for k in ("rays", "paired", "lost", "gained")}
        if counts["paired"]:
            counts["mae_gain_m"] = (
                sum(
                    (d["base"]["mae_m"] - d["trial"]["mae_m"]) * d["paired"]
                    for d in depths
                    if d["paired"]
                )
                / counts["paired"]
            )
        drops = {}
        for key in group[0]["prefix_alpha"]:
            stats = [r["prefix_alpha"][key] for r in group]
            n = sum(s["rays"] for s in stats)
            drops[key] = sum(s["rays"] * s.get("drop", 0) for s in stats) / n if n else None
        out[name] = dict(depth_2_8=counts, prefix_drop=drops)
    return out


def evaluate(out, frames, names, masks, dynamic, reference, draw, fps, full):
    out.mkdir()
    with ExitStack() as stack:
        log = stack.enter_context((out / "frames.jsonl").open("w"))
        if full:
            video = stack.enter_context(
                imageio.get_writer(
                    str(out / "front.mp4"), fps=fps, codec="libx264", quality=8, macro_block_size=1
                )
            )
        for i in frames:
            pose, ref, support = reference(i)
            base = draw(pose, None, support)
            preview = i in AUDIT_FRAMES
            if preview:
                folder = out / f"frame_{i:06d}"
                folder.mkdir()
                imageio.imwrite(folder / "raw.png", base[0])
            for name in names:
                mask = dynamic(pose) if name == "faint_wide" else masks[name]
                trial = draw(pose, mask, support)
                row = measure(ref, base, trial, support)
                row.update(frame=i, mask=name, removed=int(mask.sum()))
                print(json.dumps(row, allow_nan=False), file=log)
                if preview:
                    save_preview(folder / f"{name}.jpg", base, trial)
                if full:
                    video.append_data(np.hstack((base[0], trial[0])))
            if preview or i % 50 == 0:
                print(out.name, i, flush=True)


def audit(run, out, mode, names, groups):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("0013 needs the gsplat CUDA worker")
    manifest = load_json(run / "manifest.json")
    rollout = _artifact(run, "rollout", "rollout_episode", "episodes/sim_raw", manifest)
    physics = physics_scene_for_rollout(ArtifactRecord.from_dir(rollout))
    capture, terrain = _ground_assets(physics)
    cloud = np.load(capture / "tls/cropped_local.npy", mmap_mode="r").astype(np.float32, copy=False)
    ep = rollout / "ep_00000"
    meta = load_json(ep / "meta.json")
    k = meta["extra"]["camera_intrinsics"]["cam_front"]
    intr = [k[key] for key in ("fx", "fy", "cx", "cy")]
    w, h = int(k["width"]), int(k["height"])
    with h5py.File(ep / "telemetry.h5", "r") as src:
        poses = src["cameras/cam_front_c2w"][:]
        if len(poses) != 434 or len(src["timestamps"]) != 434:
            raise ValueError("Expected 434 aligned 0007 poses")
    frames = {"smoke": (130, 207), "audit": AUDIT_FRAMES, "full": range(len(poses))}[mode]

    def reference(i):
        ref = _project_tls_returns(cloud, poses[i], intr, w, h, terrain)
        return poses[i], ref, supported(ref, h, w)

    summary = dict(
        run=run.name,
        mode=mode,
        frames=list(frames),
        masks=names,
        groups={},
        legend="JPEG: ablated RGB | depth change (red closer, blue farther at 1m, yellow lost) | 1m prefix alpha drop. Video: raw | ablated. Independent masks overlap.",
    )
    for group in groups:
        visual = _artifact(run, "train_" + group, "scene_asset", "scenes", manifest)
        validate_scene_alignment(physics, visual)
        with np.load(visual / "visual/checkpoint.npz", allow_pickle=False) as archive:
            model = {
                key: archive[key]
                for key in (*_SPLAT_KEYS, "sh_degree", "background", "rasterize_mode")
            }
        masks, largest = geometry(model, terrain)
        used = 0
        if "mobile_free" in names:
            prep = _artifact(run, "prepare", "raw_capture", "raw_captures", manifest)
            masks["mobile_free"], used = mobile_free(
                model["means"], prep, load_json(prep / "frames.json")
            )
        summary["groups"][group] = dict(
            scene=visual.name,
            total=len(largest),
            mobile_views=used,
            counts={key: int(mask.sum()) for key, mask in masks.items()},
        )

        def dynamic(pose, model=model, largest=largest):
            return projected_mask(model["means"], largest, model["opacities"], pose, intr)

        evaluate(
            out / group,
            frames,
            names,
            masks,
            dynamic,
            reference,
            renderer(model, intr, w, h),
            meta["fps"],
            mode == "full",
        )
        with (out / group / "frames.jsonl").open() as log:
            summary["groups"][group]["effects"] = aggregate([json.loads(line) for line in log])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "audit", "full"), default="audit")
    p.add_argument("--mask", choices=MASKS)
    p.add_argument("--group", choices=("a", "b", "ab"), default="ab")
    args = p.parse_args()
    if (args.mode == "full") != bool(args.mask):
        p.error("Specify exactly one --mask for full mode only")
    run = args.run_dir.resolve(strict=True)
    names = [args.mask] if args.mask else list(MASKS)
    if args.mode == "smoke":
        names = ["surface", "large20", "faint_wide"]
    tag = "contribution_0013"
    if args.mode != "audit":
        tag += "_" + args.mode
    if args.mask:
        tag += "_" + args.mask
    if args.group != "ab":
        tag += "_" + args.group
    dest = run / f"{run.name}_{tag}.tar"
    with TemporaryDirectory(dir=run, prefix=".0013-") as tmp:
        root = Path(tmp)
        audit(run, root, args.mode, names, args.group)
        archive = root / "result.tar"
        with tarfile.open(archive, "w") as tar:
            for path in sorted(root.iterdir()):
                if path != archive:
                    tar.add(path, arcname=f"{tag}/{path.name}")
        archive.replace(dest)
    print("Upload", dest, flush=True)


if __name__ == "__main__":
    main()
