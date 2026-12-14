"""Train and render a static metric scene with the pinned gsplat API."""

from __future__ import annotations

import functools
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import export_splats, rasterization
from gsplat.strategy import MCMCStrategy
from pytorch_msssim import ssim
from scipy.spatial import cKDTree

from wf.integrations.gsplat.free_space import (
    CUTS_M,
    prefix_loss,
    supported_rays,
    surface_loss,
    surface_window,
)
from wf.integrations.gsplat.mobile_ground import GroundPrior, ground_seeds
from wf.native.oxford_spires_lidar import load_json

_SH0 = 0.28209479177387814


def render(
    splats,
    c2w,
    camera,
    width,
    height,
    sh_degree,
    *,
    rasterize_mode: str = "antialiased",
    near=0.05,
    far=100.0,
    alpha_only=False,
):
    return rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=splats["scales"].exp(),
        opacities=splats["opacities"].sigmoid(),
        colors=splats["means"][:, :1]
        if alpha_only
        else torch.cat((splats["sh0"], splats["shN"]), dim=1),
        viewmats=torch.linalg.inv(c2w)[None],
        Ks=camera[None],
        width=width,
        height=height,
        sh_degree=None if alpha_only else sh_degree,
        packed=True,
        near_plane=near,
        far_plane=far,
        render_mode="D" if alpha_only else "RGB+ED",
        rasterize_mode=rasterize_mode,
    )


def _check_prefix_gradient(surface=False):
    """Check the actual gsplat wheel before trusting an alpha-only training signal."""
    pose = torch.eye(4, device="cuda")
    k = torch.tensor([[30.0, 0.0, 16.0], [0.0, 30.0, 16.0], [0.0, 0.0, 1.0]], device="cuda")
    logits = torch.zeros(2, device="cuda", requires_grad=True)
    probe = dict(
        means=torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 3.0]], device="cuda"),
        scales=torch.full((2, 3), math.log(0.1), device="cuda"),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2, device="cuda"),
        opacities=logits,
    )
    alpha = render(probe, pose, k, 32, 32, 0, far=2.0, alpha_only=True)[1]
    grad = torch.autograd.grad(alpha.sum(), logits)[0]
    if not (torch.isfinite(grad).all() and grad[0] > 0 and grad[1] == 0):
        raise RuntimeError("gsplat failed the 2 m clipped alpha gradient check")

    if surface:

        def at(cut):
            return render(probe, pose, k, 32, 32, 0, far=cut, alpha_only=True)[1][0, 16, 16, 0]

        check = surface_loss(at(2.75), at(3.25), 0.9)
        grad = torch.autograd.grad(check, logits)[0]
        if not (torch.isfinite(grad).all() and grad[0] > 0 and grad[1] < 0):
            raise RuntimeError("Invalid gsplat surface interval gradients")


def composite_background(rgb, alpha, background: str, *, eval_mode: bool = False):
    if background == "black":
        return rgb
    if background == "white" or (background == "random" and eval_mode):
        return rgb + (1.0 - alpha)
    if background == "random":
        bg = torch.rand((1, 1, 3), device=rgb.device, dtype=rgb.dtype)
        return rgb + bg * (1.0 - alpha)
    raise ValueError(f"Unsupported background mode '{background}'; expected white, black or random")


def camera_matrix(intrinsics):
    fx, fy, cx, cy = intrinsics
    return ((fx, 0.0, cx), (0.0, fy, cy), (0.0, 0.0, 1.0))


def _load_frame(entry, capture, image_root, scale):
    path = image_root / entry["name"]
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read {path}")
    height, width = image.shape[:2]
    if (width, height) != (entry["width"], entry["height"]):
        raise ValueError(f"Training image has unexpected dimensions: {path}")
    out_w, out_h = round(width * scale), round(height * scale)
    sx, sy = out_w / width, out_h / height
    if (out_w, out_h) != (width, height):
        image = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA)
    fx, fy, cx, cy = entry["intrinsics"]
    camera = camera_matrix((fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5))
    c2w = np.array(entry["c2w"], dtype=np.float32)
    pixels = np.empty((0, 2), dtype=np.int64)
    depth = np.empty(0, dtype=np.float32)
    if entry["depth"]:
        with np.load(capture / entry["depth"]) as target:
            if len(target["depth_m"]):
                xy = np.floor((target["pixels"] + 0.5) * (sx, sy)).astype(np.int64)
                linear = xy[:, 1] * out_w + xy[:, 0]
                order = np.lexsort((target["depth_m"], linear))
                _, first = np.unique(linear[order], return_index=True)
                keep = order[first]
                pixels = xy[keep]
                depth = target["depth_m"][keep]
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), c2w, camera, pixels, depth


def _initialize(capture: Path, sh_degree: int, seed: int, cameras=None, height=1.8):
    with np.load(capture / "seeds.npz") as values:
        xyz = values["xyz"]
        rgb = values["rgb"].astype(np.float32) / 255
    prior, count = None, 0
    if cameras is not None:
        xyz, rgb, q, cells, planes = ground_seeds(xyz, rgb, cameras, height)
        count = len(planes)
        if count < 100 or len(xyz) < 4:
            raise ValueError("Insufficient ground support for 0007")
        prior = GroundPrior(cells, planes, "cuda")
    distances, _ = cKDTree(xyz).query(xyz, k=4)
    scales = np.clip(np.sqrt((distances[:, 1:] ** 2).mean(axis=1)), 0.01, 0.35)
    n = len(xyz)
    torch.manual_seed(seed)
    tensors = {
        "means": torch.tensor(xyz, dtype=torch.float32, device="cuda"),
        "scales": torch.tensor(np.log(scales), dtype=torch.float32, device="cuda")[:, None].repeat(
            1, 3
        ),
        "quats": torch.tensor([1.0, 0, 0, 0], device="cuda").repeat(n, 1),
        "opacities": torch.full((n,), math.log(0.1 / 0.9), device="cuda"),
        "sh0": torch.tensor((rgb - 0.5) / _SH0, device="cuda")[:, None],
        "shN": torch.zeros((n, (sh_degree + 1) ** 2 - 1, 3), device="cuda"),
    }
    if count:
        tensors["quats"][:count] = torch.as_tensor(q, device="cuda")
        tensors["scales"][:count] = torch.tensor([0.065, 0.065, 0.01], device="cuda").log()
    return (
        torch.nn.ParameterDict({key: torch.nn.Parameter(value) for key, value in tensors.items()}),
        prior,
        count,
    )


def _frame_on_gpu(frame):
    image, c2w, camera, pixels, depth = frame
    return (
        torch.from_numpy(image).to("cuda").float() / 255,
        torch.from_numpy(c2w).to("cuda"),
        torch.tensor(camera, dtype=torch.float32, device="cuda"),
        torch.from_numpy(pixels).to("cuda"),
        torch.from_numpy(depth).to("cuda"),
    )


def _photo_ssim(gt, prediction):
    return ssim(gt.permute(2, 0, 1)[None], prediction.permute(2, 0, 1)[None], data_range=1.0)


def _depth_loss(depth, alpha, pixels, target, max_depth_m: float = 15.0):
    u, v = pixels.T
    valid = (target > 0.25) & (target <= max_depth_m)
    if not torch.any(valid):
        return depth.new_zeros(())
    u, v, target = u[valid], v[valid], target[valid]
    confidence = alpha[0, v, u, 0]
    estimate = depth[0, v, u].clamp_min(0.1)
    # Supervise in disparity (1/z) space so near-field ground geometry gets strong,
    # well-conditioned gradients while distant returns cannot overpower RGB loss.
    residual = F.smooth_l1_loss(1.0 / estimate, 1.0 / target, beta=0.05, reduction="none")
    return (residual * confidence.detach() + 0.02 * (1.0 - confidence)).mean()


def cosine_depth_weight(
    base_weight: float, step: int, start_iter: int, stop_iter: int, floor: float = 0.0
) -> float:
    """Cosine-anneal depth supervision to a configurable floor within the active interval."""
    if base_weight <= 0.0 or step < start_iter or step >= stop_iter:
        return 0.0
    span = max(1, stop_iter - start_iter)
    progress = (step - start_iter) / span
    return floor + (base_weight - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def _evaluate(splats, load_frame, ids, degree, perceptual, *, background: str, rasterize_mode: str):
    if perceptual is not None:
        perceptual.to("cuda").eval()
    results = []
    for index in ids:
        image, c2w, camera, _, _ = _frame_on_gpu(load_frame(index))
        height, width = image.shape[:2]
        colors, alpha, _ = render(
            splats, c2w, camera, width, height, degree, rasterize_mode=rasterize_mode
        )
        prediction = composite_background(
            colors[0, ..., :3], alpha[0], background, eval_mode=True
        ).clamp(0, 1)
        mse = F.mse_loss(prediction, image).clamp_min(1e-10)
        row = dict(psnr_db=float(-10 * mse.log10()), ssim=float(_photo_ssim(image, prediction)))
        if perceptual is not None:
            a = image.permute(2, 0, 1)[None]
            b = prediction.permute(2, 0, 1)[None]
            row["lpips"] = float(perceptual(a, b, normalize=True).item())
        results.append(row)
    average = {key: float(np.mean([row[key] for row in results])) for key in results[0]}
    return results, average


def train(capture: Path, visual: Path, params: dict) -> dict:
    import time

    if not torch.cuda.is_available():
        raise RuntimeError("gsplat training requires an NVIDIA CUDA GPU in the gsplat environment")
    start = time.monotonic()
    data = load_json(capture / "frames.json")
    if data["depth_mode"] != "camera_z_m":
        raise ValueError("Expected axial depth in meters for gsplat RGB+ED")
    entries = data["frames"]
    image_root = Path(data["image_root"])
    iterations = int(params["iterations"])
    max_points = int(params["max_points"])
    depth_weight = float(params["depth_weight"])
    floor = float(params.get("depth_floor", 0))
    surface_weight = float(params.get("surface_weight", 0))
    minimum = float(params.get("surface_min_alpha", 0.5))
    if not 0 <= floor <= depth_weight or not 0 < minimum <= 1:
        raise ValueError("Invalid depth floor or surface alpha threshold")
    if not math.isfinite(surface_weight) or surface_weight < 0:
        raise ValueError("Invalid surface weight")
    free_weight = float(params.get("free_space_weight", 0))
    if not math.isfinite(free_weight) or free_weight < 0:
        raise ValueError("free_space_weight must be finite and nonnegative")
    depth_max_m = float(params.get("depth_max_m", 15.0))
    refine_stop = int(params.get("refine_stop_iter", min(int(iterations * 0.75), 25_000)))
    depth_start = int(params.get("depth_start_iter", min(500, iterations // 5)))
    depth_stop = int(params.get("depth_stop_iter", refine_stop))
    background = str(params.get("background", "white"))
    rasterize_mode = str(params.get("rasterize_mode", "antialiased"))
    exposure_comp = bool(params.get("exposure_comp", True))
    degree = int(params["sh_degree"])
    scale = float(params["resolution_scale"])
    seed = int(params["seed"])
    if iterations <= 0 or max_points < 4 or not 0 <= degree <= 3 or not 0 < scale <= 1:
        raise ValueError("Invalid training budget, SH degree or resolution")
    if (
        not math.isfinite(depth_weight)
        or depth_weight < 0
        or not math.isfinite(depth_max_m)
        or depth_max_m <= 0.25
    ):
        raise ValueError(
            "depth_weight must be finite/nonnegative and depth_max_m must exceed 0.25 m"
        )
    if not 0 <= refine_stop <= iterations or not 0 <= depth_start < depth_stop <= iterations:
        raise ValueError("Invalid refine_stop_iter, depth_start_iter, or depth_stop_iter")
    if background not in ("white", "black", "random"):
        raise ValueError(f"Unsupported background mode: {background}")
    if rasterize_mode not in ("classic", "antialiased"):
        raise ValueError(f"Unsupported rasterize_mode: {rasterize_mode}")
    train_ids = [i for i, entry in enumerate(entries) if entry["split"] == "train"]
    test_ids = [i for i, entry in enumerate(entries) if entry["split"] == "holdout"]
    if (
        not train_ids
        or not test_ids
        or (
            (depth_weight or free_weight or surface_weight)
            and not any(entries[i]["depth"] for i in train_ids)
        )
    ):
        raise ValueError("Empty training/holdout split or missing mobile LiDAR targets")
    train_slot = {frame_idx: slot for slot, frame_idx in enumerate(train_ids)}

    @functools.lru_cache(maxsize=16)
    def load_frame(index):
        return _load_frame(entries[index], capture, image_root, scale)

    perceptual = None
    if params["lpips"]:
        import lpips

        # Resolve weights before training; keep the model on the CPU until evaluation.
        perceptual = lpips.LPIPS(net="alex")

    if params.get("expected_split") and [len(train_ids), len(test_ids)] != params["expected_split"]:
        raise ValueError("Unexpected train/holdout split")
    if free_weight or surface_weight:
        _check_prefix_gradient(bool(surface_weight))
    rng = np.random.default_rng(seed)
    torch.cuda.reset_peak_memory_stats()
    camera_centers = np.array([entries[i]["c2w"] for i in train_ids])[:, :3, 3]
    weight = float(params.get("ground_weight", 0))
    if not math.isfinite(weight) or weight < 0 or (weight and not params.get("mobile_ground")):
        raise ValueError("Invalid ground weight or missing mobile ground initialization")
    splats, prior, ground_count = _initialize(
        capture,
        degree,
        seed,
        camera_centers if params.get("mobile_ground") else None,
        params.get("ground_height_m", 1.8),
    )
    ground_steps = ground_matches = 0
    ground_total = torch.zeros((), device="cuda")
    if len(splats["means"]) > max_points:
        raise ValueError("MCMC cap is below the input seed count")
    scene_radius = max(
        1.0, float(np.linalg.norm(camera_centers - camera_centers.mean(0), axis=1).max())
    )
    lrs = dict(
        means=1.6e-4 * scene_radius,
        scales=5e-3,
        quats=1e-3,
        opacities=5e-2,
        sh0=2.5e-3,
        shN=1.25e-4,
    )
    optimizers = {
        key: torch.optim.Adam([{"params": splats[key], "name": key}], lr=lr, eps=1e-15)
        for key, lr in lrs.items()
    }
    exp_log_scale = torch.zeros((len(train_ids), 3), device="cuda", requires_grad=True)
    exp_bias = torch.zeros((len(train_ids), 3), device="cuda", requires_grad=True)
    exp_optimizer = (
        torch.optim.Adam([exp_log_scale, exp_bias], lr=1e-3, eps=1e-15) if exposure_comp else None
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], gamma=0.01 ** (1 / iterations)
    )
    strategy = MCMCStrategy(cap_max=max_points, refine_stop_iter=refine_stop)
    strategy.check_sanity(splats, optimizers)
    state = strategy.initialize_state()
    order = np.empty(0, dtype=np.int64)
    supervised_steps = 0
    surface_steps = surface_rays = 0
    delta_sum = 0.0
    surface_rng = np.random.default_rng(seed + 6)
    prefix_steps = 0
    prefix_rays = 0
    prefix_sum = 0.0
    active_degree = 0
    for step in range(iterations):
        if step % len(train_ids) == 0:
            order = rng.permutation(train_ids)
        frame_idx = int(order[step % len(train_ids)])
        image, c2w, camera, pixels, target = _frame_on_gpu(load_frame(frame_idx))
        height, width = image.shape[:2]
        active_degree = min(degree, step // 1000)
        values, alpha, info = render(
            splats, c2w, camera, width, height, active_degree, rasterize_mode=rasterize_mode
        )
        prediction = composite_background(values[0, ..., :3], alpha[0], background, eval_mode=False)
        exp_reg = prediction.new_zeros(())
        if exp_optimizer is not None and step >= depth_start:
            slot = train_slot[frame_idx]
            ls = (exp_log_scale[slot] - exp_log_scale.mean(dim=0)).clamp(-0.35, 0.35)
            bi = (exp_bias[slot] - exp_bias.mean(dim=0)).clamp(-0.15, 0.15)
            prediction = (prediction * ls.exp() + bi).clamp(0.0, 1.0)
            exp_reg = 1e-3 * (ls.pow(2).mean() + bi.pow(2).mean())
        rgb_loss = 0.8 * F.l1_loss(prediction, image) + 0.2 * (1 - _photo_ssim(image, prediction))
        loss = (
            rgb_loss
            + exp_reg
            + 0.01 * (splats["opacities"].sigmoid().mean() + splats["scales"].exp().mean())
        )
        d_loss = loss.new_zeros(())
        w_depth = cosine_depth_weight(depth_weight, step, depth_start, depth_stop, floor)
        if w_depth > 0.0 and len(target):
            d_loss = _depth_loss(values[..., 3], alpha, pixels, target, max_depth_m=depth_max_m)
            loss = loss + w_depth * d_loss
            supervised_steps += 1
        # Cycle one clipped pass every other step. The ordinary depth loss
        # anneals away, but weak empty-space supervision continues through cooldown.
        offset = step - depth_start
        if free_weight and offset >= 0 and offset % 2 == 0 and len(target):
            cut = CUTS_M[(offset // 2) % len(CUTS_M)]
            mask = supported_rays(pixels, target, height, width, cut, depth_max_m)
            count = int(mask.sum())
            if count >= 16:
                early = render(
                    splats,
                    c2w,
                    camera,
                    width,
                    height,
                    active_degree,
                    rasterize_mode=rasterize_mode,
                    far=cut,
                    alpha_only=True,
                )[1]
                penalty = prefix_loss(early, pixels, mask)
                loss = loss + free_weight * penalty
                prefix_steps += 1
                prefix_rays += count
                prefix_sum += float(penalty.detach()) * count
        # Stagger clipped pairs away from prefix passes to bound peak memory.
        if surface_weight and offset >= 0 and offset % 4 == 1 and len(target):
            window = surface_window(
                pixels, target, height, width, depth_max_m, int(surface_rng.integers(2**31))
            )
            if window is not None:
                lo, hi, selected = window
                u, v = pixels[selected].T
                if len(u) >= 4:
                    before, after = [
                        render(
                            splats,
                            c2w,
                            camera,
                            width,
                            height,
                            active_degree,
                            rasterize_mode=rasterize_mode,
                            far=cut,
                            alpha_only=True,
                        )[1][0, v, u, 0]
                        for cut in (lo, hi)
                    ]
                    loss = loss + surface_weight * surface_loss(before, after, minimum)
                    surface_steps += 1
                    surface_rays += len(u)
                    delta_sum += float((after - before).detach().sum())
        if weight:
            regularizer, matched = prior.loss(splats, step)
            loss = loss + weight * regularizer
            ground_total += regularizer.detach()
            ground_steps += int(matched > 0)
            ground_matches += matched
            if step == iterations - 1 and not ground_matches:
                raise RuntimeError("No live ground matches")
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if exp_optimizer is not None and step >= depth_start:
            exp_optimizer.step()
            exp_optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        if step < refine_stop:
            strategy.step_post_backward(
                splats, optimizers, state, step, info, lr=scheduler.get_last_lr()[0]
            )
        if surface_weight and step == min(iterations - 1, depth_start + 500) and not surface_steps:
            raise RuntimeError("No supported mobile surface intervals")
        if free_weight and step == min(iterations - 1, depth_start + 500) and not prefix_steps:
            raise RuntimeError(
                "No supported free-space rays. Check mobile depth alignment and density."
            )
        if step % 250 == 0 or step == iterations - 1:
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at step {step}")
            print(
                f"{step + 1}/{iterations} loss={float(loss.detach()):.5f} "
                f"rgb={float(rgb_loss.detach()):.5f} depth={float(d_loss.detach()):.5f} "
                f"w_d={w_depth:.4f} free_steps={prefix_steps} surface_steps={surface_steps} splats={len(splats['means'])}",
                flush=True,
            )
    if depth_weight and not supervised_steps:
        raise RuntimeError("Depth-supervised run did not sample any measured depth")

    tensors = {name: tensor.detach().cpu() for name, tensor in splats.items()}
    np.savez(
        visual / "checkpoint.npz",
        sh_degree=active_degree,
        background=np.array(background),
        rasterize_mode=np.array(rasterize_mode),
        **{name: value.numpy() for name, value in tensors.items()},
    )
    ply_tensors = dict(tensors)
    ply_tensors["shN"] = ply_tensors["shN"][:, : (active_degree + 1) ** 2 - 1]
    export_splats(**ply_tensors, format="ply", save_to=str(visual / "splat.ply"))
    train_peak = int(torch.cuda.max_memory_reserved())
    rows, average = _evaluate(
        splats,
        load_frame,
        test_ids,
        active_degree,
        perceptual,
        background=background,
        rasterize_mode=rasterize_mode,
    )
    return {
        "holdout_mean": average,
        "holdout_frames": [
            {"name": entries[index]["name"], "camera": entries[index]["camera"], **row}
            for index, row in zip(test_ids, rows, strict=True)
        ],
        "ground_seed_count": ground_count,
        "ground_steps": ground_steps,
        "ground_matches": ground_matches,
        "ground_loss_mean": float(ground_total) / ground_steps if ground_steps else None,
        "gaussians": len(tensors["means"]),
        "depth_supervised_steps": supervised_steps,
        "surface_steps": surface_steps,
        "surface_rays": surface_rays,
        "surface_extra_passes": 2 * surface_steps,
        "mean_surface_delta": delta_sum / surface_rays if surface_rays else None,
        "final_depth_weight": w_depth,
        "free_space_steps": prefix_steps,
        "free_space_rays": prefix_rays,
        "mean_training_prefix_alpha": prefix_sum / prefix_rays if prefix_rays else None,
        "training_peak_reserved_bytes": train_peak,
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "gpu": torch.cuda.get_device_name(),
    }
