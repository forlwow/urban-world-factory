"""Compare raw 2DGS rendering at fixed left/right offsets from recorded front poses."""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from wf.core.storage import write_json
from wf.integrations.gs2d.op import GS2DCompositeDemoOp
from wf.integrations.gs2d.replay import _load_json, _matched_visual_scene
from wf.integrations.gs2d.tls_depth import (
    load_tls_points,
    project_tls_depth,
    summarize_depth_ranges,
    summarize_render_depth,
)
from wf.integrations.gs2d.worker import REPO_ROOT, _render_gs2d_views


def _yaw_pose(pose: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Rotate the camera about scene up while holding its optical center fixed."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    result = pose.copy()
    result[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ pose[:3, :3]
    return result


def _resize_intrinsics(intrinsics: dict[str, float], width: int) -> dict[str, float]:
    w, h = intrinsics["width"], intrinsics["height"]
    if not (math.isclose(intrinsics["cx"], w / 2, abs_tol=0.25)
            and math.isclose(intrinsics["cy"], h / 2, abs_tol=0.25)):
        raise ValueError("2DGS yaw audit requires centered front camera intrinsics")
    height = round(h * width / w)
    return {
        "width": width, "height": height,
        "fx": intrinsics["fx"] * width / w, "fy": intrinsics["fy"] * height / h,
        "cx": width / 2, "cy": height / 2,
    }


def _render_pairs(
    repo: Path, model: Path, iteration: int, poses: list[np.ndarray],
    low: dict[str, float], high: dict[str, float],
) -> Iterator[tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]]:
    # The renderer returns all CPU buffers in a batch, including the 2x view.
    for start in range(0, len(poses), 8):
        batch = poses[start : start + 8]
        small = zip(*_render_gs2d_views(repo, model, iteration, batch, low), strict=True)
        large = zip(*_render_gs2d_views(repo, model, iteration, batch, high), strict=True)
        yield from zip(small, large, strict=True)


def _audit(payload: dict[str, Any]) -> None:
    from PIL import Image

    scene = Path(payload["visual_scene"])
    info = _load_json(scene / "scene_graph.json")["extra"]
    model = scene / info["gs2d_model_relpath"]
    iteration = int(info["gs2d_iteration"])
    repo = REPO_ROOT / "third_party/repos/gs2d"
    output = Path(payload["output"])
    output.mkdir()
    max_depth = payload["max_depth_m"]
    tls_path = Path(payload["tls_points"])
    points = (
        np.asarray(np.load(tls_path), dtype=np.float32)
        if max_depth > 15
        else load_tls_points(tls_path)
    )
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected nonempty finite XYZ TLS points in the rollout frame")
    rows = []
    for path in sorted(Path(payload["rollout"]).glob("*/telemetry.h5")):
        meta = _load_json(path.parent / "meta.json")
        intrinsics = meta["extra"]["camera_intrinsics"]["cam_front"]
        low = _resize_intrinsics(intrinsics, payload["width"])
        high = _resize_intrinsics(low, low["width"] * 2)
        w, h = low["width"], low["height"]
        aw, ah = w // 2, h // 2
        fov = (2 * math.atan(w / (2 * low["fx"])), 2 * math.atan(h / (2 * low["fy"])))
        fps = float(meta["fps"])
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video FPS for {path.parent.name}")
        with h5py.File(path, "r") as h5:
            front = h5["cameras/cam_front_c2w"]
            frames = sorted({round(t * fps) for t in payload["times"]})
            if frames[-1] >= len(front):
                raise ValueError(f"Requested yaw audit is outside episode {path.parent.name}")
            samples = [
                (frame, yaw, _yaw_pose(pose, yaw))
                for frame, pose in zip(frames, front[frames], strict=True)
                for yaw in payload["yaw_deg"]
            ]
        poses = [p for _, _, p in samples]
        pairs = _render_pairs(repo, model, iteration, poses, low, high)
        for (frame, yaw, pose), (small, large) in zip(samples, pairs, strict=True):
            yaw_label = f"{yaw:+}".removesuffix(".0")
            view = output / path.parent.name / f"frame_{frame:05d}_yaw_{yaw_label}"
            view.mkdir(parents=True)
            rgb, rgb2 = Image.fromarray(small[0]), Image.fromarray(large[0])
            rgb.save(view / "rgb_low.png")
            rgb2.save(view / "rgb_high.png")
            pair = Image.new("RGB", (2 * w, h))
            pair.paste(rgb, (0, 0))
            pair.paste(rgb2.resize((w, h), Image.Resampling.LANCZOS), (w, 0))
            pair.save(view / "rgb_compare.png")
            ref = project_tls_depth(points, pose, aw, ah, *fov, max_depth_m=max_depth)
            raster = []
            for depth, alpha in (small[1:], large[1:]):
                a, b = depth.shape
                x = ((np.arange(aw) + 0.5) * b / aw).astype(int)
                y = ((np.arange(ah) + 0.5) * a / ah).astype(int)
                uv = np.ix_(y, x)
                raster.append((depth[uv], alpha[uv]))
            common = np.isfinite(ref)
            for depth, alpha in raster:
                common &= np.isfinite(depth) & (depth > 0.05) & (alpha >= 0.5)
            common_ref = np.where(common, ref, np.nan)
            row = {
                "view": str(view.relative_to(output)), "frame": frame,
                "time_s": frame / fps, "yaw_deg": yaw, "reference_raster_wh": [aw, ah],
                "intrinsics_low": low, "intrinsics_high": high,
                "low": summarize_render_depth(ref, *raster[0]),
                "high": summarize_render_depth(ref, *raster[1]),
                "low_common_depth_ranges": summarize_depth_ranges(common_ref, *raster[0]),
                "high_common_depth_ranges": summarize_depth_ranges(common_ref, *raster[1]),
            }
            write_json(view / "metrics.json", row)
            np.savez_compressed(
                view / "buffers.npz", c2w_opencv=pose, tls_depth_m=ref, paired_valid=common,
                depth_low_m=small[1], alpha_low=small[2], depth_high_m=large[1], alpha_high=large[2],
            )
            rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No episode telemetry under {payload['rollout']}")
    write_json(output / "summary.json", {**payload, "output": str(output.name), "views": rows})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing rollout run directory")
    parser.add_argument("--visual-run", type=Path, help="Reconstruction in the rollout metric frame")
    parser.add_argument("--tls-points", type=Path, help="Common visual TLS NPY in the rollout metric frame")
    parser.add_argument("--time", type=float, action="append", help="Video seconds, repeatable")
    parser.add_argument("--yaw", type=float, action="append", help="Degrees from the front axis, positive left")
    parser.add_argument("--width", type=int, default=640, help="Width of the lower resolution render")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--output", type=Path, help="New report directory")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        _audit(_load_json(args.run))
        return

    times = args.time or [1.50, 4.68, 11.52]
    yaws = sorted(set(args.yaw or [25.0, 30.0, 35.0]))
    if any(not math.isfinite(t) or t < 0 for t in times):
        parser.error("Use finite nonnegative video timestamps")
    if any(not math.isfinite(yaw) or not -180 < yaw <= 180 for yaw in yaws):
        parser.error("Yaw offsets must be in (-180, 180]")
    if not 64 <= args.width <= 1280 or (args.gpu is not None and args.gpu < 0):
        parser.error("Width must be in [64, 1280] and GPU index must be nonnegative")
    run = args.run.resolve()
    request = _load_json(run / "logs/composite_demo_request.json")
    if request.get("op_name") != "gs2d.composite_demo":
        parser.error("Expected a saved gs2d.composite_demo request")
    inputs = request["inputs"]
    scene = Path(inputs["scene_asset"])
    visual = _matched_visual_scene(scene, args.visual_run) if args.visual_run else scene
    raw = _load_json(scene / "scene_graph.json")["extra"].get("raw_capture_dir")
    if not raw and args.tls_points is None:
        parser.error("Provide --tls-points for a scene without a TLS capture")
    points = args.tls_points or Path(raw) / "tls/cropped_local.npy"
    output = (args.output or run / "report/diagnostics/yaw_detail").resolve()
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".yaw_audit_", dir=output.parent) as temporary:
        scratch = Path(temporary)
        payload = scratch / "request.json"
        report = scratch / "report"
        write_json(payload, {
            "source_run": str(run), "rollout": inputs["rollout_episode"], "visual_scene": str(visual),
            "tls_points": str(points.resolve(strict=True)), "max_depth_m": 40.0 if args.tls_points else 15.0,
            "times": times, "yaw_deg": yaws, "width": args.width, "output": str(report),
        })
        command = GS2DCompositeDemoOp().resolve_python_executable("gs2d")
        env = os.environ.copy()
        if len(command) == 1 and Path(command[0]).is_file():
            env["PATH"] = f"{Path(command[0]).parent}{os.pathsep}{env.get('PATH', '')}"
        if args.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        subprocess.run(
            [*command, "-m", "wf.integrations.gs2d.yaw_audit", "--worker", str(payload)],
            env=env, check=True,
        )
        report.rename(output)
    print(f"Yaw detail audit: {output}")


if __name__ == "__main__":
    main()
