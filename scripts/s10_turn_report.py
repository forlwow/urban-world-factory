"""Plot and replay a saved S10 turn audit without rerunning inference."""

import argparse
import hashlib
import json
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np

COLORS = ("#007D73", "#B94E22", "#3E62AF", "#8D4BA3")


def plot(path, names, traces, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        5,
        len(names),
        figsize=(5 * len(names), 13),
        squeeze=False,
        sharey="row",
        layout="constrained",
    )
    fig.suptitle(f"S10   /   {title}     |     dashed line: start of scoring", fontsize=16)
    radius = max(0.05, max(abs(x["xy"]).max() for x in traces) * 1.1)
    for col, (name, d) in enumerate(zip(names, traces, strict=True)):
        yaw, load, gap, slip, xy = axes[:, col]
        yaw.set_title(name, weight="bold")
        t = d["t"]
        yaw.plot(t, d["cmd"], "--", color="#D67F23", label="Command")
        yaw.plot(t, d["yaw"], color="#165580", lw=1, label="Measured")
        yaw.legend(ncol=2, fontsize=8)
        for i, (wheel, c) in enumerate(zip(("FL", "FR", "HL", "HR"), COLORS, strict=True)):
            for ax, key, scale in [
                (load, "load", 1),
                (gap, "clearance_mm", 1),
                (slip, "slip", 100),
            ]:
                ax.plot(t, scale * d[key][:, i], color=c, lw=0.8, label=wheel)
        load.legend(ncol=4, fontsize=8)
        load.axhline(5, color="#555555", lw=0.7)
        for ax in (yaw, load, gap, slip):
            ax.axvline(0.6, color="#888888", ls="--", lw=0.8)
            ax.set_xlim(0, t[-1])
            ax.grid(alpha=0.18)
        slip.set_xlabel("Time (s)")
        x, y = d["xy"].T
        xy.plot(x, y, color="#165580")
        xy.scatter([0, x[-1]], [0, y[-1]], color=["#008578", "#CC5020"], s=28)
        xy.set(
            xlim=(-radius, radius),
            ylim=(-radius, radius),
            xlabel="X (m)   /   green start, orange end",
        )
        xy.set_aspect("equal", adjustable="box")
        xy.grid(alpha=0.3)
    for ax, label in zip(
        axes[:, 0],
        ["Yaw (rad/s)", "Normal force (N)", "Clearance (mm)", "Loaded slip (cm/s)", "Y (m)"],
        strict=True,
    ):
        ax.set_ylabel(label)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def movie(path, names, traces, model, title):
    import mujoco as mj
    from PIL import Image, ImageDraw, ImageFont

    width, height = 480, 300
    canvas = Image.new("RGB", (width * len(names), 2 * height + 116), "#102338")
    pen = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    options = mj.MjvOption()
    if any(model.geom_group == 2):
        options.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    model.vis.quality.offsamples = 0
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.distance = 1.45
    cam.azimuth = 90
    data = mj.MjData(model)
    tmp = path.with_suffix(".part.mp4")
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{canvas.width}x{canvas.height}",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with (
        mj.Renderer(model, height=height, width=width) as renderer,
        subprocess.Popen(command, stdin=subprocess.PIPE) as enc,
    ):
        times = traces[0]["t"]
        # Full run at 1x, then a 2 s detail at 1/4 speed sampled at 100 Hz.
        for start, end, stride, rate in [
            (0, len(times), 40, "1x"),
            (min(1000, len(times) // 2), min(3000, len(times)), 10, "0.25x"),
        ]:
            for k in range(start, end, stride):
                canvas.paste("#102338", (0, 0, *canvas.size))
                for col, (name, d) in enumerate(zip(names, traces, strict=True)):
                    left = col * width
                    data.qpos[:] = d["q"][k]
                    mj.mj_forward(model, data)
                    cam.lookat[:] = [*data.qpos[:2], 0.23]
                    for row, angle in enumerate((-89, -12)):
                        cam.elevation = angle
                        renderer.update_scene(data, camera=cam, scene_option=options)
                        canvas.paste(Image.fromarray(renderer.render()), (left, 36 + row * height))
                    pen.text(
                        (left + 12, 7),
                        f"{name}    {title}    {times[k]:.2f} s   {rate}",
                        font=font,
                        fill="white",
                    )
                    y = 2 * height + 42
                    pen.text(
                        (left + 12, y),
                        f"Yaw {d['yaw'][k]:+.2f} rad/s    XY drift {100 * np.linalg.norm(d['xy'][k]):.1f} cm",
                        font=font,
                        fill="white",
                    )
                    for j, wheel in enumerate(("FL", "FR", "HL", "HR")):
                        x = left + 12 + j * 116
                        f = d["load"][k, j]
                        pen.text(
                            (x, y + 24),
                            f"{wheel} {f:.0f} N",
                            font=font,
                            fill="#76EDC2" if f > 5 else "#FFBB6C",
                        )
                        pen.text(
                            (x, y + 46),
                            f"{d['slip'][k, j] * 100:.1f} cm/s" if f > 5 else "unloaded",
                            font=font,
                            fill="#D3E1ED",
                        )
                enc.stdin.write(canvas.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--plots-only", action="store_true")
    p.add_argument("--speeds", nargs="+", type=float, default=[1.0])
    args = p.parse_args()
    root = args.directory
    audit = json.loads((root / "turn_audit.json").read_text())
    results = audit["results"]
    names = [f"Policy {i + 1}" for i in range(len(results))]
    for i, r in enumerate(results):
        path = Path(r["policy"])
        names[i] = (
            "Official"
            if "S10_sdk_deploy" in path.parts
            else (path.parent.parent.name if path.parent.name == "export" else path.stem)
        )
    model = None
    for cases in zip(*(r["cases"] for r in results), strict=True):
        title = cases[0]["scenario"]
        traces = []
        for case in cases:
            with np.load(root / case["trace"]) as d:
                traces.append(dict(d))
            if case["scenario"] != title or not np.array_equal(traces[0]["t"], traces[-1]["t"]):
                raise ValueError("Mismatched scenarios or sample times")
        plot(root / f"{title}.png", names, traces, title)
        if args.plots_only or abs(float(title.split("_")[1])) not in args.speeds:
            continue
        if model is None:
            import bench_s10_physics as bench

            xml = Path(audit["xml"])
            if hashlib.sha256(xml.read_bytes()).hexdigest() != audit["xml_sha256"]:
                raise ValueError("MJCF changed since recording")
            os.environ["S10_MJCF_XML"] = str(xml)
            cfg = bench.load_s10_sensor_config(bench.REPO_ROOT / "configs/robots/lynx_s10.yaml")
            model = bench._load_mujoco_s10_model(
                {"terrain_preset": "mujoco_flat", "extra": {}},
                cfg,
                render_wh=(480, 300),
                scene_dir=None,
                terrain_friction=cases[0]["friction"],
            )[0]
        movie(root / f"{title}.mp4", names, traces, model, title)
    # Keep compact review files separate from replay states and weights.
    if not args.plots_only:
        bundle = root / "turn_review.zip"
        with zipfile.ZipFile(bundle.with_suffix(".zip.tmp"), "w", zipfile.ZIP_DEFLATED) as z:
            z.write(root / "turn_audit.json", "turn_audit.json")
            for case in results[0]["cases"]:
                name = case["scenario"]
                z.write(root / f"{name}.png", f"{name}.png")
                if abs(float(name.split("_")[1])) in args.speeds:
                    z.write(root / f"{name}.mp4", f"{name}.mp4")
        bundle.with_suffix(".zip.tmp").replace(bundle)
        print(bundle)
    print(root)


if __name__ == "__main__":
    main()
