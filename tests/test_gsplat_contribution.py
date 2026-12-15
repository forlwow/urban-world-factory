import json
import sys
import tarfile

import numpy as np
import pytest

from wf.integrations.gsplat import audit_contribution as audit
from wf.integrations.gsplat.contribution import BANDS, geometry, mobile_free, paired, projected_mask
from wf.integrations.gsplat.replay import _TLSReturns
from wf.native.render_geometry import GroundSurface


def test_groups_and_rotated_normal():
    terrain = GroundSurface(np.zeros((3, 3)), (-1, 1, -1, 1))
    xyz = np.zeros((8, 3))
    xyz[:, 2] = [-0.2, -0.1, 0, 0.1, 0.3, 0.8, 2, 0]
    xyz[-1, 0] = 5
    q = np.tile([1.0, 0.0, 0.0, 0.0], (8, 1))
    q[3] = [1, 1, 0, 0]
    model = dict(means=xyz, quats=q, scales=np.log(np.tile([0.3, 0.3, 0.01], (8, 1))))
    masks, _ = geometry(model, terrain)
    np.testing.assert_array_equal(np.stack([masks[k] for k in BANDS]), np.eye(7, 8))
    assert masks["flat"][2] and not masks["flat"][3]
    assert masks["tilted"][3] and not masks["tilted"][2]
    assert masks["large20"].sum() == 5 and not masks["large40"].any()
    assert model["quats"][3, 0] == 1


def test_projection_changes_with_depth_and_opacity():
    xyz = np.array([[0, 0, d] for d in (1.0, 10.0, -1.0, 1.0)])
    assert projected_mask(
        xyz, np.ones(4), np.array([-5.0, -5.0, -5.0, 0.0]), np.eye(4), [100, 100, 0, 0]
    ).tolist() == [True, False, False, False]


def test_mobile_veto_and_holdout(tmp_path):
    xyz = np.array([[0, 0, 2.0], [0, 0, 4.0]])
    frames = []
    for i, d in enumerate((4, 4, 2)):
        name = f"{i}.npz"
        np.savez(tmp_path / name, pixels=np.array([[3, 3]]), depth_m=np.array([d]))
        frames.append(
            dict(
                width=7,
                height=7,
                depth=name,
                intrinsics=[3, 3, 3, 3],
                c2w=np.eye(4),
                split="train" if i < 2 else "holdout",
            )
        )
    data = dict(frames=frames, depth_mode="camera_z_m")
    mask, used = mobile_free(xyz, tmp_path, data)
    assert mask.tolist() == [True, False] and used == 2
    frames[0]["scan_timestamp_ns"] = frames[1]["scan_timestamp_ns"] = 42
    assert not mobile_free(xyz, tmp_path, data)[0].any()
    frames[1]["scan_timestamp_ns"] = 43
    frames[2]["split"] = "train"
    assert not mobile_free(xyz, tmp_path, data)[0].any()
    np.savez(tmp_path / "0.npz", pixels=np.array([[3, 3], [4, 3]]), depth_m=np.array([4, 1]))
    frames[2]["split"] = "holdout"
    assert not mobile_free(xyz, tmp_path, data)[0].any()


def test_paired_coverage():
    z = np.array([2.0, 3.0, 4.0, 8.0])
    base = (np.array([1.0, 2.0, np.nan, 5.0]), np.ones(4))
    trial = (z, np.array([1.0, 0.0, 1.0, 1.0]))
    row = paired(z, np.ones(4, bool), base, trial)["all_2_8"]
    assert (row["paired"], row["lost"], row["gained"]) == (1, 1, 1)
    assert row["base"]["mae_m"] == 1 and row["trial"]["mae_m"] == 0


def test_evaluate_and_summary(tmp_path):
    ref = _TLSReturns(np.array([[0, 0], [1, 0]]), np.array([3.0, 4.0]), np.array([0.0, 2.0]))

    def reference(i):
        return np.eye(4), ref, {1.0: np.array([True, False]), 2.0: np.array([False, False])}

    def draw(pose, mask, cuts):
        one = np.ones((16, 16))
        return (
            np.zeros((16, 16, 3), np.uint8),
            one * (1 if mask is None else 2),
            one,
            {c: one * (0.8 if mask is None else 0.2) for c in cuts},
        )

    audit.evaluate(
        tmp_path / "a",
        [130, 207],
        ["surface"],
        {"surface": np.array([True])},
        None,
        reference,
        draw,
        16,
        False,
    )
    rows = [json.loads(x) for x in (tmp_path / "a/frames.jsonl").read_text().splitlines()]
    summary = audit.aggregate(rows)["surface"]
    assert summary["prefix_drop"]["1m"] == pytest.approx(0.6)
    assert summary["prefix_drop"]["2m"] is None
    assert summary["depth_2_8"]["mae_gain_m"] == 1
    assert (tmp_path / "a/frame_000207/surface.jpg").is_file()


def test_archive_and_failed_repeat(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["0013", "--run-dir", str(tmp_path), "--mode", "smoke"])

    def run(root, out, mode, names, groups):
        assert mode == "smoke" and groups == "ab"
        (out / "summary.json").write_text("{}")

    monkeypatch.setattr(audit, "audit", run)
    audit.main()
    dest = next(tmp_path.glob("*.tar"))
    with tarfile.open(dest) as archive:
        assert archive.getnames() == ["contribution_0013_smoke/summary.json"]
    original = dest.read_bytes()

    def fail(*args):
        raise RuntimeError("failed")

    monkeypatch.setattr(audit, "audit", fail)
    with pytest.raises(RuntimeError):
        audit.main()
    assert dest.read_bytes() == original


def test_full_requires_single_mask(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["0013", "--run-dir", str(tmp_path), "--mode", "full"])
    with pytest.raises(SystemExit):
        audit.main()


def test_tensor_mask_is_not_permanent_and_video(tmp_path, monkeypatch):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("imageio_ffmpeg")

    def render(active, pose, k, w, h, degree, **options):
        assert options["rasterize_mode"] == "antialiased"
        alpha = active["opacities"].sigmoid().sum()
        return torch.ones((1, h, w, 4)), torch.ones((1, h, w, 1)) * alpha, None

    fake = SimpleNamespace(
        render=render,
        camera_matrix=lambda k: np.eye(3),
        composite_background=lambda rgb, *args, **kwargs: rgb,
    )
    monkeypatch.setitem(sys.modules, "wf.integrations.gsplat.train", fake)
    model = dict.fromkeys(audit._SPLAT_KEYS, np.zeros((2, 1), dtype=np.float32))
    model.update(
        sh_degree=np.array(3), background=np.array("white"), rasterize_mode=np.array("antialiased")
    )
    draw = audit.renderer(model, [10, 10, 8, 8], 16, 16, device="cpu")
    ref = _TLSReturns(np.array([[5, 5], [6, 5]]), np.array([3.0, 3.0]), np.array([0.0, 0.0]))
    cuts = audit.supported(ref, 16, 16)
    assert cuts[1.0].all() and not cuts[4.0].any()
    mask = np.array([True, False])
    assert draw(np.eye(4), mask, cuts)[2].mean() == 0.5
    assert draw(np.eye(4), None, cuts)[2].mean() == 1.0
    audit.evaluate(
        tmp_path / "b",
        range(434),
        ["surface"],
        {"surface": mask},
        None,
        lambda i: (np.eye(4), ref, cuts),
        draw,
        50 / 3,
        True,
    )
    with audit.imageio.get_reader(str(tmp_path / "b/front.mp4")) as reader:
        assert reader.count_frames() == 434 and reader.get_data(0).shape == (16, 32, 3)
