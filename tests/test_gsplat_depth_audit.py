from collections import defaultdict
from io import StringIO
from types import SimpleNamespace

import h5py
import imageio.v2 as imageio
import numpy as np
import pytest

from wf.integrations.gsplat.audit_depth import Errors, audit_camera, compare, preview, replay_check
from wf.integrations.gsplat.replay import _TLSReturns


def test_signed_pairs_bounds_and_missing():
    z = np.array([1, 2, 4, 6, 8, 9], dtype=np.float32)
    tls = _TLSReturns(np.column_stack([np.arange(6), np.zeros(6, int)]), z, np.arange(6) % 2)
    totals = {k: defaultdict(Errors) for k in "ab"}
    row, errors = compare(
        tls, {"a": (z - 1, np.ones(6)), "b": (z + 1, np.array([1, 0.5, 0.49, 1, 1, 1]))}, totals
    )
    assert row["b"]["missing"] == 1
    assert totals["a"]["all_2_8"].report()["rays"] == 4
    assert totals["a"]["paired_2_8"].report()["too_close_gt_50cm"] == 3
    assert totals["b"]["paired_2_8"].report()["too_far_gt_50cm"] == 3
    assert totals["b"]["6_to_8"].report()["rays"] == 2
    assert totals["a"]["4_to_6"].report()["abs_p90_m"] is None
    assert totals["a"]["ground_2_8"].report()["rays"] == 1
    rgb = preview(tls, errors, (1, 6))
    assert rgb[0, 1].tolist() == [0, 0, 255]
    assert rgb[0, 7].tolist() == [255, 0, 0]
    assert rgb[0, 8].tolist() == [255, 200, 0]


def test_cached_depth_reprojection(tmp_path, monkeypatch):
    monkeypatch.setattr("wf.integrations.gsplat.audit_depth.PREVIEWS", {0})
    ground = SimpleNamespace(height_at=lambda xy: np.full(len(xy), 3.0))
    with h5py.File(tmp_path / "test.h5", "w") as f:
        f["timestamps"] = [0.0]
        f["cameras/cam_front_c2w"] = np.eye(4)[None]
        saved = {}
        for k, d in zip("ab", [2.0, 4.0], strict=True):
            g = saved[k] = f.create_group(k)
            g.attrs["depth_mode"] = "camera_z_m"
            g["timestamps"] = [0.0]
            g["cam_front/depth_m"] = np.full((1, 2, 3), d, dtype=np.float32)
            g["cam_front/alpha"] = np.ones((1, 2, 3))
        args = (
            "cam_front",
            f,
            saved,
            dict(width=3.0, height=2.0, fx=1, fy=1, cx=0, cy=0),
            np.array([[0.0, 0.0, 3.0]], dtype=np.float32),
            ground,
            tmp_path,
            StringIO(),
        )
        data = audit_camera(*args)
        png = imageio.imread(tmp_path / "cam_front_000000.png")
        assert png.shape == (2, 6, 3)
        assert png[0, 0].tolist() == [0, 0, 255]
        assert png[0, 3].tolist() == [255, 0, 0]
        assert data["a"]["ground_2_8"]["bias_m"] == -1
        assert data["b"]["ground_2_8"]["bias_m"] == 1
        with pytest.raises(ValueError, match="pixel dimensions"):
            audit_camera(*args[:3], dict(args[3], width=3.5), *args[4:])
        saved["b"]["timestamps"][0] = 0.2
        with pytest.raises(ValueError, match="timestamps"):
            audit_camera(*args)


@pytest.mark.parametrize("missing", [0, 6])
def test_replay_six_ray_difference(missing):
    ref = dict(reference_2_8m=30824902, covered_2_8m=30824902, abs_depth_p90_m=3.16)
    actual = dict(rays=30824896, abs_p90_m=3.16)
    rows = [dict(frame=0, reference=30824896 + missing, a=dict(missing=missing))]
    result = replay_check(actual, ref, rows, {0: ref}, "a")
    assert result["status"] == "review_required"
    assert result["delta"] == dict(covered=-6, reference=missing - 6, missing=missing)
    assert result["changed_frames"][0]["missing_delta"] == missing


def test_replay_exact_and_p90_mismatch():
    ref = dict(reference_2_8m=12, covered_2_8m=10, abs_depth_p90_m=2.44)
    actual = dict(rays=10, abs_p90_m=2.44)
    rows = [dict(frame=0, reference=12, b=dict(missing=2))]
    assert replay_check(actual, ref, rows, {0: ref}, "b")["status"] == "exact"
    actual["abs_p90_m"] = 3.19
    assert replay_check(actual, ref, rows, {}, "b")["status"] == "review_required"


def test_mismatch_still_exports_both_views(tmp_path, monkeypatch):
    import json
    import sys
    import tarfile

    from wf.integrations.gsplat import audit_depth as audit

    monkeypatch.setattr(audit, "_artifact", lambda *args: tmp_path)
    monkeypatch.setattr(audit, "ArtifactRecord", SimpleNamespace(from_dir=lambda p: p))
    monkeypatch.setattr(audit, "physics_scene_for_rollout", lambda p: p)
    monkeypatch.setattr(audit, "validate_scene_alignment", lambda *args: None)
    ground = SimpleNamespace(height_at=lambda xy: np.full(len(xy), 3.0))
    monkeypatch.setattr(audit, "_ground_assets", lambda scene: (tmp_path, ground))
    monkeypatch.setattr(audit, "PREVIEWS", {0})
    monkeypatch.setattr(sys, "argv", ["audit_depth", "--run-dir", str(tmp_path)])
    (tmp_path / "tls").mkdir()
    np.save(tmp_path / "tls/cropped_local.npy", np.array([[0.0, 0.0, 3.0]]))
    (tmp_path / "manifest.json").write_text("{}")
    ep = tmp_path / "ep_00000"
    ep.mkdir()
    intr = {c: dict(width=2.0, height=2.0, fx=1, fy=1, cx=0, cy=0) for c in audit.CAMERAS}
    (ep / "meta.json").write_text(json.dumps({"extra": {"camera_intrinsics": intr}}))
    with h5py.File(ep / "telemetry.h5", "w") as f:
        f["timestamps"] = [0.0]
        for c in audit.CAMERAS:
            f[f"cameras/{c}_c2w"] = np.eye(4)[None]
    for key in "ab":
        folder = tmp_path / "report" / "demos" / f"replay_{key}" / ep.name
        folder.mkdir(parents=True)
        views = {}
        with h5py.File(folder / "background_depth.h5", "w") as f:
            f.attrs["depth_mode"] = "camera_z_m"
            f["timestamps"] = [0.0]
            for c in audit.CAMERAS:
                f[f"{c}/depth_m"] = np.full((1, 2, 2), 3.0)
                f[f"{c}/alpha"] = np.ones((1, 2, 2))
                n = 7 if c == "cam_front" and key == "a" else 1
                views[c] = dict(reference_2_8m=n, covered_2_8m=n, abs_depth_p90_m=0.01)
        (folder / "summary.json").write_text(json.dumps(dict(views=views)))
        (folder / "frames.jsonl").write_text(
            "".join(json.dumps(dict(frame=0, camera=c, **v)) + "\n" for c, v in views.items())
        )
    audit.main()
    with tarfile.open(next(tmp_path.glob("*.tar"))) as tar:
        result = json.load(tar.extractfile("depth_0010/summary.json"))
        assert result["status"] == "review_required"
        assert result["checks"]["cam_front"]["a"]["delta"]["covered"] == -6
        assert result["checks"]["third_person"]["b"]["status"] == "exact"
        assert len(tar.extractfile("depth_0010/frames.jsonl").readlines()) == 2
        assert len([n for n in tar.getnames() if n.endswith(".png")]) == 2
