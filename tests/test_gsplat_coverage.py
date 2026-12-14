import json
import tarfile

import h5py
import imageio.v2 as imageio
import numpy as np
import pytest

from wf.core.storage import write_json
from wf.integrations.gsplat import audit_coverage as ac
from wf.native.render_geometry import GroundSurface


def test_projection_rejects_occlusion_missing_and_behind():
    frame = dict(c2w=np.eye(4), width=32, height=32, intrinsics=[16, 16, 16, 16])
    points = np.array([[0, 0, 3], [0, 0, 5], [1.5, 0, 3], [0, 0, -1]], float)
    ids, uv, _ = ac.visible(points, points[:1], frame)
    assert ids.tolist() == [0]
    assert uv.tolist() == [[16, 16]]


def test_scale_and_joint_same_camera():
    j = np.array([[[2.0, 0], [0, 0.5]], [[1, 0], [0, 1]]])
    np.testing.assert_allclose(ac.sampling_ratio(j, np.eye(2)), [0.5, 1.0])
    points = np.array([[0.0, 0.0, 3.0]])
    rays = dict(
        points=points,
        z=points[:, 2],
        ground=np.array([True]),
        direction=points / 3,
        front=np.array([True]),
        inverse=np.eye(2)[None],
    )

    def photo(offset, f):
        p = np.eye(4)
        p[0, 3] = offset
        return dict(
            camera="cam1", c2w=p, width=64, height=64, intrinsics=[f, f, 32, 32], source="new"
        )

    base, combined, _, _, _, extra = ac.support(
        rays, points, [photo(0, 1), photo(2, 6)], [photo(0, 6)]
    )
    assert base["angle"][0] == 0 and base["ratio"][0] > 1 and not base["joint"][0]
    assert combined["joint"][0] and extra[0]["new_joint_ground"] == 1


def test_vertical_thickness_rotated(tmp_path):
    path = tmp_path / "checkpoint.npz"
    np.savez(
        path,
        means=[[0.0, 0.0, 0.25]],
        quats=np.array([[1.0, 0.0, 1.0, 0.0]]),
        scales=np.log([[0.4, 0.2, 0.1]]),
        opacities=np.zeros(1),
    )
    stats = ac.gaussian_stats(path, GroundSurface(np.zeros((2, 2)), (-1, 1, -1, 1)))
    assert stats["0.15_0.5"]["vertical_sigma_m_p50_p90"] == pytest.approx([0.4, 0.4])


def test_coverage_archive(tmp_path, monkeypatch):
    run = tmp_path / "02_runs/run"
    raw = tmp_path / "01_artifacts/raw_captures"
    prep = raw / "prepared"
    nvs = raw / "oxford_spires_keble_04_source/nvs_keble_04"
    scene = tmp_path / "01_artifacts/scenes/scene"
    rollout = tmp_path / "01_artifacts/episodes/sim_raw/episode"
    ep = rollout / "ep_00000"
    write_json(
        run / "manifest.json",
        {
            "steps": {
                step: dict(status="DONE", outputs={kind: str(path)})
                for step, kind, path in [
                    ("prepare", "raw_capture", prep),
                    ("rollout", "rollout_episode", rollout),
                    ("train_a", "scene_asset", scene),
                    ("train_b", "scene_asset", scene),
                ]
            }
        },
    )
    write_json(
        rollout / "artifact.json",
        dict(
            kind="rollout_episode",
            artifact_id="episode",
            producer_op="test",
            summary={"physics_scene_asset_id": "scene"},
        ),
    )
    write_json(
        scene / "scene_graph.json",
        {"extra": {"raw_capture_dir": str(raw), "terrain_spec_relpath": "spec.json"}},
    )
    write_json(
        scene / "spec.json",
        dict(hfield_file="grid.png", mujoco_size=[2, 2, 1, 1], center_xy=[0, 0], z_min_m=3),
    )
    imageio.imwrite(scene / "grid.png", np.zeros((2, 2), np.uint8))
    (raw / "tls").mkdir(parents=True)
    np.save(raw / "tls/cropped_local.npy", np.array([[0.0, 0.0, 3.0]]))
    k = dict(width=32.0, height=32.0, fx=16, fy=16, cx=16, cy=16)
    cams = ["third_person", "cam_front"]
    write_json(ep / "meta.json", {"extra": {"camera_intrinsics": dict.fromkeys(cams, k)}})
    with h5py.File(ep / "telemetry.h5", "w") as file:
        file["timestamps"] = np.arange(434)
        for c in cams:
            file[f"cameras/{c}_c2w"] = np.tile(np.eye(4), (434, 1, 1))
    images = prep / "images"
    images.mkdir(parents=True)
    imageio.imwrite(images / "im.png", np.full((32, 32, 3), 200, np.uint8))
    entries = []
    original = []
    for i in range(278):
        name = f"cam0/1710257000.{i:09d}.jpg"
        original.append(dict(file_path=name, transform_matrix=np.diag([1, -1, -1, 1]).tolist()))
        if i < 277:
            entries.append(
                dict(
                    camera="cam0",
                    timestamp_ns=ac.timestamp_ns(name),
                    split="train" if i < 257 else "holdout",
                    width=32,
                    height=32,
                    intrinsics=[16, 16, 16, 16],
                    c2w=np.eye(4).tolist(),
                    name="im.png",
                )
            )
    write_json(nvs / "transforms_train.json", dict(frames=original))
    (nvs / "cam0").mkdir()
    (nvs / name).touch()
    write_json(prep / "frames.json", dict(image_root=str(images), frames=entries))
    write_json(
        prep / "alignment.json",
        dict(
            T_local_world=np.eye(4).tolist(),
            sim3_alignment=dict(
                sim3_scale=1, sim3_rotation=np.eye(3).tolist(), sim3_translation=[0, 0, 0]
            ),
        ),
    )
    for group in "ab":
        dest = run / f"report/demos/replay_{group}/ep_00000/surface_0011"
        dest.mkdir(parents=True)
        for cam in cams:
            for i in ac.AUDIT_FRAMES:
                np.savez(
                    dest / f"{cam}_{i:06d}.npz",
                    pixels=[[16, 16]],
                    tls_z=[3.0],
                    ground=[True],
                    expected_z=[3.5],
                    before=[0.2],
                    alpha=[1.0],
                )
    monkeypatch.setattr("sys.argv", ["audit", "--run-dir", str(run)])
    ac.main()
    with tarfile.open(run / "run_coverage_0012.tar") as tar:
        r = json.load(tar.extractfile("coverage_0012/summary.json"))
        assert len(tar.getnames()) == 27
        assert r["inventory"]["extra_candidates"] == 1
        assert r["inventory"]["counts"] == {"train": 257, "holdout": 20}
        assert r["groups"]["front_ground_2_4"]["train"]["views_median"] == 257
        assert r["groups"]["third_ground_2_4"]["b"]["mae_m"] == 0.5
