"""Pure-CPU Oxford Spires (Keble College 04) ingest, fisheye undistortion & TLS terrain builder.

Provides two CPU-safe operators registered in the global DAG registry:
  1. ``native.ingest.oxford_spires``  ([] -> RawCapture)
     - Reads Oxford Spires NVS archive (COLMAP ``sparse/0`` or Nerfstudio
       ``transforms*.json``) and Leica RTC360 TLS point cloud (``gt_cloud_merged.pcd``).
     - Undistorts fisheye / radial images to standard ``PINHOLE`` compatible with
       2DGS ``scene/dataset_readers.py``.
     - Crops a walkway ROI covered by both cameras and TLS, normalizes the local
       metric frame (start at origin, ground normal -> +Z, walkway axis -> +X),
       and builds a MuJoCo ``hfield`` + piecewise ``box`` obstacle representation.
  2. ``native.scene.tls_terrain``     ([RawCapture] -> SceneAsset)
     - Materializes a ``SceneAsset`` backed by the TLS-derived ``hfield`` and
       piecewise collision boxes so S10 MuJoCo physics can be validated before or
       alongside 2DGS reconstruction.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import zlib
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any

import numpy as np

from wf.core.artifacts import (
    ArtifactKind,
    ArtifactMeta,
    ArtifactRecord,
    SceneGraphContract,
)
from wf.core.registry import BaseOperator, ExecutionContext, OperatorSpec, register_op
from wf.core.storage import write_json

# =============================================================================
# Pure-NumPy I/O helpers (PCD, 16-bit PNG hfield, COLMAP text/binary)
# =============================================================================

def read_pcd_xyz(path: Path) -> np.ndarray:
    """Read XYZ float32 points ``[N, 3]`` from an ASCII or binary ``.pcd`` (or ``.npy``)."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        return np.asarray(arr[:, :3], dtype=np.float32)

    raw = path.read_bytes()
    header_lines: list[str] = []
    pos = 0
    while pos < len(raw):
        nl = raw.find(b"\n", pos)
        if nl == -1:
            nl = len(raw)
        line = raw[pos:nl].decode("ascii", errors="ignore").strip()
        pos = nl + 1
        header_lines.append(line)
        if line.upper().startswith("DATA "):
            break

    meta: dict[str, list[str]] = {}
    for line in header_lines:
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        meta[parts[0].upper()] = parts[1:]

    fields = meta.get("FIELDS", ["x", "y", "z"])
    sizes = [int(s) for s in meta.get("SIZE", ["4"] * len(fields))]
    types = meta.get("TYPE", ["F"] * len(fields))
    counts = [int(c) for c in meta.get("COUNT", ["1"] * len(fields))]
    n_points = int(meta.get("POINTS", ["0"])[0])
    data_mode = meta.get("DATA", ["ascii"])[0].lower()

    if n_points == 0:
        return np.zeros((0, 3), dtype=np.float32)

    if data_mode == "ascii":
        ix, iy, iz = fields.index("x"), fields.index("y"), fields.index("z")
        text = raw[pos:].decode("ascii", errors="ignore")
        rows: list[list[float]] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            toks = line.split()
            if len(toks) <= max(ix, iy, iz):
                continue
            rows.append([float(toks[ix]), float(toks[iy]), float(toks[iz])])
        pts = np.asarray(rows, dtype=np.float32)
    elif data_mode == "binary":
        type_map = {("F", 4): "<f4", ("F", 8): "<f8", ("I", 1): "<i1", ("I", 2): "<i2", ("I", 4): "<i4", ("U", 1): "<u1", ("U", 2): "<u2", ("U", 4): "<u4"}
        dt_fields = []
        for name, sz, tp, cnt in zip(fields, sizes, types, counts, strict=True):
            np_t = type_map.get((tp.upper(), sz), f"<V{sz}")
            if cnt == 1:
                dt_fields.append((name, np_t))
            else:
                dt_fields.append((name, np_t, (cnt,)))
        dt = np.dtype(dt_fields)
        n_avail = min(n_points, (len(raw) - pos) // dt.itemsize)
        buf = np.frombuffer(raw, dtype=dt, count=n_avail, offset=pos)
        pts = np.column_stack([buf["x"], buf["y"], buf["z"]]).astype(np.float32)
    else:
        raise NotImplementedError(
            f"PCD DATA mode '{data_mode}' in {path.name} is not supported by the built-in reader. "
            "Convert to binary/ascii PCD (e.g., via open3d) or .npy first."
        )

    finite = np.all(np.isfinite(pts), axis=1)
    return pts[finite]


def write_binary_pcd_xyz(path: Path, pts: np.ndarray) -> None:
    """Write ``[N, 3]`` float32 points to a compact binary ``.pcd`` (handy for tests & export)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    n = len(pts)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + pts.astype("<f4").tobytes())


def write_png_u16(path: Path, grid_u16: np.ndarray) -> None:
    """Write a 2D ``uint16`` grayscale PNG using only Python stdlib ``zlib`` + ``struct``."""
    arr = np.ascontiguousarray(grid_u16, dtype=">u2")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for 16-bit PNG, got shape {arr.shape}")
    height, width = arr.shape

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    # Filter byte 0 (None) prepended to each scanline
    raw_rows = b"".join(b"\x00" + arr[r].tobytes() for r in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 16, 0, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


# =============================================================================
# Camera / Pose Representation & Frame Normalization
# =============================================================================

@dataclass
class CameraModel:
    camera_id: int
    model: str  # PINHOLE | SIMPLE_PINHOLE | OPENCV | OPENCV_FISHEYE
    width: int
    height: int
    params: list[float]  # [fx, fy, cx, cy, ...]


@dataclass
class FrameRecord:
    image_id: int
    camera_id: int
    rel_path: str
    c2w_opencv: np.ndarray  # 4x4 camera-to-world in OpenCV (+X right, +Y down, +Z forward)
    split: str = "train"  # "train" | "eval"


def rotmat_to_qvec_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion ``(w, x, y, z)``."""
    r = np.asarray(rot, dtype=np.float64)
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s])
    return q / max(float(np.linalg.norm(q)), 1e-12)


def qvec_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion ``(w, x, y, z)`` to 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in q]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def estimate_sim3_umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate Sim(3) ``dst ≈ s * (src @ R.T) + t`` via Umeyama SVD alignment."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.shape[0] < 3:
        raise ValueError(f"Need >=3 corresponding 3D points, got {src.shape} vs {dst.shape}")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = float(np.sum(xs * xs) / len(src))
    cov = (xd.T @ xs) / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    rot = u @ sign @ vt
    scale = float(np.sum(d * np.diag(sign)) / max(var_s, 1e-12))
    trans = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans


def _load_transforms_json(source_dir: Path) -> tuple[dict[int, CameraModel], list[FrameRecord]] | None:
    """Parse Nerfstudio / Oxford Spires ``transforms_*.json`` into CameraModel + FrameRecord."""
    train_json = source_dir / "transforms_train.json"
    eval_json = source_dir / "transforms_eval.json"
    combined_json = source_dir / "transforms_train_eval.json"
    plain_json = source_dir / "transforms.json"

    files_to_read: list[tuple[Path, str]] = []
    if train_json.exists():
        files_to_read.append((train_json, "train"))
        if eval_json.exists():
            files_to_read.append((eval_json, "eval"))
    elif combined_json.exists():
        files_to_read.append((combined_json, "auto"))
    elif plain_json.exists():
        files_to_read.append((plain_json, "auto"))
    else:
        return None

    cameras: dict[int, CameraModel] = {}
    cam_key_to_id: dict[tuple[Any, ...], int] = {}
    frames: list[FrameRecord] = []
    # OpenGL (Nerfstudio: +X right, +Y up, -Z forward) -> OpenCV (+X right, +Y down, +Z forward)
    gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0])

    def _get_or_add_cam(meta: dict[str, Any], top: dict[str, Any]) -> int:
        w = int(meta.get("w", top.get("w", 1440)))
        h = int(meta.get("h", top.get("h", 1080)))
        fl_x = float(meta.get("fl_x", top.get("fl_x", 600.0)))
        fl_y = float(meta.get("fl_y", top.get("fl_y", fl_x)))
        cx = float(meta.get("cx", top.get("cx", w / 2.0)))
        cy = float(meta.get("cy", top.get("cy", h / 2.0)))
        raw_model = str(meta.get("camera_model", top.get("camera_model", "PINHOLE"))).upper()
        k1 = float(meta.get("k1", top.get("k1", 0.0)))
        k2 = float(meta.get("k2", top.get("k2", 0.0)))
        k3 = float(meta.get("k3", top.get("k3", 0.0)))
        k4 = float(meta.get("k4", top.get("k4", 0.0)))
        p1 = float(meta.get("p1", top.get("p1", 0.0)))
        p2 = float(meta.get("p2", top.get("p2", 0.0)))

        if "FISHEYE" in raw_model or "EQUIDISTANT" in raw_model:
            model = "OPENCV_FISHEYE"
            params = [fl_x, fl_y, cx, cy, k1, k2, k3, k4]
        elif any(abs(v) > 1e-7 for v in (k1, k2, p1, p2)):
            model = "OPENCV"
            params = [fl_x, fl_y, cx, cy, k1, k2, p1, p2]
        else:
            model = "PINHOLE"
            params = [fl_x, fl_y, cx, cy]

        key = (model, w, h, tuple(round(v, 6) for v in params))
        if key not in cam_key_to_id:
            cid = len(cam_key_to_id) + 1
            cam_key_to_id[key] = cid
            cameras[cid] = CameraModel(camera_id=cid, model=model, width=w, height=h, params=params)
        return cam_key_to_id[key]

    seen_paths: set[str] = set()
    for json_path, default_split in files_to_read:
        top = json.loads(json_path.read_text(encoding="utf-8"))
        for item in top.get("frames", []):
            rel = str(item["file_path"]).lstrip("./")
            if rel in seen_paths:
                continue
            seen_paths.add(rel)
            cid = _get_or_add_cam(item, top)
            c2w_gl = np.asarray(item["transform_matrix"], dtype=np.float64)
            c2w_cv = c2w_gl @ gl_to_cv
            if default_split == "auto":
                split = "eval" if ("eval" in Path(rel).name.lower() or "val" in Path(rel).name.lower()) else "train"
            else:
                split = default_split
            frames.append(
                FrameRecord(
                    image_id=len(frames) + 1,
                    camera_id=cid,
                    rel_path=rel,
                    c2w_opencv=c2w_cv,
                    split=split,
                )
            )
    return cameras, frames


def _load_colmap_text(sparse_dir: Path) -> tuple[dict[int, CameraModel], list[FrameRecord]] | None:
    """Parse COLMAP ``cameras.txt`` and ``images.txt``."""
    cam_txt = sparse_dir / "cameras.txt"
    img_txt = sparse_dir / "images.txt"
    if not (cam_txt.exists() and img_txt.exists()):
        return None

    cameras: dict[int, CameraModel] = {}
    for line in cam_txt.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        cid = int(toks[0])
        model = toks[1].upper()
        w, h = int(toks[2]), int(toks[3])
        params = [float(x) for x in toks[4:]]
        if model == "SIMPLE_PINHOLE":
            f, cx, cy = params[0], params[1], params[2]
            model, params = "PINHOLE", [f, f, cx, cy]
        cameras[cid] = CameraModel(camera_id=cid, model=model, width=w, height=h, params=params)

    frames: list[FrameRecord] = []
    lines = iter(
        line for line in img_txt.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )
    for pose_line in lines:
        if not pose_line.strip():
            continue
        # The exported poses have an empty 2D observation line for every image.
        next(lines, None)
        toks = pose_line.split()
        img_id = int(toks[0])
        qvec = np.array([float(toks[1]), float(toks[2]), float(toks[3]), float(toks[4])], dtype=np.float64)
        tvec = np.array([float(toks[5]), float(toks[6]), float(toks[7])], dtype=np.float64)
        cid = int(toks[8])
        rel = " ".join(toks[9:])
        r_cw = qvec_wxyz_to_rotmat(qvec)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = r_cw.T
        c2w[:3, 3] = -(r_cw.T @ tvec)
        split = "eval" if ("eval" in Path(rel).name.lower() or "val" in Path(rel).name.lower()) else "train"
        frames.append(FrameRecord(image_id=img_id, camera_id=cid, rel_path=rel, c2w_opencv=c2w, split=split))
    return cameras, frames


_COLMAP_MODEL_SPECS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def _load_colmap_binary(sparse_dir: Path) -> tuple[dict[int, CameraModel], list[FrameRecord]] | None:
    """Parse COLMAP binary ``cameras.bin`` and ``images.bin``."""
    cam_bin = sparse_dir / "cameras.bin"
    img_bin = sparse_dir / "images.bin"
    if not (cam_bin.exists() and img_bin.exists()):
        return None

    cameras: dict[int, CameraModel] = {}
    with cam_bin.open("rb") as fh:
        num_cams = struct.unpack("<Q", fh.read(8))[0]
        for _ in range(num_cams):
            cid, model_id, w, h = struct.unpack("<iiQQ", fh.read(24))
            model_name, n_params = _COLMAP_MODEL_SPECS.get(model_id, ("PINHOLE", 4))
            params = list(struct.unpack(f"<{n_params}d", fh.read(8 * n_params)))
            if model_name == "SIMPLE_PINHOLE":
                f, cx, cy = params[0], params[1], params[2]
                model_name, params = "PINHOLE", [f, f, cx, cy]
            cameras[cid] = CameraModel(camera_id=cid, model=model_name, width=int(w), height=int(h), params=params)

    frames: list[FrameRecord] = []
    with img_bin.open("rb") as fh:
        num_imgs = struct.unpack("<Q", fh.read(8))[0]
        for _ in range(num_imgs):
            img_id = struct.unpack("<i", fh.read(4))[0]
            qw, qx, qy, qz, tx, ty, tz = struct.unpack("<7d", fh.read(56))
            cid = struct.unpack("<i", fh.read(4))[0]
            name_bytes = bytearray()
            while True:
                ch = fh.read(1)
                if not ch or ch == b"\x00":
                    break
                name_bytes.extend(ch)
            rel = name_bytes.decode("utf-8", errors="ignore")
            num_pts2d = struct.unpack("<Q", fh.read(8))[0]
            fh.seek(num_pts2d * 24, os.SEEK_CUR)
            r_cw = qvec_wxyz_to_rotmat(np.array([qw, qx, qy, qz], dtype=np.float64))
            tvec = np.array([tx, ty, tz], dtype=np.float64)
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = r_cw.T
            c2w[:3, 3] = -(r_cw.T @ tvec)
            split = "eval" if ("eval" in Path(rel).name.lower() or "val" in Path(rel).name.lower()) else "train"
            frames.append(FrameRecord(image_id=img_id, camera_id=cid, rel_path=rel, c2w_opencv=c2w, split=split))
    return cameras, frames


def _load_colmap_points3d_text(sparse_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Parse COLMAP ``points3D.txt`` into ``(xyz [N,3], rgb [N,3])``."""
    pt_txt = sparse_dir / "points3D.txt"
    if not pt_txt.exists():
        return None
    xyz_list: list[list[float]] = []
    rgb_list: list[list[int]] = []
    for line in pt_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        if len(toks) < 7:
            continue
        xyz_list.append([float(toks[1]), float(toks[2]), float(toks[3])])
        rgb_list.append([int(toks[4]), int(toks[5]), int(toks[6])])
    if not xyz_list:
        return None
    return np.asarray(xyz_list, dtype=np.float64), np.asarray(rgb_list, dtype=np.uint8)


def _load_colmap_points3d_binary(sparse_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Parse COLMAP binary ``points3D.bin`` into ``(xyz [N,3], rgb [N,3])``."""
    pt_bin = sparse_dir / "points3D.bin"
    if not pt_bin.exists():
        return None
    xyz_list: list[tuple[float, float, float]] = []
    rgb_list: list[tuple[int, int, int]] = []
    with pt_bin.open("rb") as fh:
        hdr = fh.read(8)
        if len(hdr) < 8:
            return None
        num_pts = struct.unpack("<Q", hdr)[0]
        for _ in range(num_pts):
            rec = fh.read(51)
            if len(rec) < 51:
                break
            _, x, y, z, r, g, b, _, track_len = struct.unpack("<QdddBBBdQ", rec)
            fh.seek(track_len * 8, os.SEEK_CUR)
            xyz_list.append((x, y, z))
            rgb_list.append((r, g, b))
    if not xyz_list:
        return None
    return np.asarray(xyz_list, dtype=np.float64), np.asarray(rgb_list, dtype=np.uint8)


def _discover_nvs_root_and_load(
    nvs_dir: Path,
) -> tuple[Path, dict[int, CameraModel], list[FrameRecord], tuple[np.ndarray, np.ndarray] | None] | None:
    """Recursively locate Oxford Spires ``transforms_*.json`` or COLMAP ``sparse/0`` inside ``nvs_dir``."""
    # 1. Check for Nerfstudio / Oxford Spires transforms JSON up to 3 levels deep
    cand_dirs = [nvs_dir]
    for p in sorted(nvs_dir.rglob("transforms*.json")):
        if p.parent not in cand_dirs:
            cand_dirs.append(p.parent)
    for d in cand_dirs:
        parsed = _load_transforms_json(d)
        if parsed is not None:
            return d, parsed[0], parsed[1], None

    # 2. Check for COLMAP cameras.txt or cameras.bin anywhere inside nvs_dir
    for pat, loader, pt_loader in (
        ("cameras.txt", _load_colmap_text, _load_colmap_points3d_text),
        ("cameras.bin", _load_colmap_binary, _load_colmap_points3d_binary),
    ):
        for cam_file in sorted(nvs_dir.rglob(pat)):
            sparse_dir = cam_file.parent
            parsed = loader(sparse_dir)
            if parsed is not None:
                pts3d = pt_loader(sparse_dir)
                # Resolve image root (parent of sparse/ or colmap/)
                img_root = sparse_dir
                for parent in (sparse_dir.parent, sparse_dir.parent.parent, sparse_dir.parent.parent.parent, nvs_dir):
                    if (parent / "images").exists() or (parent / "images_train_eval").exists():
                        img_root = parent
                        break
                return img_root, parsed[0], parsed[1], pts3d
    return None


def _undistort_image_to_pinhole(
    src_img: Path,
    dst_img: Path,
    cam: CameraModel,
    fov_scale: float = 0.85,
) -> CameraModel:
    """Undistort fisheye/radial image to ``PINHOLE`` (or copy directly if already pinhole)."""
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    has_distortion = len(cam.params) >= 8 and any(abs(v) > 1e-8 for v in cam.params[4:8])
    if cam.model == "PINHOLE" or not has_distortion:
        if src_img.exists():
            shutil.copy2(src_img, dst_img)
        return CameraModel(cam.camera_id, "PINHOLE", cam.width, cam.height, cam.params[:4])

    try:
        import cv2
    except ImportError:
        # Pure-CPU minimal CI fallback: keep pinhole intrinsics & copy image if cv2 absent
        if src_img.exists():
            shutil.copy2(src_img, dst_img)
        return CameraModel(cam.camera_id, "PINHOLE", cam.width, cam.height, cam.params[:4])

    img = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image for undistortion: {src_img}")
    h, w = img.shape[:2]
    fx, fy, cx, cy = cam.params[:4]
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    if cam.model == "OPENCV_FISHEYE":
        d_vec = np.array(cam.params[4:8], dtype=np.float64).reshape(4, 1)
        new_k = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            k_mat, d_vec, (w, h), np.eye(3), balance=0.0, fov_scale=fov_scale
        )
        # Center principal point so 2DGS (which assumes cx=w/2, cy=h/2) has zero pixel shift
        new_k[0, 2] = 0.5 * w
        new_k[1, 2] = 0.5 * h
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            k_mat, d_vec, np.eye(3), new_k, (w, h), cv2.CV_16SC2
        )
    else:
        d_vec = np.array(cam.params[4:8], dtype=np.float64)
        new_k, _ = cv2.getOptimalNewCameraMatrix(k_mat, d_vec, (w, h), alpha=0.0)
        new_k[0, 2] = 0.5 * w
        new_k[1, 2] = 0.5 * h
        map1, map2 = cv2.initUndistortRectifyMap(k_mat, d_vec, None, new_k, (w, h), cv2.CV_16SC2)

    rect = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    cv2.imwrite(str(dst_img), rect)
    return CameraModel(
        camera_id=cam.camera_id,
        model="PINHOLE",
        width=w,
        height=h,
        params=[float(new_k[0, 0]), float(new_k[1, 1]), float(new_k[0, 2]), float(new_k[1, 2])],
    )


def _write_colmap_text(
    sparse_dir: Path,
    cameras: dict[int, CameraModel],
    frames: list[FrameRecord],
    points_xyz: np.ndarray,
    points_rgb: np.ndarray | None = None,
    max_points: int = 60000,
) -> None:
    """Write 2DGS-compatible COLMAP text files (``cameras.txt``, ``images.txt``, ``points3D.txt``)."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    cam_lines = ["# Camera list with one line of data per camera:", "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    for cid in sorted(cameras):
        c = cameras[cid]
        p_str = " ".join(f"{v:.6f}" for v in c.params[:4])
        cam_lines.append(f"{c.camera_id} PINHOLE {c.width} {c.height} {p_str}")
    (sparse_dir / "cameras.txt").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")

    img_lines = ["# Image list with two lines of data per image:", "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME"]
    for fr in frames:
        r_wc = fr.c2w_opencv[:3, :3]
        t_wc = fr.c2w_opencv[:3, 3]
        r_cw = r_wc.T
        t_cw = -(r_cw @ t_wc)
        qw, qx, qy, qz = rotmat_to_qvec_wxyz(r_cw)
        img_lines.append(
            f"{fr.image_id} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} "
            f"{t_cw[0]:.6f} {t_cw[1]:.6f} {t_cw[2]:.6f} {fr.camera_id} {fr.rel_path}"
        )
        img_lines.append("")
    (sparse_dir / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")

    # Subsample up to max_points aligned metric 3D points as COLMAP sparse initialization for 2DGS
    pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    rgb = (
        np.asarray(points_rgb, dtype=np.uint8).reshape(-1, 3)
        if points_rgb is not None and len(points_rgb) == len(pts)
        else np.full((len(pts), 3), 140, dtype=np.uint8)
    )
    if len(pts) > max_points:
        idx_sub = np.linspace(0, len(pts) - 1, max_points, dtype=np.int64)
        pts = pts[idx_sub]
        rgb = rgb[idx_sub]
    pt_lines = ["# 3D point list with one line of data per point:", "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]"]
    for idx, (p, c) in enumerate(zip(pts, rgb, strict=True), start=1):
        pt_lines.append(f"{idx} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {int(c[0])} {int(c[1])} {int(c[2])} 0.0")
    (sparse_dir / "points3D.txt").write_text("\n".join(pt_lines) + "\n", encoding="utf-8")


# =============================================================================
# Oxford Spires GT-TUM Metric Sim(3) Alignment & Contiguous Walkway Selector
# =============================================================================

# Official Oxford Spires Frontier sensor extrinsics (ori-drs/oxford_spires_dataset/configs/sensor.yaml)
# Each entry is [tx, ty, tz, qx, qy, qz, qw]
_OXFORD_T_BASE_LIDAR_TQ = [0.0, 0.0, 0.124, 0.0, 0.0, 1.0, 0.0]
_OXFORD_T_CAM_LIDAR_TQ: dict[str, list[float]] = {
    "cam0": [
        0.00035060884033447846,
        -0.079574053851818,
        -0.053826061545697405,
        0.5034725628949727,
        0.5003337192107279,
        -0.4947539264483171,
        0.5013981452864594,
    ],
    "cam1": [
        3.388762063794015e-05,
        -0.07994358595369325,
        -0.05600121569499821,
        0.005222551021921984,
        0.7078744176660065,
        -0.7063115244548896,
        0.0032502610734581453,
    ],
    "cam2": [
        -0.0006070783260079121,
        -0.07992015242752262,
        -0.054798558347406996,
        0.7066174394729171,
        -0.001174547005383393,
        0.0015977924498378243,
        0.7075930057111628,
    ],
}

_TS_PATTERN = re.compile(r"(?<!\d)(\d{9,11}\.\d+)(?!\d)")
_CAM_PATTERN = re.compile(r"cam([012])", re.IGNORECASE)


def _tq_xyzw_to_se3(tq: list[float]) -> np.ndarray:
    """Convert ``[tx, ty, tz, qx, qy, qz, qw]`` to a 4x4 SE(3) matrix."""
    tx, ty, tz, qx, qy, qz, qw = [float(v) for v in tq]
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = qvec_wxyz_to_rotmat(np.array([qw, qx, qy, qz], dtype=np.float64))
    mat[:3, 3] = [tx, ty, tz]
    return mat


def _oxford_base_to_cam_offsets() -> dict[str, np.ndarray]:
    """Compute ``t_base_cam`` (camera origin in Frontier ``base`` frame) for cam0/cam1/cam2."""
    t_base_lidar = _tq_xyzw_to_se3(_OXFORD_T_BASE_LIDAR_TQ)
    out: dict[str, np.ndarray] = {}
    for label, tq in _OXFORD_T_CAM_LIDAR_TQ.items():
        t_cam_lidar = _tq_xyzw_to_se3(tq)
        t_base_cam = t_base_lidar @ np.linalg.inv(t_cam_lidar)
        out[label] = t_base_cam[:3, 3].copy()
    return out


def extract_timestamp_and_cam(rel_path: str) -> tuple[float | None, str | None]:
    """Extract Unix timestamp (seconds) and camera label (``cam0``/``cam1``/``cam2``) from filename."""
    m_ts = _TS_PATTERN.search(Path(rel_path).stem)
    ts = float(m_ts.group(1)) if m_ts else None
    m_cam = _CAM_PATTERN.search(rel_path)
    cam = f"cam{m_cam.group(1)}" if m_cam else None
    return ts, cam


def read_tum_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a TUM trajectory file (``timestamp tx ty tz qx qy qz qw``) sorted by timestamp."""
    rows: list[list[float]] = []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        if len(toks) < 8:
            continue
        rows.append([float(v) for v in toks[:8]])
    if not rows:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3, 3), dtype=np.float64)
    arr = np.asarray(rows, dtype=np.float64)
    order = np.argsort(arr[:, 0])
    arr = arr[order]
    ts = arr[:, 0]
    pos = arr[:, 1:4]
    rots = np.empty((len(arr), 3, 3), dtype=np.float64)
    for i in range(len(arr)):
        qx, qy, qz, qw = arr[i, 4:8]
        rots[i] = qvec_wxyz_to_rotmat(np.array([qw, qx, qy, qz], dtype=np.float64))
    return ts, pos, rots


def align_frames_to_gt_tum(
    frames: list[FrameRecord],
    tum_ts: np.ndarray,
    tum_pos: np.ndarray,
    tum_rot: np.ndarray,
    max_dt_s: float = 0.05,
    points3d_xyz: np.ndarray | None = None,
) -> tuple[list[FrameRecord], np.ndarray | None, dict[str, Any]]:
    """Align raw COLMAP/NVS frames (and optional ``points3D``) to TLS metric GT via Umeyama Sim(3)."""
    if len(tum_ts) < 3 or len(frames) < 3:
        raise ValueError("Need >=3 GT TUM poses and >=3 camera frames for Sim(3) alignment.")

    cam_offsets = _oxford_base_to_cam_offsets()
    default_off = cam_offsets["cam0"]

    src_pts: list[np.ndarray] = []
    dst_pts: list[np.ndarray] = []
    for fr in frames:
        ts, cam_lbl = extract_timestamp_and_cam(fr.rel_path)
        if ts is None:
            continue
        idx = int(np.searchsorted(tum_ts, ts))
        best_j = -1
        best_dt = max_dt_s + 1.0
        for cand in (idx - 1, idx):
            if 0 <= cand < len(tum_ts):
                dt = abs(float(tum_ts[cand]) - ts)
                if dt < best_dt:
                    best_dt = dt
                    best_j = cand
        if best_j >= 0 and best_dt <= max_dt_s:
            off = cam_offsets.get(cam_lbl or "cam0", default_off)
            p_gt = tum_pos[best_j] + tum_rot[best_j] @ off
            src_pts.append(fr.c2w_opencv[:3, 3].copy())
            dst_pts.append(p_gt)

    if len(src_pts) < 3:
        raise RuntimeError(
            f"Only matched {len(src_pts)} frames to gt-tum.txt (max_dt={max_dt_s}s). "
            "Verify that gt-tum.txt belongs to the same Oxford Spires sequence as nvs_keble_04.zip."
        )

    src_arr = np.asarray(src_pts, dtype=np.float64)
    dst_arr = np.asarray(dst_pts, dtype=np.float64)

    scale, rot, trans = estimate_sim3_umeyama(src_arr, dst_arr)
    pred = scale * (src_arr @ rot.T) + trans
    errs = np.linalg.norm(pred - dst_arr, axis=1)

    # 1-pass robust outlier trimming if enough matched poses exist
    inlier_mask = np.ones(len(errs), dtype=bool)
    if len(errs) >= 20:
        med_err = float(np.median(errs))
        thresh = max(0.35, 2.5 * med_err)
        cand_mask = errs <= thresh
        if int(cand_mask.sum()) >= max(10, int(0.6 * len(errs))):
            inlier_mask = cand_mask
            scale, rot, trans = estimate_sim3_umeyama(src_arr[inlier_mask], dst_arr[inlier_mask])
            pred = scale * (src_arr @ rot.T) + trans
            errs = np.linalg.norm(pred - dst_arr, axis=1)

    inlier_errs = errs[inlier_mask]
    aligned_frames: list[FrameRecord] = []
    for fr in frames:
        c2w_new = np.eye(4, dtype=np.float64)
        c2w_new[:3, :3] = rot @ fr.c2w_opencv[:3, :3]
        c2w_new[:3, 3] = scale * (rot @ fr.c2w_opencv[:3, 3]) + trans
        aligned_frames.append(
            FrameRecord(
                image_id=fr.image_id,
                camera_id=fr.camera_id,
                rel_path=fr.rel_path,
                c2w_opencv=c2w_new,
                split=fr.split,
            )
        )

    aligned_pts3d = None
    if points3d_xyz is not None and len(points3d_xyz) > 0:
        aligned_pts3d = (scale * (np.asarray(points3d_xyz, dtype=np.float64) @ rot.T) + trans).astype(np.float64)

    info = {
        "aligned_to_gt_tum": True,
        "num_matched_frames": int(len(src_arr)),
        "num_inlier_frames": int(inlier_mask.sum()),
        "sim3_scale": round(float(scale), 6),
        "sim3_rotation": rot.tolist(),
        "sim3_translation": trans.tolist(),
        "sim3_rmse_m": round(float(np.sqrt(np.mean(inlier_errs * inlier_errs))), 5),
        "sim3_median_err_m": round(float(np.median(inlier_errs)), 5),
        "sim3_p95_err_m": round(float(np.percentile(inlier_errs, 95)), 5),
    }
    return aligned_frames, aligned_pts3d, info


def select_walkway_frames(
    frames: list[FrameRecord],
    max_frames: int = 360,
    walkway_length_m: float = 20.0,
    walkway_start_frac: float | None = None,
    roi_xy_bounds: list[float] | None = None,
) -> tuple[list[FrameRecord], dict[str, Any]]:
    """Select a dense, chronologically ordered contiguous courtyard walkway slice across all cameras.

    Prevents sparse random striding across a 100+ m sequence by isolating a single
    walkway segment of length ``walkway_length_m`` (preserving balanced cam0/cam1/cam2
    views) so 2DGS has dense multi-view overlap and ``+X`` follows the true path.
    """
    if not frames:
        return [], {"strategy": "empty"}

    # 1. Explicit world-XY ROI filter if provided
    if roi_xy_bounds is not None and len(roi_xy_bounds) == 4:
        x0, x1, y0, y1 = [float(v) for v in roi_xy_bounds]
        pool = [
            fr
            for fr in frames
            if (x0 <= fr.c2w_opencv[0, 3] <= x1 and y0 <= fr.c2w_opencv[1, 3] <= y1)
        ]
    else:
        pool = list(frames)

    if not pool:
        return [], {"strategy": "roi_empty"}

    # 2. Sort chronologically by parsed timestamp when available
    parsed_meta = [(fr, *extract_timestamp_and_cam(fr.rel_path)) for fr in pool]
    has_ts = sum(1 for _, ts, _ in parsed_meta if ts is not None) >= max(3, int(0.8 * len(pool)))
    if has_ts:
        parsed_meta.sort(key=lambda item: (item[1] if item[1] is not None else float("inf"), item[0].rel_path))

    # 3. Extract contiguous walkway window of length walkway_length_m along primary trajectory
    sel_meta = parsed_meta
    win_info: dict[str, Any] = {"strategy": "all_frames", "has_timestamps": has_ts}
    if roi_xy_bounds is None and walkway_length_m > 0.0 and len(parsed_meta) >= 6:
        # Use cam0 as backbone if well-populated, else all frames
        cam0_items = [it for it in parsed_meta if it[2] == "cam0" and it[1] is not None]
        backbone = cam0_items if len(cam0_items) >= 10 else parsed_meta
        pos_bb = np.asarray([it[0].c2w_opencv[:3, 3] for it in backbone], dtype=np.float64)
        diffs = np.linalg.norm(np.diff(pos_bb[:, :2], axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(diffs)])
        total_arc = float(arc[-1])
        win_info["total_trajectory_arc_m"] = round(total_arc, 3)

        if total_arc > walkway_length_m * 1.15:
            best_i0, best_i1 = 0, len(backbone) - 1
            if walkway_start_frac is not None:
                s0 = float(np.clip(walkway_start_frac, 0.0, 1.0)) * max(0.0, total_arc - walkway_length_m)
                best_i0 = int(np.searchsorted(arc, s0))
                best_i1 = int(np.searchsorted(arc, s0 + walkway_length_m))
                best_i1 = min(best_i1, len(backbone) - 1)
                win_info["strategy"] = "contiguous_walkway_fixed_frac"
            else:
                # Auto-pick the straightest, densest walkway_length_m segment
                best_score = -1.0
                step_i = max(1, len(backbone) // 60)
                for i0 in range(0, len(backbone) - 2, step_i):
                    target_s = arc[i0] + walkway_length_m
                    if target_s > total_arc:
                        break
                    i1 = min(int(np.searchsorted(arc, target_s)), len(backbone) - 1)
                    if i1 <= i0 + 3:
                        continue
                    seg_arc = max(float(arc[i1] - arc[i0]), 1e-6)
                    chord = float(np.linalg.norm(pos_bb[i1, :2] - pos_bb[i0, :2]))
                    straightness = chord / seg_arc
                    # Favor straight, densely sampled walkway corridors
                    score = (straightness ** 1.5) * math.sqrt(float(i1 - i0 + 1))
                    if score > best_score:
                        best_score = score
                        best_i0, best_i1 = i0, i1
                win_info["strategy"] = "contiguous_walkway_auto_straightest"

            if has_ts and backbone[best_i0][1] is not None and backbone[best_i1][1] is not None:
                t0, t1 = float(backbone[best_i0][1]), float(backbone[best_i1][1])
                sel_meta = [it for it in parsed_meta if it[1] is not None and t0 - 0.1 <= it[1] <= t1 + 0.1]
                win_info["window_t_start"] = round(t0, 3)
                win_info["window_t_end"] = round(t1, 3)
            else:
                sel_meta = backbone[best_i0 : best_i1 + 1]
            win_info["selected_arc_m"] = round(float(arc[best_i1] - arc[best_i0]), 3)
            win_info["selected_chord_m"] = round(float(np.linalg.norm(pos_bb[best_i1, :2] - pos_bb[best_i0, :2])), 3)

    # 4. Per-camera balanced temporal subsampling if above max_frames
    if len(sel_meta) > max_frames:
        by_cam: dict[str, list[tuple[FrameRecord, float | None, str | None]]] = {}
        for it in sel_meta:
            key = it[2] or f"cid_{it[0].camera_id}"
            by_cam.setdefault(key, []).append(it)
        n_cams = max(1, len(by_cam))
        per_cam_cap = max(1, max_frames // n_cams)
        kept: list[tuple[FrameRecord, float | None, str | None]] = []
        for cam_items in by_cam.values():
            if len(cam_items) <= per_cam_cap:
                kept.extend(cam_items)
            else:
                idxs = np.linspace(0, len(cam_items) - 1, per_cam_cap, dtype=np.int64)
                kept.extend(cam_items[int(k)] for k in idxs)
        if has_ts:
            kept.sort(key=lambda item: (item[1] if item[1] is not None else float("inf"), item[0].rel_path))
        sel_meta = kept[:max_frames]

    selected_frames = [it[0] for it in sel_meta]
    cam_counts: dict[str, int] = {}
    for _, _, cl in sel_meta:
        k = cl or "unknown"
        cam_counts[k] = cam_counts.get(k, 0) + 1
    win_info["num_selected"] = len(selected_frames)
    win_info["camera_counts"] = cam_counts
    return selected_frames, win_info


def select_extra_scene_views(
    frames: list[FrameRecord],
    baseline: list[FrameRecord],
    tls_local: np.ndarray,
    route_local: np.ndarray,
    world_to_local: np.ndarray,
    max_frames: int,
    max_range_m: float,
) -> list[FrameRecord]:
    """Rank unused training photos by their estimated coverage of either side of the route."""
    if max_frames <= 0:
        return []
    used = {frame.rel_path for frame in baseline}
    x0, x1 = route_local[:, 0].min(), route_local[:, 0].max()
    y_mid = float(np.median(route_local[:, 1]))
    along_route = tls_local[(tls_local[:, 0] >= x0) & (tls_local[:, 0] <= x1)]
    scores = []
    for sign in (1, -1):
        side = along_route[sign * (along_route[:, 1] - y_mid) >= 1.0]
        sample = np.linspace(0, len(side) - 1, min(2048, len(side)), dtype=np.int64)
        points = side[sample]
        ranked = []
        if not len(points):
            scores.append([])
            continue
        for frame in frames:
            if frame.rel_path in used or frame.split != "train":
                continue
            pose = world_to_local @ frame.c2w_opencv
            xyz = (points - pose[:3, 3]) @ pose[:3, :3]
            distance_sq = np.einsum("ij,ij->i", xyz, xyz)
            x, y, z = xyz.T
            # Use a forward cone to rank candidates before decoding or rectifying images.
            sees_side = (
                (z > 0.3) & (distance_sq <= max_range_m**2)
                & (np.abs(x) <= z) & (np.abs(y) <= 0.75 * z)
            )
            if sees_side.any():
                score = float(np.sum(1.0 / (1.0 + distance_sq[sees_side])) / len(points))
                ranked.append((score, frame))
        ranked.sort(key=lambda item: (-item[0], item[1].rel_path))
        scores.append([frame for _, frame in ranked])

    selected = []
    for left, right in zip_longest(*scores):
        for frame in (left, right):
            if frame is not None and frame.rel_path not in used:
                selected.append(frame)
                used.add(frame.rel_path)
            if len(selected) == max_frames:
                return selected
    return selected


# =============================================================================
# ROI Cropping, Gravity/Walkway Frame Alignment & MuJoCo hfield + Box Builder
# =============================================================================

def compute_local_walkway_transform(
    cam_positions: np.ndarray,
    tls_xyz: np.ndarray,
    origin_offset_m: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute a rigid 4x4 ``T_local_world`` aligning ground normal to ``+Z`` and walkway to ``+X``.

    Origin ``(0, 0, 0)`` is placed on the ground directly beneath the camera waypoint
    at ``origin_offset_m`` along the walkway (default ``0.0`` = first camera waypoint)
    so S10 spawns cleanly at ``(0, 0, 0.45)`` facing ``+X`` with observed pavement both
    behind (for the third-person camera) and ahead.
    """
    cam_positions = np.asarray(cam_positions, dtype=np.float64)
    tls_xyz = np.asarray(tls_xyz, dtype=np.float64)

    # 1. Corridor-filtered ground plane fitting (avoids bias from tall gothic courtyard walls/roofs)
    ground_pts = tls_xyz
    if len(cam_positions) > 0 and len(tls_xyz) >= 30:
        z_cam_med = float(np.median(cam_positions[:, 2]))
        # Subsample camera positions to at most 64 waypoints for fast horizontal corridor distance
        cam_sub = cam_positions[np.linspace(0, len(cam_positions) - 1, min(len(cam_positions), 64), dtype=np.int64)]
        tls_sub = tls_xyz[:: max(1, len(tls_xyz) // 40000)]
        # Ground underneath handheld/backpack rig lies ~0.5..2.4 m below camera height
        z_band = (tls_sub[:, 2] >= z_cam_med - 2.4) & (tls_sub[:, 2] <= z_cam_med - 0.5)
        band_pts = tls_sub[z_band]
        if len(band_pts) >= 20:
            d2 = np.min(
                (band_pts[:, None, 0] - cam_sub[None, :, 0]) ** 2
                + (band_pts[:, None, 1] - cam_sub[None, :, 1]) ** 2,
                axis=1,
            )
            near = band_pts[d2 <= 2.5 * 2.5]
            if len(near) >= 20:
                z_lo = float(np.percentile(near[:, 2], 35))
                cand = near[near[:, 2] <= z_lo + 0.15]
                if len(cand) >= 15:
                    ground_pts = cand

    if ground_pts is tls_xyz:
        z_thresh = float(np.percentile(tls_xyz[:, 2], 25))
        cand = tls_xyz[tls_xyz[:, 2] <= z_thresh + 0.15]
        ground_pts = cand if len(cand) >= 10 else tls_xyz

    g_mean = ground_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(ground_pts - g_mean, full_matrices=False)
    z_axis = vt[2]
    if z_axis[2] < 0:
        z_axis = -z_axis
    z_axis = z_axis / np.linalg.norm(z_axis)
    # Guard against wall-biased plane fit: TLS is already gravity-levelled, so clamp if tilt > 10 deg
    if float(np.dot(z_axis, np.array([0.0, 0.0, 1.0]))) < math.cos(math.radians(10.0)):
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # 2. Walkway forward direction (+X) from chronological start -> ~8 m ahead (or end)
    if len(cam_positions) >= 2:
        dists_from_start = np.linalg.norm(cam_positions[:, :2] - cam_positions[0, :2], axis=1)
        far_idxs = np.where(dists_from_start >= 8.0)[0]
        target_idx = int(far_idxs[0]) if len(far_idxs) > 0 else (len(cam_positions) - 1)
        disp = cam_positions[target_idx] - cam_positions[0]
    else:
        disp = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    disp_proj = disp - np.dot(disp, z_axis) * z_axis
    if np.linalg.norm(disp_proj) < 0.25 and len(cam_positions) >= 3:
        # Fallback to principal horizontal axis of camera positions
        c_centered = cam_positions - cam_positions.mean(axis=0)
        c_proj = c_centered - np.outer(c_centered @ z_axis, z_axis)
        _, _, cvt = np.linalg.svd(c_proj, full_matrices=False)
        disp_proj = cvt[0]
    if np.linalg.norm(disp_proj) < 1e-6:
        disp_proj = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = disp_proj / np.linalg.norm(disp_proj)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)

    rot_lw = np.vstack([x_axis, y_axis, z_axis])  # world -> local

    # 3. Origin on ground below camera waypoint at origin_offset_m along the walkway
    p0_ref = cam_positions[0] if len(cam_positions) > 0 else g_mean
    if origin_offset_m > 0.0 and len(cam_positions) >= 2:
        d_start = np.linalg.norm(cam_positions[:, :2] - cam_positions[0, :2], axis=1)
        max_d = float(d_start.max())
        eff_off = min(float(origin_offset_m), 0.35 * max_d)
        hit = np.where(d_start >= eff_off)[0]
        if len(hit) > 0:
            p0_ref = cam_positions[int(hit[0])]
    # Project onto fitted ground plane
    p0_ground = p0_ref - np.dot(p0_ref - g_mean, z_axis) * z_axis
    t_lw = -(rot_lw @ p0_ground)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot_lw
    mat[:3, 3] = t_lw
    info = {
        "origin_world": p0_ground.tolist(),
        "origin_offset_m": round(float(origin_offset_m), 3),
        "x_axis_world": x_axis.tolist(),
        "y_axis_world": y_axis.tolist(),
        "z_axis_world": z_axis.tolist(),
        "T_local_world": mat.tolist(),
    }
    return mat, info


def _colorize_and_save_tls_reprojection_check(
    pts_local: np.ndarray,
    frames: list[FrameRecord],
    pinhole_cams: dict[int, CameraModel],
    images_dir: Path,
    diag_png: Path,
    max_color_frames: int = 32,
) -> np.ndarray:
    """Project aligned ``pts_local`` into sample undistorted images for RGB init & visual alignment proof.

    Returns ``[N, 3]`` uint8 RGB colors for ``pts_local`` (neutral gray where unseen or if cv2 absent)
    and saves a 2x2 TLS-overlay verification sheet to ``diag_png``.
    """
    n_pts = len(pts_local)
    rgb_out = np.full((n_pts, 3), 140, dtype=np.uint8)
    if n_pts == 0 or not frames:
        return rgb_out
    try:
        import cv2
    except ImportError:
        return rgb_out

    # Pick up to max_color_frames evenly spaced frames for RGB projection, and 4 for the 2x2 overlay sheet
    sample_idxs = np.linspace(0, len(frames) - 1, min(len(frames), max_color_frames), dtype=np.int64)
    overlay_set = set(sample_idxs[np.linspace(0, len(sample_idxs) - 1, min(len(sample_idxs), 4), dtype=np.int64)].tolist())
    best_depth = np.full(n_pts, np.inf, dtype=np.float32)
    pts64 = np.asarray(pts_local, dtype=np.float64)
    tiles: list[np.ndarray] = []

    for f_idx in sample_idxs.tolist():
        fr = frames[f_idx]
        img_path = images_dir / fr.rel_path
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        cam = pinhole_cams[fr.camera_id]
        fx, fy, cx, cy = cam.params[:4]
        r_wc = fr.c2w_opencv[:3, :3]
        t_wc = fr.c2w_opencv[:3, 3]
        p_cam = (pts64 - t_wc) @ r_wc  # world -> camera OpenCV (+Z forward)
        z = p_cam[:, 2]
        valid = (z > 0.6) & (z < 22.0)
        if not np.any(valid):
            continue
        v_idx = np.where(valid)[0]
        u = fx * (p_cam[v_idx, 0] / z[v_idx]) + cx
        v = fy * (p_cam[v_idx, 1] / z[v_idx]) + cy
        in_img = (u >= 0.0) & (u < w - 1.0) & (v >= 0.0) & (v < h - 1.0)
        if not np.any(in_img):
            continue
        v_idx = v_idx[in_img]
        ui = np.round(u[in_img]).astype(np.int32)
        vi = np.round(v[in_img]).astype(np.int32)
        zv = z[v_idx].astype(np.float32)

        closer = zv < best_depth[v_idx]
        if np.any(closer):
            c_idx = v_idx[closer]
            best_depth[c_idx] = zv[closer]
            bgr = img_bgr[vi[closer], ui[closer]]
            rgb_out[c_idx] = bgr[:, ::-1]

        if f_idx in overlay_set:
            canvas = img_bgr.copy()
            # Color projected TLS dots by local height z (blue=ground -> green -> red=walls)
            z_loc = pts_local[v_idx, 2]
            z_norm = np.clip((z_loc + 0.2) / 3.0, 0.0, 1.0)
            stride = max(1, len(v_idx) // 6000)
            for px, py, zn in zip(ui[::stride].tolist(), vi[::stride].tolist(), z_norm[::stride].tolist(), strict=True):
                color = (int(255 * (1.0 - zn)), int(220 * (1.0 - abs(2.0 * zn - 1.0))), int(255 * zn))
                cv2.circle(canvas, (px, py), 1, color, -1)
            cv2.putText(
                canvas,
                f"#{fr.image_id} {fr.rel_path} (n={len(v_idx)})",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            tiles.append(cv2.resize(canvas, (640, 480), interpolation=cv2.INTER_AREA))

    if tiles:
        while len(tiles) < 4:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
        diag_png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(diag_png), grid)

    return rgb_out


def build_hfield_and_boxes_from_cloud(
    pts_local: np.ndarray,
    out_dir: Path,
    cell_size_m: float = 0.05,
    obstacle_min_h_m: float = 0.25,
    obstacle_max_h_m: float = 2.5,
    box_cell_m: float = 0.40,
    max_boxes: int = 120,
) -> dict[str, Any]:
    """Convert a local-frame metric point cloud into a MuJoCo ``hfield`` PNG + piecewise ``box`` obstacles.

    Why ``hfield`` + piecewise ``box``:
      MuJoCo treats arbitrary non-convex meshes as convex hulls for collision,
      which fills in concave steps/courtyards. A 2.5D ``hfield`` handles smooth
      slopes, curbs, and low steps with exact non-convex contact, while walls and
      pillars above ``obstacle_min_h_m`` are emitted as exact axis-aligned boxes.
    """
    pts = np.asarray(pts_local, dtype=np.float64)
    if len(pts) < 4:
        raise ValueError("Need at least 4 points to build terrain hfield")

    out_dir.mkdir(parents=True, exist_ok=True)
    x_min, y_min = float(pts[:, 0].min()), float(pts[:, 1].min())
    x_max, y_max = float(pts[:, 0].max()), float(pts[:, 1].max())
    span_x = max(x_max - x_min, 1.0)
    span_y = max(y_max - y_min, 1.0)

    ncol = int(np.clip(round(span_x / cell_size_m) + 1, 16, 512))
    nrow = int(np.clip(round(span_y / cell_size_m) + 1, 16, 512))

    # Map points into grid cells; keep low-percentile z as traversable ground surface
    ix = np.clip(((pts[:, 0] - x_min) / span_x * (ncol - 1)).astype(np.int32), 0, ncol - 1)
    iy = np.clip(((pts[:, 1] - y_min) / span_y * (nrow - 1)).astype(np.int32), 0, nrow - 1)

    grid = np.full((nrow, ncol), np.nan, dtype=np.float64)
    # Vectorized min-height pass for ground envelope (robust to walls/canopies overhanging walkways)
    flat_idx = iy * ncol + ix
    order = np.argsort(pts[:, 2])  # ascending z -> first hit per cell is lowest point
    # Use 10th-percentile-like robustness by keeping lowest valid point clipped against deep outliers
    z_floor_clip = float(np.percentile(pts[:, 2], 1)) - 0.10
    valid_z = pts[order, 2] >= z_floor_clip
    order = order[valid_z]
    first_idx, first_pos = np.unique(flat_idx[order], return_index=True)
    grid.ravel()[first_idx] = pts[order[first_pos], 2]

    # Clamp cells that only saw walls/pillars (no ground points) to local ground median
    known = np.isfinite(grid)
    z_med = float(np.median(grid[known])) if np.any(known) else 0.0
    # Iterative neighbor-mean hole fill so MuJoCo never sees NaNs or vertical cliffs at missing cells
    filled = np.where(known, grid, z_med)
    # Cap abrupt wall-only cells to at most z_med + 0.60 m in hfield (walls are represented by boxes)
    filled = np.minimum(filled, z_med + 0.60)
    for _ in range(12):
        padded = np.pad(filled, 1, mode="edge")
        nb_avg = 0.25 * (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:])
        filled = np.where(known & (grid <= z_med + 0.60), grid, nb_avg)

    z_min = float(filled.min())
    z_max = float(filled.max())
    elev_span = max(z_max - z_min, 0.02)

    # MuJoCo PNG hfield row 0 is +Y (top of image), so flip vertically relative to iy (0 = y_min)
    norm = np.clip((filled - z_min) / elev_span, 0.0, 1.0)
    png_u16 = np.round(norm[::-1, :] * 65535.0).astype(np.uint16)
    hfield_path = out_dir / "terrain_tls_hfield.png"
    write_png_u16(hfield_path, png_u16)

    # Extract piecewise box obstacles for points strictly above local ground by >= obstacle_min_h_m
    local_ground_z = filled[iy, ix]
    rel_h = pts[:, 2] - local_ground_z
    obst_mask = (rel_h >= obstacle_min_h_m) & (rel_h <= obstacle_max_h_m)
    boxes: list[dict[str, Any]] = []
    if np.any(obst_mask):
        op = pts[obst_mask]
        og = local_ground_z[obst_mask]
        bx_idx = np.floor((op[:, 0] - x_min) / box_cell_m).astype(np.int32)
        by_idx = np.floor((op[:, 1] - y_min) / box_cell_m).astype(np.int32)
        cells: dict[tuple[int, int], list[int]] = {}
        for i, (cx_i, cy_i) in enumerate(zip(bx_idx.tolist(), by_idx.tolist(), strict=True)):
            cells.setdefault((cx_i, cy_i), []).append(i)
        # Keep densest obstacle cells up to max_boxes
        sorted_cells = sorted(cells.items(), key=lambda kv: len(kv[1]), reverse=True)[:max_boxes]
        for idx_b, ((cx_i, cy_i), pt_ids) in enumerate(sorted_cells):
            if len(pt_ids) < 3:
                continue
            sub = op[pt_ids]
            z0 = float(np.median(og[pt_ids]))
            z1 = float(np.percentile(sub[:, 2], 95))
            h_box = max(z1 - z0, 0.20)
            cx_m = x_min + (cx_i + 0.5) * box_cell_m
            cy_m = y_min + (cy_i + 0.5) * box_cell_m
            boxes.append(
                {
                    "name": f"tls_obst_{idx_b:03d}",
                    "pos": [round(cx_m, 4), round(cy_m, 4), round(z0 + 0.5 * h_box, 4)],
                    "size": [round(0.5 * box_cell_m, 4), round(0.5 * box_cell_m, 4), round(0.5 * h_box, 4)],
                    "point_count": len(pt_ids),
                }
            )

    cx_center = 0.5 * (x_min + x_max)
    cy_center = 0.5 * (y_min + y_max)
    # Sample ground height at spawn (0, 0)
    ix0 = int(np.clip(round((0.0 - x_min) / span_x * (ncol - 1)), 0, ncol - 1))
    iy0 = int(np.clip(round((0.0 - y_min) / span_y * (nrow - 1)), 0, nrow - 1))
    spawn_ground_z = float(filled[iy0, ix0])

    spec = {
        "hfield_file": hfield_path.name,
        "nrow": nrow,
        "ncol": ncol,
        "center_xy": [round(cx_center, 5), round(cy_center, 5)],
        "bounds_xy": [round(x_min, 5), round(x_max, 5), round(y_min, 5), round(y_max, 5)],
        # MuJoCo hfield size = (radius_x, radius_y, elevation_z, base_z)
        "mujoco_size": [round(0.5 * span_x, 5), round(0.5 * span_y, 5), round(elev_span, 5), 0.15],
        "z_min_m": round(z_min, 5),
        "z_max_m": round(z_max, 5),
        "spawn_xyz": [0.0, 0.0, round(spawn_ground_z + 0.45, 4)],
        "spawn_yaw_rad": 0.0,
        "num_obstacle_boxes": len(boxes),
        "obstacle_boxes": boxes,
    }
    write_json(out_dir / "terrain_spec.json", spec)
    return spec


def _save_coverage_bev_plot(
    out_png: Path,
    pts_local: np.ndarray,
    cam_pos_local: np.ndarray,
    terrain_spec: dict[str, Any],
) -> None:
    """Best-effort matplotlib top-down coverage diagnostic (silently skipped if matplotlib absent)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, ax = plt.subplots(figsize=(7, 5), dpi=130)
    stride = max(1, len(pts_local) // 25000)
    sub = pts_local[::stride]
    sc = ax.scatter(sub[:, 0], sub[:, 1], c=sub[:, 2], s=1.0, cmap="terrain", alpha=0.65)
    fig.colorbar(sc, ax=ax, label="Local Z (m)")
    if len(cam_pos_local) > 0:
        ax.plot(cam_pos_local[:, 0], cam_pos_local[:, 1], "r.-", ms=3, lw=1.2, label="Camera trajectory")
    for box in terrain_spec.get("obstacle_boxes", []):
        bx, by = box["pos"][0], box["pos"][1]
        hx, hy = box["size"][0], box["size"][1]
        rect = plt.Rectangle((bx - hx, by - hy), 2 * hx, 2 * hy, fill=False, ec="#f43f5e", lw=0.8)
        ax.add_patch(rect)
    ax.plot(0.0, 0.0, "b*", ms=10, label="S10 spawn (0,0)")
    ax.set_aspect("equal")
    ax.set_xlabel("Local +X walkway (m)")
    ax.set_ylabel("Local +Y left (m)")
    ax.set_title("Oxford Spires Walkway ROI — TLS Coverage & Obstacle Boxes")
    ax.legend(loc="best", fontsize=8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


# =============================================================================
# Registered Pure-CPU Operators
# =============================================================================

@register_op
class OxfordSpiresIngestOp(BaseOperator):
    """Ingest Oxford Spires Keble 04 NVS + TLS into a metric, pinhole ``RawCapture``."""

    spec = OperatorSpec(
        name="native.ingest.oxford_spires",
        stage="ingest",
        env_name="core_cpu",
        consumes=[],
        produces=[ArtifactKind.RAW_CAPTURE],
        max_vram_gb=0.0,
        description="Undistort Oxford Spires fisheye frames to pinhole, crop walkway ROI, align to TLS & build hfield.",
    )

    def run(
        self,
        inputs: dict[ArtifactKind, ArtifactRecord],
        ctx: ExecutionContext,
    ) -> dict[ArtifactKind, ArtifactRecord]:
        del inputs
        params = ctx.params
        scene_id = str(params.get("scene_id", "oxford_keble_04"))
        src_hint = params.get("source_dir") or os.environ.get("OXFORD_KEBLE04_DIR")
        if src_hint:
            source_dir = Path(str(src_hint)).expanduser().resolve()
        else:
            source_dir = (
                ctx.data_root.artifacts_dir / "raw_captures" / "oxford_spires_keble_04_source"
            ).resolve()

        nvs_dir = Path(params.get("nvs_dir", source_dir / "nvs_keble_04"))
        if not nvs_dir.exists() and (source_dir / "transforms_train.json").exists():
            nvs_dir = source_dir
        pcd_path = Path(params.get("tls_pcd_path", source_dir / "gt_cloud_merged.pcd"))

        if not nvs_dir.exists():
            raise FileNotFoundError(
                f"Oxford Spires NVS directory not found at {nvs_dir}. "
                "Run: python scripts/fetch_oxford_spires_keble04.py"
            )
        if not pcd_path.exists():
            raise FileNotFoundError(
                f"Oxford Spires TLS point cloud not found at {pcd_path}. "
                "Run: python scripts/fetch_oxford_spires_keble04.py"
            )

        # 1. Recursively locate cameras, frames & optional COLMAP sparse points3D
        discovered = _discover_nvs_root_and_load(nvs_dir)
        if discovered is None:
            top_entries = sorted(p.name for p in nvs_dir.iterdir())[:20]
            raise FileNotFoundError(
                f"No transforms_*.json or COLMAP cameras.txt/cameras.bin found under {nvs_dir}. "
                f"Top-level entries: {top_entries}"
            )
        nvs_root, cameras, all_frames, colmap_pts3d = discovered
        colmap_pts_w = colmap_pts3d[0] if colmap_pts3d is not None else None
        colmap_rgb = colmap_pts3d[1] if colmap_pts3d is not None else None

        # 1b. Align raw COLMAP/NVS frames to TLS metric world via gt-tum.txt (Umeyama Sim(3))
        gt_tum_hint = params.get("gt_tum_path")
        gt_tum_path: Path | None = Path(str(gt_tum_hint)).expanduser().resolve() if gt_tum_hint else None
        if gt_tum_path is None:
            for cand in (
                source_dir / "gt-tum.txt",
                nvs_dir / "gt-tum.txt",
                nvs_root / "gt-tum.txt",
            ):
                if cand.exists():
                    gt_tum_path = cand
                    break
        sim3_info: dict[str, Any] = {"aligned_to_gt_tum": False}
        if gt_tum_path is not None and gt_tum_path.exists():
            tum_ts, tum_pos, tum_rot = read_tum_trajectory(gt_tum_path)
            if len(tum_ts) >= 3:
                all_frames, colmap_pts_w, sim3_info = align_frames_to_gt_tum(
                    all_frames,
                    tum_ts,
                    tum_pos,
                    tum_rot,
                    max_dt_s=float(params.get("gt_tum_max_dt_s", 0.05)),
                    points3d_xyz=colmap_pts_w,
                )
                sim3_info["gt_tum_path"] = str(gt_tum_path)

        # 2. Select a straight contiguous walkway segment to define the local frame & MuJoCo hfield
        max_frames = int(params.get("max_frames", 360))
        roi_margin_m = float(params.get("roi_margin_m", 5.0))
        walkway_length_m = float(params.get("walkway_length_m", 20.0))
        walkway_start_frac_raw = params.get("walkway_start_frac")
        walkway_start_frac = float(walkway_start_frac_raw) if walkway_start_frac_raw is not None else None
        roi_xy_bounds = params.get("roi_xy_bounds")  # optional [xmin, xmax, ymin, ymax] in world frame
        spawn_offset_m = float(params.get("spawn_offset_m", 0.0))
        use_full_courtyard_for_gs = bool(params.get("use_full_courtyard_for_gs", False))
        gs_courtyard_radius_raw = params.get("gs_courtyard_radius_m")
        gs_courtyard_radius_m = float(gs_courtyard_radius_raw) if gs_courtyard_radius_raw is not None else None
        max_gs_frames = int(params.get("max_gs_frames", 700))
        gs_tls_margin_m = float(params.get("gs_tls_margin_m", 15.0))
        gs_max_init_points = int(params.get("gs_max_init_points", 100000))
        gs_extra_views = int(params.get("gs_extra_views", 0))
        gs_extra_range_m = float(params.get("gs_extra_range_m", 50.0))
        baseline_dir = Path(params["gs_baseline_capture_dir"]) if params.get("gs_baseline_capture_dir") else None
        if gs_extra_views < 0 or not math.isfinite(gs_extra_range_m) or gs_extra_range_m <= 0:
            raise ValueError("Expected gs_extra_views >= 0 and a positive finite gs_extra_range_m")

        walkway_frames, walkway_info = select_walkway_frames(
            all_frames,
            max_frames=max_frames,
            walkway_length_m=walkway_length_m,
            walkway_start_frac=walkway_start_frac,
            roi_xy_bounds=roi_xy_bounds,
        )
        if not walkway_frames:
            raise RuntimeError("No camera frames remained after ROI / walkway filtering.")

        walkway_cam_pos_w = np.asarray([fr.c2w_opencv[:3, 3] for fr in walkway_frames], dtype=np.float64)
        if use_full_courtyard_for_gs:
            gs_pool = all_frames
            if gs_courtyard_radius_m is not None and gs_courtyard_radius_m > 0.0:
                w_mid = walkway_cam_pos_w[:, :2].mean(axis=0)
                r2 = gs_courtyard_radius_m * gs_courtyard_radius_m
                gs_pool = [
                    fr
                    for fr in all_frames
                    if float(np.sum((fr.c2w_opencv[:2, 3] - w_mid) ** 2)) <= r2
                ]
                if len(gs_pool) < len(walkway_frames):
                    gs_pool = all_frames
            gs_frames, gs_sel_info = select_walkway_frames(
                gs_pool,
                max_frames=max_gs_frames,
                walkway_length_m=0.0,  # keep all frames inside courtyard radius / loop
                roi_xy_bounds=roi_xy_bounds,
            )
            selected = gs_frames
            walkway_info["gs_full_courtyard"] = True
            walkway_info["gs_courtyard_radius_m"] = gs_courtyard_radius_m
            walkway_info["gs_frames_selected"] = len(gs_frames)
            walkway_info["gs_camera_counts"] = gs_sel_info.get("camera_counts", {})
        else:
            selected = walkway_frames
            walkway_info["gs_full_courtyard"] = False

        gs_cam_pos_w = np.asarray([fr.c2w_opencv[:3, 3] for fr in selected], dtype=np.float64)

        # 3. Load & crop TLS point cloud around the S10 walkway corridor (for high-res MuJoCo hfield)
        tls_all = read_pcd_xyz(pcd_path)
        if len(tls_all) == 0:
            raise RuntimeError(f"Empty TLS point cloud at {pcd_path}")
        if roi_xy_bounds is not None and len(roi_xy_bounds) == 4:
            bx0, bx1, by0, by1 = [float(v) for v in roi_xy_bounds]
        else:
            bx0 = float(walkway_cam_pos_w[:, 0].min()) - roi_margin_m
            bx1 = float(walkway_cam_pos_w[:, 0].max()) + roi_margin_m
            by0 = float(walkway_cam_pos_w[:, 1].min()) - roi_margin_m
            by1 = float(walkway_cam_pos_w[:, 1].max()) + roi_margin_m
        z_cam_min = float(walkway_cam_pos_w[:, 2].min())
        z_cam_max = float(walkway_cam_pos_w[:, 2].max())
        mask = (
            (tls_all[:, 0] >= bx0)
            & (tls_all[:, 0] <= bx1)
            & (tls_all[:, 1] >= by0)
            & (tls_all[:, 1] <= by1)
            & (tls_all[:, 2] >= z_cam_min - 3.5)
            & (tls_all[:, 2] <= z_cam_max + 8.0)
        )
        tls_crop_w = tls_all[mask]
        if len(tls_crop_w) < 20:
            raise RuntimeError(
                "Selected camera trajectory does not overlap gt_cloud_merged.pcd "
                f"(cam_x=[{walkway_cam_pos_w[:, 0].min():.2f}, {walkway_cam_pos_w[:, 0].max():.2f}], "
                f"tls_x=[{tls_all[:, 0].min():.2f}, {tls_all[:, 0].max():.2f}], "
                f"aligned_to_gt_tum={sim3_info['aligned_to_gt_tum']}). "
                "Oxford Spires nvs_keble_04.zip uses unscaled COLMAP coordinates; "
                "run 'python scripts/fetch_oxford_spires_keble04.py' to download gt-tum.txt for Sim(3) metric alignment."
            )

        # 4. Compute local metric frame (origin inset spawn_offset_m into walkway, ground -> +Z, walkway -> +X)
        t_lw, align_info = compute_local_walkway_transform(
            walkway_cam_pos_w, tls_crop_w, origin_offset_m=spawn_offset_m
        )
        rot_lw, trans_lw = t_lw[:3, :3], t_lw[:3, 3]
        tls_local = (tls_crop_w.astype(np.float64) @ rot_lw.T + trans_lw).astype(np.float32)
        walkway_cam_local = walkway_cam_pos_w @ rot_lw.T + trans_lw
        baseline_count = len(selected)
        extra_views = []
        if gs_extra_views:
            extra_views = select_extra_scene_views(
                all_frames, selected, tls_local, walkway_cam_local, t_lw,
                gs_extra_views, gs_extra_range_m,
            )
            if not extra_views:
                raise ValueError("No unused training photos cover the route sides. Check the source coverage or increase gs_extra_range_m.")
            selected = [*selected, *extra_views]
            walkway_info["gs_extra_views"] = len(extra_views)

        base_cameras: dict[int, CameraModel] = {}
        base_frames: dict[str, FrameRecord] = {}
        if baseline_dir is not None:
            loaded = _load_colmap_text(baseline_dir / "colmap" / "sparse" / "0")
            if loaded is None or len(loaded[1]) != baseline_count:
                raise ValueError("Baseline capture does not match the original camera selection")
            base_cameras, original_frames = loaded
            base_frames = {frame.rel_path: frame for frame in original_frames}

        # Wider TLS cloud covering the entire courtyard for 2DGS points3D initialization
        if use_full_courtyard_for_gs:
            gx0 = float(gs_cam_pos_w[:, 0].min()) - gs_tls_margin_m
            gx1 = float(gs_cam_pos_w[:, 0].max()) + gs_tls_margin_m
            gy0 = float(gs_cam_pos_w[:, 1].min()) - gs_tls_margin_m
            gy1 = float(gs_cam_pos_w[:, 1].max()) + gs_tls_margin_m
            gz0 = float(gs_cam_pos_w[:, 2].min()) - 4.0
            gz1 = float(gs_cam_pos_w[:, 2].max()) + 16.0
            gmask = (
                (tls_all[:, 0] >= gx0)
                & (tls_all[:, 0] <= gx1)
                & (tls_all[:, 1] >= gy0)
                & (tls_all[:, 1] <= gy1)
                & (tls_all[:, 2] >= gz0)
                & (tls_all[:, 2] <= gz1)
            )
            tls_gs_w = tls_all[gmask] if int(gmask.sum()) >= len(tls_crop_w) else tls_crop_w
            if len(tls_gs_w) > gs_max_init_points:
                sub_i = np.linspace(0, len(tls_gs_w) - 1, gs_max_init_points, dtype=np.int64)
                tls_gs_w = tls_gs_w[sub_i]
            tls_gs_local = (tls_gs_w.astype(np.float64) @ rot_lw.T + trans_lw).astype(np.float32)
        else:
            gx0, gx1, gy0, gy1, gz0, gz1 = bx0, bx1, by0, by1, z_cam_min - 3.5, z_cam_max + 8.0
            tls_gs_local = tls_local

        out_dir = ctx.data_root.artifact_path(
            kind=ArtifactKind.RAW_CAPTURE,
            name=scene_id,
            op_name=self.spec.name,
            short_hash=ctx.config_hash,
        )
        images_out = out_dir / "images"
        images_out.mkdir(parents=True, exist_ok=True)

        # 5. Undistort images to pinhole & transform camera poses to local metric frame
        pinhole_cams: dict[int, CameraModel] = {}
        out_frames: list[FrameRecord] = []
        fov_scale = float(params.get("undistort_fov_scale", 0.85))
        for new_id, fr in enumerate(selected, start=1):
            flat_name = f"{fr.split}_{new_id:04d}{Path(fr.rel_path).suffix or '.jpg'}"
            dst_img = images_out / flat_name
            c2w_local = t_lw @ fr.c2w_opencv
            if baseline_dir is not None and new_id <= baseline_count:
                saved = base_frames.get(flat_name)
                if (
                    saved is None
                    or fr.camera_id != saved.camera_id
                    or not np.allclose(c2w_local, saved.c2w_opencv, rtol=0, atol=2e-5)
                ):
                    raise ValueError(f"Baseline frame {flat_name} changed pose or identity")
                pinhole_cams[fr.camera_id] = base_cameras[fr.camera_id]
                shutil.copyfile(baseline_dir / "images" / flat_name, dst_img)
                out_frames.append(saved)
                continue
            src_img = nvs_root / fr.rel_path
            if not src_img.exists():
                for sub in ("images", "images_train_eval"):
                    alt = nvs_root / sub / fr.rel_path
                    if alt.exists():
                        src_img = alt
                        break
            cam_orig = cameras[fr.camera_id]
            pinhole_cam = _undistort_image_to_pinhole(
                src_img, dst_img, cam_orig, fov_scale=fov_scale
            )
            if fr.camera_id in base_cameras:
                saved_cam = base_cameras[fr.camera_id]
                if (
                    (saved_cam.width, saved_cam.height) != (pinhole_cam.width, pinhole_cam.height)
                    or not np.allclose(saved_cam.params, pinhole_cam.params, rtol=0, atol=2e-5)
                ):
                    raise ValueError(f"Extra frame {flat_name} changed intrinsics for camera {fr.camera_id}")
                pinhole_cam = saved_cam
            pinhole_cams[fr.camera_id] = pinhole_cam
            out_frames.append(
                FrameRecord(
                    image_id=new_id,
                    camera_id=fr.camera_id,
                    rel_path=flat_name,
                    c2w_opencv=c2w_local,
                    split=fr.split,
                )
            )

        # 6. Colorize aligned TLS points + save TLS->camera reprojection visual alignment proof
        diag_dir = out_dir / "diagnostics"
        tls_gs_rgb = _colorize_and_save_tls_reprojection_check(
            tls_gs_local,
            out_frames[:baseline_count],
            pinhole_cams,
            images_out,
            diag_dir / "tls_reprojection_check.png",
            max_color_frames=48 if use_full_courtyard_for_gs else 24,
        )

        # Combine Sim(3)-aligned COLMAP sparse points (if present) with aligned full-quad TLS points
        init_pts = tls_gs_local.astype(np.float64)
        init_rgb = tls_gs_rgb
        if colmap_pts_w is not None and colmap_rgb is not None and len(colmap_pts_w) > 0:
            cmask = (
                (colmap_pts_w[:, 0] >= gx0)
                & (colmap_pts_w[:, 0] <= gx1)
                & (colmap_pts_w[:, 1] >= gy0)
                & (colmap_pts_w[:, 1] <= gy1)
                & (colmap_pts_w[:, 2] >= gz0)
                & (colmap_pts_w[:, 2] <= gz1)
            )
            if int(cmask.sum()) >= 100:
                c_loc = colmap_pts_w[cmask] @ rot_lw.T + trans_lw
                c_rgb = colmap_rgb[cmask]
                c_cap = gs_max_init_points // 2
                t_cap = gs_max_init_points - min(len(c_loc), c_cap)
                c_idx = np.linspace(0, len(c_loc) - 1, min(len(c_loc), c_cap), dtype=np.int64)
                t_idx = np.linspace(0, len(tls_gs_local) - 1, min(len(tls_gs_local), t_cap), dtype=np.int64)
                init_pts = np.vstack([c_loc[c_idx], tls_gs_local[t_idx].astype(np.float64)])
                init_rgb = np.vstack([c_rgb[c_idx], tls_gs_rgb[t_idx]])

        sparse_dir = out_dir / "colmap" / "sparse" / "0"
        _write_colmap_text(
            sparse_dir,
            pinhole_cams,
            out_frames,
            init_pts,
            points_rgb=init_rgb,
            max_points=gs_max_init_points,
        )
        if baseline_dir is not None:
            for name in ("points3D.txt", "points3D.ply"):
                saved = baseline_dir / "colmap" / "sparse" / "0" / name
                if saved.is_file():
                    shutil.copyfile(saved, sparse_dir / name)
        if extra_views:
            base_names = sorted(fr.rel_path.split(".")[0] for fr in out_frames[:baseline_count])
            saved_split = baseline_dir / "colmap" / "view_split.json" if baseline_dir else None
            holdout = (
                json.loads(saved_split.read_text(encoding="utf-8"))["holdout"]
                if saved_split is not None and saved_split.is_file()
                else base_names[::8]
            )
            write_json(out_dir / "colmap" / "view_split.json", {
                "baseline": base_names,
                "holdout": holdout,
                "extra_images": {
                    exported.rel_path: original.rel_path
                    for exported, original in zip(out_frames[baseline_count:], extra_views, strict=True)
                },
            })

        # 7. Persist walkway TLS cloud + MuJoCo hfield + obstacle boxes + walkway centerline waypoints
        tls_dir = out_dir / "tls"
        tls_dir.mkdir(parents=True, exist_ok=True)
        if baseline_dir is not None:
            shutil.copytree(baseline_dir / "tls", tls_dir, dirs_exist_ok=True)
            terrain_spec = json.loads((tls_dir / "terrain_spec.json").read_text(encoding="utf-8"))
        else:
            np.save(tls_dir / "cropped_local.npy", tls_local)
            terrain_spec = build_hfield_and_boxes_from_cloud(
                tls_local,
                out_dir=tls_dir,
                cell_size_m=float(params.get("hfield_cell_m", 0.05)),
                obstacle_min_h_m=float(params.get("obstacle_min_h_m", 0.25)),
                box_cell_m=float(params.get("box_cell_m", 0.40)),
            )
            # Sample forward ground-level walkway waypoints starting at S10 spawn (x >= 0).
            fwd_pts = walkway_cam_local[walkway_cam_local[:, 0] >= -0.25]
            if len(fwd_pts) < 2:
                fwd_pts = walkway_cam_local
            wp_idxs = np.linspace(0, len(fwd_pts) - 1, min(len(fwd_pts), 24), dtype=np.int64)
            terrain_spec["walkway_waypoints_xyz"] = [
                [round(float(fwd_pts[i, 0]), 4), round(float(fwd_pts[i, 1]), 4), 0.0]
                for i in wp_idxs.tolist()
            ]
            write_json(tls_dir / "terrain_spec.json", terrain_spec)
        cam_pos_local = np.asarray([fr.c2w_opencv[:3, 3] for fr in out_frames], dtype=np.float64)
        cam_mean = cam_pos_local.mean(axis=0)
        cam_radius_m = float(1.1 * np.max(np.linalg.norm(cam_pos_local - cam_mean, axis=1))) if len(cam_pos_local) > 0 else 0.0
        cam_height_med_m = float(np.median(walkway_cam_local[:, 2])) if len(walkway_cam_local) > 0 else 0.0

        _save_coverage_bev_plot(out_dir / "coverage_bev.png", tls_local, walkway_cam_local, terrain_spec)

        splits = {
            "train": [fr.rel_path for fr in out_frames if fr.split == "train"],
            "eval": [fr.rel_path for fr in out_frames if fr.split == "eval"],
        }
        align_info["sim3_alignment"] = sim3_info
        align_info["walkway_selection"] = walkway_info
        align_info["camera_bounding_radius_m"] = round(cam_radius_m, 4)
        align_info["camera_height_above_ground_m"] = round(cam_height_med_m, 4)
        write_json(out_dir / "splits.json", splits)
        write_json(out_dir / "alignment.json", align_info)

        meta = ArtifactMeta(
            artifact_id=out_dir.name,
            kind=ArtifactKind.RAW_CAPTURE,
            producer_op=self.spec.name,
            config_hash=ctx.config_hash,
            git_commit=ctx.git_commit,
            summary={
                "scene_id": scene_id,
                "num_frames": len(out_frames),
                "num_train": len(splits["train"]),
                "num_eval": len(splits["eval"]),
                "num_tls_points": int(len(tls_local)),
                "num_init_points3d": int(len(init_pts)),
                "num_obstacle_boxes": int(terrain_spec["num_obstacle_boxes"]),
                "aligned_to_gt_tum": bool(sim3_info.get("aligned_to_gt_tum", False)),
                "sim3_scale": float(sim3_info.get("sim3_scale", 1.0)),
                "sim3_rmse_m": float(sim3_info.get("sim3_rmse_m", 0.0)),
                "camera_bounding_radius_m": round(cam_radius_m, 3),
                "camera_height_above_ground_m": round(cam_height_med_m, 3),
                "use_full_courtyard_for_gs": use_full_courtyard_for_gs,
                "camera_models_in": sorted({c.model for c in cameras.values()}),
                "camera_model_out": "PINHOLE",
            },
        )
        rec = ArtifactRecord(kind=ArtifactKind.RAW_CAPTURE, artifact_id=out_dir.name, path=out_dir, meta=meta)
        rec.write_meta()
        return {ArtifactKind.RAW_CAPTURE: rec}


@register_op
class TlsTerrainSceneOp(BaseOperator):
    """Build a MuJoCo-ready ``SceneAsset`` directly from TLS ``hfield`` + piecewise boxes.

    Enables pure-CPU S10 physics validation on the real metric Keble 04 walkway
    before or alongside 2DGS GPU reconstruction.
    """

    spec = OperatorSpec(
        name="native.scene.tls_terrain",
        stage="reconstruct",
        env_name="core_cpu",
        consumes=[ArtifactKind.RAW_CAPTURE],
        produces=[ArtifactKind.SCENE_ASSET],
        max_vram_gb=0.0,
        description="Package TLS-derived MuJoCo hfield & piecewise collision boxes into a SceneAsset.",
    )

    def run(
        self,
        inputs: dict[ArtifactKind, ArtifactRecord],
        ctx: ExecutionContext,
    ) -> dict[ArtifactKind, ArtifactRecord]:
        raw_rec = inputs[ArtifactKind.RAW_CAPTURE]
        scene_id = str(ctx.params.get("scene_id") or raw_rec.meta.summary.get("scene_id", "oxford_keble_04"))

        out_dir = ctx.data_root.artifact_path(
            kind=ArtifactKind.SCENE_ASSET,
            name=scene_id,
            op_name=self.spec.name,
            short_hash=ctx.config_hash,
        )
        phys_dir = out_dir / "physics"
        phys_dir.mkdir(parents=True, exist_ok=True)

        src_tls = raw_rec.path / "tls"
        terrain_spec = json.loads((src_tls / "terrain_spec.json").read_text(encoding="utf-8"))
        shutil.copy2(src_tls / terrain_spec["hfield_file"], phys_dir / terrain_spec["hfield_file"])
        shutil.copy2(src_tls / "terrain_spec.json", phys_dir / "terrain_spec.json")
        if (raw_rec.path / "alignment.json").exists():
            shutil.copy2(raw_rec.path / "alignment.json", out_dir / "alignment.json")

        bx0, bx1, by0, by1 = terrain_spec["bounds_xy"]
        scene_graph = SceneGraphContract(
            scene_id=scene_id,
            bounds_xyz_min=[bx0, by0, float(terrain_spec["z_min_m"]) - 0.5],
            bounds_xyz_max=[bx1, by1, float(terrain_spec["z_max_m"]) + 4.0],
            collision_mesh_relpath=f"physics/{terrain_spec['hfield_file']}",
            terrain_preset="external_scene",
            extra={
                "collision_source": "tls_hfield",
                "terrain_spec_relpath": "physics/terrain_spec.json",
                "raw_capture_dir": str(raw_rec.path),
            },
        )
        write_json(out_dir / "scene_graph.json", scene_graph.model_dump())

        meta = ArtifactMeta(
            artifact_id=out_dir.name,
            kind=ArtifactKind.SCENE_ASSET,
            producer_op=self.spec.name,
            parent_artifacts=[raw_rec.artifact_id],
            config_hash=ctx.config_hash,
            git_commit=ctx.git_commit,
            summary={
                "scene_id": scene_id,
                "terrain_preset": "external_scene",
                "collision_source": "tls_hfield",
                "num_obstacle_boxes": int(terrain_spec["num_obstacle_boxes"]),
            },
        )
        rec = ArtifactRecord(kind=ArtifactKind.SCENE_ASSET, artifact_id=out_dir.name, path=out_dir, meta=meta)
        rec.write_meta()
        return {ArtifactKind.SCENE_ASSET: rec}
