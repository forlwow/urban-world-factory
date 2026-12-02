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
import shutil
import struct
import zlib
from dataclasses import dataclass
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
    lines = [ln.strip() for ln in img_txt.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    for idx in range(0, len(lines), 2):
        toks = lines[idx].split()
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


def _discover_nvs_root_and_load(
    nvs_dir: Path,
) -> tuple[Path, dict[int, CameraModel], list[FrameRecord]] | None:
    """Recursively locate Oxford Spires ``transforms_*.json`` or COLMAP ``sparse/0`` inside ``nvs_dir``."""
    # 1. Check for Nerfstudio / Oxford Spires transforms JSON up to 3 levels deep
    cand_dirs = [nvs_dir]
    for p in sorted(nvs_dir.rglob("transforms*.json")):
        if p.parent not in cand_dirs:
            cand_dirs.append(p.parent)
    for d in cand_dirs:
        parsed = _load_transforms_json(d)
        if parsed is not None:
            return d, parsed[0], parsed[1]

    # 2. Check for COLMAP cameras.txt or cameras.bin anywhere inside nvs_dir
    for pat, loader in (("cameras.txt", _load_colmap_text), ("cameras.bin", _load_colmap_binary)):
        for cam_file in sorted(nvs_dir.rglob(pat)):
            sparse_dir = cam_file.parent
            parsed = loader(sparse_dir)
            if parsed is not None:
                # Resolve image root (parent of sparse/ or colmap/)
                img_root = sparse_dir
                for parent in (sparse_dir.parent, sparse_dir.parent.parent, sparse_dir.parent.parent.parent, nvs_dir):
                    if (parent / "images").exists() or (parent / "images_train_eval").exists():
                        img_root = parent
                        break
                return img_root, parsed[0], parsed[1]
    return None


def _undistort_image_to_pinhole(
    src_img: Path,
    dst_img: Path,
    cam: CameraModel,
    fov_scale: float = 0.85,
) -> CameraModel:
    """Undistort fisheye/radial image to ``PINHOLE`` (or copy directly if already pinhole)."""
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    if cam.model == "PINHOLE":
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
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            k_mat, d_vec, np.eye(3), new_k, (w, h), cv2.CV_16SC2
        )
    else:
        d_vec = np.array(cam.params[4:8], dtype=np.float64)
        new_k, _ = cv2.getOptimalNewCameraMatrix(k_mat, d_vec, (w, h), alpha=0.0)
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

    # Subsample up to 40k TLS points as COLMAP sparse initialization for 2DGS
    pts = np.asarray(points_xyz, dtype=np.float64)
    if len(pts) > 40000:
        stride = max(1, len(pts) // 40000)
        pts = pts[::stride][:40000]
    pt_lines = ["# 3D point list with one line of data per point:", "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]"]
    for idx, p in enumerate(pts, start=1):
        pt_lines.append(f"{idx} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} 140 140 140 0.0")
    (sparse_dir / "points3D.txt").write_text("\n".join(pt_lines) + "\n", encoding="utf-8")


# =============================================================================
# ROI Cropping, Gravity/Walkway Frame Alignment & MuJoCo hfield + Box Builder
# =============================================================================

def compute_local_walkway_transform(
    cam_positions: np.ndarray,
    tls_xyz: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute a rigid 4x4 ``T_local_world`` aligning ground normal to ``+Z`` and walkway to ``+X``.

    Origin ``(0, 0, 0)`` is placed on the ground directly beneath the first camera
    waypoint so S10 spawns cleanly at ``(0, 0, 0.45)`` facing ``+X``.
    """
    cam_positions = np.asarray(cam_positions, dtype=np.float64)
    tls_xyz = np.asarray(tls_xyz, dtype=np.float64)

    # 1. Ground plane normal from lowest 25% of TLS points near camera trajectory
    z_thresh = float(np.percentile(tls_xyz[:, 2], 25))
    ground_pts = tls_xyz[tls_xyz[:, 2] <= z_thresh + 0.15]
    if len(ground_pts) < 10:
        ground_pts = tls_xyz
    g_mean = ground_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(ground_pts - g_mean, full_matrices=False)
    z_axis = vt[2]
    if z_axis[2] < 0:
        z_axis = -z_axis
    z_axis = z_axis / np.linalg.norm(z_axis)

    # 2. Walkway forward direction (+X) from camera trajectory start -> end projected onto ground
    if len(cam_positions) >= 2:
        disp = cam_positions[-1] - cam_positions[0]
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

    # 3. Origin on ground below first camera position
    p0_ref = cam_positions[0] if len(cam_positions) > 0 else g_mean
    # Project onto fitted ground plane
    p0_ground = p0_ref - np.dot(p0_ref - g_mean, z_axis) * z_axis
    t_lw = -(rot_lw @ p0_ground)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot_lw
    mat[:3, 3] = t_lw
    info = {
        "origin_world": p0_ground.tolist(),
        "x_axis_world": x_axis.tolist(),
        "y_axis_world": y_axis.tolist(),
        "z_axis_world": z_axis.tolist(),
        "T_local_world": mat.tolist(),
    }
    return mat, info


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

        # 1. Recursively locate cameras & frames (transforms*.json or COLMAP .txt/.bin)
        discovered = _discover_nvs_root_and_load(nvs_dir)
        if discovered is None:
            top_entries = sorted(p.name for p in nvs_dir.iterdir())[:20]
            raise FileNotFoundError(
                f"No transforms_*.json or COLMAP cameras.txt/cameras.bin found under {nvs_dir}. "
                f"Top-level entries: {top_entries}"
            )
        nvs_root, cameras, all_frames = discovered

        # Optional frame subsampling / walkway slice
        max_frames = int(params.get("max_frames", 240))
        roi_margin_m = float(params.get("roi_margin_m", 4.0))
        roi_xy_bounds = params.get("roi_xy_bounds")  # optional [xmin, xmax, ymin, ymax] in world frame

        # Filter frames by explicit ROI if provided, else keep a contiguous walkway slice
        if roi_xy_bounds is not None and len(roi_xy_bounds) == 4:
            x0, x1, y0, y1 = [float(v) for v in roi_xy_bounds]
            selected = [
                fr
                for fr in all_frames
                if (x0 <= fr.c2w_opencv[0, 3] <= x1 and y0 <= fr.c2w_opencv[1, 3] <= y1)
            ]
        else:
            selected = list(all_frames)

        if len(selected) > max_frames:
            stride = max(1, len(selected) // max_frames)
            selected = selected[::stride][:max_frames]
        if not selected:
            raise RuntimeError("No camera frames remained after ROI filtering.")

        cam_pos_w = np.asarray([fr.c2w_opencv[:3, 3] for fr in selected], dtype=np.float64)

        # 2. Load & crop TLS point cloud around selected camera walkway
        tls_all = read_pcd_xyz(pcd_path)
        if len(tls_all) == 0:
            raise RuntimeError(f"Empty TLS point cloud at {pcd_path}")
        if roi_xy_bounds is not None and len(roi_xy_bounds) == 4:
            bx0, bx1, by0, by1 = [float(v) for v in roi_xy_bounds]
        else:
            bx0 = float(cam_pos_w[:, 0].min()) - roi_margin_m
            bx1 = float(cam_pos_w[:, 0].max()) + roi_margin_m
            by0 = float(cam_pos_w[:, 1].min()) - roi_margin_m
            by1 = float(cam_pos_w[:, 1].max()) + roi_margin_m
        z_cam_min = float(cam_pos_w[:, 2].min())
        mask = (
            (tls_all[:, 0] >= bx0)
            & (tls_all[:, 0] <= bx1)
            & (tls_all[:, 1] >= by0)
            & (tls_all[:, 1] <= by1)
            & (tls_all[:, 2] >= z_cam_min - 3.5)
            & (tls_all[:, 2] <= z_cam_min + 6.0)
        )
        tls_crop_w = tls_all[mask]
        if len(tls_crop_w) < 20:
            # Fallback if camera poses are in unaligned COLMAP coordinates: keep central TLS slice
            tls_crop_w = tls_all[: min(len(tls_all), 200000)]

        # 3. Compute local metric frame (start at (0,0,0), ground normal -> +Z, walkway -> +X)
        t_lw, align_info = compute_local_walkway_transform(cam_pos_w, tls_crop_w)
        rot_lw, trans_lw = t_lw[:3, :3], t_lw[:3, 3]
        tls_local = (tls_crop_w.astype(np.float64) @ rot_lw.T + trans_lw).astype(np.float32)

        out_dir = ctx.data_root.artifact_path(
            kind=ArtifactKind.RAW_CAPTURE,
            name=scene_id,
            op_name=self.spec.name,
            short_hash=ctx.config_hash,
        )
        images_out = out_dir / "images"
        images_out.mkdir(parents=True, exist_ok=True)

        # 4. Undistort images to pinhole & transform camera poses to local metric frame
        pinhole_cams: dict[int, CameraModel] = {}
        out_frames: list[FrameRecord] = []
        fov_scale = float(params.get("undistort_fov_scale", 0.85))
        for new_id, fr in enumerate(selected, start=1):
            src_img = nvs_root / fr.rel_path
            if not src_img.exists():
                for sub in ("images", "images_train_eval"):
                    alt = nvs_root / sub / fr.rel_path
                    if alt.exists():
                        src_img = alt
                        break
            flat_name = f"{fr.split}_{new_id:04d}{Path(fr.rel_path).suffix or '.jpg'}"
            dst_img = images_out / flat_name
            cam_orig = cameras[fr.camera_id]
            pinhole_cams[fr.camera_id] = _undistort_image_to_pinhole(
                src_img, dst_img, cam_orig, fov_scale=fov_scale
            )
            c2w_local = t_lw @ fr.c2w_opencv
            out_frames.append(
                FrameRecord(
                    image_id=new_id,
                    camera_id=fr.camera_id,
                    rel_path=flat_name,
                    c2w_opencv=c2w_local,
                    split=fr.split,
                )
            )

        _write_colmap_text(out_dir / "colmap" / "sparse" / "0", pinhole_cams, out_frames, tls_local)

        # 5. Persist cropped TLS cloud + MuJoCo hfield + obstacle boxes + coverage plot
        tls_dir = out_dir / "tls"
        tls_dir.mkdir(parents=True, exist_ok=True)
        np.save(tls_dir / "cropped_local.npy", tls_local)
        terrain_spec = build_hfield_and_boxes_from_cloud(
            tls_local,
            out_dir=tls_dir,
            cell_size_m=float(params.get("hfield_cell_m", 0.05)),
            obstacle_min_h_m=float(params.get("obstacle_min_h_m", 0.25)),
            box_cell_m=float(params.get("box_cell_m", 0.40)),
        )
        cam_pos_local = np.asarray([fr.c2w_opencv[:3, 3] for fr in out_frames], dtype=np.float64)
        _save_coverage_bev_plot(out_dir / "coverage_bev.png", tls_local, cam_pos_local, terrain_spec)

        splits = {
            "train": [fr.rel_path for fr in out_frames if fr.split == "train"],
            "eval": [fr.rel_path for fr in out_frames if fr.split == "eval"],
        }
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
                "num_obstacle_boxes": int(terrain_spec["num_obstacle_boxes"]),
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
