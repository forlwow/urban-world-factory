"""0013. Read-only counterfactual groups and paired measurements in camera Z."""

import numpy as np

BANDS = ("buried", "below", "surface", "rim", "low", "middle", "high")
EDGES = (-0.15, -0.05, 0.05, 0.15, 0.5, 1.0)
MASKS = (*BANDS, "large10", "large20", "large40", "flat", "tilted", "faint_wide", "mobile_free")


def geometry(model, terrain):
    """Estimate tangent stretch and shortest-axis tilt relative to local terrain."""
    xyz = model["means"]
    xy = xyz[:, :2]
    height = xyz[:, 2] - terrain.height_at(xy)
    bands = np.searchsorted(EDGES, height, side="right")
    masks = {k: (bands == i) & np.isfinite(height) for i, k in enumerate(BANDS)}
    near = np.isfinite(height) & (height >= -0.15) & (height < 1)
    scales = np.exp(model["scales"])
    largest = scales.max(axis=1)
    for cm in (10, 20, 40):
        masks[f"large{cm}"] = near & (largest > cm / 100)
    p = xy[near]
    slopes = [(terrain.height_at(p + d) - terrain.height_at(p - d)) / 0.1 for d in np.eye(2) * 0.05]
    n = np.column_stack((-slopes[0], -slopes[1], np.ones(len(p))))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    q = model["quats"][near]
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    # Inverse rotation (wxyz) maps the terrain normal into principal-axis space.
    v = -q[:, 1:]
    t = 2 * np.cross(v, n)
    local = n + q[:, :1] * t + np.cross(v, t)
    s = scales[near]
    normal_var = ((s * local) ** 2).sum(axis=1)
    tangent_var = ((s**2).sum(axis=1) - normal_var) / 2
    alignment = abs(local[np.arange(len(p)), s.argmin(axis=1)])
    for key, selected in (
        ("flat", tangent_var > 100 * normal_var),
        ("tilted", (alignment < np.cos(np.pi / 4)) & (s.max(axis=1) > 3 * s.min(axis=1))),
    ):
        masks[key] = np.zeros(len(xyz), bool)
        masks[key][near] = selected
    return masks, largest


def projected_mask(xyz, largest, logits, pose, intr):
    """Upper-scale proxy at the center, independent of the SH color."""
    z = (xyz - pose[:3, 3]) @ pose[:3, 2]
    return (
        (z > 0.05)
        & (z < 100)
        & (logits.reshape(-1) < np.log(0.05 / 0.95))
        & (largest * max(intr[:2]) > 20 * z)
    )


def mobile_free(xyz, capture, data):
    """Two distinct training scans with direct mobile returns behind a center, no surface vote."""
    from scipy.ndimage import minimum_filter

    if data["depth_mode"] != "camera_z_m":
        raise ValueError("Expected camera Z")
    first_scan = np.full(len(xyz), -1, np.int32)
    repeated = np.zeros(len(xyz), bool)
    scans = {}
    conflict = np.zeros(len(xyz), bool)
    used = 0
    for entry in data["frames"]:
        if entry["split"] != "train" or not entry["depth"]:
            continue
        h, w = entry["height"], entry["width"]
        grid = np.full((h, w), np.inf, np.float32)
        with np.load(capture / entry["depth"], allow_pickle=False) as dep:
            z = dep["depth_m"]
            good = np.isfinite(z) & (z > 0.25)
            if not good.any():
                continue
            u, v = dep["pixels"][good].astype(int).T
            np.minimum.at(grid, (v, u), z[good])
        used += 1
        nearest = minimum_filter(grid, size=5, mode="constant", cval=np.inf)
        pose = np.asarray(entry["c2w"], np.float32)
        fx, fy, cx, cy = entry["intrinsics"]
        camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
        idx = np.flatnonzero((camera[:, 2] > 0.25) & (camera[:, 2] < 15))
        x, y, d = camera[idx].T
        u, v = np.rint(fx * x / d + cx).astype(int), np.rint(fy * y / d + cy).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v, d, idx = u[ok], v[ok], d[ok], idx[ok]
        endpoint = grid[v, u]
        margin = 0.2 + 0.05 * d
        # Multiple cameras can use the very same mobile scan.
        scan = scans.setdefault(entry.get("scan_timestamp_ns", entry["depth"]), len(scans))
        free = idx[(endpoint <= 15) & (nearest[v, u] > d + margin)]
        repeated[free] |= (first_scan[free] >= 0) & (first_scan[free] != scan)
        first_scan[free] = scan
        conflict[idx] |= abs(endpoint - d) <= margin
    if used < 2:
        raise ValueError("Need at least two training depth maps for mobile_free")
    return repeated & ~conflict, used


def paired(z, ground, base, trial):
    """Report losses of coverage separately from errors on the common rays."""

    def valid(depth, alpha):
        return np.isfinite(depth) & (depth > 0.05) & (alpha >= 0.5)

    a, b = valid(*base), valid(*trial)
    result = {}
    for lo, hi in ((0.5, 2), (2, 4), (4, 8), (8, 15), (2, 8)):
        for name, kind in (("ground", ground), ("other", ~ground), ("all", True)):
            if (name == "all") != (lo == 2 and hi == 8):
                continue
            region = kind & (z >= lo) & (z < hi)
            common = region & a & b
            row = dict(
                rays=int(region.sum()),
                paired=int(common.sum()),
                lost=int((region & a & ~b).sum()),
                gained=int((region & ~a & b).sum()),
            )
            if common.any():
                for label, depth in (("base", base[0]), ("trial", trial[0])):
                    err = depth[common] - z[common]
                    row[label] = dict(
                        mae_m=float(abs(err).mean()),
                        bias_m=float(err.mean()),
                        p90_m=float(np.percentile(abs(err), 90)),
                    )
            result[f"{name}_{lo}_{hi}"] = row
    return result
