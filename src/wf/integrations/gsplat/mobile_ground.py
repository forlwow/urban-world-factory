"""0007. Local, Z-up mobile LiDAR planes. No evaluation cloud or terrain inputs."""

import numpy as np
from scipy.spatial import cKDTree

CELL = 0.10


def ground_seeds(xyz, rgb, cameras, height=1.8):
    """Fit planes only around occupied cells near the training trajectory."""
    if not np.isfinite(height) or height <= 0 or not np.isfinite(xyz).all():
        raise ValueError("Invalid capture height or seed coordinates")
    dist, nearest = cKDTree(cameras[:, :2]).query(xyz[:, :2])
    near = (dist < 12) & (np.abs(xyz[:, 2] - cameras[nearest, 2] + height) < 0.45)
    ids = np.flatnonzero(near)
    if len(ids) < 10:
        raise ValueError("Insufficient mobile ground candidates")
    points = xyz[ids].astype(np.float64)
    cells, inverse = np.unique(
        np.floor(points[:, :2] / CELL).astype(np.int64), axis=0, return_inverse=True
    )
    inverse = inverse.ravel()
    xy = (cells + 0.5) * CELL
    tree = cKDTree(points[:, :2])
    planes = np.zeros((len(xy), 6))
    for start in range(0, len(xy), 4096):
        centers = xy[start : start + 4096]
        d, ix = tree.query(centers, k=min(24, len(points)))
        patch = points[ix]
        # Suppress isolated returns, but reject competing layers at curb edges.
        z0 = np.median(patch[:, :, 2], axis=1, keepdims=True)
        support = (np.abs(patch[:, :, 2] - z0) < 0.075)[:, :, None]
        count = support.sum(1).clip(1)
        mean = (patch * support).sum(1) / count
        centered = (patch - mean[:, None]) * support
        eigen, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered / count[:, :, None])
        normal = axes[:, :, 0]
        normal *= np.where(normal[:, 2:] < 0, -1.0, 1.0)
        ok = (
            (d[:, -1] < 0.50)
            & (count[:, 0] >= 0.8 * patch.shape[1])
            & (eigen[:, 1] > 0.035**2)
            & (eigen[:, 0] < 0.018**2)
            & (normal[:, 2] > 0.94)
            & (np.linalg.norm(mean[:, :2] - centers, axis=1) < 0.45 * d[:, -1])
        )
        z = mean[:, 2] - ((centers - mean[:, :2]) * normal[:, :2]).sum(1) / normal[:, 2].clip(0.1)
        planes[start + np.flatnonzero(ok)] = np.column_stack((centers, z, normal))[ok]
    # Veto both sides of abrupt jumps, even when one layer dominates the patch.
    pairs = cKDTree(xy).query_pairs(1.45 * CELL, output_type="ndarray")
    a, b = pairs.T
    counts = np.bincount(inverse)
    order = np.lexsort((points[:, 2], inverse))
    heights = points[order[counts.cumsum() - 1 - counts // 2], 2]
    jumps = (counts[a] >= 3) & (counts[b] >= 3) & (np.abs(heights[a] - heights[b]) > 0.085)
    planes[pairs[jumps].ravel()] = 0
    local = planes[inverse]
    error = np.abs(((points - local[:, :3]) * local[:, 3:]).sum(1))
    selected = (local[:, 5] > 0) & (error < 0.035)
    # One observed colour per supported cell. Preserve outliers and all non-ground seeds.
    candidates = np.flatnonzero(selected)
    if not len(candidates):
        raise ValueError("No reliable mobile ground cells")
    rank = candidates[
        np.argsort(np.linalg.norm(points[candidates] - local[candidates, :3], axis=1))
    ]
    used, first = np.unique(inverse[rank], return_index=True)
    keep = np.ones(len(xyz), dtype=bool)
    keep[ids[selected]] = False
    ground = planes[used].astype(np.float32)
    n = ground[:, 3:]
    # wxyz rotation carrying the local short axis +Z to the measured normal.
    q = np.column_stack((1 + n[:, 2], -n[:, 1], n[:, 0], np.zeros(len(n))))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return (
        np.vstack((ground[:, :3], xyz[keep])),
        np.vstack((rgb[ids[rank[first]]], rgb[keep])),
        q.astype(np.float32),
        cells[used],
        ground,
    )


class GroundPrior:
    """Reassociate by XY and signed distance after MCMC relocation and growth."""

    def __init__(self, cells, planes, device):
        import torch

        self.lo = torch.as_tensor(cells.min(0), device=device)
        size = cells.max(0) - cells.min(0) + 1
        if int(size[0]) * int(size[1]) > 4_000_000:
            raise ValueError("Ground grid too large for the local Keble04 experiment")
        table = np.zeros(tuple(size), np.int32)
        table[tuple((cells - cells.min(0)).T)] = np.arange(1, len(cells) + 1)
        self.table = torch.as_tensor(table, device=device)
        self.planes = torch.as_tensor(planes, device=device)

    def loss(self, splats, step):
        import torch
        import torch.nn.functional as F

        # Rotating strided subset bounds memory and does not consume MCMC RNG.
        means = splats["means"]
        start = step % 16
        subset = means.detach()[start::16]
        cell = torch.floor(subset[:, :2] / CELL).long() - self.lo
        x, y = cell.unbind(1)
        w, h = self.table.shape
        idx = self.table[x.clamp(0, w - 1), y.clamp(0, h - 1)].long()
        valid = (x >= 0) & (y >= 0) & (x < w) & (y < h) & (idx > 0)
        rows = torch.where(valid)[0]
        plane = self.planes[idx[rows] - 1]
        ids = rows * 16 + start
        n = plane[:, 3:]
        offset = ((means[ids] - plane[:, :3]) * n).sum(1)
        mask = offset.detach().abs() < 0.06
        ids, n, offset = ids[mask], n[mask], offset[mask]
        # Transform n to the ellipsoid frame using the conjugate quaternion.
        q = F.normalize(splats["quats"][ids], dim=1)
        v = -q[:, 1:]
        t = 2 * torch.cross(v, n, dim=1)
        local = n + q[:, :1] * t + torch.cross(v, t, dim=1)
        sigma = torch.linalg.vector_norm(local * splats["scales"][ids].exp(), dim=1)
        # Axis permutation invariant, including newly relocated ellipsoids.
        tilt = 1 - local.square().amax(1).clamp(max=1)
        penalty = F.relu(offset.abs() - 0.01) / 0.03 + F.relu(sigma - 0.015) / 0.015 + tilt
        return penalty.sum() / max(len(ids), 1), len(ids)
