"""Sparse camera-Z prefix tests. Only mobile measurements enter training."""

import torch
import torch.nn.functional as F

CUTS_M = (1.0, 2.0, 4.0, 8.0)


def supported_rays(pixels, target, height, width, cut, max_depth):
    """Reject depth edges, isolated samples and rays without a measured endpoint."""
    u, v = pixels.T
    valid = torch.isfinite(target) & (target > 0)
    # Input points are already z-buffered (unique pixels). Keep near blockers
    # even when they fall outside the supervised target interval.
    hits = target.new_zeros((1, 1, height, width))
    hits[0, 0, v, u] = valid.float()
    nearby = F.avg_pool2d(hits, 5, 1, 2, divisor_override=1)[0, 0, v, u]
    neg = torch.full_like(hits, -torch.inf)
    neg[0, 0, v, u] = torch.where(valid, -target, -torch.inf)
    nearest = -F.max_pool2d(neg, 5, 1, 2)[0, 0, v, u]
    return valid & (target <= max_depth) & (nearby >= 2) & (nearest > cut + 0.20 + 0.05 * cut)


def prefix_loss(alpha, pixels, mask):
    """Mean premature opacity. Never normalize by final opacity or expected depth."""
    u, v = pixels.T
    return alpha[0, v[mask], u[mask], 0].mean()


def audit_prefixes(output, rgb, pixels, depth, clipped):
    """Probe the raw render on matched, sparse TLS rays. No changes to the video."""
    import imageio.v2 as imageio
    import numpy as np

    from wf.core.storage import write_json

    output.mkdir(parents=True, exist_ok=True)
    height, width = rgb.shape[:2]
    imageio.imwrite(output / "raw.png", rgb)
    preview = rgb.copy()
    selected = np.zeros((height, width), dtype=np.uint8)
    stats = {}
    for cut in CUTS_M:
        mask = supported_rays(
            torch.as_tensor(pixels).long(), torch.as_tensor(depth).float(), height, width, cut, 40.0
        ).numpy()
        key = f"{int(cut)}m"
        stats[key] = {"rays": int(mask.sum())}
        if not mask.any():
            continue
        u, v = pixels[mask].T
        early, late = clipped(cut)
        values = early[v, u]
        stats[key].update(
            mean=float(values.mean()),
            p90=float(np.percentile(values, 90)),
            over_10pct=float((values > 0.1).mean()),
        )
        # Use the longest supported prefix at each sampled pixel. Unmeasured
        # pixels retain the original RGB. A far TLS return may miss a real occluder.
        selected[v, u] = int(cut)
        preview[v, u] = late[v, u]
        heat = np.zeros_like(selected)
        heat[v, u] = np.rint(values.clip(0, 1) * 255).astype(np.uint8)
        imageio.imwrite(output / f"alpha_before_{key}.png", heat)
    imageio.imwrite(output / "cut_m.png", selected)
    imageio.imwrite(output / "clipped_preview.png", preview)
    write_json(output / "prefix_alpha.json", stats)
    return stats


def surface_window(pixels, target, height, width, max_depth, sample):
    """Pick one populated 25 cm bin without consuming the training RNG."""
    u, v = pixels.T
    valid = torch.isfinite(target) & (target > 0)
    grid = target.new_full((1, 1, height, width), -torch.inf)

    def nearby_max(z):
        grid[0, 0, v, u] = torch.where(valid, z, -torch.inf)
        return F.max_pool2d(grid, 5, 1, 2)[0, 0, v, u]

    spread = nearby_max(target) + nearby_max(-target)
    hits = torch.zeros_like(grid)
    hits[0, 0, v, u] = valid.to(target.dtype)
    count = F.avg_pool2d(hits, 5, 1, 2, divisor_override=1)[0, 0, v, u]
    good = valid & (target >= 0.5) & (target <= max_depth) & (count >= 2)
    good &= spread <= (0.06 + 0.02 * target).clamp_max(0.12)
    bins = (target * 4).round()
    eligible = bins[good]
    if not len(eligible):
        return None
    counts = torch.bincount(eligible.long())
    eligible = eligible[counts[eligible.long()] >= 4]
    if not len(eligible):
        return None
    center = float(eligible[sample % len(eligible)]) / 4
    return center - 0.25, center + 0.25, good & (bins == center * 4)


def surface_loss(before, after, minimum):
    """Both cumulative alphas must retain gradients, including the nearer occluder."""
    return (minimum - (after - before)).relu().mean()
