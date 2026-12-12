"""Sparse camera-Z prefix tests. Only mobile measurements enter training."""

import torch
import torch.nn.functional as F

CUTS_M = (1.0, 2.0, 4.0, 8.0)
AUDIT_FRAMES = (36, 124, 130, 136, 150, 175, 191, 200, 207, 236, 320, 352)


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
