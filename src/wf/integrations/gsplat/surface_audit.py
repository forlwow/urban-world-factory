"""0006 replay diagnostics. TLS is only used after reconstruction."""

import numpy as np

AUDIT_FRAMES = (36, 124, 130, 136, 150, 175, 191, 200, 207, 236, 320, 352)


def sample_intervals(z, prefix):
    """Streaming prefix scan. D50 is the upper cut of the first crossing interval."""
    center = np.rint(z * 4).astype(int) * 2
    before, after, d50 = (np.full(z.shape, np.nan, np.float32) for _ in range(3))
    for tick in range(1, 123):
        a = prefix(tick / 8)
        before[center - 2 == tick] = a[center - 2 == tick]
        after[center + 2 == tick] = a[center + 2 == tick]
        d50[np.isnan(d50) & (a >= 0.5)] = tick / 8
    return before, after, d50


def depth_groups(z, ground, raw, textured, extra=None):
    rows = {}
    for lo, hi in ((0.5, 2), (2, 4), (4, 8), (8, 15)):
        for name, kind in (("ground", ground), ("other", ~ground)):
            mask = kind & (z >= lo) & (z < hi)
            if not mask.any():
                continue
            row = {"rays": int(mask.sum())}
            rows[f"{name}_{lo}_{hi}"] = row
            for label, (depth, alpha) in (("raw", raw), ("textured", textured)):
                valid = mask & (alpha >= 0.5) & np.isfinite(depth) & (depth > 0.05)
                e = depth[valid] - z[valid]
                row[label] = {"covered": len(e)}
                if len(e):
                    row[label].update(
                        bias_m=float(e.mean()),
                        mae_m=float(abs(e).mean()),
                        p90_m=float(np.percentile(abs(e), 90)),
                    )
            if extra is not None:
                before, after, d50 = extra
                hit = mask & np.isfinite(d50)
                row.update(
                    alpha_before=float(before[mask].mean()),
                    alpha_after=float(after[mask].mean()),
                    delta=float((after - before)[mask].mean()),
                    transmission=float(1 - after[mask].mean()),
                    d50_upper_mean_m=float(d50[hit].mean()) if hit.any() else None,
                    d50_beyond_15_25m=int((mask & ~hit & (raw[1] >= 0.5)).sum()),
                    d50_not_reached=int((mask & (raw[1] < 0.5)).sum()),
                )
    return rows
