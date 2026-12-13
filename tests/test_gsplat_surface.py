from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from wf.integrations.gsplat.audit_depth import Errors, compare
from wf.integrations.gsplat.surface_audit import depth_groups, sample_intervals


def test_window_and_gradient():
    torch = pytest.importorskip("torch")
    from wf.integrations.gsplat.free_space import surface_loss, surface_window

    x = torch.tensor([0, 1, 2, 3, 7, 11, 12, 16, 17, 21, 22])
    xy = torch.stack((x, torch.zeros_like(x)), dim=1)
    z = torch.tensor([3.0, 3.02, 3.01, 3.0, 3.0, 3.0, 1.0, 3.0, float("nan"), 16.0, 16.0])
    lo, hi, mask = surface_window(xy, z, 2, 23, 15, 0)
    assert (lo, hi) == (2.75, 3.25)
    assert mask.nonzero().flatten().tolist() == [0, 1, 2, 3]
    assert surface_window(xy[4:], z[4:], 2, 23, 15, 0) is None
    front = torch.tensor([0.3, 0.1], requires_grad=True)
    surface = torch.tensor([0.3, 0.9], requires_grad=True)
    after = front + (1 - front) * surface
    loss = surface_loss(front, after, 0.5)
    loss.backward()
    assert front.grad[0] > 0 and surface.grad[0] < 0
    assert front.grad[1] == surface.grad[1] == 0


def test_disparity_schedule():
    for module in ("torch", "cv2", "gsplat", "pytorch_msssim", "scipy"):
        pytest.importorskip(module)
    from wf.integrations.gsplat.train import cosine_depth_weight

    assert cosine_depth_weight(0.02, 22500, 500, 22500) == 0
    values = [
        cosine_depth_weight(0.02, i, 500, 30000, 0.005) for i in (499, 500, 22500, 29999, 30000)
    ]
    assert values[0] == values[-1] == 0
    assert values[1] == 0.02 and values[1] > values[2] > values[3] >= 0.005


def test_crossing_and_coverage():
    z = np.array([2.0, 2.0, 2.0, 14.99])
    a = np.array([1.0, 0.2, 1.0, 1.0])
    extra = sample_intervals(
        z, lambda cut: np.where(cut >= np.array([2.06, 2.0, 20.0, 15.0]), a, 0.0)
    )
    before, after, d50 = extra
    assert before.tolist() == [0] * 4
    np.testing.assert_allclose(after, a * [1, 1, 0, 1])
    assert d50[0] == 2.125 and np.isnan(d50[1:3]).all() and d50[3] == 15
    rows = depth_groups(z, np.ones(4, bool), (z + 1, a), (z, np.ones(4)), extra)
    r = rows["ground_2_4"]
    assert r["d50_not_reached"] == r["d50_beyond_15_25m"] == 1
    assert r["raw"]["bias_m"] == 1 and r["textured"]["mae_m"] == 0


def test_baseline_does_not_change_ab_pairs():
    z = np.array([2.0, 3.0, 4.0])
    tls = SimpleNamespace(depth_m=z, height_above_ground_m=z * 0)
    samples = {
        "a": (z, np.ones(3)),
        "b": (z, np.array([1, 1, 0])),
        "baseline_b": (z, np.array([1, 0, 1])),
    }
    totals = {k: defaultdict(Errors) for k in samples}
    compare(tls, samples, totals)
    assert totals["a"]["paired_2_8"].report()["rays"] == 2
    for t in totals.values():
        assert t["three_way_ground_2_8"].report()["rays"] == 1
