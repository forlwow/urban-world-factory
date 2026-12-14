import numpy as np
import pytest

pytest.importorskip("scipy")
from wf.integrations.gsplat.mobile_ground import GroundPrior, ground_seeds


def plane(step=False):
    x, y = np.mgrid[-1:1:0.04, -1:1:0.04].reshape(2, -1)
    z = 0.12 * x + (0.16 * (x > 0) if step else 0)
    xyz = np.vstack((np.column_stack((x, y, z)), [0, 0, 1.3]))
    return ground_seeds(xyz, np.zeros_like(xyz), np.array([[0, 0, 1.8]]))


def test_slope_and_non_ground():
    xyz, _, q, cells, p = plane()
    assert len(p) > 200 and len(np.unique(cells, axis=0)) == len(p)
    np.testing.assert_allclose(xyz[-1], [0, 0, 1.3])
    np.testing.assert_allclose(p[:, 2], p[:, 0] * 0.12, atol=1e-6)
    w, x, y, z = q.T
    np.testing.assert_allclose(
        np.column_stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))),
        p[:, 3:],
        atol=1e-6,
    )


def test_step_not_bridged():
    p = plane(True)[-1]
    assert len(p) > 100
    assert not (abs(p[:, 0]) < 0.09).any()


def test_sparse_and_line_fail():
    for count in (4, 100):
        pts = np.zeros((count, 3))
        pts[:, 0] = np.linspace(-1, 1, count)
        with pytest.raises(ValueError, match="ground"):
            ground_seeds(pts, pts, np.array([[0, 0, 1.8]]))


def test_dynamic_matching_and_gradients():
    torch = pytest.importorskip("torch")
    prior = GroundPrior(np.array([[0, 0]]), np.array([[0.05, 0.05, 0, 0, 0, 1]], np.float32), "cpu")
    s = {
        "means": torch.tensor([[0.05, 0.05, 0.04]]),
        "quats": torch.tensor([[1.0, 0.1, 0, 0]]),
        "scales": torch.tensor([[0.08, 0.08, 0.03]]).log(),
    }
    for value in s.values():
        value.requires_grad_()
    loss, n = prior.loss(s, 0)
    assert n == 1 and loss > 0
    loss.backward()
    assert s["means"].grad[0, 2] > 0 and s["scales"].grad[0, 2] > 0 and s["quats"].grad[0, 1] > 0
    with torch.no_grad():
        for key in s:
            s[key] = s[key].detach().repeat(17, 1)
        s["means"][0, 2] = 0.2
        s["means"][16, 0] = -0.05
    assert prior.loss(s, 0) == (0, 0)
    assert prior.loss(s, 1)[1] == 1


def test_mixed_height_noise():
    rng = np.random.default_rng(7)
    xyz = rng.uniform(-2, 2, (2400, 3))
    xyz[:2000, 2] = rng.normal(0, 0.007, 2000)
    xyz[2000:, 2] = 0.3
    out, _, _, cells, planes = ground_seeds(xyz, np.zeros_like(xyz), np.array([[0, 0, 1.8]]))
    assert len(cells) > 300
    assert np.abs(planes[:, 2]).max() < 0.025
    assert (out[:, 2] == 0.3).sum() == 400
