import numpy as np
import pytest


def test_prefix_gradient_excludes_edges_and_invalid_rays():
    torch = pytest.importorskip("torch")
    from wf.integrations.gsplat.free_space import prefix_loss, supported_rays

    xy = torch.tensor([[0, 0], [1, 0], [5, 0], [6, 0], [10, 0], [14, 0], [15, 0], [16, 0]])
    z = torch.tensor([3.0, 4.0, 9.0, 2.25, 5.0, float("nan"), 16.0, 0.0])
    mask = supported_rays(xy, z, 2, 17, 2.0, 15.0)
    assert mask.tolist() == [True, True, False, False, False, False, False, False]
    alpha = torch.full((1, 2, 17, 1), 0.3, requires_grad=True)
    loss = prefix_loss(alpha, xy, mask)
    loss.backward()
    assert loss.item() == pytest.approx(0.3)
    assert alpha.grad.flatten().tolist() == [0.5, 0.5] + [0.0] * 32


def test_tls_probe_does_not_edit_raw_or_unmeasured_pixels(tmp_path):
    pytest.importorskip("torch")
    imageio = pytest.importorskip("imageio.v2")
    from wf.integrations.gsplat.free_space import audit_prefixes

    rgb = np.full((5, 8, 3), 40, dtype=np.uint8)

    def render(cut):
        return np.full((5, 8), cut / 10), np.full_like(rgb, int(cut))

    stats = audit_prefixes(
        tmp_path,
        rgb,
        np.array([[0, 0], [1, 0], [6, 3], [7, 3]]),
        np.array([3.0, 3.0, 10.0, 10.0]),
        render,
    )
    assert stats["4m"]["rays"] == 2
    assert stats["1m"]["mean"] == pytest.approx(0.1)
    assert np.all(rgb == 40)
    preview = imageio.imread(tmp_path / "clipped_preview.png")
    assert preview[0, :, 0].tolist() == [2, 2, 40, 40, 40, 40, 40, 40]
    assert preview[3, 6, 0] == 8


def test_paired_recipe_only_changes_free_space(monkeypatch, tmp_path):
    import wf.integrations.gsplat.run as run

    def inspect(self, recipe, **kwargs):
        a, b = (dict(step.params) for step in recipe.steps if step.id.startswith("train_"))
        assert b.pop("free_space_weight") == 0.04
        assert a == b and a["depth_weight"] == 0.02
        raise StopIteration

    monkeypatch.setenv("WM_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(run.DAGRunner, "run", inspect)
    monkeypatch.setattr(run, "_file_signature", lambda path: {})
    monkeypatch.setattr("sys.argv", ["gsplat.run", "--run-id", "pair", "--free-space-ab"])
    from types import SimpleNamespace

    monkeypatch.setattr(run, "_from_run", lambda *args: SimpleNamespace(path=tmp_path))
    with pytest.raises(StopIteration):
        run.main()
