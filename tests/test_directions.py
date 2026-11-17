import torch

from hairesis.directions.mean_diff import interpolate, refusal_directions


def test_unit_norm_and_projection():
    torch.manual_seed(0)
    good = torch.randn(5, 32, dtype=torch.float64)
    bad = good + torch.randn(5, 32, dtype=torch.float64)
    d = refusal_directions(bad, good, projected=True)
    assert torch.allclose(d.norm(dim=-1), torch.ones(5), atol=1e-5)
    g = torch.nn.functional.normalize(good.float(), dim=-1)
    assert (d * g).sum(-1).abs().max() < 1e-5  # orthogonal to the harmless mean


def test_unprojected_is_normalized_difference():
    good = torch.zeros(2, 4, dtype=torch.float64)
    bad = torch.tensor([[2.0, 0, 0, 0], [0, 3.0, 0, 0]], dtype=torch.float64)
    d = refusal_directions(bad, good, projected=False)
    assert torch.allclose(d, torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0]]))


def test_interpolate_endpoints_and_midpoint():
    d = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert torch.allclose(interpolate(d, 0.0), d[0])
    assert torch.allclose(interpolate(d, 1.0), d[1])
    mid = interpolate(d, 0.5)
    assert torch.allclose(mid, torch.tensor([2**-0.5, 2**-0.5]), atol=1e-6)
