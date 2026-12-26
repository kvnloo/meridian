"""Distances of rows and the products of a chart are read from the features where they lie: the numbers of the plain formula, whatever the layout, the width and the parts."""
import pytest
import torch

from meridian import _apart

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", ["rows", "columns", "columns in parts"])
@pytest.mark.parametrize("D", [1, 50, 64, 200])
def test_distances_and_products_are_those_of_the_plain_formula(D, layout, device, monkeypatch):
    """Rows from N on are queries themselves, a copy is at the distance 0, and rows far from the origin lose nothing."""
    g = torch.Generator().manual_seed(0)
    N, M, k = 90, 37, 15
    if layout == "columns in parts":
        monkeypatch.setattr(_apart, "_CACHE", 64 * N)                                     # 64 columns at a time
    far = 1000.0 if D == 50 else 0.0
    X, x = torch.randn(N, D, generator=g) + far, torch.randn(M, D, generator=g) + far
    x[3], x[5] = X[7], x[6]
    ids = torch.randint(0, N + M, (M, k), generator=g)
    ids[3, 0], ids[5, 0] = 7, N + 6
    weight = torch.rand(M, k, generator=g) * (torch.rand(M, k, generator=g) > 0.2)
    weight /= weight.sum(1, keepdim=True)
    reach = x.abs().amax(1) + X.abs().max()
    gap = torch.cat([X, x]).double()[ids] - x.double()[:, None]                           # relative to the query
    there = X.to(device) if layout == "rows" else X.T.contiguous().to(device).T
    args = x.to(device), there, ids.to(device)
    d = _apart.distances(*args)
    assert torch.equal(d.cpu(), gap.norm(dim=2).float()) and float(d[3, 0]) == float(d[5, 0]) == 0.0
    gap = torch.cat([gap, torch.zeros(M, 1, D)], 1) / reach.double()[:, None, None]
    gap = gap - weight.double()[:, None] @ gap[:, :k]
    gap[:, :k] *= weight.double().sqrt()[:, :, None]
    exact = gap[:, :k] @ gap.transpose(1, 2)
    got = _apart.products(*args, weight.to(device), reach.to(device))
    assert float((got.cpu() - exact).abs().amax((1, 2)).div(exact.abs().amax((1, 2))).max()) < 1e-5
    rest = _apart.products(*args[:2], args[2][20:], weight[20:].to(device), reach[20:].to(device), 20)
    assert torch.equal(rest, got[20:]) and torch.equal(got, _apart.products(*args, weight.to(device), reach.to(device)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", [1e-30, 1e25])
def test_distances_of_any_size_are_finite_and_not_zero(size, device):
    """Their squares are outside the range of single precision."""
    X = size * torch.randn(20, 8, generator=torch.Generator().manual_seed(1))
    ids = torch.arange(1, 6)[None]
    d = _apart.distances(X[:1].to(device), X.to(device), ids.to(device)).cpu()
    assert torch.allclose(d.double(), (X[:1].double() - X[1:6].double()).norm(dim=1)[None], rtol=1e-6, atol=0.0) and float(d.min()) > 0.0
