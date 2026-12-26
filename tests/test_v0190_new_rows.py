"""New rows on a finished map: every fitted row is their reference. They go where they keep the most neighbours, and a local chart gives each a place of its own."""
import math

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree
from scipy.special import erfc

from meridian import MERIDIAN
from meridian._map_tree import MapTree
from meridian._place import FinishedMap

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _curves(n, d=20, k=8, seed=0):
    """Rows along k smooth curves in d dimensions, with noise: near rows differ, and a map can keep them near each other."""
    r = np.random.default_rng(seed)
    y, t = r.integers(0, k, n), r.random(n)
    c, a, b = (np.random.default_rng(9).standard_normal((k, d)) * f for f in (6.0, 5.0, 5.0))
    return (c[y] + a[y] * np.cos(3 * t)[:, None] + b[y] * np.sin(3 * t)[:, None] + 0.35 * r.standard_normal((n, d))).astype(np.float32), y


def _recall(X, Y, Xq, Yq, k=15, own=False):
    """Share of the k nearest rows of X that are also among the k nearest on the map; own: the queries are rows of X."""
    a, b = (cKDTree(p).query(q, k=k + own)[1][:, own:] for p, q in ((X, Xq), (Y, Yq)))
    return float((a[:, :, None] == b[:, None]).any(2).mean())


def _evenness(Y, Yq, depth=8):
    """Variance over mean of the number of new rows in cells that hold equally many fitted rows: 1 if they spread alike."""
    cell, c = np.zeros(len(Y), np.int64), np.zeros(len(Yq), np.int64)
    for level in range(depth):
        ax = level % 2
        cut = np.array([np.median(Y[cell == j, ax]) for j in range(1 << level)])
        cell, c = 2 * cell + (Y[:, ax] > cut[cell]), 2 * c + (Yq[:, ax] > cut[c])
    n = np.bincount(c, minlength=1 << depth)
    return float(n.var() / n.mean())


@pytest.mark.parametrize("device", DEVICES)
def test_new_rows_keep_their_neighbours_as_well_as_fitted_rows_do(device):
    X, _ = _curves(6000)
    m = MERIDIAN(device=device, seed=0).fit(X[:4500])
    Y, Yq = m.embedding_, m.transform(X[4500:])
    assert _recall(X[:4500], Y, X[4500:], Yq) > 0.93 * _recall(X[:4500], Y, X[:1500], Y[:1500], own=True)


@pytest.mark.parametrize("device", DEVICES)
def test_new_rows_of_a_structureless_cloud_spread_like_the_fitted_ones(device):
    """A hub, which is among the nearest rows of very many others, must not collect new rows (evenness 25 in version 0.18), nor may two of them share a place."""
    X = np.random.default_rng(0).standard_normal((18_000, 50)).astype(np.float32)
    m = MERIDIAN(device=device, seed=0, n_epochs=200).fit(X[:10_000])
    new = X[10_000:]
    Y, Yq = m.embedding_, m.transform(new)
    assert _evenness(Y, Yq) < 5.0 and Yq.std(0).mean() > 0.85 * Y.std(0).mean()
    m.partial_fit(new)
    for places in (Yq, m.embedding_[10_000:]):
        assert len(np.unique(places, axis=0)) == len(new)


def _setting(kind, n=4000, m=300, k=15):
    """Fitted rows with a map, and new rows with their neighbours; the first 20 new rows are copies of fitted ones, the next 20 nearly so, ten lie far outside."""
    r = np.random.default_rng(0)
    X, x = (_curves(n)[0], _curves(m, seed=1)[0]) if kind == "curves" else (r.standard_normal((n, 30)).astype(np.float32), r.standard_normal((m, 30)).astype(np.float32))
    Y = X @ np.linalg.svd(X[:1000], full_matrices=False)[2][:2].T
    Y = (Y + 0.05 * r.standard_normal(Y.shape)).astype(np.float32)
    x[:20] = X[:20]
    x[20:40] = X[20:40] + 1e-4 * x[20:40]
    x[40:50] *= 1e4
    d, idx = torch.cdist(torch.as_tensor(x).double(), torch.as_tensor(X).double()).topk(k, largest=False)
    dr, ir = torch.cdist(torch.as_tensor(X).double(), torch.as_tensor(X).double()).fill_diagonal_(float("inf")).topk(k, largest=False)
    return X, Y, x, idx, d.float(), dr.mean(1).float(), torch.bincount(ir.reshape(-1), minlength=n).float(), k


def _by_definition(X, Y, x, idx, d, s, listed, k, r2, steps, own=None):
    """The places in double precision, row by row, and the slopes of the charts. own: the new rows are the rows from `own` on themselves."""
    X, Y, x, idx, d, s, listed, r2 = (np.asarray(v, dtype=np.int64 if v.dtype in (torch.int64, np.int64) else float) for v in (X, Y, x, idx, d, s, listed, r2))
    places, slopes = [], []
    for q in range(len(x)):
        j, e = idx[q], d[q]
        P = Y[j]
        first = np.flatnonzero(e <= e.min() * (1 + 1e-6))
        first = first[P[first, 0].argmin()]
        origin, share = P[first], math.exp(-k * (e.min() / s[j[first]]) ** 2)
        w = (k / (k + listed[j])) ** 0.85 * ((e.min() / np.maximum(e, 1e-300)) ** 2 if e.min() > 0 else e == 0)
        apart = ((P[:, None] - P[None]) ** 2).sum(2)
        r = np.minimum(r2[j], [np.sort(np.delete(apart[a], a))[(k - 2) // 2] for a in range(k)])
        kept = lambda y: (w * erfc(0.5 * math.sqrt(k) * np.log(np.maximum(((y - P) ** 2).sum(1) / r, 1e-30)))).sum()
        value = np.array([kept(p) for p in P])
        best = np.flatnonzero(value >= (1 - 1e-5) * value.max())
        y = P[best[P[best, 0].argmin()]]
        now, t = kept(y), 1.0
        for _ in range(steps):
            u = np.maximum(((y - P) ** 2).sum(1) / r, 1e-30)
            edge = w * np.exp(-k / 4 * np.log(u) ** 2)
            if edge.sum() <= 1e-7 * now:
                break
            g = edge / (u * r)
            z = y + t * (g[:, None] * (P - y)).sum(0) / g.sum()
            if kept(z) > now:
                y, now = z, kept(z)
            else:
                t /= 2
        near = np.argsort(((Y - y) ** 2).sum(1), kind="stable")[:min(2 * k, 32) + 1]
        near = near[near != own + q][:min(2 * k, 32)] if own is not None else near[:-1]
        square = ((Y[near] - y) ** 2).sum(1)
        m = len(near)
        h = np.maximum(1 - square / min(square[-1], *(m / (z + 1) * square[z] for z in ((m - 1) // 2, (m - 1) // 4))), 0)
        h = h / h.sum()
        A, V = np.sqrt(h)[:, None] * (X[near] - h @ X[near]), np.sqrt(h)[:, None] * (Y[near] - h @ Y[near])
        G, C = A @ A.T, V.T @ V
        ridge = np.trace(G) * (h**2).sum()
        S = np.linalg.solve(G + ridge * np.eye(m), V)
        off = y - h @ Y[near]
        rest = ridge * S.T @ V @ np.linalg.solve(C + 1e-4 * np.trace(C) * np.eye(2), off)                      # what the regression leaves unexplained of y itself
        told = 1 / (1 + e.min() ** 2 * (h**2).sum() / np.trace(G))
        fade = (1 - share) * told
        places.append(share * origin + (1 - share) * (y + told * (S.T @ (A @ (x[q] - h @ X[near])) + rest - off)))
        slopes.append(fade**2 * S.T @ G @ S)
    return np.array(places), np.array(slopes)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["curves", "cloud"])
def test_places_follow_their_definition(kind, device):
    X, Y, x, idx, d, s, listed, k = _setting(kind)
    on = [torch.as_tensor(v).to(device) for v in (X, Y, s, listed)]
    done = FinishedMap(*on, k)
    y, slope = done.place(torch.as_tensor(x).to(device), idx.to(device), d.to(device), 10, gram=True)
    y, slope, r2 = y.cpu().numpy(), slope.cpu().numpy(), done.radius2.cpu().numpy()
    places, slopes = _by_definition(X, Y, x, idx, d, s, listed, k, r2, 10)
    error = np.linalg.norm(y - places, axis=1) / np.ptp(Y, 0).max()
    assert np.median(error) < 1e-6 and (error < 1e-5).mean() > 0.97 and error.max() < 1e-3, (np.median(error), np.sort(error)[-9:])
    alike = error < 1e-4
    assert np.median(np.linalg.norm(slope - slopes, axis=(1, 2))[alike] / np.maximum(np.linalg.norm(slopes, axis=(1, 2)), 1e-9)[alike]) < 1e-4
    assert np.array_equal(y[:20], Y[:20]) and np.abs(y[20:40] - Y[20:40]).max() < 1e-4 * np.ptp(Y, 0).max() and np.isfinite(y).all()

    p = torch.randperm(k, generator=torch.Generator().manual_seed(0))                   # the order of the neighbours does not matter
    again = done.place(torch.as_tensor(x).to(device), idx[:, p].to(device), d[:, p].to(device), 10)[0].cpu().numpy()
    assert (np.linalg.norm(again - y, axis=1) < 1e-4 * np.ptp(Y, 0).max()).mean() > 0.97
    turned = [on[0][:, ::1].t().contiguous().t(), *on[1:]]                              # features stored column by column
    assert np.allclose(FinishedMap(*turned, k).place(torch.as_tensor(x).to(device), idx.to(device), d.to(device), 10)[0].cpu().numpy(), y, atol=1e-5 * np.ptp(Y, 0).max())


@pytest.mark.parametrize("device", DEVICES)
def test_a_copy_of_two_rows_takes_the_place_of_one_of_them(device):
    g = torch.Generator().manual_seed(0)
    X, Y = torch.randn(400, 6, generator=g), torch.randn(400, 2, generator=g)
    X[200:] = X[:200]                                                                   # every row twice, in two places
    x = X[:100].clone()
    d, idx = torch.cdist(x.double(), X.double()).topk(15, largest=False)
    y = FinishedMap(X.to(device), Y.to(device), torch.full((400,), 2.0, device=device), torch.full((400,), 15.0, device=device), 15).place(x.to(device), idx.to(device), d.float().to(device), 10)[0].cpu()
    assert float(torch.minimum((y - Y[:100]).norm(dim=1), (y - Y[200:300]).norm(dim=1)).max()) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_new_rows_on_a_line_keep_their_order(device):
    x = torch.arange(100, dtype=torch.float32, device=device)
    q = torch.linspace(8.0, 91.0, 900, device=device)
    d, i = (q[:, None] - x[None]).abs().topk(15, largest=False)
    y = FinishedMap(x[:, None], torch.stack([x, torch.zeros_like(x)], 1), torch.full_like(x, 4.0), torch.full_like(x, 15.0), 15).place(q[:, None], i, d, 10)[0]
    assert float((y[:, 0] - q).abs().max()) < 1.0 and float(y[:, 1].abs().max()) < 1e-6
    assert float((y[1:, 0] - y[:-1, 0] >= 0).float().mean()) > 0.95


@pytest.mark.parametrize("device", DEVICES)
def test_the_rows_of_a_batch_count_each_other(device):
    """The rows of a batch that joins a map are neighbours of each other, and none is a witness for its own place."""
    X, Y, x, *_, k = _setting("curves")
    x, n = x[50:], len(X)
    both = np.concatenate([X, x])
    d, idx = torch.cdist(torch.as_tensor(both).double(), torch.as_tensor(both).double()).fill_diagonal_(float("inf")).topk(k, largest=False)
    s, listed = d.mean(1).float(), torch.bincount(idx.reshape(-1), minlength=len(both)).float()
    assert int((idx[n:] >= n).sum()) > 100
    at = Y[idx[n:, 0].clamp(max=n - 1)] + 0.05 * np.random.default_rng(1).standard_normal((len(x), 2)).astype(np.float32)
    places = np.concatenate([Y, at])
    done = FinishedMap(*(torch.as_tensor(v).to(device) for v in (X, places, s, listed)), k)
    y = done.place(torch.as_tensor(x).to(device), idx[n:].to(device), d[n:].float().to(device), 10, batch=True)[0].cpu().numpy()
    exact = _by_definition(both, places, x, idx[n:], d[n:], s, listed, k, done.radius2.cpu().numpy(), 10, own=n)[0]
    error = np.linalg.norm(y - exact, axis=1) / np.ptp(Y, 0).max()
    assert np.median(error) < 1e-6 and (error < 1e-5).mean() > 0.97 and error.max() < 1e-3, np.sort(error)[-9:]


def test_the_slope_of_a_place():
    """What the diagnostics report as the derivative is that of the chart, from a place that does not depend on the features. It leaves out how the step fades with the
    distance to the nearest row."""
    X, Y, x, idx, d, s, listed, k = _setting("cloud")
    x, idx, d = torch.as_tensor(x[50:]).double(), idx[50:], d[50:]
    done = FinishedMap(torch.as_tensor(X), torch.as_tensor(Y), s, listed, k)
    y, slope = done.place(x.float(), idx, d, 0, gram=True)                                    # without steps the chart starts at the place of a neighbour
    J = torch.stack([(done.place((x + 0.05 * e).float(), idx, d, 0)[0] - done.place((x - 0.05 * e).float(), idx, d, 0)[0]).double() / 0.1 for e in torch.eye(30, dtype=torch.float64)], 2)
    error = (slope.double() - J @ J.transpose(1, 2)).flatten(1).norm(dim=1) / slope.flatten(1).norm(dim=1)
    assert float(error.median()) < 1e-2 and float((error < 3e-2).double().mean()) > 0.9, error.sort().values[-30:]       # of the others the best neighbour changes within the difference


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [2, 3])
def test_the_nearest_rows_of_the_map(dim, device):
    g = torch.Generator().manual_seed(dim)
    r = lambda n: torch.randn(n, dim, generator=g)
    maps = {"cloud": r(6000), "groups": torch.cat([s * r(1500) + 100 * r(1) for s in (1e-3, 1e-2, 0.1, 1.0)]), "strays": torch.cat([r(3000), 1e5 * r(2)]), "copies": r(50).repeat(40, 1), "line": torch.arange(3000.0)[:, None] * torch.eye(dim)[:1],
            "far from 0": r(3000) + 4000, "few": r(5), "one place": torch.zeros(60, dim)}
    for name, Y in maps.items():
        tree, k = MapTree(Y.to(device)), min(15, len(Y) - 1)
        Q = torch.cat([Y[:500] + 0.01 * r(min(500, len(Y))), 3 * Y[:200] - 1])
        for places, found in ((Q, tree.nearest(Q.to(device), k)), (None, tree.nearest(None, k))):
            D = torch.cdist((Y if places is None else Q).double(), Y.double(), compute_mode="donot_use_mm_for_euclid_dist")
            D = D.fill_diagonal_(float("inf")) if places is None else D
            ids, exact = found.cpu().long(), D.topk(k, largest=False).values
            assert torch.allclose(D.gather(1, ids), exact, rtol=1e-5, atol=1e-6 * (1 + float(Y.abs().max()))), name
            assert bool((ids.sort(1).values.diff(dim=1) > 0).all()), name
        some = [0, k // 2, k - 1]
        assert torch.equal(tree.nearest(None, k, some), found[:, some]), name


def test_the_radius_on_the_map_follows_its_density():
    g = torch.Generator().manual_seed(0)
    for dim in (2, 3):
        Y = torch.cat([torch.randn(8000, dim, generator=g), 0.05 * torch.randn(4000, dim, generator=g) + 6, 30 * torch.randn(500, dim, generator=g)])
        exact = cKDTree(Y.numpy()).query(Y.numpy(), k=16)[0][:, -1]
        ratio = MapTree(Y).radius2(15).sqrt().numpy() / exact
        assert 0.7 < np.median(ratio) < 1.4 and np.quantile(ratio, 0.02) > 0.25 and np.quantile(ratio, 0.98) < 3.0


@pytest.mark.parametrize("device", DEVICES)
def test_a_batch_joins_a_frozen_map(device):
    """Ordinary rows land where transform() puts them; rows of a kind that the map has never seen find room of their own."""
    X, y = _curves(7000, k=9)
    old, new = np.flatnonzero(y[:5500] < 8), np.r_[np.flatnonzero(y == 8)[:300], 5500 + np.flatnonzero(y[5500:] < 8)]
    m = MERIDIAN(device=device, seed=0, atlas_size=2000 if device == "cuda" else 20_000).fit(X[old])
    before, known = m.embedding_.copy(), y[new] < 8
    straight = m.transform(X[new])
    m.partial_fit(X[new])
    Y = m.embedding_
    assert np.array_equal(Y[:len(old)], before) and len(m._X_ref) == len(Y)
    joined = Y[len(old):]
    ref = _recall(X[old], before, X[new][known], straight[known])
    assert _recall(X[old], before, X[new][known], joined[known]) > 0.85 * ref
    kind = y[np.r_[old, new]]
    near = cKDTree(Y).query(joined[~known], k=16)[1][:, 1:]
    assert (kind[near] == 8).mean() > 0.8


@cuda
def test_a_fit_compiles_the_kernels_that_new_rows_need(monkeypatch):
    """In the background, while it runs: the first new rows do not wait for a compiler."""
    from meridian import _cuda, _opt_cuda
    pytest.importorskip("cuda.bindings")
    X = _curves(1200)[0]
    _cuda._AHEAD.clear(), _opt_cuda._KERNEL_CACHE.clear(), _cuda._compiled.cache_clear(), _cuda._module.cache_clear()
    model = MERIDIAN(device="cuda", seed=0).fit(X[:1000])
    for ahead in _cuda._AHEAD.values():
        ahead.result()
    monkeypatch.setattr(_cuda, "_compile", None)
    assert np.isfinite(model.transform(X[1000:])).all()


@cuda
def test_list_search_finds_the_nearest_rows():
    from meridian._graph_cuda import probe_knn
    X = torch.as_tensor(_curves(20_000)[0], device="cuda")
    q = torch.as_tensor(_curves(500, seed=5)[0], device="cuda")
    search = probe_knn(X, 60, seed=0)[4]
    i, d = search(q, 15)
    true = torch.cdist(q.double(), X.double()).topk(15, largest=False)
    assert float((i[:, :, None] == true.indices[:, None]).any(2).double().mean()) > 0.97
    assert torch.allclose(d.double(), (q[:, None].double() - X[i].double()).norm(dim=2), atol=1e-3)
    one = [search(q[j:j + 1], 15) for j in range(20)]                                       # few queries are searched in another way, with the same result
    assert torch.equal(torch.cat([a for a, _ in one]), i[:20]) and torch.equal(torch.cat([b for _, b in one]), d[:20])
    twin = X[:50] + 1e-5 * torch.randn_like(X[:50])                                     # closer to a row than products of coordinates can tell
    i2, d2 = search(twin, 15)
    assert torch.equal(i2[:, 0], torch.arange(50, device="cuda")) and bool((d2[:, 0] < 1e-3).all()) and bool((d2[:, 0] > 0).all())
    assert bool((search(X[:50].clone(), 15)[1][:, 0] == 0).all())
    far = q.clone()
    far[0] *= 1e20                                                                      # its squares overflow
    i, d = search(far, 15)
    assert bool(torch.isfinite(d).all()) and int(i.min()) >= 0 and int(i.max()) < 20_000


@cuda
def test_a_joint_update_draws_landmarks_from_the_full_reference():
    X, _ = _curves(5000)
    m = MERIDIAN(device="cuda", seed=0, atlas_size=1500).fit(X[:4500])
    assert len(m._X_ref) == 4500 and np.allclose(m._ref_ht_weights, 1.0)
    m.partial_fit(X[4500:], freeze_reference=False, atlas_size=1500)
    assert m._is_atlas and len(m._X_ref) == 1500 and abs(float(np.sum(m._ref_ht_weights)) - 5000) < 1
    assert np.isfinite(m.embedding_).all() and np.isfinite(m.transform(X[:50])).all()


@pytest.mark.parametrize("options", ({"atlas_size": 300}, {}))
def test_diagnostics_with_a_single_neighbour(options):
    X = np.random.default_rng(0).standard_normal((900, 6)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, n_neighbors=1, **options).fit(X)
    assert all(np.isfinite(v).all() for v in m.transform_with_diagnostics(X[:20] + 0.01).values())


@cuda
def test_a_reference_too_large_for_the_card_is_searched_on_the_cpu(monkeypatch):
    X, _ = _curves(5000)
    m = MERIDIAN(device="cuda", seed=0, atlas_size=1500).fit(X[:4500])
    on_gpu = m.transform(X[4500:])
    m._dev_cache = None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (1 << 20, 1 << 30))
    torch.cuda.empty_cache()
    with pytest.warns(RuntimeWarning, match="placing new rows on the CPU"):
        on_cpu = m.transform(X[4500:])
    assert m._dev_cache["dev"].type == "cpu"
    assert np.quantile(np.abs(on_cpu - on_gpu).max(1), 0.95) < 1e-2 * np.abs(on_gpu).max()
    m.partial_fit(X[4500:])
    assert len(m._X_ref) == 5000 and np.isfinite(m.embedding_).all()


def test_radii_of_an_empty_map_of_many_dimensions_and_of_a_huge_one():
    rng = np.random.default_rng(3)
    assert MapTree(torch.empty((0, 2))).radius2(15).shape == (0,)
    for Y in (1e13 * rng.standard_normal((200, 3)), 1e20 * rng.standard_normal((200, 2)), rng.standard_normal((120, 32))):
        r2 = MapTree(torch.as_tensor(Y.astype(np.float32))).radius2(15)
        assert torch.isfinite(r2).all() and (r2 > 0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_maps_of_many_dimensions_take_new_rows(device):
    X = np.random.default_rng(3).standard_normal((420, 40)).astype(np.float32)
    m = MERIDIAN(n_components=32, device=device, n_epochs=25, seed=0).fit(X[:400])
    assert np.array_equal(m.transform(X[:50]), m.embedding_[:50])
    for name, value in m.transform_with_diagnostics(X[400:], compute_ift=True).items():
        assert np.isfinite(value).all(), name


@pytest.mark.parametrize("device", DEVICES)
def test_rows_without_a_finite_distance_stay_on_the_map(device):
    g = torch.Generator().manual_seed(0)
    X, Y = torch.randn(50, 4, generator=g).to(device), torch.randn(50, 2, generator=g).to(device)
    done, idx = FinishedMap(X, Y, torch.ones(50, device=device), torch.full((50,), 3.0, device=device), 3), torch.tensor([[0, 1, 2]], device=device)
    for at, d in ((1e30, [float("inf")] * 3), (1e30, [1e30, 1e30, 1e30]), (0.0, [float("inf"), 1.0, float("inf")]), (0.0, [0.0, 0.0, 0.0])):
        for x in (torch.full((1, 4), at, device=device), None):
            y = done.place(x, idx, torch.tensor([d], device=device), 5, gram=x is not None)
            assert all(bool(torch.isfinite(v).all()) for v in y if v is not None) and float(y[0].abs().max()) < 100


def test_v0190_transform_with_diagnostics_honors_chunk_size(monkeypatch):
    """Hardening Fix 1: transform_with_diagnostics on every-row CUDA must honor caller chunk_size (not override to 100k+)."""
    from meridian import MERIDIAN

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for every-row transform_with_diagnostics chunk_size check")
    rng = np.random.default_rng(21)
    X_fit = rng.normal(0.0, 1.0, (2500, 16)).astype(np.float32)
    X_q = rng.normal(0.0, 1.0, (5000, 16)).astype(np.float32)
    m = MERIDIAN(device="cuda", atlas_size=1000, n_epochs=40, seed=0).fit(X_fit)
    assert getattr(m, "_every_row", False)

    seen_chunks = []
    orig_place = m._place_neighbors
    def _spy(*args, **kwargs):
        seen_chunks.append(int(kwargs.get("chunk_size", -1)))
        return orig_place(*args, **kwargs)
    monkeypatch.setattr(m, "_place_neighbors", _spy)

    d_1024 = m.transform_with_diagnostics(X_q, chunk_size=1024, compute_ift=True)
    assert seen_chunks and all(c == 1024 for c in seen_chunks), f"chunk_size overridden: {seen_chunks}"
    for k_d, v_d in d_1024.items():
        assert np.isfinite(v_d).all(), f"Non-finite {k_d}"
    # Output must match default chunk_size=4096 within float32 rounding
    d_4096 = m.transform_with_diagnostics(X_q, chunk_size=4096, compute_ift=True)
    assert float(np.max(np.abs(d_1024["Y"] - d_4096["Y"]))) < 1e-5


def test_v0190_gpu_oom_falls_back_cleanly_to_cpu_on_transform_and_append(monkeypatch):
    """Hardening Fix 5: GPU OutOfMemoryError in every-row transform() or _append_every_row() must warn and retry on CPU."""
    import warnings
    from meridian import MERIDIAN

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for every-row OOM fallback test")
    rng = np.random.default_rng(29)
    X = rng.normal(0.0, 1.0, (2600, 12)).astype(np.float32)
    m = MERIDIAN(device="cuda", atlas_size=1000, n_epochs=35, seed=0).fit(X[:2200])
    assert getattr(m, "_every_row", False)

    # 1. Verify _query_device clamps negative free memory cleanly and includes query bytes
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (0, 1 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev=None: 1 << 30)
    m._dev_cache = None
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        dev_got = m._query_device(n_queries=500)
    assert dev_got.type == "cpu"
    assert any("0.0 GB are free" in str(w.message) for w in ws)
    monkeypatch.undo()

    # 2. Verify actual torch.cuda.OutOfMemoryError during GPU transform retries cleanly on CPU
    m._dev_cache = None
    ref_y = m.transform(X[2200:2400])
    orig_get = m._get_dev_state
    raised = {"n": 0}
    def _oom_once(dev):
        if dev.type == "cuda" and raised["n"] == 0:
            raised["n"] += 1
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        return orig_get(dev)
    monkeypatch.setattr(m, "_get_dev_state", _oom_once)
    m._dev_cache = None
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        y_fb = m.transform(X[2200:2400])
    assert raised["n"] == 1
    assert any("retrying on the CPU" in str(w.message) for w in ws)
    assert np.isfinite(y_fb).all() and float(np.max(np.abs(y_fb - ref_y))) < 1e-5 * float(np.ptp(ref_y))

    # 3. Verify mid-loop GPU->CPU fallback during _append_every_row keeps reference intact & zero drift
    monkeypatch.undo()
    y_before = m.embedding_.copy()
    calls = {"n": 0}
    orig_qd = m._query_device
    def _flip_cpu(n_queries=0):
        calls["n"] += 1
        return torch.device("cpu") if calls["n"] >= 2 else orig_qd(n_queries=n_queries)
    monkeypatch.setattr(m, "_query_device", _flip_cpu)
    m.partial_fit(X[2400:], freeze_reference=True, atlas_size=100)
    assert np.array_equal(m.embedding_[:len(y_before)], y_before)
    assert np.isfinite(m.embedding_).all() and len(m.embedding_) == 2400


def test_v0190_t1a_direct_start_skips_all_rows_scale_shrink():
    """Target 1a: capped joint partial_fit from a direct start must not shrink Y_init with all-rows s*."""
    from meridian import MERIDIAN

    rng = np.random.default_rng(77)
    X = rng.normal(0.0, 1.0, (600, 16)).astype(np.float32)
    m = MERIDIAN(device="cpu", atlas_size=300, n_epochs=40, seed=0).fit(X[:200])
    assert not getattr(m, "_is_atlas", False)
    m.partial_fit(X[200:], freeze_reference=False, atlas_size=300)
    assert m.embedding_.shape == (600, 2) and np.isfinite(m.embedding_).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("offset_source", [False, True])
def test_distortion_is_translation_invariant(device, offset_source):
    from meridian.ood import _distortion, _distortion_from_dist

    step = torch.tensor([[0.125, 0.0]], device=device)
    a, b = torch.zeros_like(step), torch.full_like(step, 1024.0)
    if offset_source:
        a, b = b, a
    state = dict(mac_c=a, Z_ref=b, m_tilde=torch.ones(1, device=device))
    assert abs(_distortion(a + step, b + step, state, 0.125, 0.125).item()) < 1e-7
    assert abs(_distortion_from_dist(step[:, :1], b + step, state, 0.125, 0.125).item()) < 1e-7


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", [41, 49])
def test_support_retains_the_upper_tail(device, n):
    from meridian.ood import score_ood

    d = torch.ones(2, 15, device=device)
    ids = torch.arange(15, device=device).expand(2, -1)
    state = dict(null=torch.arange(1 - n, 1, device=device).float(),
                 d_ref=d.new_ones(n), st_s=(0.0, 1.0), st_i=(0.0, 1.0))
    d[1] *= 2.0
    _, support = score_ood(ids, d, state)
    expected = np.asarray([1.0 - ((n - 1.0) / n) ** 15, 0.0], dtype=np.float32)
    np.testing.assert_array_equal(support.cpu().numpy(), expected)
