"""Numerical contracts for the accelerated CPU graph and force."""
import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist

from meridian._cpu import Attraction, ivf_knn
from meridian.primitives import density_tempered_seeding


def _sym_edges(neigh, w):
    n, k = neigh.shape
    s = torch.arange(n).repeat_interleave(k); d = neigh.reshape(-1); ww = w.reshape(-1)
    u = torch.minimum(s, d); v = torch.maximum(s, d); key = u * n + v; o = torch.argsort(key)
    ks, us, vs, ws = key[o], u[o], v[o], ww[o]; sn = torch.zeros(len(ks), dtype=torch.bool)
    sn[:-1] = ks[:-1] == ks[1:]; sp = torch.zeros_like(sn); sp[1:] = sn[:-1]; wm = ws.clone()
    dup = torch.nonzero(sn, as_tuple=False).squeeze(1); wm[dup] = ws[dup] + ws[dup+1] - ws[dup]*ws[dup+1]
    m = ~sp; return torch.cat([us[m], vs[m]]), torch.cat([vs[m], us[m]]), torch.cat([wm[m], wm[m]])


@pytest.mark.parametrize('features', [11, 50, 97])
def test_cpu_graph_exact_with_all_cells_and_when_probes_are_sparse(features):
    rng = np.random.default_rng(7)
    x = torch.from_numpy(rng.normal(size=(153, features)).astype('f'))
    centers = x[::4]
    assign = torch.arange(len(x)) % len(centers)
    other = x[:8] + 0.3
    for q, remove_self in [(x, True), (other, False)]:
        d = cdist(q, x)
        if remove_self:
            np.fill_diagonal(d, np.inf)
        for probes in (1, len(centers)):
            # A single list has at most 4 points, less than the requested 9.
            idx, got = ivf_knn(x, centers, assign, q, 9, probes, remove_self)
            np.testing.assert_allclose(got.numpy(), np.sort(d, axis=1)[:, :9], rtol=2e-6)
            np.testing.assert_allclose(got.numpy(), np.take_along_axis(d, idx.numpy(), 1), rtol=2e-6)


def test_cpu_graph_returns_distinct_neighbors_not_self_or_duplicates():
    rng = np.random.default_rng(51)
    x = torch.from_numpy(np.repeat(rng.normal(size=(100, 16)).astype('f'), 3, axis=0))
    c, a, _ = density_tempered_seeding(x, n_landmarks=23, seed=27)
    idx, d = ivf_knn(x, c, a, x, 9, 3, True)
    assert not torch.any(idx == torch.arange(len(x))[:, None])
    assert (idx.sort().values.diff() > 0).all()
    assert (d.diff() >= 0).all()
    assert (d[:, :2] == 0).all()


def test_compiled_sparse_attraction_matches_tensor_scatter():
    gen = torch.Generator().manual_seed(94)
    y = torch.randn((50, 2), generator=gen)
    neigh = torch.cdist(y, y).argsort()[:, 1:9]
    src, dst, w = _sym_edges(neigh, torch.rand(neigh.shape, generator=gen))
    delta = y[src] - y[dst]
    inv = 1 / (1 + delta.square().sum(1))
    ref = torch.zeros_like(y)
    ref.index_add_(0, src, (2.5 * w * (inv + 0.01 * inv.sqrt()))[:, None] * delta)
    torch.testing.assert_close(Attraction(len(y), src, dst, w)(y, 2.5), ref, rtol=2e-5, atol=2e-6)


def test_mass_weighted_mesh_interpolates_affine_fields_and_damps_outliers():
    from meridian._cpu import Mesh, _compute, _field_at_points

    gen = torch.Generator().manual_seed(792)
    origin = torch.tensor([-6.0, 2.0])
    pos = torch.rand(110, 2, generator=gen) * 8 - 0.5
    y = origin + pos / 2
    mass = 0.3 + torch.rand(len(y), generator=gen)
    grid = Mesh(y, origin, 2.0, 8, mass)
    torch.testing.assert_close(grid.grid.sum(), mass.sum())
    i, j = torch.meshgrid(torch.arange(8.), torch.arange(8.), indexing='ij')
    pot = i + 2*j + 1
    total = max(float((grid.grid[:8, :8].numpy() * pot.numpy()).sum()), 1e-6)
    force = torch.from_numpy(_compute(_field_at_points, *grid.points, (i - j).numpy(), (3*i + 2*j).numpy(), grid.drop_outside)).mul_(-4 * 0.25 / total)
    uv = pos.clamp(0, 7 - 1.e-4)
    u, v = uv.T
    ref_total = (mass * (u + 2*v + 1)).sum()
    expected = torch.stack([u - v, 3*u + 2*v], 1)
    attenuation = 1 / (1 + ((uv - pos) / 2).square().sum(1))
    torch.testing.assert_close(torch.tensor(total), ref_total)
    torch.testing.assert_close(force, -expected * (mass * attenuation / ref_total)[:, None])


def test_sequential_sampling_rejects_stale_proposals_and_depletes_support():
    from meridian._cpu import _accept_centers, draw_centers

    x = np.array([0, 1, 1.2, 5, 5.1], dtype='f')[:, None]
    # Initially only 0 is selected. After admitting 1, the repeated 1 has
    # zero weight and 1.2 has only 1/6 of its original weight. After 5, the
    # last proposal retains 0.1/5.1 of its weight, above its uniform draw.
    got = _accept_centers(x, x[:, 0]**2, np.array([1, 1, 2, 3, 4]),
                          np.array([0, .5, .3, .25, .01]), .5)
    np.testing.assert_array_equal(got, [1, 3, 4])
    points = torch.from_numpy(x.repeat(7, axis=0))
    for alpha in (.2, .5, 2.):
        def draw():
            return draw_centers(points, 0, 16, alpha, torch.Generator().manual_seed(35))
        chosen = draw()
        np.testing.assert_array_equal(chosen, draw())
        np.testing.assert_array_equal(torch.unique(points[chosen[:5]]), x[:, 0])
        assert np.all((0 <= chosen) & (chosen < len(points)))


def test_grid_bounds_match_linear_order_statistics_on_both_axes():
    from meridian._cpu import mesh_limits

    rng = np.random.default_rng(42)
    for n in (2001, 3333, 4001, 70000):
        y = rng.normal(size=(n, 2)).astype('f')
        y[:, 1] = np.sort(y[:, 1])[::-1]
        y[:7, 0] = 100
        expected = np.quantile(y, [.0005, .9995], axis=0)
        np.testing.assert_allclose(mesh_limits(torch.from_numpy(y)), expected, rtol=1e-6)


def test_live_landmark_map_and_its_adjoint_match_dense_products():
    from meridian._cpu import Landmarks

    gen = torch.Generator().manual_seed(10)
    idx = torch.randint(16, (80, 4), generator=gen)
    weights = torch.rand((80, 4), generator=gen)
    dense = torch.zeros(80, 17).scatter_add_(1, idx, weights)  # last column empty
    mass = dense.sum(0)
    op = Landmarks(idx, weights, mass)
    y = torch.randn((80, 2), generator=gen)
    g = torch.randn((17, 2), generator=gen)
    torch.testing.assert_close(op.reduce(y), (dense.T @ y) / mass[:, None].clamp_min(1.e-8))
    torch.testing.assert_close(op.spread(g), dense @ g)


def test_compiled_3d_cpu_kernels_match_tensor_references():
    from meridian._cpu import Attraction, Landmarks, mesh_limits_3d

    gen = torch.Generator().manual_seed(911)
    y = torch.randn((120, 3), generator=gen)

    # mesh_limits_3d
    y_big = torch.randn((3001, 3), generator=gen)
    np.testing.assert_allclose(
        mesh_limits_3d(y_big).numpy(),
        np.quantile(y_big.numpy(), [0.0005, 0.9995], axis=0),
        rtol=1e-5,
    )

    # Attraction 3D + fused P3M
    neigh = torch.cdist(y, y).argsort()[:, 1:9]
    src, dst, w = _sym_edges(neigh, torch.rand(neigh.shape, generator=gen))
    att = Attraction(len(y), src, dst, w)
    delta = y[src] - y[dst]
    r2 = delta.square().sum(1)
    inv = 1.0 / (1.0 + r2)
    sq = inv.sqrt()
    ref_a = torch.zeros_like(y).index_add_(0, src, (2.5 * w * (inv + 0.01 * sq))[:, None] * delta)
    torch.testing.assert_close(att(y, 2.5), ref_a, rtol=2e-5, atol=2e-6)
    # Landmarks 3D
    idx_l = torch.randint(12, (80, 4), generator=gen)
    wl = torch.rand((80, 4), generator=gen)
    dense = torch.zeros(80, 13).scatter_add_(1, idx_l, wl)
    mass_l = dense.sum(0)
    lm = Landmarks(idx_l, wl, mass_l)
    y80 = torch.randn((80, 3), generator=gen)
    g13 = torch.randn((13, 3), generator=gen)
    torch.testing.assert_close(lm.reduce(y80), (dense.T @ y80) / mass_l[:, None].clamp_min(1e-8))
    torch.testing.assert_close(lm.spread(g13), dense @ g13)

@pytest.mark.parametrize("dim", [2, 3])
def test_optimize_cpu_charts_matches_pytorch_reference(dim):
    from meridian._charts import _graph, _optimize
    from meridian._cpu import optimize_cpu_charts

    gen = torch.Generator().manual_seed(42 + dim)
    x = torch.randn(2, 256, 16, generator=gen)
    y = x[:, :, :dim].contiguous()
    y -= y.mean(1, keepdim=True)
    idx, w = _graph(x, 15)
    expected = _optimize(y, idx, w, 4)
    got = optimize_cpu_charts(y.clone(), idx, w, 4)
    assert float(torch.abs(got - expected).mean()) < 1e-5


def _explicit_padded_fft_2d(Y: torch.Tensor, G: int, beta_rep: float, mass_pt: torch.Tensor | None, core: bool):
    """Independent un-aliased 2G x 2G padded-FFT reference for live fft_cauchy_repulsion_2d."""
    from meridian.primitives import robust_quantile_bounds
    dev = Y.device; G = max(8, int(G))
    Yf = Y.float(); mf = mass_pt.float() if mass_pt is not None else None
    q_lo, q_hi = robust_quantile_bounds(Yf, q=0.001)
    span = torch.clamp(q_hi - q_lo, min=1e-3); pad = 0.14 * span + 1e-2
    origin = q_lo - pad; h = float((span + 2.0 * pad).max().item()) / (G - 1); inv_h = 1.0 / h; G2 = 2 * G; top = G - 1.0001
    u_raw = (Yf[:, 0] - origin[0]) * inv_h; v_raw = (Yf[:, 1] - origin[1]) * inv_h
    in_box = (u_raw >= 0.0) & (u_raw <= top) & (v_raw >= 0.0) & (v_raw <= top)
    u = torch.clamp(u_raw, 0.0, top); v = torch.clamp(v_raw, 0.0, top)
    ix = u.long(); iy = v.long(); fx = u - ix.float(); fy = v - iy.float()
    w00 = (1.0 - fx) * (1.0 - fy); w10 = fx * (1.0 - fy); w01 = (1.0 - fx) * fy; w11 = fx * fy
    m_in = (mf * in_box.float()) if mf is not None else in_box.float()
    gf = torch.zeros(G * G, device=dev, dtype=torch.float32)
    i00 = ix * G + iy; i10 = (ix + 1) * G + iy; i01 = ix * G + (iy + 1); i11 = (ix + 1) * G + (iy + 1)
    gf.scatter_add_(0, i00, w00 * m_in); gf.scatter_add_(0, i10, w10 * m_in)
    gf.scatter_add_(0, i01, w01 * m_in); gf.scatter_add_(0, i11, w11 * m_in)
    rho = torch.zeros((G2, G2), device=dev, dtype=torch.float32); rho[:G, :G] = gf.view(G, G)
    rf = torch.fft.rfft2(rho)
    o = torch.arange(G2, device=dev, dtype=torch.float32)
    offs = torch.where(o < G, o, o - G2) * h
    dx = offs.unsqueeze(1); dy = offs.unsqueeze(0); r2 = dx * dx + dy * dy
    K = 1.0 / (1.0 + r2); dK = (K / (h * h + r2)) if core else (K * K)
    Phi = torch.fft.irfft2(rf * torch.fft.rfft2(K), s=(G2, G2))[:G, :G].reshape(-1)
    Fx = torch.fft.irfft2(rf * torch.fft.rfft2(dx * dK), s=(G2, G2))[:G, :G].reshape(-1)
    Fy = torch.fft.irfft2(rf * torch.fft.rfft2(dy * dK), s=(G2, G2))[:G, :G].reshape(-1)
    phi_i = w00 * Phi[i00] + w10 * Phi[i10] + w01 * Phi[i01] + w11 * Phi[i11]
    fx_i = w00 * Fx[i00] + w10 * Fx[i10] + w01 * Fx[i01] + w11 * Fx[i11]
    fy_i = w00 * Fy[i00] + w10 * Fy[i10] + w01 * Fy[i01] + w11 * Fy[i11]
    d2_out = ((u_raw - u).square() + (v_raw - v).square()) * (h * h)
    dec = 1.0 / (1.0 + d2_out); dec_g = dec * torch.sqrt(dec)
    fx_i = fx_i * dec_g; fy_i = fy_i * dec_g
    if mf is not None:
        fx_i = fx_i * mf; fy_i = fy_i * mf
    fx64, fy64 = fx.double(), fy.double()
    px, py = 2.0 * fx64 * (1.0 - fx64), 2.0 * fy64 * (1.0 - fy64)
    q_ii = (1.0 - px) * (1.0 - py) + (px * (1.0 - py) + (1.0 - px) * py) / (1.0 + h * h) + (px * py) / (1.0 + 2.0 * h * h)
    Z = max(float((phi_i.double() * m_in.double()).sum().item()) - float((m_in.double().square() * q_ii).sum().item()), 1e-12)
    return torch.stack([fx_i, fy_i], dim=1) * (-4.0 * beta_rep / Z), Z


def _explicit_padded_fft_3d(Y: torch.Tensor, G: int, beta_rep: float, mass_pt: torch.Tensor | None, core: bool):
    """Independent un-aliased 2G x 2G x 2G padded-FFT reference for live fft_cauchy_repulsion_3d."""
    from meridian.primitives import robust_quantile_bounds
    from meridian._nd import _trilinear_indices_weights, _trilinear_gather
    dev = Y.device
    Yf = Y.float(); mf = mass_pt.float() if mass_pt is not None else None
    q_lo, q_hi = robust_quantile_bounds(Yf, q=0.001)
    span = torch.clamp(q_hi - q_lo, min=1e-3); pad = 0.10 * span + 1e-2
    origin = q_lo - pad; h = float((span + 2.0 * pad).max().item()) / (G - 1); inv_h = 1.0 / h; G2 = 2 * G
    idx, wts, d2_out = _trilinear_indices_weights(Yf, origin, inv_h, G)
    in_box = (d2_out <= 0.0).float()
    m_in = (mf * in_box) if mf is not None else in_box
    gf = torch.zeros(G * G * G, device=dev, dtype=torch.float32)
    for c in range(8):
        gf.scatter_add_(0, idx[c], wts[c] * m_in)
    rho = torch.zeros((G2, G2, G2), device=dev, dtype=torch.float32); rho[:G, :G, :G] = gf.view(G, G, G)
    rf = torch.fft.rfftn(rho)
    o = torch.arange(G2, device=dev, dtype=torch.float32)
    offs = torch.where(o < G, o, o - G2) * h
    dx = offs[:, None, None]; dy = offs[None, :, None]; dz = offs[None, None, :]
    r2 = dx * dx + dy * dy + dz * dz
    K = 1.0 / (1.0 + r2); dK = (torch.sqrt(K) * torch.pow(h * h + r2, -1.5)) if core else (K * K)
    Phi = torch.fft.irfftn(rf * torch.fft.rfftn(K), s=(G2, G2, G2))[:G, :G, :G].reshape(-1)
    Fx = torch.fft.irfftn(rf * torch.fft.rfftn(dx * dK), s=(G2, G2, G2))[:G, :G, :G].reshape(-1)
    Fy = torch.fft.irfftn(rf * torch.fft.rfftn(dy * dK), s=(G2, G2, G2))[:G, :G, :G].reshape(-1)
    Fz = torch.fft.irfftn(rf * torch.fft.rfftn(dz * dK), s=(G2, G2, G2))[:G, :G, :G].reshape(-1)
    phi_i = _trilinear_gather(Phi, idx, wts)
    fx_i = _trilinear_gather(Fx, idx, wts); fy_i = _trilinear_gather(Fy, idx, wts); fz_i = _trilinear_gather(Fz, idx, wts)
    dec = 1.0 / (1.0 + d2_out); dec_g = dec * torch.sqrt(dec)
    fx_i = fx_i * dec_g; fy_i = fy_i * dec_g; fz_i = fz_i * dec_g
    if mf is not None:
        fx_i = fx_i * mf; fy_i = fy_i * mf; fz_i = fz_i * mf
    u3 = torch.clamp((Yf[:, 0] - origin[0]) * inv_h, 0.0, G - 1.0001).double()
    v3 = torch.clamp((Yf[:, 1] - origin[1]) * inv_h, 0.0, G - 1.0001).double()
    w3 = torch.clamp((Yf[:, 2] - origin[2]) * inv_h, 0.0, G - 1.0001).double()
    fx64, fy64, fz64 = u3 - torch.floor(u3), v3 - torch.floor(v3), w3 - torch.floor(w3)
    px, py, pz = 2.0 * fx64 * (1.0 - fx64), 2.0 * fy64 * (1.0 - fy64), 2.0 * fz64 * (1.0 - fz64)
    e0 = (1.0 - px) * (1.0 - py) * (1.0 - pz)
    e1 = px * (1.0 - py) * (1.0 - pz) + (1.0 - px) * py * (1.0 - pz) + (1.0 - px) * (1.0 - py) * pz
    e2 = px * py * (1.0 - pz) + px * (1.0 - py) * pz + (1.0 - px) * py * pz
    e3 = px * py * pz
    q_ii = e0 + e1 / (1.0 + h * h) + e2 / (1.0 + 2.0 * h * h) + e3 / (1.0 + 3.0 * h * h)
    Z = max(float((phi_i.double() * m_in.double()).sum().item()) - float((m_in.double().square() * q_ii).sum().item()), 1e-12)
    return torch.stack([fx_i, fy_i, fz_i], dim=1) * (-4.0 * beta_rep / Z), Z


def test_symmetric_convolution_and_energy_equal_explicit_padded_mesh():
    from meridian.primitives import fft_cauchy_repulsion_2d

    gen = torch.Generator().manual_seed(733)
    y = torch.randn((4901, 2), generator=gen)
    y[42] *= 100
    weights = 0.1 + torch.rand(len(y), generator=gen)
    for side in (7, 64, 125, 256, 512):
        for core, mass in ((True, weights), (False, None)):
            ref, energy = _explicit_padded_fft_2d(y, side, 0.27, mass, core)
            got, total = fft_cauchy_repulsion_2d(y, grid_size=side, beta_rep=0.27, mass_pt=mass, core=core)
            np.testing.assert_allclose(total, energy, rtol=2e-6)
            assert torch.norm(got - ref) < 3e-6 * torch.norm(ref)


def test_fixed_mesh_matches_explicit_grid_and_smooth_frozen_decay():
    from meridian.primitives import fft_cauchy_repulsion_2d

    gen = torch.Generator().manual_seed(73)
    y = torch.rand((1000, 2), generator=gen)
    y[0], y[1] = 0, 1
    force, z = fft_cauchy_repulsion_2d(y, grid_size=64, beta_rep=0.25, core=True)
    ref, z_ref = _explicit_padded_fft_2d(y, 64, 0.25, None, True)
    torch.testing.assert_close(force, ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(z, z_ref, rtol=1e-5)
    # Smooth C^0 far-field decay for an outlier outside the box
    y_far = y.clone(); y_far[0] = -10.0
    f_far, z_far = fft_cauchy_repulsion_2d(y_far, grid_size=64, beta_rep=0.25, core=True)
    ref_far, z_ref_far = _explicit_padded_fft_2d(y_far, 64, 0.25, None, True)
    torch.testing.assert_close(f_far, ref_far, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(z_far, z_ref_far, rtol=1e-5)


def test_mesh3d_matches_explicit_padded_fft():
    from meridian._nd import fft_cauchy_repulsion_3d

    gen = torch.Generator().manual_seed(733)
    y = torch.randn((2400, 3), generator=gen)
    y[42] *= 80.0
    weights = 0.1 + torch.rand(len(y), generator=gen)
    for side in (12, 24, 32):
        for core, mass in ((True, weights), (False, None)):
            ref, z_ref = _explicit_padded_fft_3d(y, side, 0.27, mass, core)
            got, z_got = fft_cauchy_repulsion_3d(y, grid_size=side, beta_rep=0.27, mass_pt=mass, core=core)
            np.testing.assert_allclose(z_got, z_ref, rtol=3e-6)
            assert torch.norm(got - ref) < 5e-6 * torch.norm(ref)


def test_cpu_float64_fft_cauchy_repulsion_2d_and_3d():
    """Regression test: CPU float64 inputs must work cleanly without touching removed Mesh.gather."""
    from meridian.primitives import fft_cauchy_repulsion_2d
    from meridian._nd import fft_cauchy_repulsion_3d

    gen = torch.Generator().manual_seed(17)
    y2 = torch.randn((64, 2), generator=gen, dtype=torch.float64)
    m = (0.5 + torch.rand(64, generator=gen, dtype=torch.float64))
    g2_64, z2_64 = fft_cauchy_repulsion_2d(y2, grid_size=32, beta_rep=0.3, mass_pt=m, core=True)
    g2_32, z2_32 = fft_cauchy_repulsion_2d(y2.float(), grid_size=32, beta_rep=0.3, mass_pt=m.float(), core=True)
    assert torch.isfinite(g2_64).all() and np.isfinite(z2_64)
    torch.testing.assert_close(g2_64, g2_32, rtol=1e-4, atol=1e-5)

    y3 = torch.randn((64, 3), generator=gen, dtype=torch.float64)
    g3_64, z3_64 = fft_cauchy_repulsion_3d(y3, grid_size=16, beta_rep=0.3, mass_pt=m, core=True)
    g3_32, z3_32 = fft_cauchy_repulsion_3d(y3.float(), grid_size=16, beta_rep=0.3, mass_pt=m.float(), core=True)
    assert torch.isfinite(g3_64).all() and np.isfinite(z3_64)
    torch.testing.assert_close(g3_64, g3_32, rtol=1e-4, atol=1e-5)
