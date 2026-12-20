"""Tests for proximal 2D excess-density cap, weighted LMC, and int-tensor affinity guard."""
from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from meridian import MERIDIAN
from meridian.megascale import fit_meridian_megascale, stream_density_cap_2d
from meridian.primitives import (
    _binomial_smooth_2d,
    calibrate_hybrid_affinities,
    calibrate_local_affinities,
    density_cap_step_2d,
    fft_cauchy_repulsion_2d,
)


def test_binomial_smoother_is_self_adjoint_and_compact():
    rng = np.random.default_rng(0)
    x = torch.as_tensor(rng.normal(size=(32, 32)), dtype=torch.float64)
    y = torch.as_tensor(rng.normal(size=(32, 32)), dtype=torch.float64)
    lhs = float((_binomial_smooth_2d(x) * y).sum())
    rhs = float((x * _binomial_smooth_2d(y)).sum())
    assert abs(lhs - rhs) < 1e-12
    imp = torch.zeros((11, 11), dtype=torch.float32)
    imp[5, 5] = 1.0
    sm = _binomial_smooth_2d(imp)
    assert float(sm.sum()) == pytest.approx(1.0, abs=1e-6)
    mask = torch.zeros_like(imp, dtype=torch.bool)
    mask[4:7, 4:7] = True
    assert float(sm[~mask].abs().max()) == 0.0


def test_density_cap_step_zero_on_uniform_collinear_and_scale_equivariant():
    rng = np.random.default_rng(1)
    n = 4000
    r = 10.0 * np.sqrt(rng.uniform(size=n))
    th = rng.uniform(0.0, 2.0 * math.pi, size=n)
    Y_unif = torch.tensor(np.c_[r * np.cos(th), r * np.sin(th)], dtype=torch.float32)
    bc: dict = {}
    fft_cauchy_repulsion_2d(Y_unif, grid_size=64, box_cache=bc, refresh_box=True)
    Y_out = Y_unif.clone()
    density_cap_step_2d(Y_out, None, bc, 1.0)
    torch.testing.assert_close(Y_out, Y_unif, atol=1e-6, rtol=1e-5)

    # Collinear points (det == 0) remain finite and unchanged
    t = torch.linspace(-5.0, 5.0, 100)
    Y_col = torch.stack([t, 2.0 * t], dim=1)
    bc_c: dict = {}
    fft_cauchy_repulsion_2d(Y_col, grid_size=64, box_cache=bc_c, refresh_box=True)
    Y_col_out = Y_col.clone()
    density_cap_step_2d(Y_col_out, None, bc_c, 1.0)
    assert torch.isfinite(Y_col_out).all()
    torch.testing.assert_close(Y_col_out, Y_col, atol=1e-6, rtol=1e-5)

    # Scale equivariance: step(s * Y) == s * step(Y) (displacement scales linearly with h_c)
    gen = torch.Generator().manual_seed(3)
    hot = torch.cat([Y_unif[:2000], 0.05 * torch.randn(2000, 2, generator=gen)], dim=0)
    s = 7.0
    bc_a: dict = {}; bc_b: dict = {}
    fft_cauchy_repulsion_2d(hot, grid_size=64, box_cache=bc_a, refresh_box=True)
    fft_cauchy_repulsion_2d(hot * s, grid_size=64, box_cache=bc_b, refresh_box=True)
    Ya = hot.clone(); Yb = (hot * s).clone()
    density_cap_step_2d(Ya, None, bc_a, 1.0)
    density_cap_step_2d(Yb, None, bc_b, 1.0)
    da = Ya - hot; db = (Yb - hot * s) / s
    assert float(da.abs().max()) > 1e-4
    rel = float((db - da).norm() / da.norm().clamp_min(1e-12))
    assert rel < 0.02, f"Scale equivariance error too large: rel={rel}"

    # Float64 fallback matches float32 CPU path
    Y64 = hot.double().clone()
    bc64 = dict(bc_a)
    bc64["origin"] = bc_a["origin"].double()
    density_cap_step_2d(Y64, None, bc64, 1.0)
    torch.testing.assert_close(Y64.float() - hot, da, atol=1e-5, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("weighted", [False, True])
def test_density_cap_step_cpu_cuda_parity(weighted):
    gen = torch.Generator().manual_seed(17)
    Y = torch.cat([torch.randn(1200, 2, generator=gen) * 8.0, torch.randn(1200, 2, generator=gen) * 0.2], dim=0)
    m = torch.exp(torch.randn(len(Y), generator=gen) * 0.6) if weighted else None
    if m is not None:
        m = m * (float(len(Y)) / m.sum())
    bc_cpu: dict = {}; bc_gpu: dict = {}
    fft_cauchy_repulsion_2d(Y, grid_size=128, mass_pt=m, box_cache=bc_cpu, refresh_box=True)
    fft_cauchy_repulsion_2d(Y.cuda(), grid_size=128, mass_pt=(None if m is None else m.cuda()), box_cache=bc_gpu, refresh_box=True)
    Yc = Y.clone(); Yg = Y.cuda().clone()
    density_cap_step_2d(Yc, m, bc_cpu, 1.0)
    density_cap_step_2d(Yg, (None if m is None else m.cuda()), bc_gpu, 1.0)
    dc = Yc - Y; dg = Yg.cpu() - Y
    assert float(dc.abs().max()) > 1e-4
    rel = float((dg - dc).norm() / dc.norm().clamp_min(1e-12))
    assert rel < 5e-4, f"CPU/CUDA cap step mismatch: rel={rel}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dim", [2, 3])
def test_weighted_lmc_cuda_matches_reference(dim):
    from meridian._opt_cuda import lmc_grad_bal_cuda

    gen = torch.Generator(device="cuda").manual_seed(29 + dim)
    N, L = 1024, 32
    Y = torch.randn(N, dim, generator=gen, device="cuda") * 5.0
    Y_lm = torch.randn(L, dim, generator=gen, device="cuda") * 5.0
    w = torch.exp(torch.randn(N, generator=gen, device="cuda") * 0.8)
    w = w * (float(N) / w.sum())
    B = torch.randn(N, L, generator=gen, device="cuda")
    wf2 = (w / float(N * L)).unsqueeze(1)
    B = B - (wf2 * B).sum()
    B = (B / torch.sqrt((wf2 * B.square()).sum() + 1e-12)).contiguous()

    sums3 = torch.empty(3, device="cuda", dtype=torch.float64)
    out = torch.empty_like(Y)
    ok = lmc_grad_bal_cuda(Y, Y_lm, B, sums3, out, w_row=w)
    if not ok:
        pytest.skip("optional CUDA bindings unavailable")

    diff = Y.unsqueeze(1) - Y_lm.unsqueeze(0)
    R = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)
    A = torch.sqrt(R + 1e-2)
    mu_a = (wf2 * A).sum()
    Ac = A - mu_a
    sig_a = torch.sqrt((wf2 * Ac.square()).sum() + 1e-12)
    rc = (wf2 * Ac * B).sum() / sig_a
    wl = (-(B - rc * (Ac / sig_a)) / float(N * L)) / (2.0 * A * (R + 1e-2))
    ref = (wl.unsqueeze(-1) * diff).sum(dim=1)
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-3)


def test_stream_density_cap_reduces_hotspot_and_matches_cuda_cpu():
    rng = np.random.default_rng(7)
    r = 12.0 * np.sqrt(rng.uniform(size=4000))
    th = rng.uniform(0.0, 2.0 * math.pi, size=4000)
    Y = np.vstack([
        np.c_[r * np.cos(th), r * np.sin(th)],
        0.05 * rng.normal(size=(4000, 2)),
    ]).astype(np.float32)

    def _peak(arr):
        lo, hi = arr.min(0), arr.max(0)
        sp = float(max(hi - lo))
        ix = np.clip(((arr[:, 0] - lo[0]) / sp * 255).astype(int), 0, 255)
        iy = np.clip(((arr[:, 1] - lo[1]) / sp * 255).astype(int), 0, 255)
        return int(np.bincount(iy * 256 + ix).max())

    Y_cpu = stream_density_cap_2d(Y, 1.0, torch.device("cpu"), atlas_size=500, k_neighbors=15, max_steps=256)
    assert np.isfinite(Y_cpu).all()
    assert _peak(Y_cpu) < 0.7 * _peak(Y), f"Expected peak drop, got {_peak(Y)} -> {_peak(Y_cpu)}"
    assert np.array_equal(stream_density_cap_2d(Y, 0.0, torch.device("cpu")), Y)
    # Fixed-point convergence: doubling max_steps beyond 256 produces the exact same equilibrium
    Y_cpu2 = stream_density_cap_2d(Y, 1.0, torch.device("cpu"), atlas_size=500, k_neighbors=15, max_steps=512)
    assert np.array_equal(Y_cpu2, Y_cpu)
    if torch.cuda.is_available():
        Y_gpu = stream_density_cap_2d(Y, 1.0, torch.device("cuda"), atlas_size=500, k_neighbors=15, max_steps=256)
        np.testing.assert_allclose(Y_gpu, Y_cpu, atol=2e-4, rtol=1e-3)


def test_masked_integer_distances_in_affinity_solvers():
    idx = torch.stack([(torch.arange(8) + 1 + j) % 8 for j in range(6)], dim=1)
    d_int = torch.tensor([[1, 2, 3, 4, 5, 99]] * 8, dtype=torch.int64)
    v = torch.tensor([[True, True, True, True, True, False]] * 8, dtype=torch.bool)
    r_i, s_i, p_i = calibrate_local_affinities(d_int, valid=v)
    r_f, s_f, p_f = calibrate_local_affinities(d_int.float(), valid=v)
    torch.testing.assert_close(r_i, r_f)
    torch.testing.assert_close(s_i, s_f)
    torch.testing.assert_close(p_i, p_f)

    _, _, ew_i, _ = calibrate_hybrid_affinities(idx, d_int, k_local=3, perplexity=4.0, valid=v)
    _, _, ew_f, _ = calibrate_hybrid_affinities(idx, d_int.float(), k_local=3, perplexity=4.0, valid=v)
    torch.testing.assert_close(ew_i, ew_f)


def test_megascale_density_cap_zero_drift_transform_and_save_load(tmp_path):
    rng = np.random.default_rng(13)
    ctrs = rng.normal(0.0, 6.0, size=(5, 16))
    X = np.vstack([c + 0.5 * rng.normal(size=(400, 16)) for c in ctrs]).astype(np.float32)
    m = MERIDIAN(seed=42, device="cpu", n_ivf=24, n_macro=12, n_epochs=40)
    fit_meridian_megascale(m, X, atlas_size=400, n_polish_epochs=6, chunk_size=512)
    Y0 = m.embedding_.copy()
    assert np.isfinite(Y0).all()
    Yb = m.transform(X[:20])
    Ys = m.transform(X[7:8])
    assert np.array_equal(m.embedding_, Y0)
    np.testing.assert_allclose(Ys, Yb[7:8], atol=1e-5, rtol=1e-5)
    p = tmp_path / "m_v010.meridian"
    m.save(str(p))
    m2 = MERIDIAN.load(str(p))
    np.testing.assert_allclose(m2.transform(X[:20]), Yb, atol=1e-5, rtol=1e-5)


def test_geodesic_triangle_support_and_cross_component_symmetry():
    from meridian.geodesic import compute_developable_macro_metric

    # Multi-component Swiss roll + far blob: verify symmetry and row-permutation invariance of D_out.
    rng = np.random.default_rng(11)
    t1 = rng.uniform(1.5 * math.pi, 4.5 * math.pi, 6000)
    h1 = rng.uniform(0.0, 21.0, 6000)
    X1 = np.c_[t1 * np.cos(t1), h1, t1 * np.sin(t1)] + 0.05 * rng.normal(size=(6000, 3))
    X2 = np.array([60.0, 10.0, 0.0]) + 2.0 * rng.normal(size=(1000, 3))
    X = np.vstack([X1, X2]).astype(np.float32)

    from meridian.primitives import build_soft_barycenter_weights, density_tempered_seeding
    from sklearn.neighbors import NearestNeighbors

    Xt = torch.from_numpy((X - X.mean(0)) / X.std())
    mc, ma, _ = density_tempered_seeding(Xt, n_landmarks=125, alpha=0.5, seed=42, n_lloyd=3)
    _, _, lm = build_soft_barycenter_weights(Xt, mc, k_soft=4)
    _, idx = NearestNeighbors(n_neighbors=16).fit(Xt.numpy()).kneighbors(Xt.numpy())
    ki = torch.from_numpy(idx[:, 1:])

    D, a, diag = compute_developable_macro_metric(mc, ma, ki, lm, X=Xt)
    assert a > 0.3
    assert len(diag["components"]) >= 2
    torch.testing.assert_close(D, D.T, atol=1e-5, rtol=1e-5)

    # Row-permutation invariance of D_out (component ordering cannot change cross-component distances)
    perm = torch.from_numpy(rng.permutation(len(mc)))
    inv_perm = torch.argsort(perm)
    Dp, ap, _ = compute_developable_macro_metric(mc[perm], inv_perm[ma], ki, lm[perm], X=Xt)
    assert abs(ap - a) < 1e-4
    torch.testing.assert_close(Dp[inv_perm][:, inv_perm], D, atol=1e-4, rtol=1e-4)

    # Clean 3D Swiss roll retains high alpha when triangle-supported corner edges are preserved.
    tn = rng.uniform(1.5 * math.pi, 4.5 * math.pi, 8000)
    hn = rng.uniform(0.0, 21.0, 8000)
    Xn = np.c_[tn * np.cos(tn), hn, tn * np.sin(tn)] + 0.05 * rng.normal(size=(8000, 3))
    Xnt = torch.from_numpy(((Xn - Xn.mean(0)) / Xn.std()).astype(np.float32))
    mcn, man, _ = density_tempered_seeding(Xnt, n_landmarks=134, alpha=0.5, seed=7, n_lloyd=3)
    _, _, lmn = build_soft_barycenter_weights(Xnt, mcn, k_soft=4)
    _, idxn = NearestNeighbors(n_neighbors=16).fit(Xnt.numpy()).kneighbors(Xnt.numpy())
    _, an, _ = compute_developable_macro_metric(mcn, man, torch.from_numpy(idxn[:, 1:]), lmn, X=Xnt)
    assert an > 0.72, f"Triangle-supported corner edges should preserve high clean-sheet alpha, got {an}"


def test_density_cap_off_center_hotspot_zero_drift_at_stride_gt_1():
    """align_corners=False matches avg_pool2d pixel centers, preventing inward drift of off-center hotspots."""
    rng = np.random.default_rng(0)
    r = 12.0 * np.sqrt(rng.uniform(size=600))
    th = rng.uniform(0.0, 2.0 * math.pi, size=600)
    Y_bg = torch.tensor(np.c_[r * np.cos(th), r * np.sin(th)], dtype=torch.float32)
    bc: dict = {}
    fft_cauchy_repulsion_2d(Y_bg, grid_size=256, box_cache=bc, refresh_box=True)
    ox, oy = float(bc["origin"][0]), float(bc["origin"][1])
    h = float(bc["h"])
    cx = ox + (6 * 8 + 3.5) * h
    cy = oy + (16 * 8 + 3.5) * h
    offs = 0.005 * torch.randn(100, 2, generator=torch.Generator().manual_seed(1))
    Y_hot = torch.tensor([cx, cy]) + torch.cat([offs, -offs], dim=0)
    Y = torch.cat([Y_bg, Y_hot], dim=0)
    Y_out = Y.clone()
    density_cap_step_2d(Y_out, None, dict(bc), 1.0)
    mean_dx = abs(float((Y_out[600:, 0] - Y[600:, 0]).mean()))
    max_d = float((Y_out[600:] - Y[600:]).abs().max())
    # Was 0.069 (0.88x max) under align_corners=True; drops ~100x under align_corners=False.
    assert mean_dx < 0.01 and mean_dx < 0.20 * max(max_d, 1e-6), f"Off-center hotspot drift: mean_dx={mean_dx}, max_d={max_d}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_density_cap_non_contiguous_cuda_tensor():
    """Non-contiguous/transposed CUDA Y must match contiguous Y with zero stride corruption."""
    gen = torch.Generator(device="cuda").manual_seed(5)
    buf = torch.randn(2, 1000, generator=gen, device="cuda", dtype=torch.float32) * 5.0
    buf[:, 500:] = 0.05 * torch.randn(2, 500, generator=gen, device="cuda", dtype=torch.float32)
    Y_c = buf.T.contiguous().clone()
    buf_nc = buf.clone()
    Y_nc = buf_nc.T
    assert not Y_nc.is_contiguous()
    bc_c: dict = {}; bc_nc: dict = {}
    fft_cauchy_repulsion_2d(Y_c, grid_size=128, box_cache=bc_c, refresh_box=True)
    fft_cauchy_repulsion_2d(Y_nc, grid_size=128, box_cache=bc_nc, refresh_box=True)
    density_cap_step_2d(Y_c, None, bc_c, 1.0)
    density_cap_step_2d(Y_nc, None, bc_nc, 1.0)
    torch.testing.assert_close(Y_nc, Y_c, atol=1e-5, rtol=1e-5)


def test_stream_and_phase_b_density_cap_single_step_parity():
    """Megascale stream_density_cap_2d and Phase-B density_cap_step_2d share the exact same single-step law."""
    from meridian.primitives import robust_quantile_bounds

    rng = np.random.default_rng(19)
    Y = np.vstack([
        rng.normal(0.0, 10.0, size=(2000, 2)),
        rng.normal(0.0, 0.2, size=(2000, 2)),
    ]).astype(np.float32)
    G = 64
    q_lo, q_hi = robust_quantile_bounds(torch.from_numpy(Y), q=0.001)
    span = np.maximum((q_hi - q_lo).double().numpy(), 1e-6)
    pad = 0.14 * span + 1e-2
    ox, oy = float(q_lo[0].item() - pad[0]), float(q_lo[1].item() - pad[1])
    width = float(np.max(span + 2.0 * pad))
    h = width / float(G - 1)
    bc = {"G": G, "origin": torch.tensor([ox, oy], dtype=torch.float32), "h": h, "inv_h": 1.0 / h}
    Y_pb = torch.from_numpy(Y.copy())
    # At N=4000, G=64, sqrt(2*N)=89.4 > 64 -> s_star=1.0 (exact single-level stride=1).
    density_cap_step_2d(Y_pb, None, bc, 0.75)
    # On step 1 of semi-implicit proximal iteration (Y == Y_0), delta_ms == delta_pb / (1 + alpha).
    from meridian._cpu import Mesh
    from meridian.primitives import _density_cap_field_2d
    rho0 = Mesh(torch.from_numpy(Y), bc["origin"], bc["inv_h"], G, None, drop_outside=True).grid[:G, :G]
    _, _, _, mt = _density_cap_field_2d(rho0)
    alpha = (math.pi * 1000.0 * float(mt.item())) / (4.0 * 15.0 * float(rho0.sum().item()))
    Y_ms = stream_density_cap_2d(Y, 0.75, torch.device("cpu"), atlas_size=1000, k_neighbors=15, max_steps=1)
    assert float(np.abs(Y_ms - Y).max()) > 1e-4
    np.testing.assert_allclose((Y_ms - Y) * (1.0 + alpha), Y_pb.numpy() - Y, atol=2e-5, rtol=5e-4)


def test_density_cap_outlier_immunity_and_scale_free_collinearity():
    """Extreme out-of-box outliers must not inflate the in-box density threshold."""
    rng = np.random.default_rng(31)
    Y_clean = np.vstack([
        rng.normal(0.0, 5.0, size=(4000, 2)),
        rng.normal(0.0, 0.1, size=(1000, 2)),
    ]).astype(np.float32)
    Y_out = Y_clean.copy()
    Y_out[0] = [5000.0, 5000.0]
    bc0: dict = {}; bc1: dict = {}
    t0 = torch.from_numpy(Y_clean.copy()); t1 = torch.from_numpy(Y_out.copy())
    fft_cauchy_repulsion_2d(t0, grid_size=128, box_cache=bc0, refresh_box=True)
    fft_cauchy_repulsion_2d(t1, grid_size=128, box_cache=bc1, refresh_box=True)
    density_cap_step_2d(t0, None, bc0, 1.0)
    density_cap_step_2d(t1, None, bc1, 1.0)
    d0 = (t0[1:] - torch.from_numpy(Y_clean[1:])).norm().item()
    d1 = (t1[1:] - torch.from_numpy(Y_out[1:])).norm().item()
    assert abs(d1 - d0) / max(d0, 1e-6) < 0.02, f"Outlier shifted bulk cap displacement: {d0} vs {d1}"

    Y_tiny = (Y_clean * 1e-4).astype(np.float32)
    Y_tiny_out = stream_density_cap_2d(Y_tiny, 1.0, torch.device("cpu"), atlas_size=500, max_steps=2)
    assert np.isfinite(Y_tiny_out).all()

    from meridian.primitives import _density_cap_field_2d
    for rho_test in (torch.zeros((16, 16)), torch.ones((16, 16))):
        dx0, dy0, p0, m0 = _density_cap_field_2d(rho_test, m_max_override=0.0)
        assert torch.isfinite(dx0).all() and float(dx0.abs().max()) == 0.0 and float(p0.abs().max()) == 0.0


def test_megascale_polish_zero_exact_replay_and_cap_moves_points():
    from meridian.megascale import project_atlas

    rng = np.random.default_rng(23)
    ctrs = rng.normal(0.0, 6.0, size=(4, 16))
    X = np.vstack([c + 0.3 * rng.normal(size=(500, 16)) for c in ctrs]).astype(np.float32)
    m0 = MERIDIAN(seed=42, device="cpu", n_ivf=24, n_macro=12, n_epochs=40)
    fit_meridian_megascale(m0, X, atlas_size=300, n_polish_epochs=0, chunk_size=512)
    Y_proj = project_atlas(m0, X, chunk_size=512, diagnostics=False)["Y"]
    np.testing.assert_allclose(m0.embedding_, Y_proj, atol=1e-5, rtol=1e-5)

    Y_capped = stream_density_cap_2d(m0.embedding_, 1.0, torch.device("cpu"), atlas_size=300, max_steps=64)
    assert int((np.abs(Y_capped - m0.embedding_).max(axis=1) > 1e-5).sum()) > 100


def test_geodesic_zero_alpha_exact_ambient():
    from meridian.geodesic import compute_developable_macro_metric
    from meridian.primitives import build_soft_barycenter_weights, density_tempered_seeding
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(41)
    X = rng.normal(size=(1500, 30)).astype(np.float32)
    Xt = torch.from_numpy((X - X.mean(0)) / X.std())
    mc, ma, _ = density_tempered_seeding(Xt, n_landmarks=48, alpha=0.5, seed=0, n_lloyd=3)
    _, _, lm = build_soft_barycenter_weights(Xt, mc, k_soft=4)
    _, idx = NearestNeighbors(n_neighbors=16).fit(Xt.numpy()).kneighbors(Xt.numpy())
    D, a, _ = compute_developable_macro_metric(mc, ma, torch.from_numpy(idx[:, 1:]), lm, X=Xt)
    assert a == 0.0
    torch.testing.assert_close(D, torch.cdist(mc, mc, compute_mode="donot_use_mm_for_euclid_dist"), atol=1e-5, rtol=1e-5)


def test_row_and_column_shuffle_invariance_and_gaussian_null():
    """Input row/column shuffles preserve the 2D layout and isotropic Gaussian null triggers 0 alpha."""
    from scipy.linalg import orthogonal_procrustes

    def _proc_r2(A, B):
        A = A.astype(np.float64) - A.mean(0); B = B.astype(np.float64) - B.mean(0)
        A /= max(np.linalg.norm(A), 1e-12); B /= max(np.linalg.norm(B), 1e-12)
        R, _ = orthogonal_procrustes(B, A)
        return float(max(0.0, 1.0 - np.sum((A - B @ R) ** 2)))

    rng = np.random.default_rng(101)
    ctrs = rng.normal(0.0, 6.0, size=(5, 24))
    X = np.vstack([c + 0.6 * rng.normal(size=(160, 24)) for c in ctrs]).astype(np.float32)
    col_p = rng.permutation(X.shape[1])
    row_p = rng.permutation(X.shape[0])

    Y0 = MERIDIAN(seed=42, device="cpu", n_epochs=80).fit_transform(X)
    Yc = MERIDIAN(seed=42, device="cpu", n_epochs=80).fit_transform(X[:, col_p])
    Yr = MERIDIAN(seed=42, device="cpu", n_epochs=80).fit_transform(X[row_p])
    y = np.repeat(np.arange(5), 160)
    C0 = np.vstack([Y0[y == k].mean(0) for k in range(5)])
    Cc = np.vstack([Yc[y == k].mean(0) for k in range(5)])
    Cr = np.vstack([Yr[y[row_p] == k].mean(0) for k in range(5)])
    assert _proc_r2(C0, Cc) > 0.999
    assert _proc_r2(C0, Cr) > 0.995
    assert _proc_r2(Y0, Yc) > 0.99
    assert _proc_r2(Y0[row_p], Yr) > 0.93

    Yp = rng.permutation(len(Y0))
    S0 = stream_density_cap_2d(Y0, 1.0, torch.device("cpu"), atlas_size=200, max_steps=16)
    Sp = stream_density_cap_2d(Y0[Yp], 1.0, torch.device("cpu"), atlas_size=200, max_steps=16)
    np.testing.assert_allclose(Sp, S0[Yp], atol=1e-4, rtol=1e-4)

    for s in (0, 1, 2):
        Xg = np.random.default_rng(s).normal(size=(1200, 40)).astype(np.float32)
        mg = MERIDIAN(seed=s, device="cpu", n_epochs=40).fit(Xg)
        assert mg.alpha_geo_ == 0.0


def test_density_cap_continuous_across_grid_doubling_threshold():
    """Octave (mipmap) blending removes the step jump across N = 8192 (G_cap = 64 -> 128)."""
    rng = np.random.default_rng(55)
    Y_base = np.vstack([
        rng.normal(0.0, 10.0, size=(6000, 2)),
        rng.normal(2.0, 0.3, size=(2200, 2)),
    ]).astype(np.float32)
    bc: dict = {}
    fft_cauchy_repulsion_2d(torch.from_numpy(Y_base[:8192]), grid_size=256, box_cache=bc, refresh_box=True)
    disps = []
    for n_use in (8190, 8192, 8194):
        Y = torch.from_numpy(Y_base[:n_use].copy())
        density_cap_step_2d(Y, None, dict(bc), 1.0)
        disps.append((Y[:8190] - torch.from_numpy(Y_base[:8190])).numpy())
    ref = max(float(np.linalg.norm(disps[1])), 1e-12)
    assert np.linalg.norm(disps[0] - disps[1]) / ref < 0.01
    assert np.linalg.norm(disps[2] - disps[1]) / ref < 0.01


def test_weighted_lmc_cpu_matches_reference():
    """Numba lmc_grad_bal_cpu with w_row matches the exact weighted PyTorch reference."""
    from meridian._cpu import lmc_grad_bal_cpu

    gen = torch.Generator().manual_seed(71)
    N, L, D = 512, 32, 2
    Y = torch.randn(N, D, generator=gen) * 4.0
    Y_lm = torch.randn(L, D, generator=gen) * 4.0
    w = torch.exp(torch.randn(N, generator=gen) * 0.7)
    w = w * (float(N) / w.sum())
    B = torch.randn(N, L, generator=gen)
    wf2 = (w / float(N * L)).unsqueeze(1)
    B = B - (wf2 * B).sum()
    B = (B / torch.sqrt((wf2 * B.square()).sum() + 1e-12)).contiguous()

    got = lmc_grad_bal_cpu(Y.contiguous(), Y_lm.contiguous(), B, w_row=w)
    diff = Y.unsqueeze(1) - Y_lm.unsqueeze(0)
    R = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)
    A = torch.sqrt(R + 1e-2)
    mu_a = (wf2 * A).sum()
    Ac = A - mu_a
    sig_a = torch.sqrt((wf2 * Ac.square()).sum() + 1e-12)
    rc = (wf2 * Ac * B).sum() / sig_a
    wl = (-(B - rc * (Ac / sig_a)) / float(N * L)) / (2.0 * A * (R + 1e-2))
    ref = (wl.unsqueeze(-1) * diff).sum(dim=1)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-3)


def test_stream_density_cap_adapts_step_cap_for_weak_tether():
    """When atlas_size is small relative to N, default max_steps=None adapts past 256 to reach the same stop as 4000."""
    rng = np.random.default_rng(1)
    Y = np.vstack([
        rng.normal([-20.0, 0.0], 0.02, size=(5000, 2)),
        rng.normal([20.0, 0.0], 0.02, size=(5000, 2)),
        rng.uniform(-25.0, 25.0, size=(2000, 2)),
    ]).astype(np.float32)
    Y_def = stream_density_cap_2d(Y, 1.0, torch.device("cpu"), atlas_size=16, k_neighbors=15)
    Y_4k = stream_density_cap_2d(Y, 1.0, torch.device("cpu"), atlas_size=16, k_neighbors=15, max_steps=4000)
    Y_256 = stream_density_cap_2d(Y, 1.0, torch.device("cpu"), atlas_size=16, k_neighbors=15, max_steps=256)
    assert np.isfinite(Y_def).all()
    assert np.array_equal(Y_def, Y_4k)
    assert not np.array_equal(Y_def, Y_256)


def test_stream_density_cap_handles_nonfinite_tol_cell():
    """tol_cell=inf must not raise math domain error; returns after the first two steps."""
    rng = np.random.default_rng(91)
    Y = np.vstack([rng.normal(0.0, 10.0, (500, 2)), rng.normal(0.0, 0.2, (500, 2))]).astype(np.float32)
    out = stream_density_cap_2d(Y, 1.0, torch.device("cpu"), atlas_size=100, tol_cell=float("inf"))
    assert np.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_rfft_spec_2d_cuda_matches_pytorch_reference():
    """Fused rfft_spec_2d_cuda matches PyTorch spectral multiply and Parseval z_raw on both row- and col-major layouts."""
    from meridian._opt_cuda import rfft_spec_2d_cuda

    gen = torch.Generator(device="cuda").manual_seed(19)
    for G in (64, 128):
        G2 = 2 * G
        rho = torch.randn(G2, G2, device="cuda", generator=gen)
        ker = torch.randn(3, G2, G2, device="cuda", generator=gen)
        kf = torch.fft.rfft2(ker)
        for rf in (torch.fft.rfft2(rho), torch.fft.rfft2(rho.unsqueeze(0))[0]):
            sp = torch.empty((2, G2, G + 1), device="cuda", dtype=rf.dtype)
            zr = torch.empty(1, device="cuda", dtype=torch.float64)
            assert rfft_spec_2d_cuda(rf, kf, sp, zr)
            pw = (rf.real.square() + rf.imag.square()) * kf[0].real
            z_ref = float(2.0 * pw.sum() - pw[:, 0].sum() - pw[:, G].sum())
            s_ref = rf.unsqueeze(0) * kf[1:]
            assert abs(float(zr[0]) - z_ref) / max(abs(z_ref), 1.0) < 1e-5
            assert float((sp - s_ref).abs().max() / s_ref.abs().max().clamp_min(1e-6)) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_density_cap_reuse_rho_and_fft_box_cache_and_fallback(monkeypatch):
    """reuse_rho=True matches False when Y is unchanged; cached FFT matches no-cache; gather fallback works."""
    import meridian._opt_cuda as oc

    gen = torch.Generator(device="cuda").manual_seed(31)
    Y = torch.cat([torch.randn(1000, 2, device="cuda", generator=gen) * 8.0,
                   torch.randn(1000, 2, device="cuda", generator=gen) * 0.2], dim=0)
    bc: dict = {}
    g_cached, z_cached = fft_cauchy_repulsion_2d(Y, grid_size=128, box_cache=bc, refresh_box=True)
    g_nocache, z_nocache = fft_cauchy_repulsion_2d(Y, grid_size=128, box_cache=None, refresh_box=True)
    assert float((g_cached - g_nocache).norm() / g_nocache.norm().clamp_min(1e-12)) < 1e-5
    assert abs(float(z_cached) - float(z_nocache)) / max(abs(float(z_nocache)), 1e-12) < 1e-5

    Ya = Y.clone(); Yb = Y.clone()
    density_cap_step_2d(Ya, None, bc, 1.0, reuse_rho=True)
    density_cap_step_2d(Yb, None, bc, 1.0, reuse_rho=False)
    torch.testing.assert_close(Ya, Yb, atol=1e-6, rtol=1e-6)

    g_ref = g_cached.clone()
    monkeypatch.setattr(oc, "cic_gather_2d_z_cuda", lambda *a, **k: False)
    monkeypatch.setattr(oc, "cic_gather_2d_cuda", lambda *a, **k: False)
    g_fb, z_fb = fft_cauchy_repulsion_2d(Y, grid_size=128, box_cache=bc, refresh_box=False)
    assert float((g_fb - g_ref).norm() / g_ref.norm().clamp_min(1e-12)) < 1e-5
