"""Exact reference parity tests for v0.12 zero-math-change CUDA kernels and VRAM optimizations."""
from __future__ import annotations

import numpy as np
import pytest
import torch


def test_ivf_knn_and_affinity_exact_parity():
    from meridian.primitives import ivf_knn, calibrate_hybrid_affinities

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    X = torch.as_tensor(rng.standard_normal((1200, 32)), device=dev, dtype=torch.float32)
    ki, kd = ivf_knn(X, None, None, k=15, exclude_self=True)
    # Exact brute-force reference
    d_ref = torch.cdist(X, X)
    d_ref.fill_diagonal_(float("inf"))
    vd, vi = torch.topk(d_ref, k=15, dim=1, largest=False)
    assert torch.allclose(kd, vd, atol=1e-4, rtol=1e-4)
    es, ed, ew, sig = calibrate_hybrid_affinities(ki, kd, k_local=15, perplexity=30.0)
    assert abs(float(ew.sum().item()) - 1.0) < 1e-5
    assert torch.isfinite(sig).all() and (sig > 0).all()
    assert es.shape == ed.shape == ew.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_lmc_col_major_exact_cauchy_and_patch_grad_parity():
    from meridian._opt_cuda import lmc_grad_bal_cuda, exact_cauchy_repulsion_2d_cuda, patch_grad_2d_cuda

    torch.manual_seed(42)
    # 1. Coalesced lmc_grad_bal_cuda (L=300 > 256 tile, weighted and unweighted)
    N, L = 1024, 300
    Y = torch.randn(N, 2, device="cuda", dtype=torch.float32) * 5.0
    Y_lm = torch.randn(L, 2, device="cuda", dtype=torch.float32) * 5.0
    B_tgt = torch.randn(N, L, device="cuda", dtype=torch.float32)
    B_tgt -= B_tgt.mean()
    B_tgt /= B_tgt.std()
    B_tgt_T = B_tgt.T.contiguous()
    s3 = torch.empty(3, device="cuda", dtype=torch.float64)
    for weighted in (False, True):
        w = torch.rand(N, device="cuda", dtype=torch.float32) + 0.2 if weighted else None
        if w is not None:
            w = w * (float(N) / w.sum())
        out_r = torch.empty_like(Y)
        out_c = torch.empty_like(Y)
        assert lmc_grad_bal_cuda(Y, Y_lm, B_tgt, s3, out_r, w_row=w, b_col=False)
        assert lmc_grad_bal_cuda(Y, Y_lm, B_tgt_T, s3, out_c, w_row=w, b_col=True)
        rel = float((out_r - out_c).norm() / out_r.norm().clamp_min(1e-12))
        assert rel < 1e-5, f"lmc b_col mismatch (weighted={weighted}): rel={rel}"

    # 2. Tiled exact_cauchy_repulsion_2d_cuda vs PyTorch GEMM (N=600 > 256, weighted and unweighted)
    Ne = 600
    Ye = torch.randn(Ne, 2, device="cuda", dtype=torch.float32) * 3.0
    f_buf = torch.empty_like(Ye)
    z64 = torch.empty(1, device="cuda", dtype=torch.float64)
    z32 = torch.empty(1, device="cuda", dtype=torch.float32)
    for weighted in (False, True):
        m = torch.rand(Ne, device="cuda", dtype=torch.float32) + 0.1 if weighted else None
        assert exact_cauchy_repulsion_2d_cuda(Ye, 1.0, m, f_buf, z64, z32)
        yn = (Ye * Ye).sum(dim=1)
        r2 = (yn.unsqueeze(1) + yn.unsqueeze(0) - 2.0 * (Ye @ Ye.T)).clamp_min_(0.0)
        K = 1.0 / (1.0 + r2)
        K.fill_diagonal_(0.0)
        Kw = K * (m.unsqueeze(1) * m.unsqueeze(0)) if m is not None else K
        z_ref = Kw.sum().clamp_min(1e-12)
        dK = K * Kw
        F_ref = (dK.sum(dim=1, keepdim=True) * Ye - (dK @ Ye)) * (-4.0 / z_ref)
        rel_f = float((f_buf - F_ref).norm() / F_ref.norm().clamp_min(1e-12))
        rel_z = float((z32.reshape(()) - z_ref).abs() / z_ref)
        assert rel_f < 1e-5 and rel_z < 1e-5, f"exact_cauchy mismatch (w={weighted}): f={rel_f} z={rel_z}"

    # 3. Fused patch_grad_2d_cuda vs PyTorch reference (M=300 > 256)
    M = 300
    zl = torch.randn(M, 2, device="cuda", dtype=torch.float32) * 4.0
    W_p = torch.rand(M, M, device="cuda", dtype=torch.float32)
    W_p = 0.5 * (W_p + W_p.T)
    W_p.fill_diagonal_(0.0)
    W_p /= W_p.sum()
    Bp = torch.randn(M, M, device="cuda", dtype=torch.float32)
    Bp = 0.5 * (Bp + Bp.T)
    Bp -= (W_p * Bp).sum()
    inv_m = (torch.rand(M, 1, device="cuda", dtype=torch.float32) + 0.5).contiguous()
    gz_buf = torch.empty_like(zl)
    ps3 = torch.empty(3, device="cuda", dtype=torch.float64)
    assert patch_grad_2d_cuda(zl, W_p.contiguous(), Bp.contiguous(), inv_m, ps3, gz_buf)
    zn = (zl * zl).sum(dim=1)
    rz_d = torch.sqrt((zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * (zl @ zl.T)).clamp_min_(0.0) + 1e-6)
    az = torch.sqrt(rz_d + 1e-2)
    az_c = az - (W_p * az).sum()
    sz = torch.sqrt((W_p * az_c.square()).sum() + 1e-12)
    rc = (W_p * az_c * Bp).sum() / sz
    wz = (-W_p * (Bp - rc * (az_c / sz))) / (az * (rz_d + 1e-2))
    gz_ref = (wz.sum(dim=1, keepdim=True) * zl - (wz @ zl)) * inv_m
    rel_g = float((gz_buf - gz_ref).norm() / gz_ref.norm().clamp_min(1e-12))
    assert rel_g < 1e-4, f"patch_grad mismatch: rel={rel_g}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_robust_quantile_bounds_topk_exact_parity():
    from meridian.primitives import robust_quantile_bounds
    torch.manual_seed(0)
    for N in (17, 1000, 68579):
        Y = torch.randn(N, 2, device="cuda", dtype=torch.float32) * 100.0
        lo, hi = robust_quantile_bounds(Y, q=0.001)
        rank = 0.001 * (N - 1); idx0 = int(rank); frac = rank - idx0
        lo_r = (1.0 - frac) * torch.kthvalue(Y, idx0 + 1, dim=0).values + frac * torch.kthvalue(Y, idx0 + 2, dim=0).values
        hi_r = (1.0 - frac) * torch.kthvalue(Y, N - idx0, dim=0).values + frac * torch.kthvalue(Y, N - idx0 - 1, dim=0).values
        assert torch.allclose(lo, lo_r, atol=1e-5, rtol=1e-6)
        assert torch.allclose(hi, hi_r, atol=1e-5, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_exact_cauchy_vs_fft1024_at_crossover():
    from meridian.primitives import fft_cauchy_repulsion_2d
    torch.manual_seed(7)
    Y = torch.randn(16384, 2, device="cuda", dtype=torch.float32) * 8.0
    bc_e, bc_f = {}, {}
    ge, ze = fft_cauchy_repulsion_2d(Y, grid_size=1024, box_cache=bc_e, refresh_box=True, exact_small=True)
    gf, zf = fft_cauchy_repulsion_2d(Y, grid_size=1024, box_cache=bc_f, refresh_box=True, exact_small=False)
    assert torch.isfinite(ge).all() and float(ze.item()) > 0
    # Smooth well-spread cloud: G=1024 FFT closely matches exact O(N^2) repulsion at N=16384
    cos = float(torch.nn.functional.cosine_similarity(ge.reshape(1, -1), gf.reshape(1, -1)).item())
    rel_z = abs(float(ze.item()) - float(zf.item())) / float(ze.item())
    assert cos > 0.999 and rel_z < 0.01, f"crossover mismatch: cos={cos}, rel_z={rel_z}"


def test_default_grid_size_resolution_and_save_load(tmp_path):
    import numpy as np
    from meridian import MERIDIAN
    from meridian.meridian import _resolve_grid_size
    assert _resolve_grid_size(None, 2000, False) == 256
    assert _resolve_grid_size(None, 16384, False) == 256
    assert _resolve_grid_size(None, 16385, False) == 512
    assert _resolve_grid_size(None, 2000, True) == 1024
    assert _resolve_grid_size(None, 50000, True) == 1024
    assert _resolve_grid_size(1024, 2000, False) == 1024
    X = np.random.default_rng(0).standard_normal((120, 12)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0).fit(X)
    assert m.grid_size is None
    p = tmp_path / "m.pkl"
    m.save(str(p))
    m2 = MERIDIAN.load(str(p))
    assert m2.grid_size is None
    assert np.allclose(m.transform(X[:10]), m2.transform(X[:10]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_lmc_bcol_rejects_3d_and_graphed_refresh_matches_eager():
    from meridian._opt_cuda import lmc_grad_bal_cuda
    from meridian.primitives import fft_cauchy_repulsion_2d
    Y3 = torch.randn(32, 3, device="cuda", dtype=torch.float32)
    Yl3 = torch.randn(8, 3, device="cuda", dtype=torch.float32)
    Bt = torch.randn(8, 32, device="cuda", dtype=torch.float32)
    assert lmc_grad_bal_cuda(Y3, Yl3, Bt, torch.empty(3, device="cuda", dtype=torch.float64), torch.empty_like(Y3), b_col=True) is False
    torch.manual_seed(3)
    Y = torch.randn(4096, 2, device="cuda", dtype=torch.float32) * 5.0
    bc = {}
    ge, ze = fft_cauchy_repulsion_2d(Y, grid_size=512, box_cache=bc, refresh_box=True, exact_small=False)
    sc = torch.cuda.Stream()
    with torch.cuda.stream(sc):
        fft_cauchy_repulsion_2d(Y, grid_size=512, box_cache=bc, refresh_box=True, exact_small=False)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    out_g, out_z = torch.empty_like(ge), torch.empty((), device="cuda", dtype=ze.dtype)
    with torch.cuda.stream(sc), torch.cuda.graph(g):
        gg, zg = fft_cauchy_repulsion_2d(Y, grid_size=512, box_cache=bc, refresh_box=True, exact_small=False)
        out_g.copy_(gg); out_z.copy_(zg)
    torch.cuda.synchronize()
    Y.mul_(1.7)
    ge2, ze2 = fft_cauchy_repulsion_2d(Y, grid_size=512, box_cache={}, refresh_box=True, exact_small=False)
    g.replay(); torch.cuda.synchronize()
    assert torch.allclose(out_g, ge2, rtol=1e-4, atol=1e-5)
    assert torch.allclose(out_z, ze2, rtol=1e-4, atol=1e-5)
