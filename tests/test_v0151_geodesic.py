"""Tests for v0.15.1 selective parent splitting and geodesic speedups."""
import numpy as np
from scipy.stats import spearmanr
from meridian import MERIDIAN


def test_selective_parent_splitting_keeps_mixed_sheet_plus_cloud_compact():
    """Mixed Swiss roll (3k) + distant 10D Gaussian cloud (12k): unrolls the roll while keeping M_eff compact."""
    rg = np.random.default_rng(17)
    n_roll, n_cloud = 3000, 12000
    t = 1.5 * np.pi * (1.0 + 2.0 * rg.random(n_roll))
    h = 21.0 * rg.random(n_roll)
    roll = np.zeros((n_roll, 10), dtype=np.float32)
    roll[:, 0] = t * np.cos(t)
    roll[:, 1] = h
    roll[:, 2] = t * np.sin(t)
    # Place a distant 10D Gaussian cloud far from the roll (its parents have alpha == 0 and stay unsplit)
    cloud = (rg.normal(0.0, 3.0, (n_cloud, 10)) + np.array([80.0] + [0.0] * 9)).astype(np.float32)
    X = np.vstack([roll, cloud])
    m = MERIDIAN(device="cpu", seed=0, n_epochs=200).fit(X)
    assert m.geodesic_diag_["alpha_geo"] > 0.05
    # Effective patch count must stay close to default M_macro (~184) and well below 512!
    m_eff = int(m.geodesic_diag_["alpha_patch"].numel())
    assert m_eff < 215, f"Selective splitting failed to collapse non-unrolling parents: m_eff={m_eff}"
    # Verify the Swiss roll itself cleanly unrolled!
    Y_roll = m.embedding_[:n_roll]
    # Project onto dominant direction along the roll
    yc = Y_roll - Y_roll.mean(0)
    _, _, vt = np.linalg.svd(yc, full_matrices=False)
    sp = max(abs(spearmanr(t, yc @ vt[0]).statistic), abs(spearmanr(t, yc @ vt[1]).statistic))
    assert sp > 0.90, f"Swiss roll in mixed cloud failed to unroll cleanly: sp={sp:.4f}"


def test_centroid_1d_deficit_handles_1d_features_cpu_and_cuda():
    """Regression test: D_x == 1 must return 1.0 cleanly on both CPU and CUDA without IndexError."""
    import torch
    from scipy.sparse import csr_matrix
    from meridian.geodesic import _centroid_1d_deficit

    n = 16
    u = np.arange(n - 1)
    v = np.arange(1, n)
    sub = csr_matrix((np.ones(2 * (n - 1)), (np.r_[u, v], np.r_[v, u])), shape=(n, n))
    pts1 = np.linspace(0.0, 10.0, n, dtype=np.float64)[:, None]
    assert _centroid_1d_deficit(pts1, sub) == 1.0
    if torch.cuda.is_available():
        pts1_t = torch.as_tensor(pts1, device="cuda", dtype=torch.float64)
        assert _centroid_1d_deficit(pts1, sub, mu_c_t=pts1_t) == 1.0


def test_centroid_1d_deficit_cuda_f32_f64_parity():
    import pytest, torch
    from scipy.sparse import csr_matrix
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from meridian.geodesic import _centroid_1d_deficit
    n = 64
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    mu32 = np.column_stack([np.cos(th), np.sin(th), np.zeros(n)]).astype(np.float32)
    mu64 = mu32.astype(np.float64)
    u = np.arange(n, dtype=np.int64); v = (u + 1) % n
    rows = np.concatenate([u, v]); cols = np.concatenate([v, u])
    sub = csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n, n))
    g_cpu = _centroid_1d_deficit(mu64, sub, None)
    g_c32 = _centroid_1d_deficit(mu32, sub, torch.as_tensor(mu32, device="cuda"))
    g_c64 = _centroid_1d_deficit(mu64, sub, torch.as_tensor(mu64, device="cuda"))
    assert abs(g_c32 - g_cpu) < 1e-4 and abs(g_c64 - g_cpu) < 1e-6
