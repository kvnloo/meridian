"""Tests for v0.16.0 entropy-preserving SNN cosine affinity rescaling."""
import numpy as np
import pytest
import torch
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import roc_auc_score

from meridian import MERIDIAN
from meridian.primitives import (
    _bisect_gaussian_shell,
    _snn_cosine_overlap,
    calibrate_hybrid_affinities,
)


def _make_knn(X, k=20):
    D = squareform(pdist(X)).astype(np.float32)
    np.fill_diagonal(D, np.inf)
    idx = np.argpartition(D, k, axis=1)[:, :k]
    d = np.take_along_axis(D, idx, axis=1)
    ord_r = np.argsort(d, axis=1)
    idx = np.take_along_axis(idx, ord_r, axis=1)
    d = np.take_along_axis(d, ord_r, axis=1)
    return torch.as_tensor(idx, dtype=torch.long), torch.as_tensor(d, dtype=torch.float32)


def test_snn_cosine_cpu_cuda_exact_parity():
    rg = np.random.default_rng(11)
    X = np.vstack([rg.normal(i * 4.0, 1.0, (80, 16)) for i in range(4)]).astype(np.float32)
    idx_c, d_c = _make_knn(X, k=24)
    val_c = torch.ones_like(idx_c, dtype=torch.bool)
    val_c[0, 18:] = False
    val_c[10, 12:] = False
    idx_c_m = idx_c.clone()
    idx_c_m[~val_c] = 9999  # sentinel outside range

    p_c = _bisect_gaussian_shell(d_c, 30.0, valid=val_c)
    s_c = _snn_cosine_overlap(idx_c_m, p_c, valid=val_c)
    u_c, v_c, w_c, sig_c = calibrate_hybrid_affinities(idx_c_m, d_c, k_local=8, valid=val_c)
    assert torch.isfinite(s_c).all() and torch.isfinite(w_c).all() and torch.isfinite(sig_c).all()
    assert abs(float(w_c.sum().item()) - 1.0) < 1e-5
    assert float(s_c[~val_c].abs().max().item()) == 0.0

    if torch.cuda.is_available():
        p_g = _bisect_gaussian_shell(d_c.cuda(), 30.0, valid=val_c.cuda())
        s_g = _snn_cosine_overlap(idx_c_m.cuda(), p_g, valid=val_c.cuda()).cpu()
        u_g, v_g, w_g, sig_g = calibrate_hybrid_affinities(idx_c_m.cuda(), d_c.cuda(), k_local=8, valid=val_c.cuda())
        assert float((s_c - s_g).abs().max().item()) < 1e-5
        assert torch.equal(u_c, u_g.cpu()) and torch.equal(v_c, v_g.cpu())
        assert float((w_c - w_g.cpu()).abs().max().item()) < 1e-5
        assert float((sig_c - sig_g.cpu()).abs().max().item()) < 1e-5


def test_snn_handles_duplicates_isolated_precomputed_and_tiny_n():
    rg = np.random.default_rng(23)
    # Duplicates (d == 0) + isolated zero-overlap component
    X_dup = np.vstack([rg.normal(0.0, 1.0, (60, 10)), np.repeat(np.zeros((1, 10)), 25, axis=0)]).astype(np.float32)
    idx, d = _make_knn(X_dup, k=16)
    u, v, w, sig = calibrate_hybrid_affinities(idx, d, k_local=8)
    assert torch.isfinite(w).all() and torch.isfinite(sig).all()
    assert abs(float(w.sum().item()) - 1.0) < 1e-5

    # Forced isolated node (S_ij == 0) & k_all == 1
    idx_iso = idx.clone(); d_iso = d.clone()
    idx_iso[0, :] = 1; d_iso[0, :] = 1.0
    val_iso = torch.ones_like(idx_iso, dtype=torch.bool)
    val_iso[0, 1:] = False
    u2, v2, w2, sig2 = calibrate_hybrid_affinities(idx_iso, d_iso, k_local=8, valid=val_iso)
    assert torch.isfinite(w2).all() and torch.isfinite(sig2).all()

    u1, v1, w1, sig1 = calibrate_hybrid_affinities(idx[:, :1], d[:, :1], k_local=1)
    assert torch.isfinite(w1).all() and abs(float(w1.sum().item()) - 1.0) < 1e-5

    # Tiny N < 8 and metric="precomputed"
    X_tiny = rg.normal(0.0, 1.0, (6, 5)).astype(np.float32)
    Y_tiny = MERIDIAN(device="cpu", seed=0).fit_transform(X_tiny)
    assert Y_tiny.shape == (6, 2) and np.isfinite(Y_tiny).all()

    D_pre = squareform(pdist(X_dup[:50])).astype(np.float32)
    Y_pre = MERIDIAN(device="cpu", metric="precomputed", seed=0).fit_transform(D_pre)
    assert Y_pre.shape == (50, 2) and np.isfinite(Y_pre).all()


def test_snn_exact_scale_shift_rotation_and_permutation_invariance():
    rg = np.random.default_rng(31)
    X = np.vstack([rg.normal(i * 5.0, 1.0, (60, 12)) for i in range(4)]).astype(np.float32)
    Q, _ = np.linalg.qr(rg.standard_normal((12, 12)))
    X_tr = (100.0 * (X @ Q.astype(np.float32)) + 50.0).astype(np.float32)

    idx0, d0 = _make_knn(X, k=24)
    idx1, d1 = _make_knn(X_tr, k=24)
    u0, v0, w0, sig0 = calibrate_hybrid_affinities(idx0, d0, k_local=8)
    u1, v1, w1, sig1 = calibrate_hybrid_affinities(idx1, d1, k_local=8)
    assert torch.equal(u0, u1) and torch.equal(v0, v1)
    assert float((w0 - w1).abs().max().item()) < 1e-5
    # Raw sigma_loc scales linearly by exact 100.0!
    assert float(((sig1 / sig0.clamp_min(1e-12)) - 100.0).abs().max().item()) < 1e-2

    # Row-permutation invariance of P_ij edge weights
    perm = rg.permutation(len(X))
    inv_p = np.argsort(perm)
    Xp = X[perm]
    idxp, dp = _make_knn(Xp, k=24)
    up, vp, wp, _ = calibrate_hybrid_affinities(idxp, dp, k_local=8)
    # Map edges back to original indices
    d_ref = {(int(a), int(b)): float(w) for a, b, w in zip(u0, v0, w0)}
    d_prm = {(int(perm[int(a)]), int(perm[int(b)])): float(w) for a, b, w in zip(up, vp, wp)}
    assert set(d_ref.keys()) == set(d_prm.keys())
    max_pdiff = max(abs(d_ref[k] - d_prm[k]) for k in d_ref)
    assert max_pdiff < 1e-5


def test_snn_preserves_ood_novelty_and_zero_drift_transform():
    rg = np.random.default_rng(47)
    X_ref = np.vstack([rg.normal(i * 6.0, 1.0, (120, 12)) for i in range(4)]).astype(np.float32)
    X_in = np.vstack([rg.normal(i * 6.0, 1.0, (30, 12)) for i in range(4)]).astype(np.float32)
    X_ood = rg.normal(30.0, 1.0, (120, 12)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0).fit(X_ref)
    y_ref_before = m.embedding_.copy()
    res = m.transform_with_diagnostics(np.vstack([X_in, X_ood]), compute_ift=False)
    assert np.array_equal(m.embedding_, y_ref_before)  # exact zero drift
    y_true = np.array([0] * len(X_in) + [1] * len(X_ood))
    auroc = roc_auc_score(y_true, res["novelty"])
    assert auroc > 0.98


def test_snn_extreme_scale_1e35_and_1e_minus_35_finite_and_invariant():
    rg = np.random.default_rng(73)
    X = np.vstack([rg.normal(i * 4.0, 1.0, (50, 10)) for i in range(3)]).astype(np.float32)
    idx, d_base = _make_knn(X, k=20)
    u0, v0, w0, _ = calibrate_hybrid_affinities(idx, d_base, k_local=8)
    for scale in (1e35, 1e-35):
        u1, v1, w1, sig1 = calibrate_hybrid_affinities(idx, (d_base.double() * scale).float(), k_local=8)
        assert torch.isfinite(w1).all() and torch.isfinite(sig1).all()
        assert torch.equal(u0, u1) and torch.equal(v0, v1)
        assert float((w0 - w1).abs().max().item()) < 1e-5
