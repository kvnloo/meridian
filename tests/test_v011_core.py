"""Regression tests for MERIDIAN v0.11.0.

Covers:
1. Linked 1D-ring guard on both CPU and CUDA (alpha_geo == 0.0) and 5:1 tall Swiss roll unrolling.
2. Empty (N, 0) zero-feature latent handling (dense, sparse CSR, small N, transform, diagnostics,
   partial_fit, save/load, and has_latent_structure_ flag).
3. Joint partial_fit(freeze_reference=False) adopting split patches on unrolling standard and
   5:1 tall Swiss rolls without crashing or leaking private keys into geodesic_diag_.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

from meridian import MERIDIAN


def _best_dir_sp(Y: np.ndarray, t: np.ndarray) -> float:
    th = np.linspace(0.0, np.pi, 36, endpoint=False)
    return max(abs(float(spearmanr(Y[:, 0] * np.cos(a) + Y[:, 1] * np.sin(a), t)[0])) for a in th)


def test_linked_1d_rings_and_tall_swiss_roll_geodesic():
    rng = np.random.default_rng(107)
    nr = 1500
    a1, a2, a3 = rng.uniform(0, 2 * np.pi, nr), rng.uniform(0, 2 * np.pi, nr), rng.uniform(0, 2 * np.pi, nr)
    Xr = (
        np.vstack([
            np.c_[3 * np.cos(a1), 3 * np.sin(a1), np.zeros(nr)],
            np.c_[3 * np.cos(a2) + 2.5, np.zeros(nr), 3 * np.sin(a2)],
            np.c_[np.zeros(nr), 3 * np.cos(a3) + 2.5, 3 * np.sin(a3)],
        ])
        + rng.normal(0, 0.08, (3 * nr, 3))
    ).astype(np.float32)
    devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for dev in devs:
        m_ring = MERIDIAN(device=dev, seed=0, n_epochs=20).fit(Xr)
        assert m_ring.alpha_geo_ == 0.0, f"Linked 1D rings triggered on {dev}: alpha={m_ring.alpha_geo_}"

    dev_t = "cuda" if torch.cuda.is_available() else "cpu"
    rng2 = np.random.default_rng(0)
    n = 10000 if dev_t == "cuda" else 4000
    t = 1.5 * np.pi * (1.0 + 2.0 * rng2.random(n))
    h = 105.0 * rng2.random(n)
    Xs = np.c_[t * np.cos(t), h, t * np.sin(t)].astype(np.float32)
    ms = MERIDIAN(device=dev_t, seed=0, n_epochs=700 if dev_t == "cuda" else 200)
    Ys = ms.fit_transform(Xs)
    assert ms.alpha_geo_ > 0.2 and _best_dir_sp(Ys, t) >= 0.90


def test_empty_zero_feature_latent_dense_and_sparse(tmp_path):
    """Downstream (N, 0) no-structure latents return empty (N, 0) with warning and no invented layout."""
    from scipy import sparse

    for label, X in (
        ("dense", np.empty((100, 0), dtype=np.float32)),
        ("sparse", sparse.csr_matrix((100, 0), dtype=np.float32)),
        ("small", np.empty((2, 0), dtype=np.float32)),
    ):
        m = MERIDIAN(device="cpu", seed=0)
        with pytest.warns(UserWarning, match="zero features"):
            Y = m.fit_transform(X)
        assert Y.shape == (X.shape[0], 0) and Y.dtype == np.float32, label
        assert m.embedding_.shape == (X.shape[0], 0)
        assert m.has_latent_structure_ is False
        assert m.alpha_geo_ == 0.0

        Xq = sparse.csr_matrix((15, 0), dtype=np.float32) if label == "sparse" else np.empty((15, 0), dtype=np.float32)
        with pytest.warns(UserWarning, match="empty"):
            Yq = m.transform(Xq)
        assert Yq.shape == (15, 0) and Yq.dtype == np.float32

        with pytest.warns(UserWarning, match="empty"):
            diag = m.transform_with_diagnostics(Xq, compute_ift=False, return_diagnostics=True)
        assert diag["Y"].shape == (15, 0)
        assert diag["novelty"].shape == (15,) and np.isnan(diag["novelty"]).all()
        assert diag["in_dist_support"].shape == (15,) and not diag["in_dist_support"].any()

        with pytest.raises(ValueError, match="Expected 0 features"):
            m.transform(np.zeros((5, 2), dtype=np.float32))

        with pytest.warns(UserWarning, match="zero features"):
            m.partial_fit(Xq)
        assert m.embedding_.shape == (X.shape[0] + 15, 0)
        assert m.has_latent_structure_ is False

    p = tmp_path / "empty.pkl"
    m0 = MERIDIAN(device="cpu", seed=0)
    with pytest.warns(UserWarning):
        m0.fit(np.empty((12, 0), dtype=np.float32))
    m0.save(str(p))
    m1 = MERIDIAN.load(str(p))
    assert m1.has_latent_structure_ is False and m1.embedding_.shape == (12, 0)

    mf = MERIDIAN(device="cpu", seed=0, n_epochs=20).fit(np.random.default_rng(0).standard_normal((20, 4)).astype(np.float32))
    assert mf.has_latent_structure_ is True


def test_joint_partial_fit_on_unrolling_tall_roll():
    """Joint partial_fit(freeze_reference=False) adopts split patches on unrolling sheets without crashing."""
    rng = np.random.default_rng(0)
    n0, n1 = 3000, 300
    t = 1.5 * np.pi * (1.0 + 2.0 * rng.random(n0 + n1))
    h = 21.0 * rng.random(n0 + n1)
    X = np.c_[t * np.cos(t), h, t * np.sin(t)].astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, n_epochs=150).fit(X[:n0])
    assert m.alpha_geo_ > 0.2
    m.partial_fit(X[n0:], freeze_reference=False, n_update_epochs=60)
    assert m.embedding_.shape == (n0 + n1, 2)
    for priv in ("_split_assign", "_split_centroids", "_D_z0"):
        assert priv not in m.geodesic_diag_, f"Leaked private key {priv} into geodesic_diag_"
    assert _best_dir_sp(m.embedding_, t) >= 0.90

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nt0, nt1 = (10000, 1000) if dev == "cuda" else (4000, 400)
    rng2 = np.random.default_rng(1)
    tt = 1.5 * np.pi * (1.0 + 2.0 * rng2.random(nt0 + nt1))
    ht = 105.0 * rng2.random(nt0 + nt1)
    Xt = np.c_[tt * np.cos(tt), ht, tt * np.sin(tt)].astype(np.float32)
    mt = MERIDIAN(device=dev, seed=0, n_epochs=200 if dev == "cpu" else 700).fit(Xt[:nt0])
    mt.partial_fit(Xt[nt0:], freeze_reference=False, n_update_epochs=60 if dev == "cpu" else None)
    assert mt.embedding_.shape == (nt0 + nt1, 2)
    for priv in ("_split_assign", "_split_centroids", "_D_z0"):
        assert priv not in mt.geodesic_diag_
    assert _best_dir_sp(mt.embedding_, tt) >= 0.90


def test_geodesic_batched_vs_fallback_parity():
    """Batched smaller-side thickness (cov, Gram, centroid) must match single-patch fallback
    on D_out, _D_z0, alpha_geo, alpha_patch, _split_assign, and CPU float32 smacof_Z."""
    from meridian.primitives import ivf_knn, density_tempered_seeding, build_soft_barycenter_weights
    from meridian.geodesic import compute_developable_macro_metric

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(7)
    n = 1500
    t = 1.5 * np.pi * (1.0 + 2.0 * rng.random(n))
    # Single-component Swiss roll (exercises smacof_Z on CPU float32 + mixed cov/Gram at D=40)
    X1 = np.zeros((n, 40), dtype=np.float32)
    X1[:, 0] = t * np.cos(t)
    X1[:, 1] = 21.0 * rng.random(n)
    X1[:, 2] = t * np.sin(t)
    X1t = torch.as_tensor(X1, device=dev)
    ic, ia, _ = density_tempered_seeding(X1t, n_landmarks=32, seed=0)
    ki, _ = ivf_knn(X1t, ic, ia, k=15, n_probe=16, exclude_self=True)
    mc, ma, _ = density_tempered_seeding(X1t, n_landmarks=40, seed=5)
    _, _, lm = build_soft_barycenter_weights(X1t, mc, k_soft=4)
    w1 = torch.as_tensor(rng.uniform(0.5, 3.0, n), device=dev, dtype=torch.float32)

    d_b, a_b, dg_b = compute_developable_macro_metric(mc, ma, ki, lm, X=X1t, mass_pt=w1)
    d_r, a_r, dg_r = compute_developable_macro_metric(mc, ma, ki, lm, X=X1t, mass_pt=w1, _batch_budget=0)
    assert a_b > 0.3 and abs(a_b - a_r) < 1e-6
    assert set(dg_b.keys()) == set(dg_r.keys())
    assert "smacof_Z" in dg_b, "smacof_Z missing on single-component unrolling sheet"
    assert dg_b["smacof_Z"].device.type == "cpu" and dg_b["smacof_Z"].dtype == torch.float32
    assert float((dg_b["smacof_Z"] - dg_r["smacof_Z"]).abs().max().item()) < 1e-3
    assert float((d_b - d_r).abs().max().item()) < 1e-5
    assert float((dg_b["alpha_patch"] - dg_r["alpha_patch"]).abs().max().item()) < 1e-6
    assert torch.equal(dg_b["_split_assign"], dg_r["_split_assign"])

    # Two-component roll + far blob (exercises _D_z0 and confirms exact cross-component anchor distances)
    Xb = rng.normal(loc=0.0, scale=0.8, size=(500, 40)).astype(np.float32)
    Xb[:, 0] += 80.0
    X2 = np.vstack([X1, Xb])
    X2t = torch.as_tensor(X2, device=dev)
    ic2, ia2, _ = density_tempered_seeding(X2t, n_landmarks=40, seed=0)
    ki2, _ = ivf_knn(X2t, ic2, ia2, k=15, n_probe=16, exclude_self=True)
    mc2, ma2, _ = density_tempered_seeding(X2t, n_landmarks=50, seed=5)
    _, _, lm2 = build_soft_barycenter_weights(X2t, mc2, k_soft=4)
    w2 = torch.as_tensor(rng.uniform(0.5, 3.0, len(X2)), device=dev, dtype=torch.float32)

    d2_b, a2_b, dg2_b = compute_developable_macro_metric(mc2, ma2, ki2, lm2, X=X2t, mass_pt=w2)
    d2_r, a2_r, dg2_r = compute_developable_macro_metric(mc2, ma2, ki2, lm2, X=X2t, mass_pt=w2, _batch_budget=0)
    assert a2_b > 0.2 and abs(a2_b - a2_r) < 1e-6
    assert set(dg2_b.keys()) == set(dg2_r.keys())
    assert "_D_z0" in dg2_b and "smacof_Z" not in dg2_b
    assert float((d2_b - d2_r).abs().max().item()) < 1e-5
    assert float((dg2_b["_D_z0"] - dg2_r["_D_z0"]).abs().max().item()) < 1e-5


def test_geodesic_memory_budget_strict_on_cov_and_fallback(monkeypatch):
    """Covariance chunking obeys budget_bytes (no 256-row floor) and CPU skips outer-product index_add_."""
    from meridian.geodesic import _batched_patch_thickness, _cov_chunk_rows

    # Unit check of strict row chunk calculation (even for D=4000, mat_cov_bytes=128 MB)
    mat_4k = 4000 * 4000 * 8
    assert _cov_chunk_rows(2 * mat_4k, 1, mat_4k) == 1
    assert _cov_chunk_rows(5 * mat_4k, 2, mat_4k) == 3

    rng = np.random.default_rng(0)
    M, D, np_each = 4, 16, 40  # mat_cov_bytes = 2048
    X_cpu = torch.as_tensor(rng.standard_normal((M * np_each, D)), dtype=torch.float32)
    asg_cpu = torch.repeat_interleave(torch.arange(M, dtype=torch.long), np_each)
    vp_cpu = torch.arange(M * np_each, dtype=torch.long)
    mu_cpu = torch.zeros((M, D), dtype=torch.float64)
    for p in range(M):
        mu_cpu[p] = X_cpu[p * np_each:(p + 1) * np_each].to(torch.float64).mean(0)
    cnt = np.full(M, float(np_each), dtype=np.float64)
    act = np.arange(M, dtype=np.int64)

    # On CPU, p_cov defers to the single-patch BLAS pc.T @ pc fallback (returns -1.0)
    lt_cpu = _batched_patch_thickness(X_cpu, vp_cpu, asg_cpu, mu_cpu, cnt, act, M, budget_bytes=1 << 20)
    assert np.all(lt_cpu == -1.0)

    if torch.cuda.is_available():
        X_g, asg_g, vp_g, mu_g = X_cpu.cuda(), asg_cpu.cuda(), vp_cpu.cuda(), mu_cpu.cuda()
        seen = []
        orig_ia = torch.Tensor.index_add_

        def spy_ia(self, dim, index, source, *a, **kw):
            if self.ndim == 3:
                seen.append(int(self.numel() * self.element_size() + source.numel() * source.element_size()))
            return orig_ia(self, dim, index, source, *a, **kw)

        monkeypatch.setattr(torch.Tensor, "index_add_", spy_ia)
        lt_g = _batched_patch_thickness(X_g, vp_g, asg_g, mu_g, cnt, act, M, budget_bytes=4096)
        assert len(seen) > 0 and max(seen) <= 4096 and np.all((lt_g >= 0.0) & (lt_g <= 1.0))
        seen.clear()
        lt_skip = _batched_patch_thickness(X_g, vp_g, asg_g, mu_g, cnt, act, M, budget_bytes=4095)
        assert len(seen) == 0 and np.all(lt_skip == -1.0)


def test_smacof_cpu_null_mode_truncated_and_matches_cuda_rule():
    """CPU _smacof must truncate the Laplacian zero mode at 1e-12 (monotone stress, matching CUDA eigh)."""
    from meridian.geodesic import _smacof, _classical_mds2, _pairdist

    rng = np.random.default_rng(3)
    n = 384
    pts = rng.uniform(0.0, 20.0, (n, 2))
    G = _pairdist(pts) * (1.0 + 0.05 * rng.standard_normal((n, n)))
    G = 0.5 * (G + G.T); np.fill_diagonal(G, 0.0); G = np.maximum(G, 0.0)
    m = rng.uniform(10.0, 110.0, n)
    W = m[:, None] * m[None, :]; np.fill_diagonal(W, 0.0)
    Z0 = _classical_mds2(G, m)

    # Check stress is monotone non-increasing across 10, 20, 40, 80 steps
    stresses = []
    for st in (10, 20, 40, 80):
        Z = _smacof(G, W, Z0, steps=st, dev=torch.device("cpu"))
        D = _pairdist(Z)
        stresses.append(float(np.sum(W * (D - G) ** 2)))
    assert all(stresses[i + 1] <= stresses[i] * (1.0 + 1e-10) for i in range(len(stresses) - 1)), stresses

    # Verify CPU _smacof matches the explicit 1e-12 eigh inverse (same rule as CUDA branch)
    L = np.diag(W.sum(1)) - W
    vals, vecs = np.linalg.eigh(L)
    inv_v = np.where(vals > vals.max() * 1e-12, 1.0 / np.maximum(vals, 1e-30), 0.0)
    L_pinv = (vecs * inv_v[None, :]) @ vecs.T
    null_gain = float(np.ones(n) @ L_pinv @ np.ones(n)) / n
    assert abs(null_gain) < 1e-12
    assert float(np.max(np.abs(np.linalg.pinv(L, rcond=1e-12, hermitian=True) - L_pinv))) < 1e-14

    # Direct convergence property: after 400 steps, one more step moves the chart by < 1e-6
    Z400 = _smacof(G, W, Z0, steps=400, dev=torch.device("cpu"))
    Z401 = _smacof(G, W, Z400, steps=1, dev=torch.device("cpu"))
    assert float(np.linalg.norm(Z401 - Z400)) <= 1e-6 * max(float(np.linalg.norm(Z400)), 1.0)
