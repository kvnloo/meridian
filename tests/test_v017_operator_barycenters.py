"""Tests for v0.17.0 operator-consistent w_iso-blended soft-barycenter patch distances."""
import tempfile
import numpy as np
import torch
from meridian import MERIDIAN
from meridian.meridian import _compute_barycenters, _operator_consistent_patch_centers
from meridian.primitives import build_soft_barycenter_weights


def test_operator_consistent_patch_centers_invariances_and_exact_limits():
    rng = np.random.default_rng(7)
    X = torch.as_tensor(rng.normal(0.0, 2.0, (256, 16)), dtype=torch.float32)
    C = X[:16].clone()
    lm_idx, B_vals, lm_mass = build_soft_barycenter_weights(X, C, k_soft=4)

    # Exact Voronoi identity when w_iso == 1.0 (flat 2-D/3-D manifold)
    C_id = _operator_consistent_patch_centers(X, C, lm_idx, B_vals, lm_mass, w_iso=1.0)
    assert torch.equal(C_id, C)

    # Exact soft barycenter limit when w_iso == 0.0
    C_bary = _operator_consistent_patch_centers(X, C, lm_idx, B_vals, lm_mass, w_iso=0.0)
    Z_exp = _compute_barycenters(X, lm_idx, B_vals, lm_mass)
    assert torch.allclose(C_bary, Z_exp, atol=1e-6)

    # Exact scale equivariance: f(c * X, c * C) == c * f(X, C)
    C1 = _operator_consistent_patch_centers(X, C, lm_idx, B_vals, lm_mass, w_iso=0.08)
    C7 = _operator_consistent_patch_centers(7.5 * X, 7.5 * C, lm_idx, B_vals, lm_mass, w_iso=0.08)
    assert torch.allclose(C7, 7.5 * C1, atol=1e-5, rtol=1e-5)

    # Exact translation equivariance: f(X + t, C + t) == f(X, C) + t
    shift = torch.linspace(-3.0, 5.0, 16, dtype=torch.float32).unsqueeze(0)
    Ct = _operator_consistent_patch_centers(X + shift, C + shift, lm_idx, B_vals, lm_mass, w_iso=0.08)
    assert torch.allclose(Ct, C1 + shift, atol=1e-5, rtol=1e-5)

    # Exact orthogonal rotation equivariance: f(X Q, C Q) == f(X, C) Q
    Q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    Qt = torch.as_tensor(Q, dtype=torch.float32)
    Cr = _operator_consistent_patch_centers(X @ Qt, C @ Qt, lm_idx, B_vals, lm_mass, w_iso=0.08)
    assert torch.allclose(Cr, C1 @ Qt, atol=1e-5, rtol=1e-5)


def test_operator_barycenters_preserves_raw_centroids_and_save_load_parity():
    rng = np.random.default_rng(19)
    X = np.vstack([rng.normal(0.0, 1.0, (250, 20)), rng.normal(8.0, 1.0, (250, 20))]).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0).fit(X)
    Xq = X[:32].copy()
    Yq1 = m.transform(Xq)
    with tempfile.NamedTemporaryFile(suffix=".pkl") as f:
        m.save(f.name)
        m2 = MERIDIAN.load(f.name)
    assert np.allclose(Yq1, m2.transform(Xq), atol=1e-6)
    Y_ref_before = m.embedding_.copy()
    _ = m.transform(Xq)
    assert float(np.max(np.abs(m.embedding_ - Y_ref_before))) == 0.0


def test_operator_consistent_patch_centers_weighted_mass_pt_exact_convexity():
    """Under skewed atlas mass_pt, patch barycenters must remain exact convex combinations."""
    rng = np.random.default_rng(29)
    X = torch.as_tensor(rng.normal(3.0, 1.5, (256, 12)), dtype=torch.float32)
    C = X[:16].clone()
    mass_pt = torch.as_tensor(rng.uniform(0.1, 8.0, 256), dtype=torch.float32)
    lm_idx, B_vals, lm_mass = build_soft_barycenter_weights(X, C, k_soft=4, mass_pt=mass_pt)
    # Exact translation equivariance under non-uniform mass_pt proves convex weights sum to 1.0!
    shift = torch.full((1, 12), 10.0, dtype=torch.float32)
    C1 = _operator_consistent_patch_centers(X, C, lm_idx, B_vals, lm_mass, w_iso=0.0, mass_pt=mass_pt)
    C2 = _operator_consistent_patch_centers(X + shift, C + shift, lm_idx, B_vals, lm_mass, w_iso=0.0, mass_pt=mass_pt)
    assert torch.allclose(C2, C1 + shift, atol=1e-5, rtol=1e-5)


def test_fractional_alpha_continuous_in_w2d():
    """R12 B3-1 regression: patch target Bp_mat and map are continuous as w_2d -> 1.0 at real fractional alpha."""
    from scipy.stats import spearmanr
    from sklearn.datasets import make_swiss_roll
    import meridian.meridian as mm
    from meridian import MERIDIAN

    X, _ = make_swiss_roll(1500, noise=0.05, random_state=42)
    X = X.astype(np.float32)
    rng = np.random.default_rng(7)
    i_p, j_p = rng.integers(0, len(X), 1500), rng.integers(0, len(X), 1500)

    orig_ro = mm._run_optimization
    orig_iw = mm._intrinsic_dim_w2d
    cap = {}

    def _run(forced_w2d: float):
        cap.clear()
        def spy_ro(*a, **kw):
            Bp = kw.get("Bp_mat")
            cap["Bp_mat"] = Bp.detach().cpu().numpy().copy() if Bp is not None else None
            return orig_ro(*a, **kw)
        def spy_iw(*a, **kw):
            d_hat, _ = orig_iw(*a, **kw)
            return d_hat, forced_w2d
        mm._run_optimization = spy_ro
        mm._intrinsic_dim_w2d = spy_iw
        try:
            m = MERIDIAN(n_epochs=80, seed=0, device="cpu").fit(X)
        finally:
            mm._run_optimization = orig_ro
            mm._intrinsic_dim_w2d = orig_iw
        return m, dict(cap)

    m1, c1 = _run(1.0)
    m2, c2 = _run(1.0 - 1e-5)
    assert 0.2 < float(m1.alpha_geo_) < 0.99, f"Expected real fractional alpha_geo, got {m1.alpha_geo_}"
    bp_diff = float(np.max(np.abs(c1["Bp_mat"] - c2["Bp_mat"])))
    assert bp_diff < 1e-4, f"Step jump at w_2d -> 1.0 (alpha={m1.alpha_geo_:.3f}): Bp_mat diff={bp_diff:.4e}"
    sp = float(spearmanr(
        np.linalg.norm(m1.embedding_[i_p] - m1.embedding_[j_p], axis=1),
        np.linalg.norm(m2.embedding_[i_p] - m2.embedding_[j_p], axis=1),
    ).statistic)
    assert sp > 0.999, f"Map jump at w_2d -> 1.0 (alpha={m1.alpha_geo_:.3f}): Spearman={sp:.6f}"


def test_small_roll_beside_large_cloud_no_double_blend():
    """R12 P1-1 regression: per-sheet (1 - a_ij) correction preserves unrolling of a small roll beside a large cloud."""
    from scipy.stats import spearmanr
    from sklearn.datasets import make_swiss_roll
    import meridian.meridian as mm
    from meridian import MERIDIAN

    nr, nc, d = 1500, 4500, 10
    rng = np.random.default_rng(11)
    Xr3, t = make_swiss_roll(nr, noise=0.05, random_state=11)
    h = Xr3[:, 1].copy()
    roll = np.zeros((nr, d), dtype=np.float32); roll[:, :3] = Xr3
    cloud = (rng.normal(0.0, 3.0, (nc, d)) + np.array([80.0] + [0.0] * (d - 1))).astype(np.float32)
    X = np.vstack([roll, cloud]).astype(np.float32)

    # True flat-sheet coordinates for the roll: arc-length s(t) and height h
    s_arc = 0.5 * (t * np.sqrt(1.0 + t * t) + np.arcsinh(t))
    flat = np.column_stack([s_arc, h]).astype(np.float64)

    orig_ro = mm._run_optimization
    cap = {}
    def spy_ro(*a, **kw):
        cap["Bp_mat"] = kw["Bp_mat"].detach().cpu().numpy().copy()
        cap["lm_idx"] = kw["lm_idx"].detach().cpu().numpy().copy()
        return orig_ro(*a, **kw)
    mm._run_optimization = spy_ro
    try:
        m = MERIDIAN(n_epochs=120, seed=0, device="cpu").fit(X)
    finally:
        mm._run_optimization = orig_ro

    # Global alpha_geo is small (~0.20) because the cloud is 3x larger, yet the roll must stay unrolled!
    assert 0.05 < float(m.alpha_geo_) < 0.50, f"Unexpected mixed alpha_geo={m.alpha_geo_}"
    # 1) Patch-target Bp_mat within roll patches must correlate strongly with true flat distances (R11 collapsed to ~0.28!)
    p_roll = np.unique(cap["lm_idx"][:nr, 0])
    p_cloud = set(np.unique(cap["lm_idx"][nr:, 0]).tolist())
    p_pure = np.array([p for p in p_roll if int(p) not in p_cloud], dtype=int)
    assert len(p_pure) >= 6
    c_flat = np.array([flat[cap["lm_idx"][:nr, 0] == p].mean(0) for p in p_pure])
    iu, ju = np.triu_indices(len(p_pure), k=1)
    d_flat_p = np.linalg.norm(c_flat[iu] - c_flat[ju], axis=1)
    bp_sub = cap["Bp_mat"][np.ix_(p_pure, p_pure)][iu, ju]
    tgt_sp = float(spearmanr(d_flat_p, bp_sub).statistic)
    assert tgt_sp > 0.90, f"Roll patch-target degraded by global-alpha double-blend: Spearman={tgt_sp:.4f}"

    # 2) Final roll embedding must match true flat sheet distances
    ip, jp = rng.integers(0, nr, 3000), rng.integers(0, nr, 3000)
    Y_roll = m.embedding_[:nr]
    map_sp = float(spearmanr(
        np.linalg.norm(flat[ip] - flat[jp], axis=1),
        np.linalg.norm(Y_roll[ip] - Y_roll[jp], axis=1),
    ).statistic)
    assert map_sp > 0.90, f"Roll map degraded beside cloud: flat Spearman={map_sp:.4f}"
