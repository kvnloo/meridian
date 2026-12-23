import pickle
import numpy as np
import pytest
import torch

from meridian import MERIDIAN
from meridian._atlas import fit_atlas_sinkhorn_gamma
from meridian.ood import fit_ood_state, place_queries_with_diagnostics


def test_fit_atlas_sinkhorn_gamma_exact_eb_formula_and_degenerate_guards():
    # Degenerate small / empty graphs return 0.0 cleanly
    assert fit_atlas_sinkhorn_gamma(torch.zeros((3, 2), dtype=torch.long), torch.ones((3, 2))) == 0.0
    assert fit_atlas_sinkhorn_gamma(torch.zeros((10, 0), dtype=torch.long), torch.ones((10, 0))) == 0.0

    # Perfectly regular cycle graph: every node has identical inbound occupancy -> CV_0 == 0 -> gamma == 0.0
    n = 32
    idx_cyc = torch.stack([
        (torch.arange(n) + 1) % n,
        (torch.arange(n) - 1) % n,
        (torch.arange(n) + 2) % n,
        (torch.arange(n) - 2) % n,
    ], dim=1)
    d_cyc = torch.tensor([[1.0, 1.0, 2.0, 2.0]] * n, dtype=torch.float32)
    g_cyc = fit_atlas_sinkhorn_gamma(idx_cyc, d_cyc)
    assert abs(g_cyc) < 1e-6, f"Expected 0.0 on symmetric cycle, got {g_cyc}"

    # Strong hub graph (all nodes point to node 0 with small distance) -> high CV_0 -> gamma close to 1
    idx_hub = torch.zeros((64, 4), dtype=torch.long)
    idx_hub[:, 1] = 1
    idx_hub[:, 2] = (torch.arange(64) + 2) % 64
    idx_hub[:, 3] = (torch.arange(64) + 3) % 64
    d_hub = torch.tensor([[0.1, 0.2, 1.0, 1.2]] * 64, dtype=torch.float32)
    g_hub = fit_atlas_sinkhorn_gamma(idx_hub, d_hub)
    assert 0.7 < g_hub < 1.0, f"Expected high gamma on hub graph, got {g_hub}"


def test_coord_eq_fixes_float32_cancellation_on_euclidean_and_cosine():
    rng = np.random.default_rng(7)
    X_ref = torch.as_tensor(rng.normal(0.0, 1.0, (200, 32)), dtype=torch.float32)
    Y_ref = torch.as_tensor(rng.normal(0.0, 2.0, (200, 2)), dtype=torch.float32)
    # Simulate float32 ||a||^2 + ||b||^2 - 2 a.b cancellation: exact self-match at col 0 with noisy d = 2e-3
    idx = torch.arange(200, dtype=torch.long).unsqueeze(1).repeat(1, 8)
    for j in range(1, 8):
        idx[:, j] = (torch.arange(200) + j) % 200
    d_noisy = torch.full((200, 8), 1.0, dtype=torch.float32)
    d_noisy[:, 0] = 2e-3  # > 1e-12 cancellation error

    f_dual = torch.linspace(-5.0, 5.0, 200, dtype=torch.float32)
    dev_state = {
        "X_ref": X_ref,
        "Y_ref": Y_ref,
        "Z_ref": Y_ref[:16],
        "macro_centroids": X_ref[:16],
        "sinkhorn_dual": f_dual,
        "sinkhorn_gamma": 0.7,
        "shift_ref": torch.zeros_like(Y_ref),
    }
    ood_state = fit_ood_state(idx, torch.ones_like(d_noisy))
    out_exact = place_queries_with_diagnostics(
        X_ref, idx, d_noisy, dev_state, ood_state, 1.0, 1.0,
        n_newton=1, return_diagnostics=True, compute_ift=False,
    )
    # With exact coord_eq zeroing d[:, 0] = 0.0, exact self-matches get identical placement regardless of f_dual!
    dev_state_zero = dict(dev_state, sinkhorn_dual=torch.zeros_like(f_dual))
    out_nodual = place_queries_with_diagnostics(
        X_ref, idx, d_noisy, dev_state_zero, ood_state, 1.0, 1.0,
        n_newton=1, return_diagnostics=True, compute_ift=False,
    )
    assert torch.allclose(out_exact["Y"], out_nodual["Y"], atol=1e-6)
    assert torch.isfinite(out_exact["Y"]).all()

    # Cosine-normalized exact self-match also triggers coord_eq cleanly
    X_cos = X_ref / X_ref.norm(dim=1, keepdim=True)
    dev_cos = dict(dev_state, X_ref=X_cos)
    dev_cos_zero = dict(dev_state_zero, X_ref=X_cos)
    o_c1 = place_queries_with_diagnostics(X_cos, idx, d_noisy, dev_cos, ood_state, 1.0, 1.0, n_newton=1, return_diagnostics=False, compute_ift=False)
    o_c2 = place_queries_with_diagnostics(X_cos, idx, d_noisy, dev_cos_zero, ood_state, 1.0, 1.0, n_newton=1, return_diagnostics=False, compute_ift=False)
    assert torch.allclose(o_c1["Y"], o_c2["Y"], atol=1e-6)


def test_sinkhorn_gamma_save_load_roundtrip_legacy_fallback_and_partial_fit(tmp_path):
    rng = np.random.default_rng(13)
    X = rng.normal(0.0, 1.0, (1200, 16)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, atlas_size=400, n_epochs=40).fit(X)
    assert getattr(m, "_sinkhorn_dual", None) is not None
    g_fit = float(getattr(m, "_sinkhorn_gamma", -1.0))
    assert 0.0 < g_fit < 1.0

    # Save / load roundtrip preserves exact _sinkhorn_gamma and identical transform()
    ckpt = tmp_path / "m_v017.pkl"
    m.save(str(ckpt))
    m_loaded = MERIDIAN.load(str(ckpt))
    assert float(m_loaded._sinkhorn_gamma) == pytest.approx(g_fit, rel=0.0, abs=1e-12)
    Xq = rng.normal(0.0, 1.0, (50, 16)).astype(np.float32)
    np.testing.assert_allclose(m.transform(Xq), m_loaded.transform(Xq), atol=1e-6)

    # Legacy checkpoint lacking _sinkhorn_gamma falls back cleanly to 0.5
    raw = pickle.loads(ckpt.read_bytes())
    raw.pop("_sinkhorn_gamma", None)
    legacy = tmp_path / "m_legacy.pkl"
    legacy.write_bytes(pickle.dumps(raw))
    m_leg = MERIDIAN.load(str(legacy))
    st_leg = m_leg._get_dev_state(torch.device("cpu"))
    assert st_leg["sinkhorn_gamma"] == 0.5
    assert np.isfinite(m_leg.transform(Xq)).all()

    # Frozen partial_fit keeps ref_drift == 0.0 and clears/keeps sinkhorn consistent on joint partial_fit
    Y0 = m.embedding_.copy()
    m.partial_fit(Xq, freeze_reference=True)
    assert np.array_equal(m.embedding_[: len(X)], Y0)
    m_j = MERIDIAN.load(str(ckpt))
    m_j.partial_fit(Xq, freeze_reference=False, n_update_epochs=10)
    assert m_j._sinkhorn_dual is None and float(m_j._sinkhorn_gamma) == 0.0


def test_coord_eq_all_columns_duplicate_symmetry_and_non_col0_self_match():
    rng = np.random.default_rng(11)
    X_bg = torch.as_tensor(rng.normal(0.0, 1.0, (48, 16)), dtype=torch.float32)
    base = torch.as_tensor(rng.normal(1e3, 1.0, (1, 16)), dtype=torch.float32)
    X_ref = torch.cat([base, base, X_bg], dim=0)
    Y_ref = torch.as_tensor(rng.normal(0.0, 1.0, (50, 2)), dtype=torch.float32)
    Y_a = Y_ref.clone()
    Y_a[0] = torch.tensor([10.0, 0.0])
    Y_a[1] = torch.tensor([-10.0, 0.0])
    Y_b = Y_a.clone()
    Y_b[0], Y_b[1] = Y_a[1].clone(), Y_a[0].clone()

    # Duplicate copies in cols 0 and 1 both suffer identical float32 cancellation > 0
    idx_dup = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
    d_dup = torch.tensor([[2e-3, 2e-3, 5.0, 5.1, 5.2, 5.3, 5.4, 5.5]], dtype=torch.float32)
    d_exact = d_dup.clone()
    d_exact[0, :2] = 0.0
    ood_state = fit_ood_state(
        torch.arange(50).unsqueeze(1).repeat(1, 8),
        torch.full((50, 8), 5.0, dtype=torch.float32),
    )
    st_a = {
        "X_ref": X_ref, "Y_ref": Y_a, "Z_ref": Y_a[:8],
        "macro_centroids": X_ref[:8], "shift_ref": torch.zeros_like(Y_a),
    }
    st_b = dict(st_a, Y_ref=Y_b, Z_ref=Y_b[:8])
    out_a = place_queries_with_diagnostics(base, idx_dup, d_dup, st_a, ood_state, 1.0, 1.0, n_newton=5, compute_ift=False)
    out_b = place_queries_with_diagnostics(base, idx_dup, d_dup, st_b, ood_state, 1.0, 1.0, n_newton=5, compute_ift=False)
    out_ex = place_queries_with_diagnostics(base, idx_dup, d_exact, st_a, ood_state, 1.0, 1.0, n_newton=5, compute_ift=False)
    # Swapping two identical reference rows must leave placement and novelty invariant
    assert torch.allclose(out_a["Y"], out_b["Y"], atol=1e-6)
    assert torch.allclose(out_a["Y"], out_ex["Y"], atol=1e-6)
    assert torch.allclose(out_a["novelty"], out_ex["novelty"], atol=1e-6)

    # Exact self-match displaced to column 3 (with d[:, 0] > 0) must still be zeroed,
    # bypassing Sinkhorn scaling and selecting its macro patch for triangle distortion_kl.
    idx_nc0 = torch.tensor([[2, 3, 4, 0, 5, 6, 7, 8]], dtype=torch.long)
    d_nc0 = torch.tensor([[1e-3, 1.1e-3, 1.2e-3, 2e-3, 5.0, 5.1, 5.2, 5.3]], dtype=torch.float32)
    f_dual = torch.linspace(-5.0, 5.0, 50, dtype=torch.float32)
    macro_assign = torch.zeros(50, dtype=torch.long)
    macro_assign[0] = 1
    D_macro = torch.tensor([[0.0, 10.0], [10.0, 0.0]], dtype=torch.float32)
    st_nc0 = {
        "X_ref": X_ref, "Y_ref": Y_ref, "Z_ref": Y_ref[:2],
        "D_macro": D_macro, "macro_assign": macro_assign,
        "m_tilde": torch.tensor([0.5, 0.5], dtype=torch.float32),
        "sinkhorn_dual": f_dual, "sinkhorn_gamma": 0.8,
        "shift_ref": torch.zeros_like(Y_ref),
    }
    st_nc0_nodual = dict(st_nc0, sinkhorn_dual=torch.zeros_like(f_dual))
    idx_col0 = torch.tensor([[0, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    d_col0 = torch.tensor([[0.0, 1e-3, 1.1e-3, 1.2e-3, 5.0, 5.1, 5.2, 5.3]], dtype=torch.float32)
    o1 = place_queries_with_diagnostics(base, idx_nc0, d_nc0, st_nc0, ood_state, 1.0, 1.0, n_newton=1, compute_ift=False)
    o2 = place_queries_with_diagnostics(base, idx_nc0, d_nc0, st_nc0_nodual, ood_state, 1.0, 1.0, n_newton=1, compute_ift=False)
    o_ex = place_queries_with_diagnostics(base, idx_col0, d_col0, st_nc0, ood_state, 1.0, 1.0, n_newton=1, compute_ift=False)
    assert torch.allclose(o1["Y"], o2["Y"], atol=1e-6)
    assert torch.allclose(o1["Y"], o_ex["Y"], atol=1e-6)
    assert torch.allclose(o1["distortion_kl"], o_ex["distortion_kl"], atol=1e-3)

    # Edge cases: 1D features preserve duplicate symmetry, zero-width k=1 does not IndexError, NaN never matches
    st_1d_a = dict(st_a, X_ref=X_ref[:, :1], macro_centroids=X_ref[:8, :1])
    st_1d_b = dict(st_b, X_ref=X_ref[:, :1], macro_centroids=X_ref[:8, :1])
    o_1d_a = place_queries_with_diagnostics(base[:, :1], idx_dup, d_dup, st_1d_a, ood_state, 1.0, 1.0, n_newton=5, compute_ift=False)
    o_1d_b = place_queries_with_diagnostics(base[:, :1], idx_dup, d_dup, st_1d_b, ood_state, 1.0, 1.0, n_newton=5, compute_ift=False)
    assert torch.allclose(o_1d_a["Y"], o_1d_b["Y"], atol=1e-6)
    st_0d = dict(st_a, X_ref=X_ref[:, :0], macro_centroids=None)
    o_0d = place_queries_with_diagnostics(base[:, :0], idx_dup[:, :1], d_dup[:, :1], st_0d, ood_state, 1.0, 1.0, n_newton=1, compute_ift=False)
    assert torch.isfinite(o_0d["Y"]).all()
    X_nan = X_ref.clone()
    X_nan[0, 0] = float("nan")
    q_nan = base.clone()
    q_nan[0, 0] = float("nan")
    st_nan = dict(st_a, X_ref=X_nan)
    o_nan = place_queries_with_diagnostics(q_nan, idx_dup[:, :1], d_dup[:, :1], st_nan, ood_state, 1.0, 1.0, n_newton=1, compute_ift=False)
    o_pos = place_queries_with_diagnostics(base + 9.0, idx_dup[:, :1], d_dup[:, :1], st_a, ood_state, 1.0, 1.0, n_newton=1, compute_ift=False)
    assert torch.allclose(o_nan["novelty"], o_pos["novelty"], atol=1e-6)


@pytest.mark.parametrize("metric,shift", [("euclidean", 1e3), ("cosine", 0.0), ("correlation", 0.0)])
def test_transform_duplicate_ref_row_permutation_symmetry(metric, shift):
    for seed in range(6):
        rng = np.random.default_rng(seed)
        base = rng.standard_normal(32).astype(np.float32) + shift
        X_bg = rng.standard_normal((50, 32)).astype(np.float32) + shift
        X = np.vstack([base, base, X_bg]).astype(np.float32)
        m = MERIDIAN(device="cpu", n_neighbors=10, metric=metric, n_epochs=20, seed=0).fit(X)
        Y_a = m._Y_ref.clone()
        Y_a[0] = torch.tensor([10.0, 0.0], dtype=Y_a.dtype)
        Y_a[1] = torch.tensor([-10.0, 0.0], dtype=Y_a.dtype)
        Y_b = Y_a.clone()
        Y_b[0], Y_b[1] = Y_a[1].clone(), Y_a[0].clone()
        m._Y_ref = Y_a
        m._dev_cache = None
        ya = m.transform(X[:1])
        m._Y_ref = Y_b
        m._dev_cache = None
        yb = m.transform(X[:1])
        np.testing.assert_allclose(ya, yb, atol=1e-5)
