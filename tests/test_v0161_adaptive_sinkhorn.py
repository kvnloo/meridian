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
