import numpy as np
import pytest
import torch

from meridian import MERIDIAN
from meridian._incremental import _FrozenRefField2D
from meridian.primitives import fft_cauchy_repulsion_2d


@pytest.mark.parametrize("core", [False, True])
@pytest.mark.parametrize("m_new", [120, 1200])
def test_frozen_ref_field_2d_matches_full_fft_repulsion(core, m_new):
    rng = np.random.default_rng(7)
    Y_ref = torch.as_tensor(rng.normal(0, 4.0, (800, 2)), dtype=torch.float32)
    Y_new = torch.as_tensor(rng.normal(0, 4.0, (m_new, 2)), dtype=torch.float32)
    Y_comb = torch.cat([Y_ref, Y_new], dim=0)

    g_full, z_full = fft_cauchy_repulsion_2d(Y_comb, grid_size=256, beta_rep=0.25, core=core)
    fld = _FrozenRefField2D(Y_ref, Y_new, grid_size=256, core=core)
    g_fast, z_fast = fld.repulsion_on_new(Y_new, beta_rep=0.25, lr=0.1)

    z_full_f = float(z_full.item()) if isinstance(z_full, torch.Tensor) else float(z_full)
    assert abs(z_fast - z_full_f) / max(z_full_f, 1e-6) < 0.02
    g_ref_slice = g_full[len(Y_ref):]
    cos_sim = float(torch.nn.functional.cosine_similarity(g_fast.reshape(-1), g_ref_slice.reshape(-1), dim=0).item())
    rel_l2 = float((g_fast - g_ref_slice).norm().item() / max(g_ref_slice.norm().item(), 1e-8))
    assert cos_sim > (0.995 if core else 0.999), f"cos_sim={cos_sim}"
    assert rel_l2 < (0.08 if core else 0.03), f"rel_l2={rel_l2}"


def test_partial_fit_frozen_zero_ref_drift_and_finite():
    rng = np.random.default_rng(11)
    X0 = np.vstack([c + rng.normal(0, 0.6, (200, 16)) for c in rng.normal(0, 5.0, (4, 16))]).astype(np.float32)
    X1 = np.vstack([c + rng.normal(0, 0.6, (60, 16)) for c in rng.normal(0, 5.0, (4, 16))]).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0).fit(X0)
    Y0 = m.embedding_.copy()
    m.partial_fit(X1, freeze_reference=True)
    assert np.array_equal(m.embedding_[: len(X0)], Y0)
    assert np.isfinite(m.embedding_).all()


def test_partial_fit_frozen_cuda_large_batch_uses_fft2d_not_rff(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    import meridian._incremental as inc_mod
    import meridian._nd as nd_mod

    fft_calls = [0]
    rff_calls = [0]
    orig_fft = inc_mod.fft_cauchy_repulsion_2d
    orig_rff = nd_mod.rff_cauchy_repulsion_nd

    def spy_fft(*args, **kwargs):
        fft_calls[0] += 1
        return orig_fft(*args, **kwargs)

    def spy_rff(*args, **kwargs):
        rff_calls[0] += 1
        return orig_rff(*args, **kwargs)

    monkeypatch.setattr(inc_mod, "fft_cauchy_repulsion_2d", spy_fft)
    monkeypatch.setattr(nd_mod, "rff_cauchy_repulsion_nd", spy_rff)

    rng = np.random.default_rng(19)
    X0 = np.vstack([c + rng.normal(0, 0.6, (250, 16)) for c in rng.normal(0, 5.0, (4, 16))]).astype(np.float32)
    X1 = np.vstack([c + rng.normal(0, 0.6, (300, 16)) for c in rng.normal(0, 5.0, (4, 16))]).astype(np.float32)  # M = 1200 > 1024
    m = MERIDIAN(device="cuda", seed=0).fit(X0)
    Y0 = m.embedding_.copy()
    m.partial_fit(X1, freeze_reference=True, n_update_epochs=6)
    assert np.array_equal(m.embedding_[: len(X0)], Y0)
    assert fft_calls[0] == 6, f"Expected 6 fft_cauchy_repulsion_2d calls on CUDA M=1200, got {fft_calls[0]}"
    assert rff_calls[0] == 0, f"Unexpected rff_cauchy_repulsion_nd calls on 2D CUDA: {rff_calls[0]}"
