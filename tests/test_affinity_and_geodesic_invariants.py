"""Regression tests for scale-invariant log-space affinity solvers and geodesic conductance floor."""
from __future__ import annotations

import copy
import inspect
import math
import numpy as np
import torch
from sklearn.datasets import load_digits, make_swiss_roll
from sklearn.neighbors import NearestNeighbors

from meridian import MERIDIAN
import meridian._incremental as inc_mod
from meridian.geodesic import compute_developable_macro_metric
from meridian.primitives import (
    build_soft_barycenter_weights,
    calibrate_hybrid_affinities,
    calibrate_local_affinities,
    density_tempered_seeding,
)


def _row_entropy(p: torch.Tensor) -> float:
    return float(-(p * torch.log(p.clamp_min(1e-12))).sum().item())


def test_calibrate_local_affinities_log_space_sharp_and_extreme_scales():
    """Log-space bisection eliminates linear-step floors on sharp bimodal and extreme-scale rows."""
    for row in (
        [0.0, 1e-8, 2e-8, 3e-8, 4e-8, 5e-8] + [1.0] * 9,
        [0.0, 1e-7, 2e-7, 3e-7, 4e-7, 5e-7] + [1e3] * 9,
        [1e3, 1e3 + 1e-4, 1e3 + 2e-4, 1e3 + 3e-4, 1e3 + 4e-4] + [1e4] * 10,
    ):
        d = torch.tensor([row], dtype=torch.float32)
        rho, sig, p = calibrate_local_affinities(d)
        assert torch.isfinite(sig).all() and torch.isfinite(p).all()
        sum_exp = float(torch.exp(-(d - rho[:, None]) / sig[:, None]).sum().item())
        assert abs(sum_exp - math.log2(len(row))) < 1e-3

    # Exact scale invariance across float32 dynamic range including 1e-30 and 1e35
    base = torch.tensor([[0.1, 0.2, 0.4, 0.8, 1.5]], dtype=torch.float32)
    _, s0, p0 = calibrate_local_affinities(base)
    for scale in (1e-30, 1e-12, 1e12, 1e35):
        _, ss, ps = calibrate_local_affinities(base * scale)
        assert torch.isfinite(ss).all() and torch.isfinite(ps).all()
        torch.testing.assert_close(ps, p0, atol=1e-6, rtol=1e-5)

    # Exact ties preserve 1e-30 sigma floor; masked empty/deg-1/unsorted rows stay finite and accurate
    d_mix = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [99.0, 0.1, 0.2, 0.4, 0.8],
        ],
        dtype=torch.float32,
    )
    v_mix = torch.tensor(
        [
            [True, False, False, False, False],
            [False, False, False, False, False],
            [False, True, True, True, True],
        ],
        dtype=torch.bool,
    )
    rho, sig, p = calibrate_local_affinities(d_mix, valid=v_mix)
    assert torch.isfinite(rho).all() and torch.isfinite(sig).all() and torch.isfinite(p).all()
    tie_f32 = float(np.float32(1e-30))
    assert float(sig[0]) == tie_f32 and float(sig[1]) == tie_f32
    assert float(p[1].sum()) == 0.0 and float(p[2, 0]) == 0.0
    assert abs(float(rho[2]) - 0.1) < 1e-6


def test_calibrate_hybrid_affinities_masked_unmasked_and_overflow_safe():
    """Gaussian branch hits target entropy on sharp/offset masked rows and stays finite at 1e38."""
    # Direct test on 16-node ring with sparse variable-degree valid mask, sharp cluster, and huge scale
    n, k_all = 16, 15
    idx = torch.stack([(torch.arange(n) + 1 + j) % n for j in range(k_all)], dim=1)
    # Offset + sharp distances (previously errored by +0.68 nats under 20-step linear bisection)
    row_offset = torch.tensor([100.0 + 1e-4 * j for j in range(12)] + [100.0] * 3, dtype=torch.float32)
    row_sharp = torch.tensor([1e-5 * (j + 1) for j in range(8)] + [1.0] * 4 + [1.0] * 3, dtype=torch.float32)
    row_huge = torch.tensor([1e38 + 1e37 * j for j in range(12)] + [float('inf')] * 3, dtype=torch.float32)
    row_empty = torch.zeros(k_all, dtype=torch.float32)
    d = row_offset.unsqueeze(0).repeat(n, 1)
    v = torch.tensor([True] * 12 + [False] * 3).unsqueeze(0).repeat(n, 1)
    d[1], d[2], d[3] = row_sharp, row_huge, row_empty
    v[3] = False
    v &= idx != 3  # truly isolated node (no incoming edges from other nodes either)

    es, ed, ew, sig = calibrate_hybrid_affinities(idx, d, k_local=5, perplexity=10.0, mix=0.0, valid=v)
    assert torch.isfinite(ew).all() and torch.isfinite(sig).all()
    assert abs(float(ew.sum()) - 1.0) < 1e-5
    # Truly isolated node 3 must have no incident edges
    assert not bool((es == 3).any())

    # Verify exact target entropy on a uniform-row offset graph (100 + 1e-4*j) with mask
    # (every row identical so symmetric P_ij = p_{j|i} / N preserves per-row entropy)
    # Build symmetric 12-regular distances (6 closest on each side)
    offsets = torch.tensor([1, 2, 3, 4, 5, 6, 15, 14, 13, 12, 11, 10, 7, 8, 9], dtype=torch.long)
    idx_sym = (torch.arange(n)[:, None] + offsets[None, :]) % n
    vals_sym = torch.tensor([100.0 + 1e-3 * abs(int(o if o <= 8 else o - 16)) for o in offsets], dtype=torch.float32)
    d_sym = vals_sym.unsqueeze(0).repeat(n, 1)
    v_sym = torch.tensor([True] * 12 + [False] * 3).unsqueeze(0).repeat(n, 1)
    es_s, _, ew_s, _ = calibrate_hybrid_affinities(idx_sym, d_sym, k_local=5, perplexity=10.0, mix=0.0, valid=v_sym)
    p_row0 = ew_s[es_s == 0]
    p_row0 = p_row0 / p_row0.sum()
    assert abs(_row_entropy(p_row0) - math.log(10.0)) < 5e-3

    # Unmasked scale invariance from 1e-30 to 1e35 (previously overflowed to NaN past ~1.8e19)
    rng = np.random.default_rng(7)
    d_base = torch.sort(torch.as_tensor(rng.uniform(0.5, 2.5, size=(n, k_all)), dtype=torch.float32), dim=1).values
    _, _, ew0, _ = calibrate_hybrid_affinities(idx, d_base, k_local=5, perplexity=10.0, mix=0.0)
    for scale in (1e-30, 1e20, 1e35):
        _, _, ews, _ = calibrate_hybrid_affinities(idx, d_base * scale, k_local=5, perplexity=10.0, mix=0.0)
        assert torch.isfinite(ews).all()
        torch.testing.assert_close(ews, ew0, atol=1e-6, rtol=1e-5)

    # All-True mask matches unmasked branch exactly
    _, _, ew_m, _ = calibrate_hybrid_affinities(
        idx, d_base, k_local=5, perplexity=10.0, mix=0.0, valid=torch.ones_like(d_base, dtype=torch.bool)
    )
    torch.testing.assert_close(ew_m, ew0, atol=1e-6, rtol=1e-5)


def test_geodesic_inverse_simpson_conductance_floor():
    """Inverse-Simpson floor unrolls noisy coiled sheets while keeping controls at alpha == 0."""
    def _run_geo(X: np.ndarray) -> float:
        Xn = (X.astype(np.float64) - X.mean(0)) / max(float(X.std()), 1e-12)
        Xt = torch.as_tensor(Xn, dtype=torch.float32)
        n = len(Xt)
        m = min(max(4, n // 2), min(384, max(48, int(round(1.5 * math.sqrt(n))))))
        mc, ma, _ = density_tempered_seeding(Xt, n_landmarks=m, alpha=0.5, seed=47, n_lloyd=3)
        _, _, lm = build_soft_barycenter_weights(Xt, mc, k_soft=4)
        _, knn = NearestNeighbors(n_neighbors=16).fit(Xn).kneighbors(Xn)
        D, alpha, _ = compute_developable_macro_metric(mc, ma, torch.as_tensor(knn[:, 1:], dtype=torch.long), lm)
        assert torch.isfinite(D).all()
        return alpha

    X_noisy, _ = make_swiss_roll(n_samples=15000, noise=0.85, random_state=0)
    assert _run_geo(X_noisy) > 0.5, "Noisy Swiss roll (sigma=0.85) should unroll cleanly"

    rng = np.random.default_rng(0)
    v = rng.normal(size=(4000, 3))
    sphere = v / np.linalg.norm(v, axis=1, keepdims=True)
    assert _run_geo(sphere) == 0.0
    assert _run_geo(rng.normal(size=(4000, 20))) == 0.0


def test_frozen_partial_fit_stop_tolerance_robust_to_halved_lr():
    """5e-4 displacement stop fires before the 350-epoch cap without prematurely collapsing novel-class clearance at 0.5x lr."""
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.float32)
    rng = np.random.default_rng(42)
    is_ood = np.isin(y, [8, 9])
    id_idx = rng.permutation(np.flatnonzero(~is_ood))
    n_ref = int(0.8 * len(id_idx))
    ref_idx, te_idx = id_idx[:n_ref], id_idx[n_ref:]
    X_stream = np.vstack([X[te_idx], X[np.flatnonzero(is_ood)]])

    base = MERIDIAN(seed=42, device="cpu").fit(X[ref_idx])
    base._ensure_ivf(force=True)
    Y_ref = base.embedding_.copy()
    d_rr, _ = NearestNeighbors(n_neighbors=16).fit(Y_ref).kneighbors(Y_ref)
    rk = float(np.median(d_rr[:, -1]))

    def _clearance(lr_scale: float, auto_stop: bool = True) -> tuple[float, int]:
        m = copy.deepcopy(base)
        raw_src = inspect.getsource(inc_mod._frozen_reference_relax_new)
        assert "0.0413 * R_rms" in raw_src
        src = raw_src.replace("0.0413 * R_rms", f"{0.0413 * lr_scale} * R_rms")
        stopped_at = [int(m.n_epochs // 2)]
        if not auto_stop:
            assert "if auto_stop and epoch > cohesion_end + 8:" in src
            src = src.replace("if auto_stop and epoch > cohesion_end + 8:", "if False:")
        else:
            assert "                        break" in src
            src = src.replace("                        break", "                        _stopped_at[0] = epoch; break", 1)
        ns = dict(inc_mod.__dict__)
        ns["_stopped_at"] = stopped_at
        exec(src, ns)
        orig = inc_mod._frozen_reference_relax_new
        inc_mod._frozen_reference_relax_new = ns["_frozen_reference_relax_new"]
        try:
            m.partial_fit(X_stream, freeze_reference=True)
        finally:
            inc_mod._frozen_reference_relax_new = orig
        assert np.array_equal(m.embedding_[:n_ref], Y_ref)
        Y_ood = m.embedding_[n_ref + len(te_idx):]
        dn, _ = NearestNeighbors(n_neighbors=1).fit(Y_ref).kneighbors(Y_ood)
        return float((dn[:, 0] > 2.0 * rk).mean()), stopped_at[0]

    c_base, ep_base = _clearance(1.0, auto_stop=True)
    c_half, ep_half = _clearance(0.5, auto_stop=True)
    c_half_nostop, ep_nostop = _clearance(0.5, auto_stop=False)
    # Non-tautological: the stop rule must actually fire before the full budget at both 1x and 0.5x lr.
    assert ep_base < ep_nostop and ep_half < ep_nostop, f"Stop did not fire: ep_base={ep_base}, ep_half={ep_half}, cap={ep_nostop}"
    assert c_base >= 0.35
    assert c_half >= 0.30
    assert c_half_nostop - c_half < 0.08, f"Premature-stop cliff at 0.5x lr: nostop={c_half_nostop:.3f} vs stop={c_half:.3f}"
