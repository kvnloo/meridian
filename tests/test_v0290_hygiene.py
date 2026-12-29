"""PyTorch-free regression tests for v0.29.0 hygiene: zero-column invariance, translation stability, k=0 guard, partial_fit validation, OOD pre-masking, and signed AnnData X."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from meridian import MERIDIAN


def test_euclidean_row_rms_and_plus50_zero_column_invariance_torch_free():
    """Appending +50 zero columns must leave preprocess_fit_stats x_scale and MERIDIAN embedding bit/1e-6 invariant."""
    from meridian._metrics import preprocess_fit_stats

    rng = np.random.default_rng(91)
    N, D = 300, 32
    centers = rng.normal(0.0, 3.0, size=(5, D))
    X = np.vstack([centers[i % 5] + 0.4 * rng.normal(size=(N // 5, D)) for i in range(5)]).astype(np.float32)
    X_pad = np.hstack([X, np.zeros((N, 50), dtype=np.float32)])

    _, s_dn = preprocess_fit_stats(X, "euclidean")
    _, s_dn_pad = preprocess_fit_stats(X_pad, "euclidean")
    _, s_sp = preprocess_fit_stats(sparse.csr_matrix(X), "euclidean")
    _, s_sp_pad = preprocess_fit_stats(sparse.csr_matrix(X_pad), "euclidean")
    assert abs(s_dn_pad - s_dn) <= 1e-12 * max(s_dn, 1.0)
    assert abs(s_sp_pad - s_sp) <= 1e-12 * max(s_sp, 1.0)
    assert abs(s_sp - s_dn) <= 1e-12 * max(s_dn, 1.0)

    m1 = MERIDIAN(device="cpu", seed=7, n_epochs=60).fit(X)
    m2 = MERIDIAN(device="cpu", seed=7, n_epochs=60).fit(X_pad)
    assert float(np.abs(m2.embedding_ - m1.embedding_).max()) <= 1e-6
    Q = (centers[:3] + 0.2 * rng.normal(size=(3, D))).astype(np.float32)
    Q_pad = np.hstack([Q, np.zeros((3, 50), dtype=np.float32)])
    assert float(np.abs(m2.transform(Q_pad) - m1.transform(Q)).max()) <= 1e-6


def test_preprocess_fit_stats_extreme_translation_stability_torch_free():
    """Shifting a float64 matrix by +1e12 must preserve centering and row-RMS scale to <1e-5 relative error."""
    from meridian._metrics import preprocess_fit_stats

    rng = np.random.default_rng(12)
    X0 = rng.normal(0.0, 1.0, size=(2000, 16))
    X_shift = X0 + 1e12
    m0, s0 = preprocess_fit_stats(X0, "euclidean")
    ms, ss = preprocess_fit_stats(X_shift, "euclidean")
    assert float(np.abs((ms - 1e12) - m0).max()) < 1e-3
    assert abs(ss - s0) / s0 < 1e-5


def test_apart_products_and_host_row_products_k_zero_never_segfault_torch_free():
    """Private _apart.products and compiled _host row_products must safely guard k == 0 without OOB reads."""
    from meridian import _apart, _arrays as xp, _host

    M, N, D = 8, 12, 16
    x = xp.zeros((M, D), dtype=xp.float32)
    X = xp.zeros((N, D), dtype=xp.float32)
    ids = xp.zeros((M, 0), dtype=xp.long)
    w = xp.zeros((M, 0), dtype=xp.float32)
    reach = xp.ones((M,), dtype=xp.float32)
    out = _apart.products(x, X, ids, w, reach)
    assert tuple(out.shape) == (M, 0, 1)

    if _host.available():
        out_np = np.empty((M, 0, 1), dtype=np.float32)
        ok = _host.invoke(
            "row_products",
            (
                np.zeros((M, D), np.float32),
                np.zeros((N, D), np.float32),
                np.zeros((M, 0), np.int64),
                np.zeros((M, 0), np.float32),
                np.ones((M,), np.float32),
                np.ones((M,), np.float32),
                out_np,
            ),
            (0,),
        )
        assert ok is False


def test_partial_fit_rejects_atlas_size_below_4_torch_free():
    """partial_fit(atlas_size < 4) must fail closed with ValueError matching MERIDIAN.__init__."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 8)).astype(np.float32)
    X_new = rng.normal(size=(10, 8)).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, n_epochs=20).fit(X)
    for bad in (-1, 0, 1, 3):
        with pytest.raises(ValueError, match="atlas_size must be >= 4"):
            m.partial_fit(X_new, atlas_size=bad)
        with pytest.raises(ValueError, match="atlas_size must be >= 4"):
            m.partial_fit(X_new, freeze_reference=False, atlas_size=bad)


def test_ood_valid_premasking_handles_oob_indices_and_inf_nan_slots_torch_free():
    """fit_ood_state and score_ood must pre-mask invalid slots before indexing d_ref or multiplying dists."""
    from meridian import _arrays as xp
    from meridian.ood import fit_ood_state, score_ood

    N, k = 32, 6
    rng = np.random.default_rng(5)
    idx = rng.integers(0, N, size=(N, k), dtype=np.int64)
    dists = rng.uniform(0.5, 1.5, size=(N, k)).astype(np.float32)
    valid = np.ones((N, k), dtype=bool)
    valid[:, -2:] = False
    idx[: N // 2, -2:] = -1
    idx[N // 2 :, -2:] = N + 99
    dists[: N // 2, -2:] = np.inf
    dists[N // 2 :, -2:] = np.nan

    st = fit_ood_state(xp.as_tensor(idx, dtype=xp.long), xp.as_tensor(dists), valid=xp.as_tensor(valid))
    assert np.all(np.isfinite(st["d_ref"].numpy()))
    assert np.all(np.isfinite(st["null"].numpy()))

    q_idx = idx[:10].copy()
    q_d = dists[:10].copy()
    q_v = valid[:10].copy()
    q_v[-1, :] = False
    nov, sup = score_ood(xp.as_tensor(q_idx, dtype=xp.long), xp.as_tensor(q_d), st, valid=xp.as_tensor(q_v))
    assert np.all(np.isfinite(nov.numpy()))
    assert np.all(np.isfinite(sup.numpy()))
    assert float(sup.numpy()[-1]) == 0.0


def test_embed_anndata_zscored_negative_x_with_layers_counts_and_raw_torch_free():
    """embed_anndata must embed signed z-scored adata.X cleanly without touching layers['counts'] or .raw."""
    anndata = pytest.importorskip("anndata")
    from meridian.anndata import embed_anndata

    rng = np.random.default_rng(19)
    counts = rng.poisson(3.0, size=(60, 16)).astype(np.float32)
    z = (counts - counts.mean(axis=0)) / np.maximum(counts.std(axis=0), 1e-6)
    assert float(z.min()) < 0.0
    ad = anndata.AnnData(X=z.copy(), layers={"counts": counts.copy()})
    ad.raw = anndata.AnnData(X=counts.copy())

    embed_anndata(ad, device="cpu", seed=0, n_epochs=25)
    assert ad.obsm["X_meridian"].shape == (60, 2)
    assert np.all(np.isfinite(ad.obsm["X_meridian"]))
    assert ad.uns["meridian"]["params"]["source"] == "X"
    assert len(ad.uns["meridian_provenance"]["input_sha256"]) == 64
    np.testing.assert_array_equal(ad.layers["counts"], counts)
    np.testing.assert_array_equal(ad.raw.X, counts)
