"""Regression tests for backed AnnData (.h5ad) CSR/CSC/dense compatibility."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy import sparse

from meridian import MERIDIAN, embed_anndata
from meridian._metrics import _is_backed_dataset, preprocess_fit_stats


def _make_clusters(n_per: int = 30, d: int = 10, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 4.0, size=(3, d))
    X = np.vstack([centers[c] + 0.5 * rng.normal(size=(n_per, d)) for c in range(3)]).astype(np.float32)
    X[np.abs(X) < 1.2] = 0.0
    return X


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_backed_h5ad_parity_fit_transform_and_embed_anndata(tmp_path, fmt: str):
    ad = pytest.importorskip("anndata")
    X_dense = _make_clusters()
    X_in = {"csr": sparse.csr_matrix(X_dense), "csc": sparse.csc_matrix(X_dense), "dense": X_dense}[fmt]
    path = tmp_path / f"meridian_{fmt}.h5ad"
    ad.AnnData(X=X_in).write_h5ad(path)

    backed = ad.read_h5ad(path, backed="r")
    try:
        assert _is_backed_dataset(backed.X)
        mem = backed.to_memory()
        m_mem = MERIDIAN(metric="euclidean", n_epochs=20, seed=7, device="cpu").fit(mem.X)
        y_mem = m_mem.transform(mem.X[:15])

        mean_m, scale_m = preprocess_fit_stats(mem.X, "euclidean")
        mean_b, scale_b = preprocess_fit_stats(backed.X, "euclidean")
        np.testing.assert_allclose(mean_b, mean_m, rtol=1e-6, atol=1e-6)
        assert scale_b == pytest.approx(scale_m, rel=1e-6)

        m_backed = MERIDIAN(metric="euclidean", n_epochs=20, seed=7, device="cpu").fit(backed.X)
        np.testing.assert_allclose(m_backed.embedding_, m_mem.embedding_, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(m_backed.transform(backed.X[:15]), y_mem, rtol=1e-5, atol=1e-5)
    finally:
        backed.file.close()

    backed_rw = ad.read_h5ad(path, backed="r+")
    try:
        embed_anndata(backed_rw, use_rep="X", metric="cosine", n_epochs=15, seed=7, device="cpu")
        assert backed_rw.obsm["X_meridian"].shape == (len(X_dense), 2)
        assert np.isfinite(backed_rw.obsm["X_meridian"]).all()
    finally:
        backed_rw.file.close()


def test_non_backed_inputs_stay_on_normal_path():
    X = _make_clusters(n_per=15, d=8, seed=3)
    t_in = torch.from_numpy(X.copy())
    assert not _is_backed_dataset(t_in)
    m_np = MERIDIAN(metric="euclidean", n_epochs=15, seed=5, device="cpu").fit(X)
    m_pt = MERIDIAN(metric="euclidean", n_epochs=15, seed=5, device="cpu").fit(t_in)
    np.testing.assert_allclose(m_pt.embedding_, m_np.embedding_, rtol=1e-5, atol=1e-5)

    ad = pytest.importorskip("anndata")
    adata = ad.AnnData(X=X)
    assert not _is_backed_dataset(adata)
    with pytest.raises(ValueError):
        MERIDIAN(metric="euclidean", n_epochs=10, seed=5, device="cpu").fit(adata)


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
@pytest.mark.parametrize("bad_val", [np.nan, np.inf])
def test_backed_nonfinite_and_zero_row_handling(tmp_path, fmt: str, bad_val: float):
    ad = pytest.importorskip("anndata")
    X_bad = _make_clusters(n_per=10, d=6, seed=19)
    X_bad[0, 0] = bad_val
    X_in = {"csr": sparse.csr_matrix(X_bad), "csc": sparse.csc_matrix(X_bad), "dense": X_bad}[fmt]
    bad_path = tmp_path / f"bad_{fmt}_{'nan' if np.isnan(bad_val) else 'inf'}.h5ad"
    ad.AnnData(X=X_in).write_h5ad(bad_path)
    backed_bad = ad.read_h5ad(bad_path, backed="r")
    try:
        for metric in ("euclidean", "cosine"):
            with pytest.raises(ValueError, match="NaN or Inf"):
                preprocess_fit_stats(backed_bad.X, metric)
    finally:
        backed_bad.file.close()

    if np.isnan(bad_val):
        X_empty = np.empty((0, 6), dtype=np.float32)
        X_e_in = {"csr": sparse.csr_matrix(X_empty), "csc": sparse.csc_matrix(X_empty), "dense": X_empty}[fmt]
        ep = tmp_path / f"empty_{fmt}.h5ad"
        ad.AnnData(X=X_e_in).write_h5ad(ep)
        backed_empty = ad.read_h5ad(ep, backed="r")
        try:
            mean_e, scale_e = preprocess_fit_stats(backed_empty.X, "euclidean")
            assert mean_e.shape == (6,) and np.all(mean_e == 0.0) and scale_e == 1.0
            mean_c, scale_c = preprocess_fit_stats(backed_empty.X, "cosine")
            assert mean_c is None and scale_c == 1.0
        finally:
            backed_empty.file.close()


@pytest.mark.parametrize("fmt", ["csr", "dense"])
def test_backed_h5ad_atlas_fallback(tmp_path, fmt: str):
    ad = pytest.importorskip("anndata")
    X_dense = _make_clusters(n_per=40, d=10, seed=19)
    path = tmp_path / f"atlas_{fmt}.h5ad"
    ad.AnnData(X=sparse.csr_matrix(X_dense) if fmt == "csr" else X_dense).write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    try:
        m = MERIDIAN(metric="euclidean", seed=42, device="cpu", atlas_size=80, n_ivf=8, n_macro=6, n_epochs=15).fit(backed.X)
        assert m.embedding_.shape == (len(X_dense), 2) and np.isfinite(m.embedding_).all()
        yq = m.transform(backed.X)
        assert yq.shape == (len(X_dense), 2) and np.isfinite(yq).all()
    finally:
        backed.file.close()
