"""Regression tests for backed AnnData (.h5ad) CSR/CSC/dense inputs."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from meridian import MERIDIAN, embed_anndata
from meridian._metrics import preprocess_fit_stats


def _make_clusters(n_per: int = 30, d: int = 10, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 4.0, size=(3, d))
    X = np.vstack([centers[c] + 0.5 * rng.normal(size=(n_per, d)) for c in range(3)]).astype(np.float32)
    X[np.abs(X) < 1.2] = 0.0
    return X


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_backed_h5ad_fit_transform_and_embed_anndata(tmp_path, fmt: str):
    ad = pytest.importorskip("anndata")
    X_dense = _make_clusters()
    X_in = {"csr": sparse.csr_matrix(X_dense), "csc": sparse.csc_matrix(X_dense), "dense": X_dense}[fmt]
    path = tmp_path / f"meridian_{fmt}.h5ad"
    ad.AnnData(X=X_in).write_h5ad(path)
    m_mem = MERIDIAN(metric="euclidean", n_epochs=20, seed=7, device="cpu").fit(X_in)
    y_mem_q = m_mem.transform(X_in[:15])

    backed = ad.read_h5ad(path, backed="r")
    try:
        mean_m, scale_m = preprocess_fit_stats(X_in, "euclidean")
        mean_b, scale_b = preprocess_fit_stats(backed.X, "euclidean")
        np.testing.assert_allclose(mean_b, mean_m, rtol=1e-6, atol=1e-6)
        assert scale_b == pytest.approx(scale_m, rel=1e-6)
        m_backed = MERIDIAN(metric="euclidean", n_epochs=20, seed=7, device="cpu").fit(backed.X)
        np.testing.assert_allclose(m_backed.embedding_, m_mem.embedding_, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(m_backed.transform(backed.X[:15]), y_mem_q, rtol=1e-5, atol=1e-5)
    finally:
        backed.file.close()

    backed_rw = ad.read_h5ad(path, backed="r+")
    try:
        embed_anndata(backed_rw, use_rep="X", metric="cosine", n_epochs=15, seed=7, device="cpu")
        assert backed_rw.obsm["X_meridian"].shape == (len(X_dense), 2) and np.isfinite(backed_rw.obsm["X_meridian"]).all()
    finally:
        backed_rw.file.close()


@pytest.mark.parametrize("fmt", ["csr", "dense"])
def test_backed_h5ad_atlas_fallback_and_nan_rejection(tmp_path, fmt: str):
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

    X_bad = X_dense.copy(); X_bad[0, 0] = np.nan
    bad_path = tmp_path / f"nan_{fmt}.h5ad"
    ad.AnnData(X=sparse.csr_matrix(X_bad) if fmt == "csr" else X_bad).write_h5ad(bad_path)
    backed_bad = ad.read_h5ad(bad_path, backed="r")
    try:
        with pytest.raises(ValueError, match="NaN or Inf"):
            preprocess_fit_stats(backed_bad.X, "cosine")
    finally:
        backed_bad.file.close()
