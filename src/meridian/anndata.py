"""Drop-in AnnData / Scanpy helper with zero hard anndata or scanpy dependency."""
from __future__ import annotations

import hashlib
from typing import Any
import numpy as np
from scipy import sparse

from .meridian import MERIDIAN


def _update_bytes(h: "hashlib._Hash", buf: Any, *, dtype: Any = None) -> None:
    arr = np.asarray(buf) if dtype is None else np.asarray(buf, dtype=dtype)
    if arr.dtype == object:
        arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return
    h.update(memoryview(np.ascontiguousarray(arr)).cast("B"))


def _hash_csr_chunk(h: "hashlib._Hash", chunk: Any) -> None:
    csr = chunk if sparse.isspmatrix_csr(chunk) else chunk.tocsr()
    _update_bytes(h, csr.data)
    _update_bytes(h, csr.indices, dtype=np.int64)
    _update_bytes(h, np.diff(csr.indptr), dtype=np.int64)


def _input_sha256(X: Any) -> str:
    """Deterministic, full-byte, value-based streaming SHA-256 for dense, sparse, or backed matrices."""
    from ._metrics import _is_backed_dataset, _read_backed_rows

    h = hashlib.sha256()
    if _is_backed_dataset(X):
        shape = tuple(int(s) for s in X.shape)
        dt = np.dtype(getattr(X, "dtype", np.float64))
        dt_str = "float64" if dt == object else str(dt)
        if 0 in shape:
            h.update(f"empty:{shape}:{dt_str}:".encode())
            return h.hexdigest()
        n = shape[0] if shape else 0
        d = shape[1] if len(shape) > 1 else 1
        chunk_rows = max(1, min(max(n, 1), (4 << 20) // max(d * max(dt.itemsize, 8), 8)))
        first = _read_backed_rows(X, 0, min(n, chunk_rows))
        if sparse.issparse(first):
            h.update(f"sparse:{shape}:{dt_str}:".encode())
            _hash_csr_chunk(h, first)
            for a in range(min(n, chunk_rows), n, chunk_rows):
                _hash_csr_chunk(h, _read_backed_rows(X, a, min(n, a + chunk_rows)))
        else:
            h.update(f"dense:{shape}:{dt_str}:".encode())
            _update_bytes(h, first)
            for a in range(min(n, chunk_rows), n, chunk_rows):
                _update_bytes(h, _read_backed_rows(X, a, min(n, a + chunk_rows)))
        return h.hexdigest()
    if sparse.issparse(X):
        csr = X if sparse.isspmatrix_csr(X) else X.tocsr()
        shape = tuple(int(s) for s in csr.shape)
        dt_str = "float64" if csr.dtype == object else str(csr.dtype)
        if 0 in shape:
            h.update(f"empty:{shape}:{dt_str}:".encode())
            return h.hexdigest()
        n, d = shape[0], shape[1] if len(shape) > 1 else 1
        chunk_rows = max(1, min(n, (4 << 20) // max(d * max(csr.dtype.itemsize, 8), 8)))
        h.update(f"sparse:{shape}:{dt_str}:".encode())
        for a in range(0, n, chunk_rows):
            _hash_csr_chunk(h, csr[a:min(n, a + chunk_rows)])
        return h.hexdigest()
    arr = np.asarray(X)
    if arr.dtype == object:
        arr = np.asarray(arr, dtype=np.float64)
    shape = tuple(int(s) for s in arr.shape)
    if 0 in shape or arr.size == 0:
        h.update(f"empty:{shape}:{arr.dtype}:".encode())
        return h.hexdigest()
    h.update(f"dense:{shape}:{arr.dtype}:".encode())
    if arr.ndim == 0 or arr.nbytes <= (4 << 20):
        _update_bytes(h, arr)
    else:
        n = shape[0]
        row_b = max(1, arr.nbytes // n)
        chunk_rows = max(1, (4 << 20) // row_b)
        for a in range(0, n, chunk_rows):
            _update_bytes(h, arr[a:min(n, a + chunk_rows)])
    return h.hexdigest()


def _resolve_input(adata: Any, use_rep: str | None, neighbors_key: str | None, metric: str | None):
    """Select the feature matrix or precomputed k-NN distance graph from an AnnData-like object."""
    if neighbors_key is not None and use_rep is not None:
        raise ValueError("Specify at most one of use_rep and neighbors_key.")

    if neighbors_key is not None or metric == "precomputed":
        if not hasattr(adata, "obsp"):
            raise TypeError("Expected an AnnData-like object with an .obsp mapping.")
        nkey = neighbors_key or "neighbors"
        dist_key = None
        if hasattr(adata, "uns") and nkey in adata.uns and isinstance(adata.uns[nkey], dict):
            dist_key = adata.uns[nkey].get("distances_key")
        if dist_key is None:
            dist_key = "distances" if nkey == "neighbors" else f"{nkey}_distances"
        if dist_key not in adata.obsp:
            raise KeyError(
                f"Precomputed distance graph {dist_key!r} not found in adata.obsp "
                f"(available: {list(adata.obsp.keys())})."
            )
        return adata.obsp[dist_key], "precomputed", f"obsp:{dist_key}"

    if use_rep is not None:
        if use_rep == "X":
            return adata.X, metric or "euclidean", "X"
        if not hasattr(adata, "obsm") or use_rep not in adata.obsm:
            avail = list(adata.obsm.keys()) if hasattr(adata, "obsm") else []
            raise KeyError(f"Representation {use_rep!r} not found in adata.obsm (available: {avail}).")
        return adata.obsm[use_rep], metric or "euclidean", f"obsm:{use_rep}"

    if hasattr(adata, "obsm") and "X_pca" in adata.obsm:
        return adata.obsm["X_pca"], metric or "euclidean", "obsm:X_pca"
    if hasattr(adata, "X"):
        return adata.X, metric or "euclidean", "X"
    raise TypeError("Expected an AnnData-like object with .obsm or .X.")


def embed_anndata(
    adata: Any,
    *,
    use_rep: str | None = None,
    neighbors_key: str | None = None,
    key_added: str = "X_meridian",
    metric: str | None = None,
    model: MERIDIAN | None = None,
    diagnostics_prefix: str | None = None,
    copy: bool = False,
    return_model: bool = False,
    **meridian_kwargs,
):
    """Embed an AnnData object in-place (or on a copy) using MERIDIAN.

    Supports three standard workflows with zero hard dependency on ``anndata`` or ``scanpy``:
      1. Fit on a representation (defaults to ``adata.obsm['X_pca']`` if present, else ``adata.X``):
         ``embed_anndata(adata, use_rep='X_pca', metric='cosine')``
      2. Fit directly on a precomputed Scanpy k-NN distance graph in ``adata.obsp``:
         ``embed_anndata(adata, neighbors_key='neighbors')``
      3. Zero-drift reference projection with an already fitted ``MERIDIAN`` model:
         ``embed_anndata(adata_query, model=ref_model, use_rep='X_pca', diagnostics_prefix='meridian_')``

    Parameters
    ----------
    adata : AnnData-like
        Annotated data matrix providing ``.obsm`` (and optionally ``.obsp``, ``.uns``, ``.obs``, ``.X``).
    use_rep : str or None, default None
        Key in ``adata.obsm`` (or ``'X'`` for ``adata.X``). Defaults to ``'X_pca'`` if present.
    neighbors_key : str or None, default None
        Scanpy neighbors key whose ``adata.obsp`` sparse distance graph is embedded with
        ``metric='precomputed'``.
    key_added : str, default 'X_meridian'
        Key under ``adata.obsm`` where coordinates are stored.
    metric : str or None, default None
        Distance metric passed to ``MERIDIAN`` (ignored when ``model`` is provided).
    model : MERIDIAN or None, default None
        Pre-fitted ``MERIDIAN`` model for zero-drift ``transform()`` projection.
    diagnostics_prefix : str or None, default None
        When ``model`` is supplied, if set (e.g. ``'meridian_'``), writes ``novelty``,
        ``in_dist_support``, and ``distortion_kl`` into ``adata.obs`` with this prefix.
    copy : bool, default False
        If True, operate on and return ``adata.copy()`` instead of mutating in place.
    return_model : bool, default False
        If True, return ``(target, fitted_model)`` instead of ``target`` alone.
    **meridian_kwargs
        Forwarded to ``MERIDIAN(...)`` when fitting a new model.
    """
    from ._pbx import is_pbx_source, read_pbx
    from_pbx = is_pbx_source(adata)
    if from_pbx:
        target = read_pbx(adata, as_anndata=True)
        if use_rep is None and neighbors_key is None and metric != "precomputed" and "X_latent" in target.obsm:
            use_rep = "X_latent"
    else:
        target = adata.copy() if copy else adata
    X_in, resolved_metric, source_label = _resolve_input(target, use_rep, neighbors_key, metric)

    if model is not None:
        if meridian_kwargs:
            raise ValueError("Do not pass MERIDIAN constructor kwargs when projecting with an existing model.")
        if diagnostics_prefix is not None:
            res = model.transform_with_diagnostics(X_in, compute_ift=False, return_diagnostics=True)
            coords = res["Y"]
            if hasattr(target, "obs"):
                for diag_key in ("novelty", "in_dist_support", "distortion_kl"):
                    if diag_key in res:
                        target.obs[f"{diagnostics_prefix}{diag_key}"] = np.asarray(res[diag_key], dtype=np.float32)
        else:
            coords = model.transform(X_in)
        fitted = model
    else:
        if "metric" in meridian_kwargs:
            raise ValueError("Pass metric as the explicit metric= argument, not in meridian_kwargs.")
        fitted = MERIDIAN(metric=resolved_metric, **meridian_kwargs)
        coords = fitted.fit_transform(X_in)

    target.obsm[key_added] = np.asarray(coords, dtype=np.float32)

    if hasattr(target, "uns"):
        from . import __version__ as _meridian_version

        uns_key = "meridian" if key_added == "X_meridian" else f"{key_added}_params"
        mode_str = "transform" if model is not None else "fit"
        target.uns[uns_key] = {
            "params": {
                "metric": str(getattr(fitted, "metric", "euclidean")),
                "n_neighbors": int(fitted.n_neighbors),
                "seed": int(fitted.seed),
                "source": source_label,
                "mode": mode_str,
            },
            "intrinsic_dim": float(getattr(fitted, "intrinsic_dim_", float("nan"))),
            "alpha_geo": float(getattr(fitted, "alpha_geo_", 0.0)),
            "has_latent_structure": bool(getattr(fitted, "has_latent_structure_", True)),
        }
        upstream = {
            str(k): v
            for k, v in target.uns.items()
            if isinstance(k, str) and k.endswith("_provenance") and k != "meridian_provenance" and isinstance(v, dict)
        }
        target.uns["meridian_provenance"] = {
            "tool": "meridian",
            "version": str(_meridian_version),
            "mode": mode_str,
            "source": source_label,
            "key_added": str(key_added),
            "input_sha256": _input_sha256(X_in),
            "upstream": upstream,
        }

    if return_model:
        return target, fitted
    return target if (copy or from_pbx) else None
