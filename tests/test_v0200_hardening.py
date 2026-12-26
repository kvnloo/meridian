"""Regression tests for v0.20.0 hardening fixes (lgamma map_radius2, non-sticky GPU recovery, streamed query VRAM)."""

from __future__ import annotations

import warnings
from unittest import mock

import numpy as np
import pytest
import torch

from meridian import MERIDIAN
from meridian._map_tree import MapTree


def test_v0200_map_radius2_and_online_512d():
    """MapTree.radius2 uses log-space lgamma so n_components >= 342 (e.g. 512) never raises OverflowError."""
    rng = np.random.default_rng(0)
    for dim in (342, 512):
        Y = torch.from_numpy(rng.normal(size=(64, dim)).astype(np.float32))
        r2 = MapTree(Y).radius2(15)
        assert r2.shape == (64,)
        assert torch.isfinite(r2).all() and (r2 > 0).all()

    X = rng.normal(size=(96, 16)).astype(np.float32)
    X_new = rng.normal(size=(16, 16)).astype(np.float32)
    X_more = rng.normal(size=(24, 16)).astype(np.float32)
    model = MERIDIAN(n_components=512, seed=0, device="cpu")
    Y_fit = model.fit_transform(X)
    assert Y_fit.shape == (96, 512) and np.all(np.isfinite(Y_fit))

    Y_tr = model.transform(X_new)
    assert Y_tr.shape == (16, 512) and np.all(np.isfinite(Y_tr))

    res = model.transform_with_diagnostics(X_new)
    assert res["Y"].shape == (16, 512) and np.all(np.isfinite(res["Y"]))
    assert np.all(np.isfinite(res["novelty"]))

    model.partial_fit(X_more)
    assert model.embedding_.shape == (120, 512) and np.all(np.isfinite(model.embedding_))


def _fake_every_row_model(N: int, D: int) -> MERIDIAN:
    m = MERIDIAN(device="cuda")
    m._every_row = True
    m._X_ref = torch.empty((N, D), dtype=torch.float32)
    m._dev_cache = None
    return m


def test_v0200_query_device_recovers_gpu_after_cpu_fallback():
    """After a transient low-VRAM fallback caches CPU state, _query_device recovers to CUDA once VRAM frees up."""
    m = _fake_every_row_model(N=100_000, D=50)
    cuda_dev = torch.device("cuda:0")
    low_free = 100 * 2**20       # 100 MiB free -> forces CPU fallback
    high_free = 12 * 2**30       # 12 GiB free -> plenty of room on GPU

    with mock.patch("meridian.meridian.get_device", return_value=cuda_dev), mock.patch("meridian._opt_cuda._get_driver", return_value=object()),          mock.patch("torch.cuda.mem_get_info", return_value=(low_free, 24 * 2**30)),          mock.patch("torch.cuda.memory_reserved", return_value=0),          mock.patch("torch.cuda.memory_allocated", return_value=0):
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            d1 = m._query_device(n_queries=1000)
        assert d1.type == "cpu"
        assert any(issubclass(w.category, RuntimeWarning) for w in ws)

    # Simulate _get_dev_state(cpu) having populated a CPU cache during the fallback call.
    m._dev_cache = {"dev": torch.device("cpu")}

    with mock.patch("meridian.meridian.get_device", return_value=cuda_dev), mock.patch("meridian._opt_cuda._get_driver", return_value=object()),          mock.patch("torch.cuda.mem_get_info", return_value=(high_free, 24 * 2**30)),          mock.patch("torch.cuda.memory_reserved", return_value=0),          mock.patch("torch.cuda.memory_allocated", return_value=0):
        d2 = m._query_device(n_queries=1000)
    assert d2.type == "cuda", f"Sticky CPU fallback: expected CUDA recovery, got {d2}"


def test_v0200_query_device_uses_streamed_chunk_bytes():
    """Large streamed query batches (e.g. 6M x 1000) size GPU headroom by streamed chunk, not full unstreamed M."""
    m = _fake_every_row_model(N=200_000, D=1000)
    cuda_dev = torch.device("cuda:0")
    free_12g = 12 * 2**30        # Reference ~0.8 GB + 1 streamed chunk ~0.14 GB + 0.3 GB = ~1.24 GB << 12 GB

    with mock.patch("meridian.meridian.get_device", return_value=cuda_dev), mock.patch("meridian._opt_cuda._get_driver", return_value=object()),          mock.patch("torch.cuda.mem_get_info", return_value=(free_12g, 24 * 2**30)),          mock.patch("torch.cuda.memory_reserved", return_value=0),          mock.patch("torch.cuda.memory_allocated", return_value=0):
        d_uncached = m._query_device(n_queries=6_000_000)
        assert d_uncached.type == "cuda", f"Spurious CPU fallback on streamed 6M x 1000 query: got {d_uncached}"

        # Also verify when CUDA _dev_cache is already warm!
        m._dev_cache = {"dev": cuda_dev}
        d_cached = m._query_device(n_queries=6_000_000)
        assert d_cached.type == "cuda", f"Spurious cached CPU fallback on streamed 6M x 1000 query: got {d_cached}"


def test_v0210_query_device_cpu_fallback_without_driver():
    """Without cuda-bindings (_get_driver() is None), _query_device warns and falls back cleanly to CPU."""
    m = _fake_every_row_model(N=10_000, D=16)
    with mock.patch("meridian.meridian.get_device", return_value=torch.device("cuda:0")), \
         mock.patch("meridian._opt_cuda._get_driver", return_value=None):
        with pytest.warns(RuntimeWarning, match="cuda-bindings"):
            assert m._query_device(n_queries=100).type == "cpu"


@pytest.mark.parametrize("mode", ["matmul", "global"])
def test_v0200_public_transform_under_fp32_precision_tf32(mode):
    """Public MERIDIAN.transform() and transform_with_diagnostics() succeed under fp32_precision='tf32' (direct & every-row)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if mode == "matmul" and not hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        pytest.skip("PyTorch lacks cuda.matmul.fp32_precision")
    if mode == "global" and not hasattr(torch.backends, "fp32_precision"):
        pytest.skip("PyTorch lacks backends.fp32_precision")
    import subprocess, sys
    code = """
import sys, numpy as np, torch
from meridian import MERIDIAN

rng = np.random.default_rng(0)
X = rng.normal(size=(256, 16)).astype(np.float32)
Q = rng.normal(size=(32, 16)).astype(np.float32)
m = MERIDIAN(seed=0, device="cuda").fit(X)
y_def = m.transform(Q)

if sys.argv[1] == "matmul":
    torch.backends.cuda.matmul.fp32_precision = "tf32"
else:
    torch.backends.fp32_precision = "tf32"

y_tf = m.transform(Q)
d_tf = m.transform_with_diagnostics(Q)
assert np.all(np.isfinite(y_tf)) and np.all(np.isfinite(d_tf["novelty"]))
assert np.max(np.abs(y_def - y_tf)) < 1e-2, f"max diff={np.max(np.abs(y_def - y_tf))}"
"""
    r = subprocess.run([sys.executable, "-c", code, mode], capture_output=True, text=True)
    assert r.returncode == 0, f"Public transform under {mode} fp32_precision='tf32' failed:\n{r.stderr}"


def test_v0200_transfer_euclidean_empty_and_wide_cached_x2():
    """Empty transfer_euclidean returns (0, D) cleanly; ListSearch caches x2 and gives exact binary64 IDs on wide D=2000."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from meridian._list_search import transfer_euclidean, transfer_reference
    from meridian._graph_cuda import ListSearch

    empty = transfer_euclidean(np.empty((0, 12), dtype=np.float32), None, 1.0, torch.device("cuda"))
    assert empty.shape == (0, 12) and empty.is_cuda

    rng = np.random.default_rng(123)
    X_np = rng.normal(size=(600, 2000)).astype(np.float32)
    Q_np = rng.normal(size=(25, 2000)).astype(np.float32)
    X = transfer_reference(torch.from_numpy(X_np), torch.device("cuda"))
    Q = torch.from_numpy(Q_np).cuda()
    lists = torch.zeros(len(X), device="cuda", dtype=torch.long)
    rs = ListSearch(X, lists, X[:1].contiguous(), probes=1)
    ids1, d1 = rs(Q, 15)
    ids2, d2 = rs(Q, 15)
    assert torch.equal(ids1, ids2) and torch.equal(d1, d2)
    gt = torch.cdist(torch.from_numpy(Q_np).double(), torch.from_numpy(X_np).double(),
                     compute_mode="donot_use_mm_for_euclid_dist").topk(15, dim=1, largest=False).indices
    assert torch.equal(ids1.cpu(), gt)
