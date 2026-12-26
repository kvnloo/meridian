"""Regression test for multi-process warm Numba disk-cache CPU fits (including numba<0.61)."""
from __future__ import annotations

import os
import subprocess
import sys


def test_cpu_warm_numba_cache_survives_consecutive_subprocesses(tmp_path):
    """Two consecutive fresh Python processes sharing NUMBA_CACHE_DIR must both succeed cleanly."""
    cache_dir = tmp_path / "numba_cache"
    cache_dir.mkdir()
    env = os.environ.copy()
    env["NUMBA_CACHE_DIR"] = str(cache_dir)
    env["NUMBA_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    code = (
        "import numpy as np; from meridian import MERIDIAN; "
        "X = np.random.default_rng(0).standard_normal((120, 12)).astype(np.float32); "
        "Y = MERIDIAN(device='cpu', seed=0, n_epochs=40).fit_transform(X); "
        "assert Y.shape == (120, 2) and np.isfinite(Y).all()"
    )
    for proc_idx in range(2):
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=180)
        assert res.returncode == 0, f"Subprocess {proc_idx} failed (rc={res.returncode}): {res.stderr[-400:]}"


def test_possible_rejects_insufficient_main_memory_with_main_memory_reason_cpu():
    """CPU-runnable guard: possible_reason checks host main memory and reports 'main memory'."""
    from unittest import mock
    import torch
    from meridian._stream import host_memory_need, possible, possible_reason

    need = host_memory_need(17_772_221, 50, k_local=15)
    assert need > 25 * 2**30
    with mock.patch("meridian._screen.supported", return_value=True), \
         mock.patch("torch.cuda.mem_get_info", return_value=(20 * 2**30, 24 * 2**30)):
        ok, reason = possible_reason(17_772_221, 50, torch.device("cuda"), None, k_local=15, main_memory=14 * 2**30)
        assert not ok and reason is not None and "main memory" in reason
        assert not possible(17_772_221, 50, torch.device("cuda"), None, k_local=15, main_memory=14 * 2**30)


def test_free_memory_reads_nested_cgroup_subpath_cpu(tmp_path):
    """CPU-runnable guard: free_memory() respects nested /proc/self/cgroup v1/v2 memory limits."""
    from meridian.meridian import free_memory

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable: 500000000 kB\n")
    cg_v1 = tmp_path / "cg1"
    sub_v1 = cg_v1 / "ta-container123"
    sub_v1.mkdir(parents=True)
    (sub_v1 / "memory.limit_in_bytes").write_text(str(16 * 2**30))
    (sub_v1 / "memory.usage_in_bytes").write_text(str(4 * 2**30))
    (sub_v1 / "memory.stat").write_text("inactive_file 0\n")
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("6:memory:/ta-container123\n")
    avail = free_memory(
        meminfo_path=str(meminfo),
        cgroup_v2_dir=str(tmp_path / "no_v2"),
        cgroup_v1_dir=str(cg_v1),
        proc_cgroup_path=str(proc_cg),
    )
    assert abs(avail - 12 * 2**30) < 1024


def test_cpu_init_parallel_runtime_guard_and_3d_warm_cache(tmp_path):
    """Defensive _init_parallel_runtime_cpu() guard is idempotent and 3-D warm-cache runs cleanly across consecutive processes."""
    from pathlib import Path
    from meridian._cpu import _init_parallel_runtime_cpu
    _init_parallel_runtime_cpu()
    _init_parallel_runtime_cpu()

    cache_dir = tmp_path / "nb_cache_3d"
    cache_dir.mkdir()
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    worker = (
        f"import sys, numpy as np; sys.path.insert(0, {src_root!r}); "
        "from meridian import MERIDIAN; "
        "X = np.random.default_rng(0).standard_normal((200, 16)).astype(np.float32); "
        "Y = MERIDIAN(device='cpu', n_components=3, seed=0, n_epochs=30).fit_transform(X); "
        "assert Y.shape == (200, 3) and np.isfinite(Y).all()"
    )
    for step in range(2):
        env = os.environ.copy()
        env["NUMBA_CACHE_DIR"] = str(cache_dir)
        env["NUMBA_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        p = subprocess.run([sys.executable, "-c", worker], env=env, capture_output=True, text=True, timeout=180)
        assert p.returncode == 0, f"3-D warm-cache step {step} failed rc={p.returncode}: {p.stderr[-600:]}"
