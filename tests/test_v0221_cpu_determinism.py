"""Tests for exact thread-count-independent (T=1/4/8) CPU determinism and linear algebra parity."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from meridian._cpu import addmm_bt, det_eigh, det_eigvalsh_batch, det_pinv_sym, det_solve, mm_bt


def test_deterministic_cpu_linalg_accuracy():
    """Pure-Numba deterministic matmul, eigh, batch eigvalsh, pinv, and solve match torch.linalg, including edge cases."""
    rng = np.random.default_rng(7)

    # 1. mm_bt & addmm_bt (float32 and float64)
    A32 = torch.from_numpy(rng.standard_normal((137, 29)).astype(np.float32))
    B32 = torch.from_numpy(rng.standard_normal((73, 29)).astype(np.float32))
    bias32 = torch.from_numpy(rng.standard_normal((73,)).astype(np.float32))
    assert float((mm_bt(A32, B32) - (A32 @ B32.T)).abs().max()) < 5e-5
    assert float((addmm_bt(bias32, A32, B32, alpha=-2.0) - torch.addmm(bias32, A32, B32.T, alpha=-2.0)).abs().max()) < 1e-4

    A64 = torch.from_numpy(rng.standard_normal((65, 31)).astype(np.float64))
    B64 = torch.from_numpy(rng.standard_normal((51, 31)).astype(np.float64))
    assert float((mm_bt(A64, B64) - (A64 @ B64.T)).abs().max()) < 1e-12

    # 2. det_eigh on symmetric indefinite matrix
    M = rng.standard_normal((48, 48))
    S = torch.from_numpy(0.5 * (M + M.T))
    w, v = det_eigh(S)
    w_ref, _ = torch.linalg.eigh(S)
    assert float((w - w_ref).abs().max()) < 1e-12
    assert float((S @ v - v * w.unsqueeze(0)).abs().max()) < 1e-12
    assert float((v.T @ v - torch.eye(48, dtype=torch.float64)).abs().max()) < 1e-12

    # 3. det_eigvalsh_batch on (32, 20, 20)
    Mb = rng.standard_normal((32, 20, 20))
    Sb = torch.from_numpy(0.5 * (Mb + np.swapaxes(Mb, 1, 2)))
    wb = det_eigvalsh_batch(Sb)
    wb_ref = torch.linalg.eigvalsh(Sb)
    assert float((wb - wb_ref).abs().max()) < 1e-12

    # 4. det_pinv_sym on rank-deficient Laplacian, indefinite matrix, and empty 0x0 tensor
    W = np.abs(rng.standard_normal((36, 36)))
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    L = torch.from_numpy(np.diag(W.sum(1)) - W)
    Lp = det_pinv_sym(L, rcond=1e-12)
    Lp_ref = torch.linalg.pinv(L, rcond=1e-12, hermitian=True)
    assert torch.isfinite(Lp).all()
    assert float((Lp - Lp_ref).abs().max()) < 1e-11

    Sp = det_pinv_sym(S, rcond=1e-12)
    Sp_ref = torch.linalg.pinv(S, rcond=1e-12, hermitian=True)
    assert torch.isfinite(Sp).all()
    assert float((Sp - Sp_ref).abs().max()) < 1e-11

    empty = torch.empty((0, 0), dtype=torch.float64)
    assert det_pinv_sym(empty).shape == (0, 0)

    # 5. det_solve on well-conditioned system and LinAlgError on exact singular matrix
    As = torch.from_numpy(rng.standard_normal((40, 40)) + 8.0 * np.eye(40))
    Bs = torch.from_numpy(rng.standard_normal((40, 5)))
    Xs = det_solve(As, Bs)
    assert float((As @ Xs - Bs).abs().max()) < 1e-12

    with pytest.raises(torch.linalg.LinAlgError):
        det_solve(torch.zeros((4, 4), dtype=torch.float64), torch.ones((4, 2), dtype=torch.float64))


def test_cpu_end_to_end_bit_exact_across_thread_counts(tmp_path):
    """2-D fit (incl. N=20,000), transform, diagnostics, partial_fit, 3-D N=3,000 default-epoch fit, and 3-D joint partial_fit are bit-exact across T=1, 4, 8."""
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    worker = f"""
import sys, numpy as np
sys.path.insert(0, {src_root!r})
from meridian import MERIDIAN

out_dir = sys.argv[1]
rng = np.random.default_rng(19)
X_flat = rng.standard_normal((1500, 24)).astype(np.float32)
X_q = rng.standard_normal((120, 24)).astype(np.float32)

# Curved Swiss roll (triggers geodesic unrolling alpha_geo > 0)
t = np.linspace(1.5 * np.pi, 4.5 * np.pi, 1500)
h = rng.uniform(-6.0, 6.0, 1500)
X_roll = np.column_stack([t * np.cos(t), h, t * np.sin(t)]).astype(np.float32)

m_flat = MERIDIAN(device="cpu", seed=0, n_epochs=80).fit(X_flat)
np.save(f"{{out_dir}}/flat.npy", m_flat.embedding_)
diag = m_flat.transform_with_diagnostics(X_q)
np.save(f"{{out_dir}}/transform.npy", diag["Y"])
np.save(f"{{out_dir}}/distortion_kl.npy", diag["distortion_kl"])

m_roll = MERIDIAN(device="cpu", seed=0, n_epochs=80).fit(X_roll)
np.save(f"{{out_dir}}/roll.npy", m_roll.embedding_)

m_pf_f = MERIDIAN(device="cpu", seed=0, n_epochs=80).fit(X_flat)
m_pf_f.partial_fit(X_q, freeze_reference=True, n_update_epochs=30)
np.save(f"{{out_dir}}/pf_frozen.npy", m_pf_f.embedding_)

m_pf_j = MERIDIAN(device="cpu", seed=0, n_epochs=80).fit(X_flat)
m_pf_j.partial_fit(X_q, freeze_reference=False, n_update_epochs=30)
np.save(f"{{out_dir}}/pf_joint.npy", m_pf_j.embedding_)

# Large 2-D fit crossing M_macro^2 > 32,768 ATen OpenMP reduction threshold
X_20k = rng.standard_normal((20000, 30)).astype(np.float32)
m_20k = MERIDIAN(device="cpu", seed=0, n_epochs=25).fit(X_20k)
np.save(f"{{out_dir}}/fit_20k.npy", m_20k.embedding_)

# 3-D fit at N=3,000 (default epochs, Mesh3D FFT + .sqrt().sqrt()) and 3-D joint partial_fit (2,000 + 200)
X_3d_3k = np.random.default_rng(77).standard_normal((3000, 30)).astype(np.float32)
m_3d_3k = MERIDIAN(device="cpu", n_components=3, seed=0).fit(X_3d_3k)
np.save(f"{{out_dir}}/fit_3d_3k.npy", m_3d_3k.embedding_)

X_3d_2k = rng.standard_normal((2000, 30)).astype(np.float32)
X_3d_q = rng.standard_normal((200, 30)).astype(np.float32)
m_3d_pf = MERIDIAN(device="cpu", n_components=3, seed=0, n_epochs=60).fit(X_3d_2k)
m_3d_pf.partial_fit(X_3d_q, freeze_reference=False, n_update_epochs=30)
np.save(f"{{out_dir}}/pf_joint_3d_2k.npy", m_3d_pf.embedding_)
"""
    cache_dir = tmp_path / "numba_cache"
    cache_dir.mkdir()
    outs = {}
    keys = ("flat", "roll", "transform", "distortion_kl", "pf_frozen", "pf_joint", "fit_20k", "fit_3d_3k", "pf_joint_3d_2k")
    for T in (8, 4, 1):
        out_dir = tmp_path / f"out_T{T}"
        out_dir.mkdir()
        env = os.environ.copy()
        env["NUMBA_CACHE_DIR"] = str(cache_dir)
        env["NUMBA_NUM_THREADS"] = str(T)
        env["OMP_NUM_THREADS"] = str(T)
        env["MKL_NUM_THREADS"] = str(T)
        env["OPENBLAS_NUM_THREADS"] = str(T)
        p = subprocess.run([sys.executable, "-c", worker, str(out_dir)], env=env, capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, f"T={T} failed: {p.stderr[-800:]}"
        outs[T] = {k: np.load(out_dir / f"{k}.npy") for k in keys}

    for key in keys:
        for T in (4, 8):
            diff = float(np.max(np.abs(outs[1][key] - outs[T][key])))
            assert diff == 0.0, f"{key}: T=1 vs T={T} max_abs_diff={diff}"
