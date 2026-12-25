"""single-ULP scale invariance regression tests (X * 0.1 vs X / 10.0 and tied shells)."""
import numpy as np
from sklearn.datasets import load_digits

from meridian import MERIDIAN


def test_float64_single_ulp_scale_invariance():
    """X * 0.1 and X / 10.0 produce identical float64 fit() and transform_with_diagnostics() outputs."""
    X = load_digits().data.astype(np.float64)
    X_tr, X_q = X[:-100], X[-100:]
    m0 = MERIDIAN(device="cpu", seed=0).fit(X_tr)
    m_mul = MERIDIAN(device="cpu", seed=0).fit(X_tr * 0.1)
    m_div = MERIDIAN(device="cpu", seed=0).fit(X_tr / 10.0)
    assert np.max(np.abs(m0.embedding_ - m_mul.embedding_)) == 0.0
    assert np.max(np.abs(m0.embedding_ - m_div.embedding_)) == 0.0
    q0 = m0.transform_with_diagnostics(X_q)
    q_mul = m_mul.transform_with_diagnostics(X_q * 0.1)
    q_div = m_div.transform_with_diagnostics(X_q / 10.0)
    assert np.max(np.abs(q0["Y"] - q_mul["Y"])) == 0.0
    assert np.max(np.abs(q0["Y"] - q_div["Y"])) == 0.0
    assert np.max(np.abs(q0["novelty"] - q_mul["novelty"])) == 0.0
    assert np.max(np.abs(q0["novelty"] - q_div["novelty"])) == 0.0


def test_tied_lattice_float32_scale_novelty_stability():
    """Boundary-vanishing shell weights eliminate 1-ULP float32 tie-shell novelty jumps on regular lattices."""
    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, 20), np.linspace(0.0, 1.0, 20))
    grid = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(400), np.zeros(400)]).astype(np.float64)
    X_tr, X_q = grid[:-100], grid[-100:]
    m0 = MERIDIAN(device="cpu", seed=0).fit(X_tr)
    m_f32 = MERIDIAN(device="cpu", seed=0).fit((X_tr * 0.1).astype(np.float32))
    q0 = m0.transform_with_diagnostics(X_q)
    q_f32 = m_f32.transform_with_diagnostics((X_q * 0.1).astype(np.float32))
    # Prior uniform shell average jumped by +18.18 on this 2.4e-7 ULP shift; boundary-vanishing stays < 0.05!
    assert float(np.max(np.abs(q0["novelty"] - q_f32["novelty"]))) < 0.05
    # And true 5x far OOD queries still trigger high novelty & near-zero support.
    q_ood = m0.transform_with_diagnostics(X_q * 5.0 + 10.0)
    assert float(np.median(q_ood["novelty"])) > 10.0
    assert float(np.median(q_ood["in_dist_support"])) < 0.05
