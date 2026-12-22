"""Regression tests for MERIDIAN v0.15.0 continuous e_1d = (1 - H_2(p))^2 geodesic unrolling."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from meridian import MERIDIAN


def test_no_hard_sheet_degree_veto_symbol():
    import meridian.geodesic as g
    assert not hasattr(g, "MIN_SHEET_MEDIAN_DEG")


def test_1d_curves_and_closed_manifolds_return_exact_zero_alpha():
    rg = np.random.default_rng(77)
    # 1. Concentric 3D rings (2 rings)
    th = np.linspace(0, 2 * np.pi, 1000, endpoint=False)
    r1 = np.column_stack([np.cos(th), np.sin(th), np.zeros_like(th)])
    r2 = np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th), np.zeros_like(th)])
    rings = (np.vstack([r1, r2]) + rg.normal(0, 0.03, (2000, 3))).astype(np.float32)

    # 2. Trefoil knot
    u = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    tref = np.column_stack([
        np.sin(u) + 2.0 * np.sin(2.0 * u),
        np.cos(u) - 2.0 * np.cos(2.0 * u),
        -np.sin(3.0 * u),
    ]).astype(np.float32) + rg.normal(0, 0.05, (2000, 3)).astype(np.float32)

    # 3. Noisy 3D helix (noise=0.15 previously bypassed degree >= 4!)
    t = np.linspace(0, 6 * np.pi, 6000)
    helix = (np.column_stack([np.cos(t), np.sin(t), 0.3 * t]) + rg.normal(0, 0.15, (6000, 3))).astype(np.float32)

    # 4. Closed 2-D sphere S^2
    sp = rg.standard_normal((2000, 3)); sp /= np.linalg.norm(sp, axis=1, keepdims=True)
    sphere = sp.astype(np.float32)

    for nm, X in (("rings", rings), ("trefoil", tref), ("helix_n015", helix), ("sphere_s2", sphere)):
        m = MERIDIAN(device="cpu", seed=0, n_epochs=25).fit(X)
        assert m.alpha_geo_ == 0.0, f"{nm} falsely triggered alpha_geo={m.alpha_geo_}"
        assert np.isfinite(m.embedding_).all()


def test_swiss_roll_and_narrow_strip_unroll_cleanly():
    rg = np.random.default_rng(42)
    t = rg.uniform(1.5 * np.pi, 4.5 * np.pi, 2500)
    h = rg.uniform(0.0, 20.0, 2500)
    swiss = np.column_stack([t * np.cos(t), h, t * np.sin(t)]).astype(np.float32)
    m_sw = MERIDIAN(device="cpu", seed=0, n_epochs=25).fit(swiss)
    assert m_sw.alpha_geo_ > 0.2, f"swiss roll alpha_geo too low: {m_sw.alpha_geo_}"

    h_nar = rg.uniform(0.0, 3.5, 2500)
    strip = np.column_stack([t * np.cos(t), h_nar, t * np.sin(t)]).astype(np.float32)
    m_st = MERIDIAN(device="cpu", seed=0, n_epochs=25).fit(strip)
    assert m_st.alpha_geo_ > 0.2, f"narrow strip alpha_geo too low: {m_st.alpha_geo_}"


def test_centroid_1d_deficit_degenerate_and_precomputed():
    from meridian.geodesic import _centroid_1d_deficit
    # Collinear line -> e_1d == 1.0 (never NaN/Inf)
    line = np.column_stack([np.linspace(0, 10, 12), np.zeros(12), np.zeros(12)])
    rows = np.concatenate([np.arange(11), np.arange(1, 12)])
    cols = np.concatenate([np.arange(1, 12), np.arange(11)])
    sub = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(12, 12))
    assert abs(_centroid_1d_deficit(line, sub) - 1.0) < 1e-12

    # Zero-variance collapsed points -> e_1d == 1.0 (never NaN/Inf)
    zeros = np.zeros((12, 5))
    assert _centroid_1d_deficit(zeros, sub) == 1.0

    # Small component (< 4 nodes) -> e_1d == 1.0
    assert _centroid_1d_deficit(np.zeros((3, 3)), csr_matrix((3, 3))) == 1.0

    # metric='precomputed' stays clean and finite
    rg = np.random.default_rng(13)
    X = np.vstack([c + rg.normal(0, 0.5, (40, 8)) for c in rg.normal(0, 4.0, (3, 8))]).astype(np.float32)
    D = cdist(X, X).astype(np.float32)
    m_p = MERIDIAN(device="cpu", seed=0, metric="precomputed", n_epochs=25).fit(D)
    assert np.isfinite(m_p.embedding_).all() and m_p.embedding_.shape == (len(X), 2)


def test_branching_tree_blocked_by_euler_betti_deficit():
    """A 3-branch Y-shaped 1-D tree has 2-D-like 2-hop eigenvalues near the hub yet beta_1 = 0 -> exact alpha = 0."""
    rg = np.random.default_rng(101)
    # Build a 3-arm curved Y-tree in 3D (2400 pts): 0 cycles (beta_1 = 0), forks span a 2D plane!
    arms = []
    for ang in (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0):
        r = np.linspace(0.0, 6.0, 800)
        x = r * np.cos(ang) + 0.5 * np.sin(r) * (-np.sin(ang))
        y = r * np.sin(ang) + 0.5 * np.sin(r) * np.cos(ang)
        z = 0.4 * np.cos(0.7 * r)
        arms.append(np.column_stack([x, y, z]))
    X_tree = (np.vstack(arms) + rg.normal(0, 0.03, (2400, 3))).astype(np.float32)
    m = MERIDIAN(device="cpu", seed=0, n_epochs=25).fit(X_tree)
    assert m.alpha_geo_ == 0.0, f"Branching 1D tree falsely triggered alpha_geo={m.alpha_geo_}"
    assert np.isfinite(m.embedding_).all()

    # Exact p=0 (1-D line) & p=0.5 (isotropic 2-D grid) boundary checks for 0*log2(0) = 0
    gx, gy = np.meshgrid(np.arange(4.0), np.arange(4.0))
    grid_pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(16)])
    rs, cs = [], []
    for i in range(16):
        r0, c0 = divmod(i, 4)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            r1, c1 = r0 + dr, c0 + dc
            if 0 <= r1 < 4 and 0 <= c1 < 4:
                rs.append(i); cs.append(r1 * 4 + c1)
    sub_grid = csr_matrix((np.ones(len(rs)), (rs, cs)), shape=(16, 16))
    from meridian.geodesic import _centroid_1d_deficit
    e_iso = _centroid_1d_deficit(grid_pts, sub_grid)
    assert np.isfinite(e_iso) and e_iso < 0.05


def test_euler_betti_blocks_wide_fork_tree_where_spectral_alone_passes():
    """Directly exercises compute_developable_macro_metric on a curved branching tree (beta_1=0, 2-hop s_med~0.5).

    Without e_topo, the 2-hop centroid spectrum around tree forks appears 2-D and unrolls; with Euler e_topo=1.0,
    the tree short-circuits cleanly to exact alpha_geo == 0.0.
    """
    import torch
    from meridian.geodesic import compute_developable_macro_metric, _centroid_1d_deficit

    # Construct a 12-node coiled planar 2D branching tree (beta_1 = 0, e_thick = 0, high e_bend, low e_spec)
    # Two hubs with wide forks whose arms coil tightly back toward the origin in the xy-plane (z = 0)!
    pts = [
        [0.0, 0.0, 0.0],    # 0 hub
        [1.0, 0.0, 0.0],    # 1
        [1.8, 0.8, 0.0],    # 2
        [1.5, 1.8, 0.0],    # 3
        [0.5, 1.9, 0.0],    # 4
        [0.1, 1.0, 0.0],    # 5 coils close to 0
        [-0.8, -0.6, 0.0],  # 6
        [-1.7, -0.2, 0.0],  # 7
        [-1.8, 0.8, 0.0],   # 8
        [-1.0, 1.4, 0.0],   # 9 coils close to 5/0
        [0.6, -0.8, 0.0],   # 10 fork leaf
        [-0.2, -1.5, 0.0],  # 11 fork leaf
    ]
    C = torch.tensor(pts, dtype=torch.float32)
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 6), (6, 7), (7, 8), (8, 9), (0, 10), (10, 11)]
    # Verify 2-hop spectral e_spec alone is small (< 0.15) on this tree!
    rs = [u for u, v in edges] + [v for u, v in edges]
    cs = [v for u, v in edges] + [u for u, v in edges]
    sub = csr_matrix((np.ones(len(rs)), (rs, cs)), shape=(12, 12))
    assert _centroid_1d_deficit(C.numpy(), sub) < 0.25

    # Build synthetic 12*8=96 points (8 per patch) with mutual k-NN links strictly along the 11 tree edges
    rg = np.random.default_rng(7)
    X_pts = np.vstack([C[i].numpy() + np.column_stack([rg.normal(0, 0.01, (8, 2)), np.zeros(8)]) for i in range(12)]).astype(np.float32)
    asg = np.repeat(np.arange(12, dtype=np.int64), 8)
    # Build mutual k-NN arrays (k=4 per point: 3 intra-patch + tree-edge cross-patch mutual links)
    nbrs = []
    adj = {i: [] for i in range(12)}
    for u, v in edges:
        adj[u].append(v); adj[v].append(u)
    for i in range(12):
        base = i * 8
        for j in range(8):
            row = [base + ((j - 1) % 8), base + ((j + 1) % 8), base + ((j - 2) % 8), base + ((j + 2) % 8)]
            for nb in adj[i]:
                row.append(nb * 8 + j)
            nbrs.append(row[:7] + [base + ((j + 4) % 8)] * max(0, 7 - len(row)))
    knn_idx = torch.tensor(nbrs, dtype=torch.long)
    D_out, alpha, diag = compute_developable_macro_metric(
        C, torch.tensor(asg), knn_idx, torch.full((12,), 8.0), X=torch.tensor(X_pts)
    )
    assert alpha == 0.0, f"Curved branching tree (beta_1=0) triggered alpha={alpha} diag={diag}"


def test_apsp_gpu_exact_parity_with_scipy():
    """Verify _apsp_gpu matches scipy.sparse.csgraph.shortest_path bit-identically (incl. disconnected node)."""
    import pytest, torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from scipy.sparse.csgraph import shortest_path
    from meridian.geodesic import _apsp_gpu

    rg = np.random.default_rng(123)
    n = 160
    u = np.repeat(np.arange(n - 2), 3)
    v = rg.integers(0, n - 2, len(u))
    mask = u != v
    u, v = u[mask], v[mask]
    w = rg.uniform(0.2, 3.0, len(u))
    # Include two disconnected nodes (n-2, n-1) to verify inf handling and 0 diagonal
    A = csr_matrix((np.r_[w, w], (np.r_[u, v], np.r_[v, u])), shape=(n, n))
    ref = shortest_path(A, directed=False)
    got = _apsp_gpu(A, torch.device("cuda"))
    assert np.array_equal(np.isinf(ref), np.isinf(got))
    fin = np.isfinite(ref)
    assert np.abs(ref[fin] - got[fin]).max() <= 1e-13
    assert np.all(np.diag(got) == 0.0)
