"""A coarse MERIDIAN atlas and a local, all-row graph on its projected charts.

Only the atlas is used for out-of-sample placement. The second level orders
nearby points using actual high-dimensional distances, without storing the
full reference or an n-by-k graph. It does not promise exact re-projection.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
from scipy import sparse
import torch

from ._atlas import AtlasIndex
from ._metrics import normalize_chunk_torch, normalize_rows_float32, preprocess_fit_stats
from .primitives import density_tempered_seeding, get_device


def _choose_atlas_weighted(x, size, device, seed, metric="euclidean"):
    """Full-corpus streaming density-tempered sample with exact Horvitz-Thompson weights.

    Fits a sqrt-codebook on a bounded sample, streams ALL N rows in memory-bounded chunks to
    compute exact global cell populations (and exact full-corpus Chan/Welford mean/scale for
    Euclidean inputs), selects the top `size` arrivals under exponential clocks weighted by
    sqrt(n_cell), and computes exact post-stratified Horvitz-Thompson weights
    w_tilde_i = (size / N) * (n_{c(i)} / m_{c(i)}) summing to `size`.
    """
    n = int(x.shape[0])
    d = int(x.shape[1])
    is_sp = sparse.issparse(x)
    x_src = (x.tocsr() if not sparse.isspmatrix_csr(x) else x) if is_sp else x

    if n <= size:
        return x_src, np.arange(n, dtype=np.int64), None, None, None

    rng = np.random.default_rng(seed)
    # 1. Fit codebook on a bounded sample (<= 200k rows, <= ~256 MB float32)
    cb_cap = min(n, 200_000, max(4096, (1 << 26) // max(d, 1)))
    if cb_cap < n:
        cb_ids = np.sort(rng.choice(n, cb_cap, replace=False))
        x_cb = x_src[cb_ids]
    else:
        x_cb = x_src

    x_mean, x_scale = preprocess_fit_stats(x_cb, metric)
    u_cb = normalize_rows_float32(x_cb, metric, x_mean, x_scale)
    pts_cb = torch.as_tensor(u_cb, device=device, dtype=torch.float32)
    n_cb = max(8, min(2048, math.isqrt(min(n, 1_500_000))))
    n_cb = min(n_cb, max(4, len(pts_cb) // 2))
    cb_centroids, _, _ = density_tempered_seeding(
        pts_cb, n_cb, seed=seed, n_lloyd=2, subsample_cap=min(65536, len(pts_cb)),
    )
    del pts_cb, u_cb

    cb_norm = cb_centroids.square().sum(dim=1)
    mean_t = torch.as_tensor(x_mean, device=device, dtype=torch.float64) if x_mean is not None else None
    chunk = max(1024, min(262_144, (1 << 26) // max(d, n_cb, 1)))

    # 2. Pass 1 over ALL N rows: exact global cell counts + exact NaN/Inf validation
    # + exact Chan/Welford parallel mean/variance for Euclidean inputs (zero extra pass).
    counts = np.zeros(len(cb_centroids), dtype=np.int64)
    cell_chunks: list[np.ndarray] | None = [] if n <= 20_000_000 else None
    track_stats = metric == "euclidean"
    wf_n = 0
    wf_mean = torch.zeros(d, device=device, dtype=torch.float64) if track_stats else None
    wf_m2 = torch.zeros((), device=device, dtype=torch.float64) if track_stats else None
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        part = x_src[a:b].toarray() if is_sp else np.ascontiguousarray(x_src[a:b])
        raw_t = torch.as_tensor(part, device=device)
        q = normalize_chunk_torch(raw_t, metric, mean_t, x_scale)
        if track_stats:
            wf_sub = max(256, (1 << 23) // max(d, 1))
            for sa in range(0, int(raw_t.shape[0]), wf_sub):
                sb = min(sa + wf_sub, int(raw_t.shape[0]))
                t64 = raw_t[sa:sb].double()
                nb = sb - sa
                blk_mean = t64.mean(dim=0)
                blk_m2 = (t64 - blk_mean.unsqueeze(0)).square().sum()
                if wf_n == 0:
                    wf_mean = blk_mean
                    wf_m2 = blk_m2
                    wf_n = nb
                else:
                    tot_n = wf_n + nb
                    delta = blk_mean - wf_mean
                    wf_mean = wf_mean + delta * (float(nb) / float(tot_n))
                    wf_m2 = wf_m2 + blk_m2 + delta.square().sum() * (float(wf_n) * float(nb) / float(tot_n))
                    wf_n = tot_n
        c_ids = torch.addmm(cb_norm, q, cb_centroids.T, alpha=-2.0).argmin(dim=1).cpu().numpy()
        counts += np.bincount(c_ids, minlength=len(cb_centroids))
        if cell_chunks is not None:
            cell_chunks.append(c_ids.astype(np.int16, copy=False))
    sqrt_counts = np.sqrt(np.maximum(counts, 1).astype(np.float64))

    full_mean = None
    full_scale = None
    if track_stats and wf_n > 0:
        full_mean = wf_mean.cpu().numpy().astype(np.float64)
        fs = math.sqrt(max(float(wf_m2.item()) / float(max(wf_n * d, 1)), 0.0))
        full_scale = fs if (math.isfinite(fs) and fs > 0.0) else 1.0

    # 3. Pass 2: select exact top-`size` arrivals across ALL N rows in O(size) RAM
    if cell_chunks is not None:
        all_cells = np.concatenate(cell_chunks)
        del cell_chunks
        times = rng.standard_exponential(n) * sqrt_counts[all_cells]
        pick = np.argpartition(times, size - 1)[:size]
        pick.sort()
        pick_cells = all_cells[pick].astype(np.int64, copy=False)
        del all_cells
    else:
        best_times = np.empty(0, dtype=np.float64)
        best_ids = np.empty(0, dtype=np.int64)
        best_cells = np.empty(0, dtype=np.int64)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            part = x_src[a:b].toarray() if is_sp else np.ascontiguousarray(x_src[a:b])
            q = normalize_chunk_torch(torch.as_tensor(part, device=device), metric, mean_t, x_scale)
            c_ids = torch.addmm(cb_norm, q, cb_centroids.T, alpha=-2.0).argmin(dim=1).cpu().numpy()
            t_blk = rng.standard_exponential(b - a) * sqrt_counts[c_ids]
            id_blk = np.arange(a, b, dtype=np.int64)
            c_blk = c_ids.astype(np.int64, copy=False)
            if len(best_times) == 0:
                if len(t_blk) <= size:
                    best_times, best_ids, best_cells = t_blk, id_blk, c_blk
                else:
                    sel = np.argpartition(t_blk, size - 1)[:size]
                    best_times, best_ids, best_cells = t_blk[sel], id_blk[sel], c_blk[sel]
            else:
                comb_t = np.concatenate([best_times, t_blk])
                comb_i = np.concatenate([best_ids, id_blk])
                comb_c = np.concatenate([best_cells, c_blk])
                if len(comb_t) <= size:
                    best_times, best_ids, best_cells = comb_t, comb_i, comb_c
                else:
                    sel = np.argpartition(comb_t, size - 1)[:size]
                    best_times, best_ids, best_cells = comb_t[sel], comb_i[sel], comb_c[sel]
        ord_id = np.argsort(best_ids)
        pick = best_ids[ord_id]
        pick_cells = best_cells[ord_id]

    m_c = np.bincount(pick_cells, minlength=len(counts))
    w_raw = counts[pick_cells].astype(np.float64) / np.maximum(m_c[pick_cells], 1).astype(np.float64)
    w_sum = float(w_raw.sum())
    w_tilde = (w_raw * (float(size) / max(w_sum, 1e-12))).astype(np.float32)

    sample = x_src[pick]
    return sample, pick.astype(np.int64, copy=False), w_tilde, full_mean, full_scale


def _choose_atlas_with_indices(x, size, device, seed, metric="euclidean"):
    """Full-corpus streaming density-tempered sample without replacement (dense or sparse CSR)."""
    sample, pick, _, _, _ = _choose_atlas_weighted(x, size, device, seed, metric=metric)
    return sample, pick


def _choose_atlas(x, size, device, seed, metric="euclidean"):
    """A density-tempered sample without replacement, not a coverage guarantee."""
    return _choose_atlas_with_indices(x, size, device, seed, metric=metric)[0]


@torch.no_grad()
def project_atlas(model, x, *, n_newton=10, compute_ift=False, diagnostics=True,
                  chunk_size=262144):
    """The same frozen-neighbor placement for the training stream and new rows."""
    dev = get_device(model.device_str)
    state = model._get_dev_state(dev)
    d = state["X_ref"].shape[1]
    if x.ndim != 2 or x.shape[1] != d:
        raise ValueError(f"Expected 2D input with {d} features, got {x.shape}")
    metric = getattr(model, "metric", "euclidean")
    mean = torch.as_tensor(model._x_mean, device=dev, dtype=torch.float64) if model._x_mean is not None else None
    k = model._k_eff
    index = state.get("atlas_index")
    if index is None:
        index = AtlasIndex(state, k, model._n_probe_eff)
        state["atlas_index"] = index
    # Bound rows-by-D feature storage AND rows-by-centers distance storage independently
    chunk = min(chunk_size, max(64, (1 << 26) // max(len(index.centers), d, k, 1)))
    inner = min(chunk, max(64, (1 << 26) // max(d * k, 2 * k * k, 1)))
    keys = ["Y"]
    if diagnostics:
        keys.extend(["novelty", "in_dist_support", "distortion_kl"])
        if compute_ift:
            keys.extend(["crowding_anisotropy", "jacobian_norm"])
    is_sp = sparse.issparse(x)
    x_src = x.tocsr() if is_sp and not sparse.isspmatrix_csr(x) else x
    n_rows = int(x_src.shape[0])
    out_dim = int(state["Y_ref"].shape[1])
    result = {key: np.empty((n_rows, out_dim) if key == "Y" else n_rows, dtype=np.float32)
              for key in keys}
    for start in range(0, n_rows, chunk):
        part_raw = x_src[start:start + chunk]
        part = np.ascontiguousarray(part_raw.toarray() if is_sp else part_raw)
        q = normalize_chunk_torch(torch.as_tensor(part, device=dev), metric, mean, model._x_scale)
        ids, dist = index(q)
        for i in range(0, len(q), inner):
            local = slice(i, i + inner)
            rows = slice(start + i, start + min(i + inner, len(q)))
            placed = model._place_neighbors(q[local], ids[local], dist[local], state,
                                            n_newton, compute_ift, diagnostics, chunk_size=inner)
            for key, dest in result.items():
                dest[rows] = placed[key].cpu().numpy()
    return result


@torch.no_grad()
def stream_density_cap_2d(
    y_np: np.ndarray,
    high_dim: float,
    device: torch.device,
    *,
    atlas_size: int | None = None,
    k_neighbors: int = 15,
    chunk_size: int = 1 << 20,
    max_steps: int | None = None,
    tol_cell: float = 5e-3,
) -> np.ndarray:
    """Self-stopping, tethered O(N) 2D excess-density relaxation after atlas projection.

    Solves the semi-implicit proximal-point fixed-point iteration
        Y_{t+1} = (Y_t - 0.5 * h^2 * hd * grad_y p(Y_t) + alpha * Y_0) / (1 + alpha),
    whose stationary point satisfies Y* = Y_0 - sigma^2 * hd * grad_y p(Y*) using the
    exact same _density_cap_field_2d C^1 pressure as Phase-B density_cap_step_2d. The
    tether radius sigma = sqrt(k_neighbors * A_ell / (pi * atlas_size)) is the exact
    radius of a 2D disk holding k_neighbors atlas atoms at the in-box mean atlas density
    atlas_size / A_ell (so alpha = (pi * atlas_size * m_max) / (4 * k_neighbors * m_tot)
    is strictly dimensionless and yields an approximately grid-spacing-independent fixed
    point once the grid resolves cluster width). Stops when rms(Y_{t+1} - Y_t) < tol_cell * h
    (a fixed per-step tolerance, not distance to equilibrium), or immediately if no cell
    exceeds m_max on step 1 or the in-box layout is collinear. When max_steps is None, the
    safety cap adapts to the tether contraction rate as max(256, ceil(log(1 / tol_cell) /
    log1p(alpha))); large exact-duplicate masses (e.g. a large fraction of rows at one
    coordinate) can still hit this cap while remaining finite and bounded. Keeps Y_0 and Y
    resident in GPU VRAM when free memory exceeds 5 * N * 8 bytes, and streams in chunks
    otherwise.
    """
    from .primitives import _density_cap_field_2d, robust_quantile_bounds

    n = int(y_np.shape[0])
    hd = max(0.0, min(1.0, float(high_dim)))
    if n < 16 or hd <= 0.0 or (max_steps is not None and max_steps <= 0) or y_np.ndim != 2 or y_np.shape[1] != 2:
        return y_np
    a_sz = max(1, int(n if atlas_size is None else min(int(atlas_size), n)))
    k_eff = max(1, int(k_neighbors))

    stride = max(1, n // (1 << 21))
    sample = np.ascontiguousarray(y_np[::stride], dtype=np.float32)
    q_lo_t, q_hi_t = robust_quantile_bounds(torch.from_numpy(sample), q=0.001)
    q_lo = q_lo_t.double().numpy()
    q_hi = q_hi_t.double().numpy()
    span = np.maximum(q_hi - q_lo, 1e-6)
    pad = 0.14 * span + 1e-2
    ox, oy = float(q_lo[0] - pad[0]), float(q_lo[1] - pad[1])
    width = float(np.max(span + 2.0 * pad))

    g_raw = 1 << max(0, math.isqrt(max(2 * n, 1)).bit_length() - 1)
    G = max(64, min(1024, g_raw))
    h = width / float(G - 1)
    inv_h = 1.0 / h
    top = float(G) - 1.0001
    # -0.25 = -0.5 (half-cell step factor) * 0.5 (central difference 1/2), matching density_cap_step_2d.
    step_scale = -0.25 * h * hd
    stop_rms = float(tol_cell) * h

    is_cuda = device.type == "cuda"
    use_cuda_cic = False
    resident = False
    if is_cuda:
        from ._opt_cuda import cic_gather_2d_cuda, cic_scatter_2d_cuda
        origin_t = torch.tensor([ox, oy], device=device, dtype=torch.float32)
        inv_h_t = torch.tensor([inv_h], device=device, dtype=torch.float32)
        sc_t = torch.tensor([step_scale], device=device, dtype=torch.float32)
        rho = torch.empty((G, G), device=device, dtype=torch.float32)
        use_cuda_cic = True
        y0_dev = y_dev = disp_dev = None
        try:
            free_bytes = int(torch.cuda.mem_get_info(device)[0])
            # Need Y0, Y, disp (3 * n * 8 bytes) plus square() temp and headroom.
            if free_bytes > 5 * n * 8 + 16 * G * G * 4 + (256 << 20):
                y0_dev = torch.as_tensor(np.ascontiguousarray(y_np, dtype=np.float32), device=device)
                y_dev = y0_dev.clone()
                disp_dev = torch.empty((n, 2), device=device, dtype=torch.float32)
                resident = True
        except RuntimeError:
            y0_dev = y_dev = disp_dev = None
            resident = False
    else:
        rho_flat = torch.empty(G * G, device=device, dtype=torch.float32)

    if not resident:
        out = np.array(y_np, dtype=np.float32, copy=True)
    step_chunk = max(1024, int(chunk_size))
    m_max_ref: float | None = None
    alpha = 0.0
    inv_1pa = 1.0
    n_cap = 256 if max_steps is None else int(max_steps)
    step_idx = 0
    while step_idx < n_cap:
        if resident:
            rho.zero_()
            if not cic_scatter_2d_cuda(y_dev, origin_t, inv_h_t, None, rho, G, m2_out=None):
                out = y_dev.cpu().numpy()
                del y0_dev, y_dev, disp_dev
                resident = False
                use_cuda_cic = False
                rho_flat = torch.zeros(G * G, device=device, dtype=torch.float32)
        if not resident and use_cuda_cic:
            rho.zero_()
            for s in range(0, n, step_chunk):
                yb = torch.as_tensor(out[s:s + step_chunk], device=device, dtype=torch.float32).contiguous()
                if not cic_scatter_2d_cuda(yb, origin_t, inv_h_t, None, rho, G, m2_out=None):
                    use_cuda_cic = False
                    rho_flat = torch.zeros(G * G, device=device, dtype=torch.float32)
                    break
        if not resident and not use_cuda_cic:
            rho_flat.zero_()
            for s in range(0, n, step_chunk):
                yb = torch.as_tensor(out[s:s + step_chunk], device=device, dtype=torch.float32)
                ur = (yb[:, 0] - ox) * inv_h
                vr = (yb[:, 1] - oy) * inv_h
                ok = (ur >= 0.0) & (ur <= top) & (vr >= 0.0) & (vr <= top)
                if not bool(ok.any()):
                    continue
                u = ur[ok]; v = vr[ok]
                ix = u.long(); iy = v.long()
                fx = u - ix.float(); fy = v - iy.float()
                r0 = ix * G + iy; r1 = r0 + G
                rho_flat.scatter_add_(0, r0, (1.0 - fx) * (1.0 - fy))
                rho_flat.scatter_add_(0, r0 + 1, (1.0 - fx) * fy)
                rho_flat.scatter_add_(0, r1, fx * (1.0 - fy))
                rho_flat.scatter_add_(0, r1 + 1, fx * fy)
            rho = rho_flat.view(G, G)

        gx, gy, pressure, m_max_t = _density_cap_field_2d(rho, m_max_override=m_max_ref)
        if m_max_ref is None:
            m_val = float(m_max_t.item())
            m_tot_val = float(rho.sum().item())
            if not (math.isfinite(m_val) and m_val > 0.0 and m_tot_val > 0.0):
                break
            m_max_ref = m_val
            # alpha = 0.5 * h^2 / sigma^2 with sigma^2 = k_eff * A_ell / (pi * a_sz)
            # and A_ell_cells = 2 * m_tot_val / m_max_ref.
            alpha = (math.pi * float(a_sz) * m_max_ref) / (4.0 * float(k_eff) * m_tot_val)
            inv_1pa = 1.0 / (1.0 + alpha)
            if max_steps is None and 0.0 < float(tol_cell) < 1.0 and alpha > 0.0:
                n_cap = max(n_cap, int(math.ceil(-math.log(float(tol_cell)) / math.log1p(alpha))))
            if not bool((pressure > 0.0).any()):
                break
        gx = gx.contiguous()
        gy = gy.contiguous()

        d2_sum = 0.0
        if resident:
            if cic_gather_2d_cuda(y_dev, origin_t, inv_h_t, None, gx, gy, sc_t, disp_dev, G):
                # Semi-implicit update: delta = (disp + alpha * (y0 - y)) / (1 + alpha)
                disp_dev.add_(y0_dev, alpha=alpha).add_(y_dev, alpha=-alpha).mul_(inv_1pa)
                d2_sum = float(disp_dev.square().sum().item())
                y_dev.add_(disp_dev)
            else:
                out = y_dev.cpu().numpy()
                del y0_dev, y_dev, disp_dev
                resident = False
                use_cuda_cic = False
                rho_flat = torch.zeros(G * G, device=device, dtype=torch.float32)

        if not resident:
            gather_fallback_from: int | None = None
            if use_cuda_cic:
                for s in range(0, n, step_chunk):
                    e = min(s + step_chunk, n)
                    yb = torch.as_tensor(out[s:e], device=device, dtype=torch.float32).contiguous()
                    y0b = torch.as_tensor(np.ascontiguousarray(y_np[s:e], dtype=np.float32), device=device)
                    disp = torch.empty(yb.shape, device=device, dtype=torch.float32)
                    if not cic_gather_2d_cuda(yb, origin_t, inv_h_t, None, gx, gy, sc_t, disp, G):
                        use_cuda_cic = False
                        rho_flat = torch.zeros(G * G, device=device, dtype=torch.float32)
                        gather_fallback_from = s
                        break
                    disp.add_(y0b, alpha=alpha).add_(yb, alpha=-alpha).mul_(inv_1pa)
                    d2_sum += float(disp.square().sum().item())
                    out[s:e] = (yb + disp).cpu().numpy()
            if (not use_cuda_cic) or (gather_fallback_from is not None):
                start_s = 0 if gather_fallback_from is None else gather_fallback_from
                gx_f = gx.reshape(-1); gy_f = gy.reshape(-1)
                for s in range(start_s, n, step_chunk):
                    e = min(s + step_chunk, n)
                    yb = torch.as_tensor(out[s:e], device=device, dtype=torch.float32)
                    y0b = torch.as_tensor(np.ascontiguousarray(y_np[s:e], dtype=np.float32), device=device)
                    ur = (yb[:, 0] - ox) * inv_h
                    vr = (yb[:, 1] - oy) * inv_h
                    u = torch.clamp(ur, 0.0, top); v = torch.clamp(vr, 0.0, top)
                    ix = u.long(); iy = v.long()
                    fx = u - ix.float(); fy = v - iy.float()
                    w00 = (1.0 - fx) * (1.0 - fy); w01 = (1.0 - fx) * fy
                    w10 = fx * (1.0 - fy); w11 = fx * fy
                    r0 = ix * G + iy; r1 = r0 + G
                    dx_g = w00 * gx_f[r0] + w01 * gx_f[r0 + 1] + w10 * gx_f[r1] + w11 * gx_f[r1 + 1]
                    dy_g = w00 * gy_f[r0] + w01 * gy_f[r0 + 1] + w10 * gy_f[r1] + w11 * gy_f[r1 + 1]
                    d2_out = ((ur - u).square() + (vr - v).square()) * (h * h)
                    decay = torch.pow(1.0 + d2_out, -1.5)
                    ddx = (dx_g * decay * step_scale + alpha * (y0b[:, 0] - yb[:, 0])) * inv_1pa
                    ddy = (dy_g * decay * step_scale + alpha * (y0b[:, 1] - yb[:, 1])) * inv_1pa
                    d2_sum += float((ddx.square() + ddy.square()).sum().item())
                    out[s:e, 0] = (yb[:, 0] + ddx).cpu().numpy()
                    out[s:e, 1] = (yb[:, 1] + ddy).cpu().numpy()

        if step_idx >= 1 and math.sqrt(d2_sum / float(n)) < stop_rms:
            break
        step_idx += 1
    if resident:
        return y_dev.cpu().numpy()
    return out


@torch.no_grad()
def fit_meridian_megascale(model, X_np, atlas_size: int = 200_000,
                          n_polish_epochs: int | None = None, chunk_size: int = 262144,
                          verbose: bool = False):
    """Fit a density-tempered atlas, project every row, then refine in local charts."""
    from ._charts import refine

    if atlas_size < 4:
        raise ValueError("atlas_size must be in >= 4")
    if (n_polish_epochs is not None and n_polish_epochs < 0) or chunk_size < 1:
        raise ValueError("Expected nonnegative n_polish_epochs and positive chunk_size")
    dev = get_device(model.device_str)
    times = [time.perf_counter()]
    metric = getattr(model, "metric", "euclidean")
    sample, atlas_idx, w_tilde, full_mean, full_scale = _choose_atlas_weighted(
        X_np, atlas_size, dev, model.seed, metric=metric
    )
    times.append(time.perf_counter())
    # Fit a separate instance so a failed streaming pass cannot leave a
    # partially fitted estimator or references to a stale device cache.
    atlas = copy.copy(model)._fit_reference(
        sample, atlas=True, sample_weights=w_tilde,
        x_mean_override=full_mean, x_scale_override=full_scale,
    )
    del sample
    times.append(time.perf_counter())
    # Project training rows onto the atlas with the exact same placement & novelty law as transform().
    y = project_atlas(atlas, X_np, chunk_size=chunk_size, diagnostics=False)["Y"]
    # Refinement reorders the whole map but never consults the frozen atlas.
    # Release its device mirror before allocating the stable-sort workspace.
    atlas._dev_cache = None
    times.append(time.perf_counter())
    if n_polish_epochs is None or n_polish_epochs > 0:
        high_dim = (1.0 - float(getattr(atlas, "_w_iso", 0.0))) * (1.0 - float(getattr(atlas, "alpha_geo_", 0.0)))
        if y.ndim == 2 and y.shape[1] == 2 and high_dim > 0.0:
            y = stream_density_cap_2d(
                y, high_dim, dev,
                atlas_size=int(atlas._Y_ref.shape[0]),
                k_neighbors=int(atlas._k_eff),
                chunk_size=max(chunk_size, 4 << 20),
            )
        y = refine(
            X_np, y, atlas._k_eff, n_polish_epochs, dev,
            atlas._x_mean, atlas._x_scale, metric=metric, w_iso=None,
        )
        # Synchronize the frozen atlas coordinates with the post-refinement local
        # chart frame so transform() queries inherit refined fine-scale geometry.
        atlas._Y_ref = torch.from_numpy(y[atlas_idx].copy())
        atlas._dev_cache = None
    times.append(time.perf_counter())
    if verbose:
        print("MERIDIAN (s):", dict(zip(("sampling", "atlas", "projection", "charts"),
                                          np.diff(times).round(3).tolist())), flush=True)
    atlas.embedding_ = y
    model.__dict__.update(vars(atlas))
    return model
