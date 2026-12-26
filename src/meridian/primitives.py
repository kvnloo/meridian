"""Landmark hierarchy, local graph, spectral start and particle-mesh forces."""
from __future__ import annotations
import math
import threading
import numpy as np
import torch


def get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def default_n_macro(n: int, n_macro: int | None = None) -> int:
    """Default density-tempered macro-patch count bounded by dataset size."""
    if n_macro is None:
        m = min(384, max(48, int(round(1.5 * math.sqrt(n)))))
    else:
        m = min(int(n_macro), max(8, n // 16))
    return min(m, max(4, n // 2))


def far_rank_scores(q64: torch.Tensor, ref64: torch.Tensor, ref_n64: torch.Tensor, q_len: torch.Tensor) -> torch.Tensor:
    """Overflow-safe scale-normalized distance ranking (||x||^2 - 2 q^T x) / ||q|| for far queries."""
    return (ref_n64.unsqueeze(0) - 2.0 * (q64 @ ref64.T)) / q_len[:, None]


def far_norm_threshold(dtype: torch.dtype | np.dtype) -> float:
    """Unified norm cutoff derived from finfo(dtype) where floating-point squares
    or offset distances lose half their mantissa precision or overflow."""
    fi = torch.finfo(dtype) if isinstance(dtype, torch.dtype) else np.finfo(dtype)
    return float(min(1.0 / math.sqrt(float(fi.eps)), math.sqrt(float(fi.max))))


# ---------------------------------------------------------------------------
# 1. Density-Tempered IVF-Voronoi Hierarchy + Fast Exact IVF k-NN
# ---------------------------------------------------------------------------

def _device_centers(x, first, count, alpha, generator):
    """Exact sequential density-tempered draws on CUDA via batched rejection sampling.

    Proposes up to 64 candidates from the current weights and accepts sequentially
    against already-accepted centers in the block with exact acceptance ratio
    new_weight / old_weight, updating all N nearest distances in one batched cdist.
    """
    n = len(x)
    dev = x.device
    chosen = np.empty(count, dtype=np.int64)
    chosen[0] = first
    nearest = torch.full((n,), torch.inf, device=dev, dtype=torch.float32)
    tiny = float(torch.finfo(torch.float32).tiny)
    start, stop = 0, 1
    while stop < count:
        batch_ids = torch.as_tensor(chosen[start:stop], device=dev, dtype=torch.long)
        d_new = torch.cdist(x, x.index_select(0, batch_ids), compute_mode="donot_use_mm_for_euclid_dist")
        nearest = torch.minimum(nearest, d_new.amin(dim=1))
        if alpha == 0.5:
            weights = nearest.double()
        else:
            scale = nearest.max().clamp_min(tiny)
            weights = (nearest / scale).double().square().pow(alpha)
        cdf = torch.cumsum(weights, dim=0)
        tot = float(cdf[-1].item())
        if tot <= 1e-12:
            chosen[stop:] = torch.randint(n, (count - stop,), generator=generator).numpy()
            break
        m = min(count - stop, 128)
        u = torch.rand((m,), generator=generator, dtype=torch.float64, device="cpu")
        v = torch.rand((m,), generator=generator, dtype=torch.float64, device="cpu").numpy()
        targets = (u * tot).clamp_max(math.nextafter(tot, 0.0)).to(dev)
        prop_t = torch.searchsorted(cdf, targets, right=True).clamp_max(n - 1)
        prop_d = nearest.index_select(0, prop_t).cpu().numpy()
        prop_x = x.index_select(0, prop_t)
        pair_d = torch.cdist(prop_x, prop_x, compute_mode="donot_use_mm_for_euclid_dist").cpu().numpy()
        prop = prop_t.cpu().numpy()
        acc = []
        acc_local = []
        for t_i in range(m):
            old_d = float(prop_d[t_i])
            best_d = old_d
            for prev_local in acc_local:
                cand = float(pair_d[t_i, prev_local])
                if cand < best_d:
                    best_d = cand
            if best_d >= old_d or (old_d > 0.0 and v[t_i] < (best_d / old_d) ** (2.0 * alpha)):
                acc.append(int(prop[t_i]))
                acc_local.append(t_i)
        if not acc:
            acc.append(int(prop[0]))
        start, stop = stop, stop + len(acc)
        chosen[start:stop] = acc
    return torch.as_tensor(chosen, device=dev, dtype=torch.long)


def density_tempered_seeding(
    X: torch.Tensor,
    n_landmarks: int,
    alpha: float = 0.5,
    seed: int = 42,
    n_lloyd: int = 3,
    subsample_cap: int = 200_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Density-tempered D^alpha landmark seeding + light Lloyd refinement."""
    N, D = X.shape
    dev = X.device
    M0 = min(n_landmarks, N)
    if M0 < 1 or subsample_cap < 1:
        raise ValueError('Landmark selection requires positive counts')
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError('alpha must be finite and nonnegative')
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if N > subsample_cap:
        sub_idx = torch.randperm(N, generator=gen)[:subsample_cap].to(dev)
        X_sub = X[sub_idx]
    else:
        X_sub = X[:N]
    Ns = X_sub.shape[0]
    first = int(torch.randint(0, Ns, (1,), generator=gen).item())
    is_cuda = dev.type == "cuda"
    with torch.no_grad():
        if dev.type == "cpu":
            from ._cpu import draw_centers
            chosen = draw_centers(X_sub, first, M0, alpha, gen)
        else:
            chosen = _device_centers(X_sub, first, M0, alpha, gen)

        centroids = X_sub[torch.as_tensor(chosen, device=dev, dtype=torch.long)].clone()

        if n_lloyd > 0:
            if is_cuda:
                x_sub64 = X_sub.double()
                ones64 = torch.ones(Ns, device=dev, dtype=torch.float64)
                for _ in range(n_lloyd):
                    c_norm = (centroids * centroids).sum(dim=1)
                    a_all = torch.empty(Ns, device=dev, dtype=torch.long)
                    for i in range(0, Ns, 32768):
                        xb = X_sub[i:i + 32768]
                        d2 = torch.addmm(c_norm, xb, centroids.T, alpha=-2.0)
                        a_all[i:i + 32768] = d2.argmin(dim=1)
                    sums = torch.zeros((M0, D), device=dev, dtype=torch.float64)
                    counts = torch.zeros(M0, device=dev, dtype=torch.float64)
                    sums.index_add_(0, a_all, x_sub64)
                    counts.index_add_(0, a_all, ones64)
                    nonempty = counts > 0
                    c_new = centroids.double()
                    c_new[nonempty] = sums[nonempty] / counts[nonempty].unsqueeze(1)
                    centroids = c_new.float()
            else:
                x_sub_cpu64 = X_sub.detach().cpu().double()
                ones_cpu64 = torch.ones(Ns, dtype=torch.float64)
                for _ in range(n_lloyd):
                    c_norm = (centroids * centroids).sum(dim=1)
                    a_all = torch.empty(Ns, device=dev, dtype=torch.long)
                    from ._cpu import addmm_bt
                    for i in range(0, Ns, 4096):
                        xb = X_sub[i:i + 4096]
                        d2 = addmm_bt(c_norm, xb, centroids, alpha=-2.0)
                        a_all[i:i + 4096] = d2.argmin(dim=1)
                    sums_cpu = torch.zeros((M0, D), dtype=torch.float64)
                    counts_cpu = torch.zeros(M0, dtype=torch.float64)
                    sums_cpu.index_add_(0, a_all, x_sub_cpu64)
                    counts_cpu.index_add_(0, a_all, ones_cpu64)
                    nonempty = counts_cpu > 0
                    c_new = centroids.detach().cpu().double()
                    c_new[nonempty] = sums_cpu[nonempty] / counts_cpu[nonempty].unsqueeze(1)
                    centroids = c_new.float()

        c_norm = (centroids * centroids).sum(dim=1)
        assign = torch.empty(N, device=dev, dtype=torch.long)
        min_d2 = torch.empty(N, device=dev, dtype=torch.float32)
        bs = 65536 if is_cuda else 8192
        for i in range(0, N, bs):
            xb = X[i:i + bs]
            if dev.type == "cpu":
                from ._cpu import addmm_bt
                md2, a = addmm_bt(c_norm, xb, centroids, alpha=-2.0).min(dim=1)
                md2.add_(xb.square().sum(dim=1))
            else:
                d2 = (xb * xb).sum(1, keepdim=True) + c_norm.unsqueeze(0) - 2.0 * (xb @ centroids.T)
                md2, a = d2.min(dim=1)
            assign[i:i + bs] = a
            min_d2[i:i + bs] = torch.clamp(md2, min=0.0)

    return centroids, assign, min_d2


def build_soft_barycenter_weights(
    X: torch.Tensor,
    centroids: torch.Tensor,
    k_soft: int = 4,
    mass_pt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute sparse soft landmark membership B (top-k_soft nearest centroids per point)."""
    N = X.shape[0]
    M0 = centroids.shape[0]
    k_eff = min(k_soft, M0)
    dev = X.device
    c_norm = (centroids * centroids).sum(dim=1)
    lm_idx = torch.empty((N, k_eff), device=dev, dtype=torch.long)
    B_vals = torch.empty((N, k_eff), device=dev, dtype=torch.float32)
    lm_mass = torch.zeros(M0, device=dev, dtype=torch.float64)
    bs = 65536 if dev.type == "cuda" else 8192

    with torch.no_grad():
        _mm_bt = None
        if dev.type == "cpu":
            from ._cpu import mm_bt as _mm_bt
        for i in range(0, N, bs):
            xb = X[i:i + bs]
            if _mm_bt is None:
                d2 = torch.clamp((xb * xb).sum(1, keepdim=True) + c_norm.unsqueeze(0) - 2.0 * (xb @ centroids.T), min=0.0)
            else:
                d2 = torch.clamp((xb * xb).sum(1, keepdim=True) + c_norm.unsqueeze(0) - 2.0 * _mm_bt(xb, centroids), min=0.0)
            vals, idx = torch.topk(d2, k=k_eff, dim=1, largest=False, sorted=True)
            d = torch.sqrt(vals)
            d0 = d[:, 0:1]
            sigma = torch.clamp(d[:, -1:] - d0, min=1e-6)
            w = torch.exp(-((d - d0) / sigma) * 2.0)
            w = w / torch.clamp(w.sum(dim=1, keepdim=True), min=1e-12)
            lm_idx[i:i + bs] = idx
            B_vals[i:i + bs] = w
            wm = (w * mass_pt[i:i + bs].unsqueeze(1)) if mass_pt is not None else w
            lm_mass.scatter_add_(0, idx.reshape(-1), wm.reshape(-1).double())

    return lm_idx, B_vals, lm_mass.float()


def ivf_knn(
    X: torch.Tensor,
    centroids: torch.Tensor | None = None,
    assign: torch.Tensor | None = None,
    k: int = 15,
    n_probe: int = 32,
    exclude_self: bool = True,
    Q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """k-NN search: exact blocked GEMM on CUDA (and on CPU when M <= n_probe),
    approximate inverted-list search (n_probe cells) on CPU when M > n_probe.
    """
    N, D = X.shape
    dev = X.device
    query_mode = Q is not None
    Q_t = X if Q is None else Q
    M_q = Q_t.shape[0]
    k_eff = min(k, N - (1 if (exclude_self and not query_mode) else 0))
    if k_eff <= 0 or M_q == 0:
        return (
            torch.zeros((M_q, 0), device=dev, dtype=torch.long),
            torch.zeros((M_q, 0), device=dev, dtype=torch.float32),
        )

    use_cpu_ivf = (
        dev.type == "cpu"
        and centroids is not None
        and assign is not None
        and len(centroids) > n_probe
    )

    with torch.no_grad():
        if use_cpu_ivf:
            from ._cpu import ivf_knn as _cpu_ivf_knn
            return _cpu_ivf_knn(
                X, centroids, assign, Q_t, k_eff, min(n_probe, len(centroids)),
                exclude_self and not query_mode,
            )

        # Exact blocked GEMM k-NN (CUDA, or CPU when n_probe covers all cells)
        x_norm = (X * X).sum(dim=1)
        q_norm = x_norm if not query_mode else (Q_t * Q_t).sum(dim=1)
        knn_idx = torch.empty((M_q, k_eff), device=dev, dtype=torch.long)
        knn_dists = torch.empty((M_q, k_eff), device=dev, dtype=torch.float32)
        if dev.type == "cuda":
            raw_bs = (256 * 1024 * 1024) // max(N * 4, 1)
            bs = max(256, min(4096, (raw_bs // 256) * 256))
        else:
            bs = 1024
        far_norm = far_norm_threshold(X.dtype) if query_mode else 0.0
        far_sq = far_norm * far_norm
        any_far = bool((~(q_norm <= far_sq)).any().item()) if query_mode else False
        f_max = float(torch.finfo(knn_dists.dtype).max)
        for i in range(0, M_q, bs):
            j = min(i + bs, M_q)
            qb = Q_t[i:j]
            qnb = q_norm[i:j]
            if any_far:
                far_mask = ~(qnb <= far_sq)
                if bool(far_mask.any().item()):
                    near_ids = torch.nonzero(~far_mask, as_tuple=False).squeeze(1)
                    _addmm = _mm = None
                    if dev.type == "cpu":
                        from ._cpu import addmm_bt as _addmm, mm_bt as _mm
                    if near_ids.numel() > 0:
                        d2_n = (torch.addmm(x_norm, qb[near_ids], X.T, alpha=-2.0) if _addmm is None else _addmm(x_norm, qb[near_ids], X, alpha=-2.0)).add_(qnb[near_ids, None]).clamp_min_(0.0)
                        vals_n, idx_n = torch.topk(d2_n, k=k_eff, dim=1, largest=False)
                        knn_idx[i + near_ids] = idx_n
                        knn_dists[i + near_ids] = torch.sqrt(vals_n.clamp_min_(0.0))
                        del d2_n, vals_n, idx_n
                    far_ids = torch.nonzero(far_mask, as_tuple=False).squeeze(1)
                    qf = qb[far_ids]
                    # Scale-normalized ranking (||x||^2 - 2 q^T x) / s omits ||q||^2 and
                    # updates scores in place so no second bs x N buffer is allocated.
                    q_len = torch.linalg.vector_norm(qf.double(), dim=1).clamp_min(1.0)
                    inv_s = (1.0 / q_len).to(X.dtype)
                    qf_s = (qf.double() / q_len[:, None]).to(X.dtype)
                    scores = torch.mm(qf_s, X.T) if _mm is None else _mm(qf_s, X)
                    scores.mul_(-2.0)
                    scores.addcmul_(inv_s[:, None], x_norm.unsqueeze(0))
                    _, idx_f = torch.topk(scores, k=k_eff, dim=1, largest=False)
                    knn_idx[i + far_ids] = idx_f
                    del scores
                    q_step = max(1, (1 << 22) // max(k_eff * D, 1))
                    for a in range(0, len(far_ids), q_step):
                        b = min(a + q_step, len(far_ids))
                        diff = qf[a:b].double().unsqueeze(1) - X[idx_f[a:b]].double()
                        knn_dists[i + far_ids[a:b]] = torch.linalg.vector_norm(diff, dim=-1).clamp_max(f_max).to(knn_dists.dtype)
                    continue
            if dev.type == "cpu":
                from ._cpu import addmm_bt
                d2 = addmm_bt(x_norm, qb, X, alpha=-2.0).add_(qnb[:, None]).clamp_min_(0.0)
            else:
                d2 = torch.addmm(x_norm, qb, X.T, alpha=-2.0).add_(qnb[:, None]).clamp_min_(0.0)
            if exclude_self and not query_mode:
                rows = torch.arange(j - i, device=dev)
                d2[rows, rows + i] = float("inf")
            vals, idx = torch.topk(d2, k=k_eff, dim=1, largest=False)
            del d2
            knn_idx[i:j] = idx
            knn_dists[i:j] = torch.sqrt(vals.clamp_min_(0.0))
            del vals, idx
    return knn_idx, knn_dists




def calibrate_local_affinities(
    knn_dists: torch.Tensor,
    target_perplexity: float | None = None,
    n_iter: int = 24,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-point (rho_i, sigma_i, p_ij) via vectorized binary search."""
    if not knn_dists.is_floating_point():
        knn_dists = knn_dists.float()
    N, k = knn_dists.shape
    dev = knn_dists.device
    if valid is None:
        target: float | torch.Tensor = math.log2(max(k, 2)) if target_perplexity is None else float(target_perplexity)
    else:
        deg = valid.sum(dim=1, keepdim=True).clamp_min(2).float()
        target = torch.log2(deg) if target_perplexity is None else float(target_perplexity)

    is_fp = knn_dists.is_floating_point()
    f_max = float(torch.finfo(knn_dists.dtype).max) if is_fp else float("inf")
    f_tiny = float(torch.finfo(knn_dists.dtype).tiny) if is_fp else 1e-30
    with torch.no_grad():
        if valid is None:
            rho = knn_dists.min(dim=1).values
            delta = torch.clamp(knn_dists - rho.unsqueeze(1), min=0.0)
            d_max = delta.max(dim=1, keepdim=True).values
            has_span = d_max > 0.0
            d_scale = torch.where(has_span, d_max, torch.ones_like(d_max))
            # Span-normalized log-space bisection is overflow-free and strictly scale-invariant
            # across the entire floating-point range without linear-step floors on sharp clusters.
            d_rel = delta / d_scale
            hi = torch.full_like(d_scale, 10.0)
            for _ in range(6):
                val = torch.exp(-d_rel / hi).sum(dim=1, keepdim=True)
                hi = torch.where(has_span & (val < target), hi * 4.0, hi)

            log_lo = torch.full_like(d_scale, math.log(1e-12))
            log_hi = torch.log(hi)
            for _ in range(n_iter):
                mid = 0.5 * (log_lo + log_hi)
                val = torch.exp(-d_rel * torch.exp(-mid)).sum(dim=1, keepdim=True)
                log_lo = torch.where(val < target, mid, log_lo)
                log_hi = torch.where(val >= target, mid, log_hi)

            sig_rel = torch.exp(0.5 * (log_lo + log_hi)).clamp_min(1e-30)
            p = torch.clamp(torch.exp(-d_rel / sig_rel), min=1e-6, max=1.0)
            sigma = torch.where(
                has_span,
                (sig_rel * d_scale).clamp(min=f_tiny, max=f_max),
                torch.full_like(d_scale, 1e-30),
            ).squeeze(1)
        else:
            vf = valid.to(knn_dists.dtype)
            rho_raw = torch.where(valid, knn_dists, torch.full_like(knn_dists, float("inf"))).min(dim=1).values
            rho = torch.where(torch.isfinite(rho_raw), rho_raw, torch.zeros_like(rho_raw))
            delta = torch.where(valid, torch.clamp(knn_dists - rho.unsqueeze(1), min=0.0), torch.zeros_like(knn_dists))
            d_max = delta.max(dim=1, keepdim=True).values
            has_span = d_max > 0.0
            d_scale = torch.where(has_span, d_max, torch.ones_like(d_max))
            d_rel = torch.where(valid, delta / d_scale, torch.zeros_like(delta))
            hi = torch.full_like(d_scale, 10.0)
            for _ in range(6):
                val = (torch.exp(-d_rel / hi) * vf).sum(dim=1, keepdim=True)
                hi = torch.where(has_span & (val < target), hi * 4.0, hi)

            log_lo = torch.full_like(d_scale, math.log(1e-12))
            log_hi = torch.log(hi)
            for _ in range(n_iter):
                mid = 0.5 * (log_lo + log_hi)
                val = (torch.exp(-d_rel * torch.exp(-mid)) * vf).sum(dim=1, keepdim=True)
                log_lo = torch.where(val < target, mid, log_lo)
                log_hi = torch.where(val >= target, mid, log_hi)

            sig_rel = torch.exp(0.5 * (log_lo + log_hi)).clamp_min(1e-30)
            p_raw = torch.clamp(torch.exp(-d_rel / sig_rel), min=1e-6, max=1.0)
            p = torch.where(valid, p_raw, torch.zeros_like(p_raw))
            sigma = torch.where(
                has_span,
                (sig_rel * d_scale).clamp(min=f_tiny, max=f_max),
                torch.full_like(d_scale, 1e-30),
            ).squeeze(1)
    return rho, sigma, p


def _bisect_gaussian_shell(
    dists: torch.Tensor,
    perp: float,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Overflow-safe, scale-invariant Shannon-entropy Gaussian kernel over a k-NN shell.

    Uses shifted span-normalized squared distances
    `(d^2 - d0^2) / (dm^2 - d0^2) = ((d - d0)/(dm - d0)) * ((d/dm + d0/dm) / (1 + d0/dm))`
    in `[0, 1]` with `d0 = min_c d`, `dm = max_c d` (order-agnostic on rescaled distances)
    and 24-step log-space bisection targeting `log(min(perp, deg - 1))`.
    """
    _, k_all = dists.shape
    if valid is None:
        eff_perp = min(float(perp), max(1.0, float(k_all - 1)))
        target_h: float | torch.Tensor = math.log(max(eff_perp, 1.0))
        d0 = dists.min(dim=1, keepdim=True).values
        dm = dists.max(dim=1, keepdim=True).values
        diff = (dists - d0).clamp_min(0.0)
        span = (dm - d0).clamp_min(0.0)
        has_span = span > 0.0
        span_s = torch.where(has_span, span, torch.ones_like(span))
        dm_s = torch.where(dm > 0.0, dm, torch.ones_like(dm))
        sum_ratio = (dists / dm_s + d0 / dm_s) / (1.0 + d0 / dm_s)
        d2_rel = torch.where(has_span, (diff / span_s) * sum_ratio, torch.zeros_like(dists))
        hi = torch.full_like(span_s, 10.0)
        for _ in range(6):
            p = torch.softmax(-d2_rel / hi, dim=1)
            h = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=1, keepdim=True)
            hi = torch.where(has_span & (h < target_h), hi * 4.0, hi)
        log_lo = torch.full_like(span_s, math.log(1e-24))
        log_hi = torch.log(hi)
        for _ in range(24):
            mid_log = 0.5 * (log_lo + log_hi)
            p = torch.softmax(-d2_rel * torch.exp(-mid_log), dim=1)
            h = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=1, keepdim=True)
            log_lo = torch.where(h < target_h, mid_log, log_lo)
            log_hi = torch.where(h >= target_h, mid_log, log_hi)
        return torch.softmax(-d2_rel * torch.exp(-0.5 * (log_lo + log_hi)), dim=1)

    vf = valid.to(dists.dtype)
    deg = vf.sum(dim=1, keepdim=True)
    has_any = deg > 0.0
    has = deg > 1.0
    target_h = torch.log(torch.clamp(deg - 1.0, min=1.0, max=float(perp)))
    d0_raw = torch.where(valid, dists, torch.full_like(dists, float("inf"))).min(dim=1, keepdim=True).values
    d0 = torch.where(torch.isfinite(d0_raw), d0_raw, torch.zeros_like(d0_raw))
    d_safe = torch.where(valid, dists, torch.zeros_like(dists))
    dm = d_safe.max(dim=1, keepdim=True).values
    diff = torch.where(valid, (d_safe - d0).clamp_min(0.0), torch.zeros_like(d_safe))
    span = (dm - d0).clamp_min(0.0)
    has_span = has & (span > 0.0)
    span_s = torch.where(has_span, span, torch.ones_like(span))
    dm_s = torch.where(dm > 0.0, dm, torch.ones_like(dm))
    sum_ratio = (d_safe / dm_s + d0 / dm_s) / (1.0 + d0 / dm_s)
    d2_rel = torch.where(valid & has_span, (diff / span_s) * sum_ratio, torch.zeros_like(dists))
    safe_valid = valid.clone()
    safe_valid[:, 0:1] = safe_valid[:, 0:1] | (~has_any)
    neg_inf = torch.full_like(d2_rel, float("-inf"))
    hi = torch.full_like(span_s, 10.0)
    for _ in range(6):
        logits = torch.where(safe_valid, -d2_rel / hi, neg_inf)
        p = torch.softmax(logits, dim=1) * vf
        h = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=1, keepdim=True)
        hi = torch.where(has_span & (h < target_h), hi * 4.0, hi)
    log_lo = torch.full_like(span_s, math.log(1e-24))
    log_hi = torch.log(hi)
    for _ in range(24):
        mid_log = 0.5 * (log_lo + log_hi)
        logits = torch.where(safe_valid, -d2_rel * torch.exp(-mid_log), neg_inf)
        p = torch.softmax(logits, dim=1) * vf
        h = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=1, keepdim=True)
        log_lo = torch.where(h < target_h, mid_log, log_lo)
        log_hi = torch.where(h >= target_h, mid_log, log_hi)
    logits = torch.where(safe_valid, -d2_rel * torch.exp(-0.5 * (log_lo + log_hi)), neg_inf)
    return torch.softmax(logits, dim=1) * vf


def _snn_cosine_overlap(
    knn_idx: torch.Tensor,
    p_mat: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact shared-nearest-neighbor cosine overlap S_ij = <p_i, p_j> / (||p_i|| ||p_j||)
    evaluated on every directed k-NN edge (i, j) in knn_idx.

    Uses compiled parallel two-pointer merge on CPU and chunked torch.searchsorted on GPU
    (< 64 MiB temp memory even at N = 200k x 60; exact parity < 1e-6).
    """
    N, k_all = int(knn_idx.shape[0]), int(knn_idx.shape[1])
    dev = knn_idx.device
    if dev.type == "cpu":
        from ._cpu import snn_cosine_cpu
        return snn_cosine_cpu(knn_idx, p_mat, valid)

    p_clean = torch.where(valid, p_mat.float(), torch.zeros_like(p_mat, dtype=torch.float32)) if valid is not None else p_mat.float()
    idx_dt = torch.int32 if N < ((1 << 31) - 1) else torch.long
    in_range = (knn_idx >= 0) & (knn_idx < N)
    eff_valid = (valid & in_range) if valid is not None else in_range
    idx_safe = torch.where(eff_valid, knn_idx, torch.full_like(knn_idx, N)).to(idx_dt)
    nb_s, ord_s = torch.sort(idx_safe, dim=1)
    p_un = p_clean / p_clean.norm(dim=1, keepdim=True).clamp_min(1e-12)
    pw_s = p_un.gather(1, ord_s)
    S = torch.zeros((N, k_all), device=dev, dtype=torch.float32)
    # Cap temporary (chunk * k_all, k_all) searchsorted workspace proportionally to graph size
    # (floor 262,144, ceiling 6,000,000 elements -> ~18 MiB at N=3k, ~240 MiB at N=200k).
    budget_elems = max(262144, min(6000000, 2 * N * k_all))
    chunk = max(1, budget_elems // max(k_all * k_all, 1))
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        n_c = b - a
        u = torch.arange(a, b, device=dev, dtype=torch.long).unsqueeze(1).expand(n_c, k_all).reshape(-1)
        v_raw = knn_idx[a:b].reshape(-1)
        v_ok = eff_valid[a:b].reshape(-1)
        v_cl = torch.where(v_ok, v_raw, torch.zeros_like(v_raw))
        iu = nb_s.index_select(0, u)
        iv = nb_s.index_select(0, v_cl)
        pos = torch.searchsorted(iv, iu).clamp_max(k_all - 1)
        hit = (iv.gather(1, pos) == iu) & (iu < N) & v_ok.unsqueeze(1)
        pu = pw_s.index_select(0, u)
        pv = pw_s.index_select(0, v_cl).gather(1, pos)
        S[a:b] = (pu * pv * hit.float()).sum(dim=1).view(n_c, k_all)
    return S.to(dtype=p_mat.dtype)


def calibrate_hybrid_affinities(
    knn_idx: torch.Tensor,
    knn_dists: torch.Tensor,
    k_local: int = 15,
    perplexity: float | None = None,
    mix: float = 1.0 / 3.0,
    valid: torch.Tensor | None = None,
    mass_pt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-scale SNN-denoised affinity graph: computes shared-neighbor cosine overlap
    S_ij from an initial raw Gaussian shell (perplexity = 2 * k_local), rescales distances
    smoothly via d_eff = d / clamp(S_ij, 1e-6)^0.25 (equivalently d_eff^2 = d^2 / sqrt(S_ij)),
    and blends Shannon-entropy Gaussian affinities (perplexity = 3 * k_local) with sharp
    local fuzzy affinities (ratio mix = k_local / perp = 1/3), symmetrized to sum(P_ij) = 1.

    Raw-distance sigma_local (from unscaled knn_dists[:, :k_local]) is returned so OOD
    diagnostics and transform() stay on the exact raw query distance scale.
    Returns (edge_src, edge_dst, edge_w, sigma_local).
    """
    if not knn_dists.is_floating_point():
        knn_dists = knn_dists.float()
    N, k_all = knn_dists.shape
    dev = knn_dists.device
    if k_all == 0:
        empty_i = torch.empty(0, device=dev, dtype=torch.long)
        empty_w = torch.empty(0, device=dev, dtype=torch.float32)
        return empty_i, empty_i, empty_w, torch.ones(N, device=dev, dtype=torch.float32)

    kl = min(int(k_local), k_all)
    perp_init = float(2 * kl)
    perp = float(3 * kl) if perplexity is None else float(perplexity)

    with torch.no_grad():
        # 1. Raw local sigma_local on unscaled knn_dists[:, :kl] for OOD/transform calibration.
        v_loc = valid[:, :kl] if valid is not None else None
        _, sigma_loc, p_loc_raw = calibrate_local_affinities(knn_dists[:, :kl], valid=v_loc)

        # 2. Scale-invariant SNN cosine rescaling: d_eff = d / clamp(S_ij, 1e-6)^0.25.
        if k_all >= 2 and N >= 2:
            p_init = _bisect_gaussian_shell(knn_dists, perp_init, valid=valid)
            S_ij = _snn_cosine_overlap(knn_idx, p_init, valid=valid)
            del p_init
            # Normalize per-row distances into [0, 1] before dividing by S_ij^0.25 so
            # d_eff stays strictly bounded in [0, 31.63] even at 1e+37 or 1e-37 input scale.
            d_clean = torch.where(valid, knn_dists, torch.zeros_like(knn_dists)) if valid is not None else knn_dists
            dm_row = d_clean.max(dim=1, keepdim=True).values
            dm_safe = torch.where(dm_row > 0.0, dm_row, torch.ones_like(dm_row))
            d_norm = torch.where(dm_row > 0.0, d_clean / dm_safe, torch.zeros_like(d_clean))
            d_eff = d_norm / S_ij.clamp_min(1e-6).sqrt().sqrt()
            del S_ij, d_clean, dm_row, dm_safe, d_norm
            if valid is not None:
                d_eff = torch.where(valid, d_eff, torch.zeros_like(d_eff))
            _, _, p_loc_raw = calibrate_local_affinities(d_eff[:, :kl], valid=v_loc)
            p_gauss = _bisect_gaussian_shell(d_eff, perp, valid=valid)
            del d_eff
        else:
            p_gauss = _bisect_gaussian_shell(knn_dists, perp, valid=valid)

        p_loc = p_loc_raw / p_loc_raw.sum(dim=1, keepdim=True).clamp_min(1e-12)
        p_gauss.mul_(1.0 - mix)
        p_gauss[:, :kl].add_(p_loc, alpha=mix)
        del p_loc, p_loc_raw
        p_comb = p_gauss

        src = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, k_all).reshape(-1)
        dst = knn_idx.reshape(-1)
        w = p_comb.reshape(-1)
        if valid is not None:
            mask = valid.reshape(-1) & (src != dst)
            src, dst, w = src[mask], dst[mask], w[mask]
            del mask
            if src.numel() == 0:
                empty_i = torch.empty(0, device=dev, dtype=torch.long)
                empty_w = torch.empty(0, device=dev, dtype=torch.float32)
                return empty_i, empty_i, empty_w, sigma_loc

        u = torch.minimum(src, dst)
        v = torch.maximum(src, dst)
        del src, dst
        keys = u * N + v
        order = torch.argsort(keys)
        keys_s = keys[order]
        del keys
        same_next = torch.zeros(keys_s.shape[0], device=dev, dtype=torch.bool)
        same_next[:-1] = keys_s[:-1] == keys_s[1:]
        del keys_s
        same_prev = torch.zeros_like(same_next)
        same_prev[1:] = same_next[:-1]
        keep = ~same_prev
        del same_prev
        idx_dup = torch.nonzero(same_next, as_tuple=False).squeeze(1)
        del same_next
        w_s = w[order]
        del p_comb, p_gauss, w
        if idx_dup.numel() > 0:
            w_s[idx_dup] = w_s[idx_dup] + w_s[idx_dup + 1]
        del idx_dup
        w_u = w_s[keep]
        del w_s
        ord_k = order[keep]
        del order, keep
        u_u = u[ord_k]
        v_u = v[ord_k]
        del u, v, ord_k

        edge_src = torch.cat([u_u, v_u], dim=0)
        edge_dst = torch.cat([v_u, u_u], dim=0)
        edge_w = torch.cat([w_u, w_u], dim=0)
        if mass_pt is not None and edge_src.numel() > 0:
            edge_w = edge_w * torch.minimum(mass_pt[edge_src], mass_pt[edge_dst])
        if edge_w.is_cuda:
            edge_w = edge_w / edge_w.sum().clamp_min(1e-12)
        else:
            from ._cpu import det_sum
            edge_w = edge_w / det_sum(edge_w).clamp_min(1e-12)
    return edge_src, edge_dst, edge_w, sigma_loc


# ---------------------------------------------------------------------------
# 3. Mass-Weighted Rank-2 Gram Initialization (PCA / Burer-Monteiro)
# ---------------------------------------------------------------------------

def burer_monteiro_init(
    D_macro: torch.Tensor,
    masses: torch.Tensor | None = None,
    init: str = "pca",
    seed: int = 42,
    n_steps: int = 140,
    target_radius: float = 2.0,
) -> torch.Tensor:
    """Mass-weighted rank-2 classical MDS (init='pca') or Burer-Monteiro descent (init='random')."""
    M0 = D_macro.shape[0]
    dev = D_macro.device
    with torch.no_grad():
        D2 = D_macro * D_macro
        if masses is not None:
            w = masses / torch.clamp(masses.sum(), min=1e-12)
        else:
            w = torch.full((M0,), 1.0 / M0, device=dev, dtype=torch.float32)

        if dev.type == "cpu":
            from ._cpu import det_sum, mm_bt
            row_mean = mm_bt(D2, w.unsqueeze(0)).squeeze(1)
            total_mean = det_sum(w * row_mean)
        else:
            row_mean = D2 @ w
            total_mean = (w * row_mean).sum()
        G = -0.5 * (D2 - row_mean.unsqueeze(1) - row_mean.unsqueeze(0) + total_mean)
        G = 0.5 * (G + G.T)
        w_safe = torch.clamp(w, min=0.1 / M0)
        w_safe = w_safe / w_safe.sum()
        sqrt_w = torch.sqrt(w_safe)
        inv_sqrt_w = torch.rsqrt(w_safe)
        G_w = G * (sqrt_w.unsqueeze(1) * sqrt_w.unsqueeze(0))
        G_w = 0.5 * (G_w + G_w.T)

        frob = det_sum(G_w.square()).sqrt() if dev.type == "cpu" else torch.norm(G_w)
        if float(frob.item()) < 1e-12:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            return torch.randn((M0, 2), generator=gen, dtype=torch.float32).to(dev) * target_radius
        G_norm = G_w / frob

        if init == "pca":
            if dev.type == "cpu":
                from ._cpu import det_eigh
                evals, evecs = det_eigh(G_norm)
            else:
                evals, evecs = torch.linalg.eigh(G_norm)
            top2_val = torch.clamp(evals[-2:], min=1e-9).flip(0)
            top2_vec = evecs[:, -2:].flip(1)
            for c in range(2):
                k_max = int(torch.argmax(torch.abs(top2_vec[:, c])).item())
                if float(top2_vec[k_max, c].item()) < 0:
                    top2_vec[:, c] = -top2_vec[:, c]
            U = top2_vec * torch.sqrt(top2_val).unsqueeze(0)
            Z = U * inv_sqrt_w.unsqueeze(1)
        else:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            U = torch.randn((M0, 2), generator=gen, dtype=torch.float32).to(dev) * 0.1
            v_pow = torch.randn((M0, 1), generator=gen, dtype=torch.float32).to(dev)
            v_pow = v_pow / torch.clamp(torch.norm(v_pow), min=1e-8)
            for _ in range(16):
                v_pow = G_norm @ v_pow
                v_pow = v_pow / torch.clamp(torch.norm(v_pow), min=1e-8)
            lam1 = float(torch.clamp((v_pow.T @ (G_norm @ v_pow)).squeeze(), min=1e-4).item())
            G_scaled = G_norm / lam1

            V = torch.zeros_like(U)
            lr, mom = 0.18, 0.85
            steps_eff = max(n_steps, 160)
            for _ in range(steps_eff):
                U_look = U + mom * V
                grad = 2.0 * (U_look @ (U_look.T @ U_look) - G_scaled @ U_look)
                gn = torch.norm(grad)
                if float(gn.item()) > 5.0:
                    grad = grad * (5.0 / gn)
                V = mom * V - lr * grad
                U = U + V
            Z = U * inv_sqrt_w.unsqueeze(1)
            Z = Z - (w_safe.unsqueeze(1) * Z).sum(dim=0, keepdim=True)

        z_norm = (Z * Z).sum(dim=1)
        if dev.type == "cpu":
            from ._cpu import mm_bt
            z_dots = mm_bt(Z, Z)
        else:
            z_dots = Z @ Z.T
        zd = torch.sqrt(torch.clamp(z_norm.unsqueeze(1) + z_norm.unsqueeze(0) - 2.0 * z_dots, min=0.0))
        med = torch.median(zd[zd > 1e-9]) if (zd > 1e-9).any() else torch.tensor(1.0, device=dev)
        Z = Z * (target_radius / torch.clamp(med, min=1e-6))
    return Z


# ---------------------------------------------------------------------------
# 4. Generalized 2D FFT Smooth Particle-Mesh Repulsion
# ---------------------------------------------------------------------------

_OFFS_CACHE_2D: dict[tuple[int, str], torch.Tensor] = {}
_RHO_TLS_2D = threading.local()


def robust_quantile_bounds(Y: torch.Tensor, q: float = 0.001) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-axis robust [q, 1-q] order-statistic bounds without torch.quantile's 16.7M limit."""
    N = Y.shape[0]
    if N < 16:
        return Y.amin(dim=0), Y.amax(dim=0)
    if Y.device.type == "cpu" and Y.dtype == torch.float32 and Y.shape[1] in (2, 3):
        if Y.shape[1] == 2:
            from ._cpu import mesh_limits
            lim = mesh_limits(Y, q=q)
            return lim[0], lim[1]
        from ._cpu import mesh_limits_3d
        lim = mesh_limits_3d(Y, q=q)
        return lim[0], lim[1]
    rank = q * (N - 1)
    idx0 = int(math.floor(rank))
    frac = float(rank - idx0)
    k_lo1 = max(1, min(N, idx0 + 1))
    k_lo2 = max(1, min(N, idx0 + 2))
    k_hi1 = max(1, min(N, N - idx0))
    k_hi2 = max(1, min(N, N - idx0 - 1))
    if Y.device.type == "cuda":
        Yt = Y.transpose(0, 1).contiguous()
        vl = torch.topk(Yt, k=k_lo2, dim=1, largest=False, sorted=True).values
        vh = torch.topk(Yt, k=k_lo2, dim=1, largest=True, sorted=True).values
        i1 = k_lo1 - 1
        i2 = k_lo2 - 1
        lo = (1.0 - frac) * vl[:, i1] + frac * vl[:, i2]
        hi = (1.0 - frac) * vh[:, i1] + frac * vh[:, i2]
        return lo, hi
    lo = (1.0 - frac) * torch.kthvalue(Y, k_lo1, dim=0).values + frac * torch.kthvalue(Y, k_lo2, dim=0).values
    hi = (1.0 - frac) * torch.kthvalue(Y, k_hi1, dim=0).values + frac * torch.kthvalue(Y, k_hi2, dim=0).values
    return lo, hi


# Note: on CUDA with box_cache supplied, fft_cauchy_repulsion_2d returns cached gradient/z_t buffers
# overwritten on the next call using the same box_cache.
def fft_cauchy_repulsion_2d(
    Y: torch.Tensor,
    grid_size: int = 256,
    beta_rep: float = 1.0,
    mass_pt: torch.Tensor | None = None,
    core: bool = False,
    step_size: float = 0.0,
    width_hint: float | None = None,
    box_cache: dict | None = None,
    refresh_box: bool = True,
    exact_small: bool = False,
) -> tuple[torch.Tensor, float] | tuple[torch.Tensor, float, dict]:
    """2D particle-mesh Cauchy repulsion on a robust quantile bulk-support domain.

    When exact_small=True on CUDA for N <= 16384 (tiled CUDA kernel; PyTorch fallback <= 3072,
    requested), evaluates exact O(N^2) pairwise Cauchy repulsion via GEMM. Otherwise,
    defines the FFT mesh over the robust bulk domain [q_0.001, q_0.999] with 14%
    margin (exact [min, max] for N < 16) so extreme heavy-tailed outliers never
    crush grid resolution; rare out-of-box points are excluded from grid deposition
    and experience smooth C^0 far-field damping (1 + d_out^2)^(-3/2).
    """
    N = Y.shape[0]
    dev = Y.device
    G = max(8, int(grid_size))
    G2 = 2 * G

    with torch.no_grad():
        if exact_small and dev.type == "cuda" and not core and N <= 16384:
            from ._opt_cuda import exact_cauchy_repulsion_2d_cuda
            if Y.dtype == torch.float32:
                Yc = Y if Y.is_contiguous() else Y.contiguous()
                if box_cache is not None and box_cache.get("_ex_n") == N and box_cache["_ex_f"].device == dev:
                    f_buf = box_cache["_ex_f"]
                    z64_buf = box_cache["_ex_z64"]
                    z32_buf = box_cache["_ex_z32"]
                else:
                    f_buf = torch.empty_like(Yc)
                    z64_buf = torch.empty(1, device=dev, dtype=torch.float64)
                    z32_buf = torch.empty(1, device=dev, dtype=torch.float32)
                    if box_cache is not None:
                        box_cache["_ex_n"] = N
                        box_cache["_ex_f"] = f_buf
                        box_cache["_ex_z64"] = z64_buf
                        box_cache["_ex_z32"] = z32_buf
                if exact_cauchy_repulsion_2d_cuda(Yc, beta_rep, mass_pt, f_buf, z64_buf, z32_buf):
                    return f_buf, z32_buf.reshape(())
        if exact_small and dev.type == "cuda" and not core and N <= 3072:
            yn = (Y * Y).sum(dim=1)
            r2 = (yn.unsqueeze(1) + yn.unsqueeze(0) - 2.0 * (Y @ Y.T)).clamp_min_(0.0)
            K = 1.0 / (1.0 + r2)
            K.fill_diagonal_(0.0)
            Kw = K * (mass_pt.unsqueeze(1) * mass_pt.unsqueeze(0)) if mass_pt is not None else K
            z_t = Kw.sum().clamp_min(1e-12)
            dK = K * Kw
            F = dK.sum(dim=1, keepdim=True) * Y - (dK @ Y)
            scale_t = (-4.0 * beta_rep) / z_t
            return F * scale_t, z_t

        if dev.type == "cuda":
            if refresh_box or box_cache is None or "origin" not in box_cache:
                q_lo, q_hi = robust_quantile_bounds(Y, q=0.001)
                span = torch.clamp(q_hi - q_lo, min=1e-3)
                pad = 0.14 * span + 1e-2
                origin = (q_lo - pad).contiguous()
                width_t = (span + 2.0 * pad).max()
                h = width_t / float(G - 1)
                inv_h = (float(G - 1) / width_t).contiguous()
                h_changed = True
                if box_cache is not None:
                    if "origin" in box_cache and box_cache["origin"].shape == origin.shape:
                        box_cache["origin"].copy_(origin); origin = box_cache["origin"]
                        box_cache["h"].copy_(h); h = box_cache["h"]
                        box_cache["inv_h"].copy_(inv_h); inv_h = box_cache["inv_h"]
                    else:
                        box_cache["origin"] = origin
                        box_cache["h"] = h
                        box_cache["inv_h"] = inv_h
                    box_cache["G"] = G
            elif box_cache.get("G") != G:
                h_changed = True
                origin = box_cache["origin"]
                width_t = box_cache["h"] * float(box_cache["G"] - 1)
                h = width_t / float(G - 1)
                inv_h = (float(G - 1) / width_t).contiguous()
                box_cache["h"] = h
                box_cache["inv_h"] = inv_h
                box_cache["G"] = G
            else:
                h_changed = False
                origin = box_cache["origin"]
                h = box_cache["h"]
                inv_h = box_cache["inv_h"]

            from ._opt_cuda import cic_scatter_2d_cuda, cic_gather_2d_cuda, cic_gather_2d_z_cuda, rfft_spec_2d_cuda
            rkey = (G2, str(dev))
            cache = getattr(_RHO_TLS_2D, "buf", None)
            if cache is None:
                cache = {}
                _RHO_TLS_2D.buf = cache
            rho_pad = cache.get(rkey)
            if rho_pad is None:
                rho_pad = torch.empty((G2, G2), device=dev, dtype=torch.float32)
                cache[rkey] = rho_pad
            rho_pad.zero_()
            Y_c = Y.contiguous()
            fft_state = box_cache.get("_fft_state") if box_cache is not None else None
            if fft_state is None or fft_state.device != dev:
                fft_state = torch.empty(2, device=dev, dtype=torch.float64)
                if box_cache is not None:
                    box_cache["_fft_state"] = fft_state
                    box_cache["_z_raw_buf"] = fft_state[:1]
                    box_cache["_m2_buf"] = fft_state[1:2]
            fft_state.zero_()
            m2_buf = box_cache["_m2_buf"] if box_cache is not None else fft_state[1:2]
            used_fused = cic_scatter_2d_cuda(Y_c, origin, inv_h, mass_pt, rho_pad, G, m2_out=m2_buf)
            if not used_fused:
                top = G - 1.0001
                u_raw = (Y[:, 0] - origin[0]) * inv_h
                v_raw = (Y[:, 1] - origin[1]) * inv_h
                in_box = (u_raw >= 0.0) & (u_raw <= top) & (v_raw >= 0.0) & (v_raw <= top)
                u = torch.clamp(u_raw, 0.0, top)
                v = torch.clamp(v_raw, 0.0, top)
                ix = u.long(); iy = v.long(); fx = u - ix.float(); fy = v - iy.float()
                w00 = (1.0 - fx) * (1.0 - fy); w10 = fx * (1.0 - fy); w01 = (1.0 - fx) * fy; w11 = fx * fy
                grid_flat = torch.zeros(G * G, device=dev, dtype=torch.float32)
                idx00 = ix * G + iy; idx10 = (ix + 1) * G + iy; idx01 = ix * G + (iy + 1); idx11 = (ix + 1) * G + (iy + 1)
                m_in = (mass_pt * in_box.to(torch.float32)) if mass_pt is not None else in_box.to(torch.float32)
                grid_flat.scatter_add_(0, idx00, w00 * m_in); grid_flat.scatter_add_(0, idx10, w10 * m_in)
                grid_flat.scatter_add_(0, idx01, w01 * m_in); grid_flat.scatter_add_(0, idx11, w11 * m_in)
                rho_pad[:G, :G] = grid_flat.view(G, G)
                fx64 = fx.double(); fy64 = fy.double(); h2_fb = h.double() * h.double()
                px = 2.0 * fx64 * (1.0 - fx64); py = 2.0 * fy64 * (1.0 - fy64)
                q_ii = (1.0 - px) * (1.0 - py) + (px * (1.0 - py) + (1.0 - px) * py) / (1.0 + h2_fb) + (px * py) / (1.0 + 2.0 * h2_fb)
                m2_buf = (m_in.double().square() * q_ii).sum()
            # Batched 1xG2xG2 rfft2 returns row-major contiguous (G+1, 1) so rfft_spec_2d coalesces all 6 arrays.
            rho_fft = torch.fft.rfft2(rho_pad.unsqueeze(0))[0]
            ker_key = (G, bool(core))
            ker_fft = None if (h_changed or box_cache is None or box_cache.get("_ker_key") != ker_key) else box_cache.get("_ker_fft")
            if ker_fft is None:
                okey = (G, str(dev))
                offs_u = _OFFS_CACHE_2D.get(okey)
                if offs_u is None:
                    o = torch.arange(G2, device=dev, dtype=torch.float32)
                    offs_u = torch.where(o < G, o, o - G2)
                    _OFFS_CACHE_2D[okey] = offs_u
                offs = offs_u * h
                dx = offs.unsqueeze(1); dy = offs.unsqueeze(0)
                r2 = dx * dx + dy * dy
                K = 1.0 / (1.0 + r2)
                dK = (K / (h * h + r2)) if core else (K * K)
                ker_fft = torch.fft.rfft2(torch.stack([K, dx * dK, dy * dK], dim=0))
                h2_s = h * h
                s_cic = torch.ones_like(h2_s)
                if box_cache is not None:
                    if "_ker_fft" in box_cache and box_cache["_ker_fft"].shape == ker_fft.shape and box_cache["_ker_fft"].dtype == ker_fft.dtype:
                        box_cache["_ker_fft"].copy_(ker_fft); ker_fft = box_cache["_ker_fft"]
                        box_cache["_s_cic"].copy_(s_cic); s_cic = box_cache["_s_cic"]
                    else:
                        box_cache["_ker_fft"] = ker_fft
                        box_cache["_s_cic"] = s_cic
                    box_cache["_ker_key"] = ker_key
            else:
                s_cic = box_cache["_s_cic"]
            spec_out = box_cache.get("_spec_out") if box_cache is not None else None
            z_raw_buf = box_cache.get("_z_raw_buf") if box_cache is not None else None
            if used_fused and box_cache is not None:
                sw = int(rho_fft.shape[1])
                if spec_out is None or spec_out.shape != (2, G2, sw) or spec_out.device != dev:
                    spec_out = torch.empty((2, G2, sw), device=dev, dtype=rho_fft.dtype)
                    box_cache["_spec_out"] = spec_out
            if used_fused and spec_out is not None and isinstance(s_cic, torch.Tensor) and rfft_spec_2d_cuda(rho_fft, ker_fft, spec_out, z_raw_buf, clear_z=False):
                F_full = torch.fft.irfft2(spec_out, s=(G2, G2)).contiguous()
                z_t_buf = box_cache.get("_z_t_buf")
                if z_t_buf is None or z_t_buf.device != dev:
                    z_t_buf = torch.empty((), device=dev, dtype=torch.float32)
                    box_cache["_z_t_buf"] = z_t_buf
                grad_rep = box_cache.get("_grad_rep")
                if grad_rep is None or grad_rep.shape != Y_c.shape or grad_rep.device != dev or not grad_rep.is_contiguous():
                    grad_rep = torch.empty(Y_c.shape, device=dev, dtype=torch.float32)
                    box_cache["_grad_rep"] = grad_rep
                if cic_gather_2d_z_cuda(
                    Y_c, origin, inv_h, mass_pt, F_full[0], F_full[1],
                    z_raw_buf, m2_buf, s_cic, z_t_buf, grad_rep, G,
                    1.0 / float(G2 * G2), -4.0 * float(beta_rep),
                ):
                    return grad_rep, z_t_buf
                z_raw64 = z_raw_buf[0] * (1.0 / float(G2 * G2))
                z_t = (z_raw64 - m2_buf.reshape(()).double()).to(torch.float32).clamp_min(1e-12)
                scale_t = ((-4.0 * beta_rep) / z_t).reshape(1)
                F_grid = F_full[:, :G, :G].contiguous()
                if cic_gather_2d_cuda(Y_c, origin, inv_h, mass_pt, F_grid[0], F_grid[1], scale_t, grad_rep, G):
                    return grad_rep, z_t
                # Both CUDA gather kernels returned False: compute PyTorch CIC indices before falling through.
                top = G - 1.0001
                u_raw = (Y[:, 0] - origin[0]) * inv_h
                v_raw = (Y[:, 1] - origin[1]) * inv_h
                u = torch.clamp(u_raw, 0.0, top)
                v = torch.clamp(v_raw, 0.0, top)
                ix = u.long(); iy = v.long(); fx = u - ix.float(); fy = v - iy.float()
                w00 = (1.0 - fx) * (1.0 - fy); w10 = fx * (1.0 - fy); w01 = (1.0 - fx) * fy; w11 = fx * fy
                idx00 = ix * G + iy; idx10 = (ix + 1) * G + iy; idx01 = ix * G + (iy + 1); idx11 = (ix + 1) * G + (iy + 1)
            else:
                pw = (rho_fft.real.square() + rho_fft.imag.square()) * ker_fft[0].real
                z_raw = (2.0 * pw.sum() - pw[:, 0].sum() - pw[:, G].sum()) / float(G2 * G2)
                # Subtract exact expected 2D CIC diagonal self-energy (critical for weighted HT atlases)
                z_t = (z_raw.double() - m2_buf.reshape(()).double()).to(torch.float32).clamp_min(1e-12)
                F_grid = torch.fft.irfft2(rho_fft.unsqueeze(0) * ker_fft[1:], s=(G2, G2))[:, :G, :G].contiguous()
                scale_t = (-4.0 * beta_rep) / z_t
                if not isinstance(scale_t, torch.Tensor):
                    scale_t = torch.tensor(scale_t, device=dev, dtype=torch.float32)
                if used_fused:
                    grad_rep = torch.empty_like(Y_c)
                    if cic_gather_2d_cuda(Y_c, origin, inv_h, mass_pt, F_grid[0], F_grid[1], scale_t, grad_rep, G):
                        return grad_rep, z_t
                    top = G - 1.0001
                    u_raw = (Y_c[:, 0] - origin[0]) * inv_h
                    v_raw = (Y_c[:, 1] - origin[1]) * inv_h
                    u = torch.clamp(u_raw, 0.0, top)
                    v = torch.clamp(v_raw, 0.0, top)
                    ix = u.long(); iy = v.long(); fx = u - ix.float(); fy = v - iy.float()
                    w00 = (1.0 - fx) * (1.0 - fy); w10 = fx * (1.0 - fy); w01 = (1.0 - fx) * fy; w11 = fx * fy
                    idx00 = ix * G + iy; idx10 = (ix + 1) * G + iy; idx01 = ix * G + (iy + 1); idx11 = (ix + 1) * G + (iy + 1)
            Fx_flat = F_grid[0].reshape(-1); Fy_flat = F_grid[1].reshape(-1)
            fx_i = w00 * Fx_flat[idx00] + w10 * Fx_flat[idx10] + w01 * Fx_flat[idx01] + w11 * Fx_flat[idx11]
            fy_i = w00 * Fy_flat[idx00] + w10 * Fy_flat[idx10] + w01 * Fy_flat[idx01] + w11 * Fy_flat[idx11]
            d2_out = ((u_raw - u).square() + (v_raw - v).square()) * (h * h)
            decay = torch.pow(1.0 + d2_out, -1.5)
            if mass_pt is not None:
                decay = decay * mass_pt
            return torch.stack([fx_i * decay * scale_t, fy_i * decay * scale_t], dim=1), z_t

        if (not refresh_box) and box_cache is not None and "origin" in box_cache:
            if box_cache.get("G") != G:
                origin = box_cache["origin"]
                width = float(box_cache["h"]) * float(box_cache["G"] - 1)
                h = width / (G - 1)
                inv_h = 1.0 / h
                box_cache["h"] = h
                box_cache["inv_h"] = inv_h
                box_cache["G"] = G
                box_cache.pop("_cpu_ker", None)
            else:
                origin = box_cache["origin"]
                h = float(box_cache["h"])
                inv_h = float(box_cache["inv_h"])
        else:
            q_lo, q_hi = robust_quantile_bounds(Y, q=0.001)
            span = torch.clamp(q_hi - q_lo, min=1e-3)
            pad = 0.14 * span + 1e-2
            origin = q_lo - pad
            extent = span + 2.0 * pad
            width = float(extent.max().item())
            h = width / (G - 1)
            inv_h = 1.0 / h
            if box_cache is not None:
                box_cache["origin"] = origin
                box_cache["h"] = h
                box_cache["inv_h"] = inv_h
                box_cache["G"] = G
                box_cache.pop("_cpu_ker", None)

        if dev.type == "cpu" and Y.dtype == torch.float32:
            from ._cpu import Mesh
            interpolator = Mesh(Y, origin, inv_h, G, mass_pt, drop_outside=True)
            return interpolator.repulsion(h, core, beta_rep, box_cache=box_cache)

        Yf = Y.float()
        mf = mass_pt.float() if mass_pt is not None else None
        top = G - 1.0001
        u_raw = (Yf[:, 0] - origin[0]) * inv_h
        v_raw = (Yf[:, 1] - origin[1]) * inv_h
        in_box = (u_raw >= 0.0) & (u_raw <= top) & (v_raw >= 0.0) & (v_raw <= top)
        u = torch.clamp(u_raw, 0.0, top)
        v = torch.clamp(v_raw, 0.0, top)
        ix = u.long(); iy = v.long(); fx = u - ix.float(); fy = v - iy.float()
        w00 = (1.0 - fx) * (1.0 - fy); w10 = fx * (1.0 - fy); w01 = (1.0 - fx) * fy; w11 = fx * fy
        grid_flat = torch.zeros(G * G, device=dev, dtype=torch.float32)
        idx00 = ix * G + iy; idx10 = (ix + 1) * G + iy; idx01 = ix * G + (iy + 1); idx11 = (ix + 1) * G + (iy + 1)
        m_in = (mf * in_box.to(torch.float32)) if mf is not None else in_box.to(torch.float32)
        grid_flat.scatter_add_(0, idx00, w00 * m_in); grid_flat.scatter_add_(0, idx10, w10 * m_in)
        grid_flat.scatter_add_(0, idx01, w01 * m_in); grid_flat.scatter_add_(0, idx11, w11 * m_in)
        rho_pad = torch.zeros((G2, G2), device=dev, dtype=torch.float32)
        rho_pad[:G, :G] = grid_flat.view(G, G)

        rho_fft = torch.fft.rfft2(rho_pad)
        okey = (G, str(dev))
        offs_u = _OFFS_CACHE_2D.get(okey)
        if offs_u is None:
            o = torch.arange(G2, device=dev, dtype=torch.float32)
            offs_u = torch.where(o < G, o, o - G2)
            _OFFS_CACHE_2D[okey] = offs_u
        offs = offs_u * h
        dx = offs.unsqueeze(1); dy = offs.unsqueeze(0)
        r2 = dx * dx + dy * dy
        K = 1.0 / (1.0 + r2)
        dK = (K / (h * h + r2)) if core else (K * K)

        Phi_grid = torch.fft.irfft2(rho_fft * torch.fft.rfft2(K), s=(G2, G2))[:G, :G]
        Fx_grid = torch.fft.irfft2(rho_fft * torch.fft.rfft2(dx * dK), s=(G2, G2))[:G, :G]
        Fy_grid = torch.fft.irfft2(rho_fft * torch.fft.rfft2(dy * dK), s=(G2, G2))[:G, :G]

        Phi_flat = Phi_grid.reshape(-1)
        Fx_flat = Fx_grid.reshape(-1)
        Fy_flat = Fy_grid.reshape(-1)
        phi_i = w00 * Phi_flat[idx00] + w10 * Phi_flat[idx10] + w01 * Phi_flat[idx01] + w11 * Phi_flat[idx11]
        fx_i = w00 * Fx_flat[idx00] + w10 * Fx_flat[idx10] + w01 * Fx_flat[idx01] + w11 * Fx_flat[idx11]
        fy_i = w00 * Fy_flat[idx00] + w10 * Fy_flat[idx10] + w01 * Fy_flat[idx01] + w11 * Fy_flat[idx11]
        d2_out = ((u_raw - u).square() + (v_raw - v).square()) * (h * h)
        decay_phi = 1.0 / (1.0 + d2_out)
        decay_grad = decay_phi * torch.sqrt(decay_phi)
        # Exact Parseval identity: Z_part = <rho, rho * K> over in-box particles
        phi_in = phi_i * m_in
        fx_i = fx_i * decay_grad
        fy_i = fy_i * decay_grad
        if mf is not None:
            fx_i = fx_i * mf; fy_i = fy_i * mf
        h2_ex = float(h) * float(h)
        fx64 = fx.double(); fy64 = fy.double()
        px = 2.0 * fx64 * (1.0 - fx64); py = 2.0 * fy64 * (1.0 - fy64)
        q_ii = (1.0 - px) * (1.0 - py) + (px * (1.0 - py) + (1.0 - px) * py) / (1.0 + h2_ex) + (px * py) / (1.0 + 2.0 * h2_ex)
        z_self_ex = float((m_in.double().square() * q_ii).sum().item())
        Z_part = max(float(phi_in.double().sum().item()) - z_self_ex, 1e-12)
        scale = -4.0 * beta_rep / Z_part
        grad_rep = torch.stack([fx_i * scale, fy_i * scale], dim=1)

    return grad_rep, Z_part
