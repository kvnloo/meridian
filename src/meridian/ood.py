"""Reference-calibrated novelty and local projection, shared by both fit sizes."""
from __future__ import annotations
import math
import torch

from .primitives import far_norm_threshold



def _shell_weights(dists: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Unbiased outer-shell boundary taper: w_j = clamp((d_max - d_j) / (1e-3 * d_max), 0, 1).

    Assigns exact weight 0 to arbitrary tied neighbors on the outer k-th distance shell d_max
    (eliminating 1-ULP tie-shell novelty jumps on regular lattices and quantized data) while
    staying strictly uniform (w_j == 1) across every interior neighbor on continuous clouds.
    Falls back smoothly to uniform weights when all valid neighbors share the same distance.
    """
    if valid is None:
        d_max = dists.max(dim=1, keepdim=True).values
        d_min = dists.min(dim=1, keepdim=True).values
        span = (1e-3 * d_max).clamp_min(1e-12)
        w = ((d_max - dists) / span).clamp_(0.0, 1.0)
        flat = (d_max - d_min) <= (1e-5 * d_max.clamp_min(1e-12))
        w = torch.where(flat, torch.ones_like(w), w)
        return w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
    vf = valid.to(dists.dtype)
    d_max = torch.where(valid, dists, torch.full_like(dists, -1.0)).max(dim=1, keepdim=True).values.clamp_min(0.0)
    d_min = torch.where(valid, dists, torch.full_like(dists, float("inf"))).min(dim=1, keepdim=True).values
    span = (1e-3 * d_max).clamp_min(1e-12)
    w = ((d_max - dists) / span).clamp_(0.0, 1.0) * vf
    flat = (d_max - d_min) <= (1e-5 * d_max.clamp_min(1e-12))
    w = torch.where(flat, vf, w)
    return w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)


def _robust_scale(v: torch.Tensor) -> tuple[float, float]:
    med = float(torch.median(v).item())
    mad = max(float((1.4826 * torch.median(torch.abs(v - med))).item()), 1e-6)
    return med, mad


def fit_ood_state(
    ref_knn_idx: torch.Tensor,
    ref_knn_dists: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> dict:
    """Calibrate novelty on the reference's own leave-one-out neighbour distances.

    Two statistics, both read off the neighbour graph that already exists:

        scale_i     = mean over i's neighbours j of d_j      (how sparse is the neighbourhood)
        isolation_i = d_i / scale_i                          (how far is i from it, relative to that)

    with d_i the mean distance from i to its k nearest reference rows. Their logarithms are
    close to uncorrelated across the reference (|r| < 0.2 on every benchmark), and their
    product is the plain k-NN distance d_i. Novelty standardizes each by its own reference
    median and spread and adds them, so that a sparse neighbourhood and a point standing
    apart from its neighbourhood count as two separate, equally weighted pieces of evidence;
    the plain distance instead weights each by how widely it happens to vary in the reference.
    """
    with torch.no_grad():
        w_sh = _shell_weights(ref_knn_dists, valid)
        if valid is None:
            d_ref = ref_knn_dists.mean(dim=1).clamp_min(1e-12)
            step = max(1, (1 << 25) // max(ref_knn_idx.shape[1], 1))
            scale = torch.cat(
                [(d_ref[part.long()] * wp).sum(dim=1) for part, wp in zip(ref_knn_idx.split(step), w_sh.split(step))]
            ).clamp_min(1e-12)
            d_near = ref_knn_dists.min(dim=1).values
        else:
            vf = valid.to(ref_knn_dists.dtype)
            cnt = vf.sum(dim=1)
            has = cnt > 0
            raw_mean = (ref_knn_dists * vf).sum(dim=1) / cnt.clamp_min(1.0)
            fallback = float(torch.median(raw_mean[has]).item()) if has.any() else 1.0
            d_ref = torch.where(has, raw_mean, torch.full_like(raw_mean, fallback)).clamp_min(1e-12)
            raw_scale = (d_ref[ref_knn_idx] * w_sh).sum(dim=1)
            scale = torch.where(has, raw_scale, d_ref).clamp_min(1e-12)
            d_masked = torch.where(valid, ref_knn_dists, torch.full_like(ref_knn_dists, float("inf")))
            d_near_raw = d_masked.min(dim=1).values
            d_near = torch.where(has, d_near_raw, torch.zeros_like(d_near_raw))
        log_scale = torch.log(scale)
        log_iso = torch.log(d_ref / scale)
        st_s = _robust_scale(log_scale)
        st_i = _robust_scale(log_iso)
        nov_self = (log_scale - st_s[0]) / st_s[1] + (log_iso - st_i[0]) / st_i[1]
        return {
            "d_ref": d_ref.detach().cpu(),
            "d_near": d_near.detach().cpu(),
            "st_s": st_s,
            "st_i": st_i,
            "null": nov_self.sort().values.detach().cpu(),
            "spread": _robust_scale(nov_self)[1],
        }


def score_ood(
    q_idx: torch.Tensor,
    q_dists: torch.Tensor,
    ood_dev_state: dict,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Continuous novelty and rank-based support in [0, 1]."""
    with torch.no_grad():
        f_max = float(torch.finfo(q_dists.dtype).max)
        if valid is None:
            raw_dq = q_dists.mean(dim=1)
            bad = ~torch.isfinite(raw_dq)
            if bool(bad.any().item()):
                bad_ids = torch.nonzero(bad, as_tuple=False).squeeze(1)
                raw_dq = raw_dq.clone()
                raw_dq[bad_ids] = q_dists[bad_ids].double().mean(dim=1).clamp_max(f_max).to(q_dists.dtype)
            d_q = raw_dq.clamp_min(1e-12)
            scale = (ood_dev_state["d_ref"][q_idx] * _shell_weights(q_dists)).sum(dim=1).clamp_min(1e-12)
            k_pow: int | torch.Tensor = q_idx.shape[1]
        else:
            vf = valid.to(q_dists.dtype)
            cnt = vf.sum(dim=1)
            has = cnt > 0
            med_ref = float(torch.median(ood_dev_state["d_ref"]).item())
            raw_dq = (q_dists * vf).sum(dim=1) / cnt.clamp_min(1.0)
            bad = ~torch.isfinite(raw_dq)
            if bool(bad.any().item()):
                bad_ids = torch.nonzero(bad, as_tuple=False).squeeze(1)
                vb = valid[bad_ids]
                qd64 = torch.where(vb, q_dists[bad_ids].double(), 0.0)
                raw_dq = raw_dq.clone()
                raw_dq[bad_ids] = (qd64.sum(dim=1) / vb.double().sum(dim=1).clamp_min(1.0)).clamp_max(f_max).to(q_dists.dtype)
            d_q = torch.where(has, raw_dq, torch.full_like(raw_dq, med_ref)).clamp_min(1e-12)
            raw_sc = (ood_dev_state["d_ref"][q_idx] * _shell_weights(q_dists, valid)).sum(dim=1)
            scale = torch.where(has, raw_sc, torch.full_like(raw_sc, med_ref)).clamp_min(1e-12)
            k_pow = cnt.clamp_min(1.0)
        st_s, st_i = ood_dev_state["st_s"], ood_dev_state["st_i"]
        log_scale = torch.log(scale)
        ratio = d_q / scale
        log_iso = torch.where(
            torch.isfinite(ratio) & (ratio > 0),
            torch.log(ratio),
            torch.log(d_q) - log_scale,
        )
        novelty = (log_scale - st_s[0]) / st_s[1] + (log_iso - st_i[0]) / st_i[1]

        # Chance a score larger than k independent reference scores
        # would be at least this surprising. Averaged over a continuous
        # null, the unsupported fraction is 1/(k+1). Use a strict rank
        # for ties: a score equal to every reference is unexceptional.
        null = ood_dev_state["null"]
        cdf = torch.searchsorted(null, novelty) / len(null)
        s_in = 1.0 - cdf.pow(k_pow)
        if valid is not None and not bool(has.all()):
            # A precomputed query row with zero edges has no reference neighbors:
            # mark it strictly novel (above the entire reference null) with zero support.
            empty_nov = float(null[-1].item()) + 2.0 * max(float(ood_dev_state["spread"]), 1e-3)
            novelty = torch.where(has, novelty, torch.full_like(novelty, empty_nov))
            s_in = torch.where(has, s_in, torch.zeros_like(s_in))
        return novelty, s_in


def fit_open_space(Y_ref: torch.Tensor, patch: torch.Tensor, n_patch: int, grid: int = 256) -> torch.Tensor:
    """For every reference row, an open-space offset outside the fitted point cloud.

    The fitted map is rasterized; a Euclidean distance transform gives each empty cell its
    clearance from the nearest fitted point. Used as the open-space fallback for strictly
    edgeless precomputed query rows (zero graph neighbors) and preserved for legacy
    checkpoint compatibility.
    """
    if Y_ref.shape[1] != 2:
        from ._nd import fit_open_space_nd
        return fit_open_space_nd(Y_ref, patch, n_patch)
    from scipy.ndimage import distance_transform_edt

    dev = Y_ref.device
    with torch.no_grad():
        cnt = torch.bincount(patch, minlength=n_patch).to(Y_ref.dtype)
        center = torch.zeros(n_patch, 2, device=dev, dtype=Y_ref.dtype).index_add_(0, patch, Y_ref) / cnt.clamp_min(1)[:, None]
        # Median distance of a patch's rows from its center: its footprint on the map.
        dist = (Y_ref - center[patch]).norm(dim=1)
        order = torch.argsort(dist)
        order = order[torch.argsort(patch[order], stable=True)]
        first = torch.cumsum(cnt.long(), 0) - cnt.long()
        mid = (first + (cnt.long() // 2)).clamp_max(len(dist) - 1)
        radius = torch.where(cnt > 0, dist[order][mid], torch.zeros_like(cnt))
        lo = Y_ref.min(dim=0).values
        hi = Y_ref.max(dim=0).values
        span = float((hi - lo).max().clamp_min(1e-6))
        need = 2.0 * radius
        # Raster with room around the map for the largest clearance asked for.
        pad = 0.05 * span + float(need.max()) * 1.5
        cell = (span + 2.0 * pad) / grid
        origin = lo - pad
        ij = ((Y_ref - origin) / cell).long().clamp_(0, grid - 1)
        occ = torch.zeros(grid * grid, dtype=torch.bool, device=dev)
        occ[ij[:, 0] * grid + ij[:, 1]] = True
        clear = distance_transform_edt(~occ.view(grid, grid).cpu().numpy()) * cell
        clear = torch.as_tensor(clear, device=dev, dtype=Y_ref.dtype).reshape(-1)
        axis = (torch.arange(grid, device=dev, dtype=Y_ref.dtype) + 0.5) * cell
        cx = (origin[0] + axis).repeat_interleave(grid)
        cy = (origin[1] + axis).repeat(grid)
        target = center.clone()
        for a in range(0, n_patch, 64):
            b = min(a + 64, n_patch)
            d2 = (cx[None, :] - center[a:b, 0:1]).square() + (cy[None, :] - center[a:b, 1:2]).square()
            d2 = d2.masked_fill(clear[None, :] < need[a:b, None], float("inf"))
            best = d2.argmin(dim=1)
            ok = torch.isfinite(d2.gather(1, best[:, None])).flatten()
            target[a:b] = torch.where(ok[:, None], torch.stack([cx[best], cy[best]], 1), center[a:b])
        return (target - center)[patch]


def _distortion(x, y, state, input_scale, map_scale):
    """Mass-weighted Bernoulli KL over all landmark correspondences."""
    def prob(a, b, scale):
        if a.numel() == 0:
            return torch.empty((len(a), len(b)), device=a.device, dtype=a.dtype)
        s = max(float(scale), 1.e-6)
        far_norm = far_norm_threshold(a.dtype)
        far_sq = far_norm * far_norm
        a_sq = a.square().sum(1)
        far_rows = ~(a_sq <= far_sq)
        if bool(far_rows.any().item()):
            out = torch.empty((len(a), len(b)), device=a.device, dtype=a.dtype)
            near_ids = torch.nonzero(~far_rows, as_tuple=False).squeeze(1)
            far_ids = torch.nonzero(far_rows, as_tuple=False).squeeze(1)
            _addmm = _mm = None
            if not a.is_cuda:
                from ._cpu import addmm_bt as _addmm, mm_bt as _mm
            if near_ids.numel() > 0:
                an = a[near_ids]
                d2_n = torch.addmm(b.square().sum(1), an, b.T, alpha=-2) if _addmm is None else _addmm(b.square().sum(1), an, b, alpha=-2.0)
                d2_n.add_(an.square().sum(1, keepdim=True)).clamp_min_(0)
                out[near_ids] = (1.0 + d2_n / max(s * s, 1.e-12)).reciprocal_()
            af64 = a[far_ids].double() / s
            b64 = b.double() / s
            d2_f = (af64.square().sum(1, keepdim=True) + b64.square().sum(1) - 2.0 * ((af64 @ b64.T) if _mm is None else _mm(af64, b64))).clamp_min_(0.0)
            out[far_ids] = (1.0 + d2_f).reciprocal_().to(a.dtype)
            return out
        if a.is_cuda:
            d2 = torch.addmm(b.square().sum(1), a, b.T, alpha=-2)
        else:
            from ._cpu import addmm_bt
            d2 = addmm_bt(b.square().sum(1), a, b, alpha=-2.0)
        d2.add_(a_sq.unsqueeze(1)).clamp_min_(0)
        return (1.0 + d2 / max(s * s, 1.e-12)).reciprocal_()

    p = prob(x, state["mac_c"], input_scale)
    q = prob(y, state["Z_ref"], map_scale)
    eps = torch.finfo(p.dtype).eps
    loss = p * torch.log((p + eps) / (q + eps)) + (1-p) * torch.log(
        (1 - p + eps) / (1 - q + eps))
    mass = state["m_tilde"]
    if loss.is_cuda:
        return loss @ (mass / mass.sum().clamp_min(1.e-12))
    from ._cpu import det_sum, mm_bt
    w = (mass / det_sum(mass).clamp_min(1.e-12)).unsqueeze(0)
    return mm_bt(loss, w).squeeze(1)


def map_radius2(Y: torch.Tensor, k: int) -> torch.Tensor:
    """For every row, the squared radius of a ball of the map that holds k rows at the density around it.

    The density is that of the smallest cell with at least k rows of a tree that halves the bounding cube along every axis.
    """
    N, dim = Y.shape
    if N == 0:
        return Y.new_empty(0)
    low = Y.amin(dim=0)
    span = float((Y.amax(dim=0) - low).max())
    if not span > 0.0:
        return torch.ones(N, device=Y.device, dtype=Y.dtype)
    depth = min(62 // dim, 20)                                                           # float32 tells no finer cells apart
    cell = ((Y - low).double() / span * (1 << depth)).long().clamp_(0, (1 << depth) - 1)
    code = torch.zeros(N, device=Y.device, dtype=torch.int64)
    for bit in range(depth):                                                             # rows of a cell of any level are neighbours in this order
        for c in range(dim):
            code |= ((cell[:, c] >> bit) & 1) << (bit * dim + c)
    code, order = code.sort()
    log_ball = 0.5 * dim * math.log(math.pi) - math.lgamma(0.5 * dim + 1.0)
    r2 = torch.empty(N, device=Y.device, dtype=Y.dtype)
    for level in range(depth + 1):
        _, of_row, size = torch.unique_consecutive(code >> (dim * (depth - level)), return_inverse=True, return_counts=True)
        rows = size[of_row]
        enough = rows >= (k if level else 0)
        if not bool(enough.any()):
            break
        finfo = torch.finfo(Y.dtype)
        log_span = math.log(span) - level * math.log(2.0)
        log_r2 = (2.0 / dim) * (math.log(k) - torch.log(rows.double()) - log_ball) + 2.0 * log_span
        r2_lvl = torch.exp(log_r2.clamp(math.log(finfo.tiny), math.log(finfo.max))).to(Y.dtype)
        r2 = torch.where(enough, r2_lvl, r2)
    return torch.empty_like(r2).index_copy_(0, order, r2)


def _cap_r2_by_neighbors(places: torch.Tensor, r2: torch.Tensor,
                         valid: torch.Tensor | None = None,
                         apart: torch.Tensor | None = None) -> torch.Tensor:
    """Cap each neighbour's squared kernel width at its median squared map distance to the other k - 1 neighbours.

    On small or sparse references where a tight cluster holds fewer than k rows, map_radius2 falls back to a coarse
    ancestor cell spanning empty space; capping against the query's own neighbour geometry prevents distant outliers
    from pulling the placed point out of the cluster, with zero new tuning constants.
    """
    k = places.shape[1]
    if k < 2:
        return r2
    tiny = torch.finfo(r2.dtype).tiny
    if apart is None:
        apart = (places[:, :, None] - places[:, None]).square().sum(3)
    if valid is None:
        other = apart.sort(dim=2).values[:, :, 1:]
        med = other[:, :, (k - 2) // 2]
        return torch.where(med > tiny, torch.minimum(r2, med), r2)
    eye = torch.eye(k, device=places.device, dtype=torch.bool)[None]
    ok_col = valid[:, None, :] & (~eye)
    masked = torch.where(ok_col, apart, torch.full_like(apart, float("inf")))
    sorted_d = masked.sort(dim=2).values
    n_other = ok_col.sum(dim=2)
    mid = ((n_other - 1) // 2).clamp_min(0)
    med = sorted_d.gather(2, mid.unsqueeze(2)).squeeze(2)
    use = (n_other >= 1) & valid & torch.isfinite(med) & (med > tiny)
    return torch.where(use, torch.minimum(r2, med), r2)


def place_among(places: torch.Tensor, r2: torch.Tensor, d: torch.Tensor, s: torch.Tensor, steps: int,
                valid: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The place on the map where the neighbours of a new row are densest, and the weights of the neighbours.

    y = argmax sum_j (s_j / d_j)^4 / (1 + |y - y_j|^2 / r_j^2) over the k nearest reference rows j. d_j is the distance to
    row j and s_j the mean distance of row j to its own neighbours, so a neighbour counts by how near the new row is by
    the measure of that neighbour: a hub, which is among the nearest rows of very many others, does not collect them, and a copy of a
    reference row takes its place. The kernel is the similarity of the map, as wide as the ball that holds k rows at y_j,
    capped at the neighbour's median squared distance to the other neighbours.
    Mean shift, from the neighbour's place with the largest sum.
    """
    tiny = torch.finfo(d.dtype).tiny
    d_fin = torch.isfinite(d)
    valid_eff = d_fin if valid is None else (valid & d_fin)
    any_fin = valid_eff.any(dim=1, keepdim=True)
    d_safe = torch.where(valid_eff, d.clamp_min(tiny), torch.ones_like(d))
    u = torch.log(d_safe) - torch.log(s.clamp_min(tiny))
    u = torch.where(valid_eff, u, torch.full_like(u, float("inf")))
    u_min = torch.where(any_fin, u.amin(dim=1, keepdim=True), torch.zeros_like(u[:, :1]))
    w = torch.where(valid_eff, torch.exp(4.0 * (u_min - u)), torch.zeros_like(u))
    if not bool(any_fin.all()):
        fallback_mask = (~any_fin) & (torch.ones_like(valid_eff) if valid is None else valid)
        w = torch.where(any_fin, w, fallback_mask.to(w.dtype))
    apart = (places[:, :, None] - places[:, None]).square().sum(3)
    r2_eff = _cap_r2_by_neighbors(places, r2, valid, apart=apart)
    value = (w[:, None] / (1.0 + apart / r2_eff[:, None])).sum(2)
    if valid is not None:
        value = torch.where(valid, value, torch.full_like(value, -1.0))
    tied = value >= (1.0 - 1e-5) * value.amax(dim=1, keepdim=True)                         # the leftmost of equal ones: the order of the rows does not matter
    first = torch.where(tied, places[:, :, 0], torch.full_like(value, float("inf"))).argmin(dim=1)
    y = places[torch.arange(len(places), device=places.device), first]
    for _ in range(steps):
        off = places - y[:, None]
        g = w / r2_eff / (1.0 + off.square().sum(2) / r2_eff).square()
        y = y + (g[:, :, None] * off).sum(1) / g.sum(1, keepdim=True).clamp_min(tiny)
    return y, w


@torch.no_grad()
def place_among_landmarks(x: torch.Tensor, idx: torch.Tensor, d: torch.Tensor, dev_state: dict, steps: int,
                          sensitivity: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Places of rows whose reference is a set of landmarks, each standing for many rows, and, if asked for, dy/dx (dy/dx)^T.

    Many rows share the same nearest landmarks, and `place_among` would bring them to nearly one place. Here a regression of the
    landmarks' places on their features (kernel-ridge moving least squares around a robust mode) keeps them apart.
    """
    from .primitives import calibrate_local_affinities

    dev, k = d.device, idx.shape[1]
    nbr = dev_state["Y_ref"][idx]
    weights = calibrate_local_affinities(d)[2]
    f_dual = dev_state.get("sinkhorn_dual")
    if f_dual is not None and len(f_dual) == len(dev_state["Y_ref"]):
        # Empirical-Bayes damped Sinkhorn marginal scaling (gamma* = CV_0 / (1 + CV_0)):
        # p_{j|q} proportional to K_{qj} * exp(gamma* * f_j), where hubs have f_j < 0.
        exact_hit = (d <= 1e-12).any(dim=1, keepdim=True)
        gamma_s = float(dev_state.get("sinkhorn_gamma", 0.5))
        lv = gamma_s * f_dual[idx].clamp_max(0.0)
        w_adj = weights * torch.exp(lv - lv.amax(dim=1, keepdim=True))
        w_sum = w_adj.sum(dim=1, keepdim=True)
        weights = torch.where(exact_hit | (w_sum <= 1e-12), weights, w_adj / w_sum.clamp_min(1e-12))
    r2 = (nbr[:, :, None] - nbr[:, None]).square().sum(3)
    if k > 1:
        r2_max = r2.amax(dim=(1, 2))
        eps_m = float(torch.finfo(r2.dtype).eps)
        r2_loc = r2.median(dim=2).values.clamp_min(1e-24)
        tol = (r2_loc * eps_m).clamp_min(1e-24)[:, :, None]
        distinct_r2 = torch.where(r2 > tol, r2, torch.full_like(r2, float("inf")))
        nn_r2 = distinct_r2.min(dim=2).values
        fin_nn = torch.isfinite(nn_r2)
        cnt_nn = fin_nn.sum(dim=1)
        inv_sum = torch.where(fin_nn, 1.0 / nn_r2.clamp_min(1e-12), torch.zeros_like(nn_r2)).sum(dim=1)
        h2_hm = cnt_nn.clamp_min(1).to(r2.dtype) / inv_sum.clamp_min(1e-12)
        fallback = torch.where(r2_max > 1e-12, r2_max, torch.ones_like(r2_max))
        h2 = torch.where(cnt_nn > 0, h2_hm, fallback).clamp_min(1e-12)
    else:
        h2 = torch.ones(len(idx), device=dev, dtype=r2.dtype)

    # 1. Smooth weighted-KDE mode initialization (no discontinuous nbr[:, 0] anchor)
    kde = (weights[:, None, :].double() / (1.0 + r2.double() / h2.double()[:, None, None])).sum(dim=2)
    j_star = kde.argmax(dim=1)
    y = nbr[torch.arange(len(idx), device=dev), j_star]
    del r2
    # 2. Cauchy-IRLS on raw weights (rejects torn-manifold outliers smoothly across bisectors)
    delta = y[:, None] - nbr
    gc = weights / (1.0 + delta.square().sum(2) / h2[:, None])
    for _ in range(steps):
        y = (gc[:, :, None] * nbr).sum(1) / gc.sum(1, keepdim=True).clamp_min(1.e-12)
        delta = y[:, None] - nbr
        gc = weights / (1.0 + delta.square().sum(2) / h2[:, None])
    near = d.min(dim=1).values
    y_placed, gram = y, d.new_zeros((len(d), nbr.shape[2], nbr.shape[2]))                  # one neighbour: every query near it takes its place
    # 3. Dual k x k kernel-ridge Moving Least Squares (1st-order local tangent projection)
    # with continuous 1-Lipschitz OOD attenuation alpha_tan = 1 / (1 + d_min^2 / tr(K)).
    if k >= 2:
        g_sum = gc.sum(dim=1, keepdim=True)
        g = gc / g_sum.clamp_min(1.e-12)
        x_nbr = dev_state["X_ref"][idx]
        x_bar = (g[:, :, None] * x_nbr).sum(dim=1)
        dX = x_nbr - x_bar[:, None]
        dY = nbr - y[:, None]
        sg = g.sqrt()
        Xw = sg[:, :, None] * dX
        Yw = sg[:, :, None] * dY
        K = torch.bmm(Xw, Xw.transpose(1, 2))
        trK = K.diagonal(dim1=1, dim2=2).sum(dim=1)
        lam = (trK / float(k)).clamp_min(1.e-12)
        eye_k = torch.eye(k, device=dev, dtype=K.dtype).unsqueeze(0)
        A_mat = K + lam[:, None, None] * eye_k
        far_norm = far_norm_threshold(x.dtype)
        far_mls = (near > far_norm) | (x.abs().amax(dim=1) > far_norm)
        far_ids = None
        if bool(far_mls.any().item()):
            near_ids = torch.nonzero(~far_mls, as_tuple=False).squeeze(1)
            far_ids = torch.nonzero(far_mls, as_tuple=False).squeeze(1)
            y_placed = y.clone()
            alpha_tan = y.new_empty(len(idx))
            ok_mls = torch.zeros(len(idx), device=dev, dtype=torch.bool)
            if near_ids.numel() > 0:
                rhs_n = torch.bmm(Xw[near_ids], (x[near_ids] - x_bar[near_ids]).unsqueeze(-1))
                coef_n = torch.linalg.solve(A_mat[near_ids], rhs_n)
                dy_n = torch.bmm(Yw[near_ids].transpose(1, 2), coef_n).squeeze(-1)
                at_n = 1.0 / (1.0 + near[near_ids].square() / trK[near_ids].clamp_min(1.e-12))
                ok_n = (trK[near_ids] > 1.e-12) & (g_sum[near_ids].squeeze(1) > 1.e-12)
                bad_n = ok_n & ~torch.isfinite(dy_n).all(dim=1)
                if bool(bad_n.any().item()):
                    far_ids = torch.cat([far_ids, near_ids[bad_n]])
                    keep_n = ~bad_n
                    near_ids = near_ids[keep_n]
                    dy_n, at_n, ok_n = dy_n[keep_n], at_n[keep_n], ok_n[keep_n]
                if near_ids.numel() > 0:
                    alpha_tan[near_ids] = at_n
                    ok_mls[near_ids] = ok_n
                    y_placed[near_ids] = torch.where(ok_n[:, None], y[near_ids] + at_n[:, None] * dy_n, y[near_ids])
        else:
            rhs = torch.bmm(Xw, (x - x_bar).unsqueeze(-1))
            coef = torch.linalg.solve(A_mat, rhs)
            dy = torch.bmm(Yw.transpose(1, 2), coef).squeeze(-1)
            alpha_tan = 1.0 / (1.0 + near.square() / trK.clamp_min(1.e-12))
            ok_mls = (trK > 1.e-12) & (g_sum.squeeze(1) > 1.e-12)
            y_placed = torch.where(ok_mls[:, None], y + alpha_tan[:, None] * dy, y)
            bad_post = ok_mls & ~torch.isfinite(dy).all(dim=1)
            if bool(bad_post.any().item()):
                far_ids = torch.nonzero(bad_post, as_tuple=False).squeeze(1)
        if far_ids is not None:
            near_f = near[far_ids].double()
            trK_f = trK[far_ids].double().clamp_min(1.e-12)
            at64_f = 1.0 / (1.0 + (near_f * near_f) / trK_f)
            # Attenuate (x - x_bar) before solving only for overflow-risk rows.
            dx_att = (at64_f[:, None] * (x[far_ids].double() - x_bar[far_ids].double())).to(x.dtype)
            rhs_f = torch.bmm(Xw[far_ids], dx_att.unsqueeze(-1))
            coef_f = torch.linalg.solve(A_mat[far_ids], rhs_f)
            dy_f = torch.bmm(Yw[far_ids].transpose(1, 2), coef_f).squeeze(-1)
            ok_f = (trK[far_ids] > 1.e-12) & (g_sum[far_ids].squeeze(1) > 1.e-12) & torch.isfinite(dy_f).all(dim=1)
            alpha_tan[far_ids] = at64_f.to(y.dtype)
            ok_mls[far_ids] = ok_f
            y_placed[far_ids] = torch.where(ok_f[:, None], y[far_ids] + dy_f, y[far_ids])
        if not sensitivity:
            return y_placed, None
        # Exact local Jacobian Gram matrix J J^T = Yw^T A^{-1} K A^{-1} Yw (out_dim x out_dim)
        # without ever materializing a D x D or D x out_dim matrix.
        AY = torch.linalg.solve(A_mat, Yw)
        raw_gram = torch.bmm(AY.transpose(1, 2), torch.bmm(K, AY)) * alpha_tan.square()[:, None, None]
        gram = torch.where(ok_mls[:, None, None], raw_gram, torch.zeros_like(raw_gram))
    return y_placed, gram


def _sensitivity(y, places, r2, w, x, features, d):
    """dy/dx (dy/dx)^T for the place of `place_among`.

    By the implicit function theorem dy/dx = 4 H^-1 sum_j a_j (y - y_j) (x - x_j)^T / d_j^2 with a_j = w_j q_j^2 / r_j^2 and
    H = sum_j a_j (1 - 4 q_j (y - y_j) (y - y_j)^T / r_j^2). The scale factors stay in the matrices of k x k, so no
    matrix of the size of the features is formed.
    """
    r2 = _cap_r2_by_neighbors(places, r2)
    delta = y[:, None] - places
    q = 1.0 / (1.0 + delta.square().sum(2) / r2)
    a = w * q.square() / r2
    far = torch.where(d > 0.0, d.double(), torch.full_like(d, float("inf"), dtype=torch.float64))        # at a copy of a reference row the map is flat
    unit = (x[:, None].double() - features.double()) / far[:, :, None]
    b = a.double() / far
    left = b[:, :, None] * delta.double()
    gram = left.transpose(1, 2) @ (unit @ unit.transpose(1, 2)) @ left
    H = torch.diag_embed(a.sum(1, keepdim=True).expand(-1, delta.shape[2])) - 4.0 * ((a * q / r2)[:, :, None] * delta).transpose(1, 2) @ delta
    values, vectors = torch.linalg.eigh(H.double())
    values = values.clamp_min(1e-6 * a.sum(1, keepdim=True).double())                      # not at a maximum yet (few steps)
    inverse = (vectors / values[:, None]) @ vectors.transpose(1, 2)
    res = 16.0 * inverse @ gram @ inverse
    res = torch.where(torch.isfinite(res), res, torch.zeros_like(res))
    cap = math.sqrt(float(torch.finfo(y.dtype).max))
    peak = res.abs().amax(dim=(1, 2), keepdim=True)
    res = torch.where(peak > cap, res * (cap / peak.clamp_min(1.0)), res)
    return res.to(y.dtype)


def _distortion_from_dist(d_in, y, state, input_scale, map_scale):
    """Mass-weighted Bernoulli KL when input landmark distances are supplied directly."""
    p = (1.0 + (d_in / max(input_scale, 1.e-6)).square()).reciprocal_()
    b = state["Z_ref"]
    if y.is_cuda:
        d2 = torch.addmm(b.square().sum(1), y, b.T, alpha=-2)
    else:
        from ._cpu import addmm_bt
        d2 = addmm_bt(b.square().sum(1), y, b, alpha=-2.0)
    d2.add_(y.square().sum(1, keepdim=True)).clamp_min_(0)
    q = (1.0 + d2 / max(map_scale * map_scale, 1.e-12)).reciprocal_()
    eps = torch.finfo(p.dtype).eps
    loss = p * torch.log((p + eps) / (q + eps)) + (1 - p) * torch.log(
        (1 - p + eps) / (1 - q + eps))
    mass = state["m_tilde"]
    if loss.is_cuda:
        return loss @ (mass / mass.sum().clamp_min(1.e-12))
    from ._cpu import det_sum, mm_bt
    w = (mass / det_sum(mass).clamp_min(1.e-12)).unsqueeze(0)
    return mm_bt(loss, w).squeeze(1)


@torch.no_grad()
def place_queries_with_diagnostics(
    X_q: torch.Tensor | None,
    q_idx: torch.Tensor,
    q_dists: torch.Tensor,
    dev_state: dict,
    ood_dev_state: dict,
    med_d_macro: float,
    R0: float,
    n_newton: int = 10,
    compute_ift: bool = False,
    return_diagnostics: bool = True,
    chunk_size: int = 4096,
    q_valid: torch.Tensor | None = None,
    landmarks: bool = False,
) -> dict[str, torch.Tensor]:
    """Project independent queries without changing any reference coordinates.

    Every query is placed by `place_among`, or by `place_among_landmarks` if the reference is a set of landmarks,
    in n_newton steps. Precomputed query rows without any neighbour go to an open-space site outside the reference
    cloud. Novelty, in-distribution support, macro distortion and local sensitivity are returned as diagnostics and
    do not change the place.
    """
    if n_newton < 0 or chunk_size < 1:
        raise ValueError("Expected nonnegative n_newton and positive chunk_size")
    n, k = q_idx.shape
    dim = X_q.shape[1] if X_q is not None else 1
    out_dim = dev_state["Y_ref"].shape[1]
    dev = q_dists.device
    has_features = X_q is not None and dev_state.get("X_ref") is not None
    result = {"Y": q_dists.new_empty(n, out_dim)}
    if return_diagnostics:
        for key in ("novelty", "in_dist_support", "distortion_kl"):
            result[key] = q_dists.new_empty(n)
        if compute_ift and has_features:
            result["crowding_anisotropy"] = q_dists.new_empty(n)
            result["jacobian_norm"] = q_dists.new_empty(n)
    if n == 0:
        return result
    radius2 = dev_state.get("r2_ref")
    if radius2 is None and not landmarks:
        radius2 = map_radius2(dev_state["Y_ref"], k)
    # Bound neighbor feature gathers, the pairwise mode kernel and the
    # optional all-landmark comparison independently of the query count.
    chunk_size = min(chunk_size, max(1, (1 << 28) // max(k*dim, 2*k*k)))
    if return_diagnostics:
        chunk_size = min(chunk_size, max(1, (1 << 24) // len(dev_state["Z_ref"])))
    for start in range(0, n, chunk_size):
        sl = slice(start, start + chunk_size)
        x = X_q[sl] if X_q is not None else None
        idx, d = q_idx[sl], q_dists[sl]
        v_sl = q_valid[sl] if q_valid is not None else None
        if x is not None and isinstance(dev_state.get("X_ref"), torch.Tensor) and v_sl is None and x.shape[1] > 0 and d.shape[1] > 0:
            # Guard against float32 ||a||^2 + ||b||^2 - 2 a.b cancellation on exact matches
            # across all k retrieved neighbors (preserves duplicate-row symmetry and catches
            # exact self-matches displaced past column 0 by rounding). Gate by the IEEE-754
            # cancellation bound first so distant neighbors on sparse / zero-column-0 data
            # never gather X_ref, then verify remaining candidates in bounded chunks.
            x_ref = dev_state["X_ref"]
            eps = float(torch.finfo(x.dtype).eps) if x.is_floating_point() else 0.0
            if x_ref.is_floating_point():
                eps = max(eps, float(torch.finfo(x_ref.dtype).eps))
            if d.is_floating_point():
                eps = max(eps, float(torch.finfo(d.dtype).eps))
            scale_sq = 4.0 * (dim + 2) * eps
            from ._list_search import _strict_fp32_matmul
            if x.is_cuda and x.dtype == torch.float32 and not _strict_fp32_matmul(True):
                scale_sq += 4.0 / 1024.0
            x_norm = torch.linalg.vector_norm(x if x.is_floating_point() else x.float(), dim=1)
            tol = x_norm * math.sqrt(scale_sq)
            cand = (d > 0.0) & (d <= tol[:, None]) & torch.isfinite(x_norm)[:, None]
            if bool(cand.any().item()):
                rows, cols = torch.nonzero(cand, as_tuple=True)
                ref_ids = idx[rows, cols]
                pair_chunk = max(1, (1 << 20) // max(dim, 1))
                hits = torch.empty(len(rows), device=dev, dtype=torch.bool)
                for p0 in range(0, len(rows), pair_chunk):
                    p1 = min(p0 + pair_chunk, len(rows))
                    hits[p0:p1] = (x[rows[p0:p1]] == x_ref[ref_ids[p0:p1]]).all(dim=1)
                if bool(hits.any().item()):
                    d = d.clone()
                    d[rows[hits], cols[hits]] = 0.0
        empty_q = (v_sl.sum(dim=1) == 0) if v_sl is not None else None
        nbr = dev_state["Y_ref"][idx]
        if landmarks:
            y_placed, gram = place_among_landmarks(x, idx, d, dev_state, n_newton, sensitivity=return_diagnostics and compute_ift)
        else:
            y_placed, weights = place_among(nbr, radius2[idx], d, ood_dev_state["d_ref"][idx], n_newton, v_sl)
        near, near_col = (d if v_sl is None else torch.where(v_sl, d, torch.full_like(d, float("inf")))).min(dim=1)
        near = torch.where(torch.isfinite(near), near, torch.zeros_like(near))

        if empty_q is not None and bool(empty_q.any()):
            y_ref = dev_state["Y_ref"]
            y_mean = y_ref.mean(dim=0, keepdim=True)
            sr = dev_state.get("shift_ref")
            if sr is not None:
                open_sites = y_ref + sr
                open_pt = open_sites[(open_sites - y_mean).square().sum(dim=1).argmax()]
            else:
                patch = torch.zeros(len(y_ref), device=y_ref.device, dtype=torch.long)
                sr_lazy = fit_open_space(y_ref, patch, 1)
                open_sites = y_ref + sr_lazy
                open_pt = open_sites[(open_sites - y_mean).square().sum(dim=1).argmax()]
            y_placed = torch.where(empty_q[:, None], open_pt[None, :].expand_as(y_placed), y_placed)
        result["Y"][sl] = y_placed
        if return_diagnostics:
            result["novelty"][sl], result["in_dist_support"][sl] = score_ood(idx, d, ood_dev_state, valid=v_sl)
            if x is not None and dev_state.get("mac_c") is not None:
                result["distortion_kl"][sl] = _distortion(x, result["Y"][sl], dev_state, med_d_macro, R0)
            elif dev_state.get("D_macro") is not None and dev_state.get("macro_assign") is not None:
                # Triangle bound from nearest reference patch to every landmark
                p_near = dev_state["macro_assign"][idx.gather(1, near_col[:, None]).squeeze(1)]
                d_in = dev_state["D_macro"][p_near] + near[:, None]
                if empty_q is not None and bool(empty_q.any()):
                    d_far = torch.full_like(d_in, max(float(med_d_macro), 1.0) * 10.0)
                    d_in = torch.where(empty_q[:, None], d_far, d_in)
                result["distortion_kl"][sl] = _distortion_from_dist(d_in, result["Y"][sl], dev_state, med_d_macro, R0)
            else:
                result["distortion_kl"][sl] = 0.0
            if compute_ift and has_features:
                if not landmarks:
                    r2_sens = _cap_r2_by_neighbors(nbr, radius2[idx], v_sl)
                    gram = _sensitivity(y_placed, nbr, r2_sens, weights, x, dev_state["X_ref"][idx], d)
                spectrum = torch.linalg.eigvalsh(gram).clamp_min(1.e-12).sqrt()
                result["jacobian_norm"][sl] = spectrum[:, -1]
                result["crowding_anisotropy"][sl] = torch.log(spectrum[:, -1] / spectrum[:, 0])
    return result
