"""Optimisation of a 2-D map over every row, without landmarks (CUDA, more than `atlas_size` rows).

Objective: the KL divergence between the neighbour affinities and the Cauchy similarities of the map, as in the direct
fit, but normalised patch by patch, so that groups need not all take the same room (see `PatchNormaliser`); the mean of the
KL divergences of the coarser scales (see `CoarseScales`); and the global-order terms of the direct fit.

Schedule: the kernel at row i holds sum_j q_ij^2 rows, q = 1 / (1 + r^2); unlike sum_j q_ij this has no far-field part.
The map starts small, under a kernel that holds as many rows as the first few patches, and grows until it holds k rows,
so that every scale is arranged once, while the kernel is as wide as that scale. The count follows a geometric path at the
median row, so that a group which no growth can thin out does not drive it. All the while
- the neighbours pull with their full weight. What they leave of the push is shared equally by the global-order force
  and by links as long as the kernel (see `FarLinks`), because neighbours are all short and cannot answer a wide kernel;
- the global-order force places single rows as far as the kernel does not resolve the patches, and whole patches once it
  does (see `GlobalOrder`);
- pieces of the map jump along their links to places where the objective is lower (see `Moves`).
At the end the kernel stays at k rows until the map has settled.
"""
from __future__ import annotations

import math

import torch

from ._moves import Moves
from ._opt_cuda import bary_moments_cuda, bary_reduce_cuda, bary_spread_cuda, jacobs_step_cuda, patch_grad_2d_cuda
from ._repulsion_cuda import CauchyRepulsion2D, PatchNormaliser
from ._scales import CoarseScales

_W_GLOBAL = 4.8        # weight of the row-to-patch term, as in the direct fit
_W_PATCH = 1.5         # weight of the patch-to-patch term, as in the direct fit
_FIRST = 8.0           # patches under the kernel at the start
_SLOW = 5              # epochs between two updates of what changes slowly: the forces of the coarse scales and the normalisers of the push


@torch.no_grad()
def stress_layout(D, mass, Z, n_iter: int = 200):
    """Start layout of the patches: minimise sum_ij m_i m_j (1 - |z_i - z_j| / D_ij)^2 by majorisation, from Z.

    Every distance counts by its relative error, so separate groups are laid out correctly inside and not
    only placed correctly; the two main axes of all distances would shrink their insides to points.
    """
    D = D.double().clamp_min(1e-6 * float(D.median()) + 1e-30)
    m = (mass.double() / mass.sum()).clamp_min(1e-6)
    W = m[:, None] * m[None] / D.square()
    W.fill_diagonal_(0.0)
    inverse = torch.linalg.pinv(torch.diag(W.sum(1)) - W, hermitian=True)
    WD, z = W * D, Z.double()
    noise = torch.randn(z.shape, generator=torch.Generator(device="cpu").manual_seed(0), dtype=torch.float64).to(z.device)
    z = z + 1e-3 * z.square().sum(1).mean().sqrt() * noise                                       # separates patches that coincide in Z
    r = torch.cdist(z, z)
    z = z * ((WD * r).sum() / (W * r.square()).sum().clamp_min(1e-300))
    for i in range(n_iter):
        B = -WD / torch.cdist(z, z).clamp_min(1e-12)
        B.fill_diagonal_(0.0)
        B.diagonal().sub_(B.sum(1))
        new = inverse @ (B @ z)
        done = i % 10 == 9 and float((new - z).norm() / new.norm().clamp_min(1e-300)) < 1e-4
        z = new
        if done:
            break
    return z.to(Z.dtype)


def typical_group(levels, patch, n_patch: int) -> float:
    """Number of rows in the group of the median row.

    Groups come from the partition behind the global-order term, which cuts the patch graph at its weak links with
    weights between 0 (no cut) and 1 (no link). What it leaves over belongs to the whole map.
    """
    N, dev = len(patch), patch.device
    rows = torch.bincount(patch, minlength=n_patch).double()
    rest, size = torch.ones(n_patch, device=dev, dtype=torch.float64), torch.zeros(n_patch, device=dev, dtype=torch.float64)
    for lv in levels[1:]:
        group = lv["cl"].long()
        on, group = group >= 0, group.clamp_min(0)
        total = torch.zeros(int(lv["n_comp"]), device=dev, dtype=torch.float64)
        weight = lv["comp_w"].double() / (total.index_add(0, group[on], rows[on]) / N).clamp_min(1e-30).pow(0.25)      # without the size factor of the global-order term
        w = torch.where(on, weight[group], torch.zeros_like(rest))
        size += w * total.index_add(0, group, rows * (w > 0.0))[group]
        rest -= w
    return float((size + rest.clamp_min(0.0) * N).float()[patch].median())


class GlobalOrder:
    """Row-to-patch and patch-to-patch correlation terms of the direct fit.

    The force on a row is own * (its own force) + (1 - own) * (mean force of its patch). With `count` rows under the
    kernel and M rows per patch, own = count / (count + M): under a wide kernel rows are placed one by one, and a
    patch the kernel resolves is moved as a whole, its inside being left to the neighbours.
    """

    def __init__(self, targets, lm_idx, B_vals, lm_mass, patch_terms, gamma: float):
        M, dev = len(lm_mass), lm_mass.device
        self.targets, self.idx, self.B, self.terms = targets, lm_idx, B_vals, patch_terms
        self.w_row, self.w_patch = _W_GLOBAL * float(gamma), _W_PATCH * float(gamma)
        self.rows_per_patch = len(lm_idx) / M
        self.inv_mass = (1.0 / lm_mass.clamp_min(1e-8)).contiguous()
        self.z, self.g_patch, self.v = torch.empty((M, 2), device=dev), torch.empty((M, 2), device=dev), torch.empty(M, device=dev)
        self.moments, self.sums = torch.empty((M, 4), device=dev, dtype=torch.float64), torch.empty(3, device=dev, dtype=torch.float64)

    def own(self, count: float) -> float:
        return count / (count + self.rows_per_patch)

    def locate_patches(self, Y, step: int = 1 << 20) -> None:
        """Centre and variance of every patch on the map."""
        if bary_moments_cuda(Y, self.idx, self.B, self.inv_mass, self.moments, self.z, self.v, t_var=1.0, b2=0.0):
            return
        self.moments.zero_()                                                                      # that kernel takes at most 512 patches
        for a in range(0, len(Y), step):
            y = Y[a:a + step].double()
            row = torch.cat([y, y.square().sum(1, keepdim=True), torch.ones_like(y[:, :1])], 1)
            for j in range(self.idx.shape[1]):
                self.moments.index_add_(0, self.idx[a:a + step, j], row * self.B[a:a + step, j:j + 1])
        c = self.moments[:, :3] / self.moments[:, 3:].clamp_min(1e-12)
        self.z.copy_(c[:, :2])
        self.v.copy_((c[:, 2] - c[:, :2].square().sum(1)).clamp_min(0.0))

    def __call__(self, Y, out, own: float):
        """Writes the force on every row into out."""
        self.locate_patches(Y)
        self.targets(Y, self.z, self.v, out)
        ok = bary_reduce_cuda(out, self.idx, self.B, self.inv_mass, self.g_patch) is not None
        ok = ok and bary_spread_cuda(self.g_patch, self.idx, self.B, out, alpha_self=own, alpha_spread=1.0 - own)
        out.sub_(out.mean(0, keepdim=True)).mul_(self.w_row)
        if self.terms is not None:
            ok = ok and patch_grad_2d_cuda(self.z, *self.terms, self.sums, self.g_patch)
            ok = ok and bary_spread_cuda(self.g_patch, self.idx, self.B, out, alpha_self=1.0, alpha_spread=self.w_patch)
        if not ok:
            raise RuntimeError("CUDA kernel launch failed")
        return out

    def change(self, A, B, row):
        """Per moved row: change of the row-to-patch term, times N, from its place in A to that in B."""
        return self.targets.change(A, B, row, self.z, self.v).mul_(self.w_row)


def _along(u, *forces) -> list[float]:
    """Components of the forces along the displacement u."""
    return torch.stack([(u * f).sum(dtype=torch.float64) for f in forces]).tolist()


def _typical(held) -> float:
    """Number of rows held by the kernel at the median row."""
    return max(float(held.median()), 1e-12)


@torch.no_grad()
def optimize_all_rows(Y, graph, links, *, typical, between, lm_idx, B_vals, lm_mass, targets, patch_terms, gamma, n_epochs, k, seed, grid_size=None):
    """Return the optimised (N, 2) map. Y: start map; graph: SharedNeighborGraph; links: FarLinks; typical: see typical_group; between: sums of the
    affinities between patches; targets: PatchTargets or None."""
    N, dev = len(Y), Y.device
    push = CauchyRepulsion2D(N, dev, grid_size, PatchNormaliser(lm_idx, B_vals, between))
    scales = CoarseScales(links, push) if links.levels > 0 else None
    order = GlobalOrder(targets, lm_idx, B_vals, lm_mass, patch_terms, gamma) if targets is not None and gamma > 0.0 else None
    moves = Moves(graph, links, order, seed=seed)
    Y = Y - Y.mean(0, keepdim=True)
    att, extra, slow, vel, gains = torch.empty_like(Y), torch.empty_like(Y), torch.zeros_like(Y), torch.zeros_like(Y), torch.ones_like(Y)
    near_mass, far_mass = (graph.row_mass() * N).clamp_min(1.0), torch.empty(N, device=dev)
    lr = max(N / 12.0, 1.0)
    stable = N / (2.0 * lr)                                                              # largest stable step over lr, at attraction 1

    # The start layout places patches, and the kernel starts wide enough to rearrange the next ones. But a group is torn under a kernel wider than
    # itself, so the kernel stays a factor 4, one level of links, below the typical group.
    widest = min(_FIRST * N / len(lm_mass), 0.25 * typical)
    for _ in range(12):
        push(Y, count=True)
        count = _typical(push.held)
        step = 0.5 * math.log(count / widest)                                            # rows held fall with the square of the scale
        if abs(step) < 0.02:
            break
        Y = Y * math.exp(min(max(step, -1.0), 1.0))
    begin, end = max(math.log(count), math.log(k)), math.log(k)
    n_unfold = max(1, round(n_epochs / 14 * (begin - end) / math.log(4.0)))              # as many epochs for every factor 4 of the count
    n_settle = max(1, round(1.5 * n_epochs / 14))
    grown = 1.0

    for epoch in range(n_unfold + n_settle):
        path = end + (begin - end) * max(1.0 - (epoch + 1) / n_unfold, 0.0)              # log of the rows that the kernel is to hold
        renew = epoch % _SLOW == 1 or epoch == 0                                         # right after the moves
        if scales is not None:
            if renew:
                scales(Y, math.exp(path), slow)
            else:
                slow.div_(grown)                                                         # the same map on a larger scale
        rep, _ = push(Y, count=True, renew=renew)
        count = _typical(push.held)
        g = graph.attract(Y, att)
        outward, near = _along(Y, rep, g)
        outward = max(-outward, 1e-30)
        near = max(near, 0.0) / outward                                                  # what a force takes up is measured in shares of the push
        taken = 0.0
        if order is not None:
            own = order.own(count)
            f = order(Y, extra, own)
            against, whole = _along(rep, f, rep)
            taken = max(-against / max(whole, 1e-300), 0.0)                              # Z changes by force . repulsion
        free = 1.0 / max(near + taken, 1e-30)
        rho, w_order = min(free, 1.0), min(free, 0.5 * (1.0 + free))                     # with too little push for both, both are weakened; else the order force takes half of the room
        g.mul_(rho)
        if order is not None:
            g.add_(f, alpha=w_order)
        match, far, mass = links.matching(math.exp(path)), [], near_mass
        if sum(match) > 0.0:                                                             # links as long as the kernel take the other half
            links.attract(Y, match, extra, far_mass)
            held = _along(Y, extra)[0] / outward
            mu = max(1.0 - rho * near - w_order * taken, 0.0) / held if held > 0.0 else 0.0
            g.add_(extra, alpha=mu)
            far = [mu / rho * w for w in match]
            mass = near_mass + (mu / rho) * far_mass
        g.add_(slow).add_(rep)
        g.mul_((stable / (rho * mass)).clamp_max(1.0)[:, None])
        if not jacobs_step_cuda(Y, vel, gains, g, lr, 0.5 if epoch < 75 else 0.8):
            raise RuntimeError("CUDA kernel launch failed")
        lag = (math.log(count) - path) / min(max(2.0 * outward, 1e-6), 2.0)              # log growth that brings the count to its path
        grown = math.exp(min(max(lag, -0.5), 0.5))
        Y.mul_(grown)
        vel.mul_(grown)
        if order is not None:
            targets.rescaled(grown)
        Y.sub_(Y.mean(0, keepdim=True))
        if epoch % 10 == 5 and epoch < n_unfold + n_settle - 20:                         # the last rows to move need some epochs to settle
            moves(Y, vel, push, scales, count, rho, far, own if order is not None else 1.0, w_order)
    return Y
