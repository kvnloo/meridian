"""Moves of whole pieces of a map along their links, kept when the objective falls (CUDA, 2-D maps).

A gradient cannot carry a small island past others that lie between it and its relatives, nor a lone row back
over a void. A move can.
"""
from __future__ import annotations

import torch

from ._opt_cuda import _launch_ex
from ._repulsion_cuda import _MAX_PAIRS

_TRIES = 8             # places tried per piece and call

_SRC = r"""
__device__ __forceinline__ float decode(const unsigned short u) { const float x = (float)u * (1.f / 65535.f); return x * x; }
__device__ __forceinline__ int root_of(int* parent, int i) {
    int p = parent[i];
    while (p != i) { const int g = parent[p]; if (g != p) parent[i] = g; i = p; p = g; }
    return i;
}
// Joins the two rows of every near link with |y_i - y_j|^2 < reach2. The larger root goes under the smaller, so the result does not depend on the order.
extern "C" __global__ void join(const float2* __restrict__ Y, const int* __restrict__ nb, int* parent, const int N, const int k, const float reach2) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    for (int s = 0; s < k; ++s) {
        const int j = nb[i * k + s];
        const float dx = Y[i].x - Y[j].x, dy = Y[i].y - Y[j].y;
        if (dx * dx + dy * dy >= reach2) continue;
        int a = root_of(parent, (int)i), b = root_of(parent, j);
        while (a != b) {
            if (a < b) { const int t = a; a = b; b = t; }
            const int seen = atomicCAS(&parent[a], a, b);
            if (seen == a) break;
            a = root_of(parent, seen); b = root_of(parent, b);
        }
    }
}
// Every thread writes only its own entry: shortening another path here could overwrite a root already found.
extern "C" __global__ void flatten(int* parent, const int N) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int p = parent[i];
    while (parent[p] != p) p = parent[p];
    parent[i] = p;
}
__device__ __forceinline__ float longer(const float2 y, const float2 q, const float2 z, const float s2) {
    const float ax = y.x - z.x, ay = y.y - z.y, bx = q.x - z.x, by = q.y - z.y;
    return logf((s2 + bx * bx + by * by) / (s2 + ax * ax + ay * ay));
}
// sum_j w_ij log((s^2 + |q_i - y_j|^2) / (s^2 + |y_i - y_j|^2)) for i = row[r], q_i = Q[r], over its links that leave its piece: near links with s = 1,
// far links of level l with weight[l] and s = 1, and with kept[l] and s^2 = width2[l].
extern "C" __global__ void link_change(const float2* __restrict__ Y, const float2* __restrict__ Q, const int* __restrict__ row, const int* __restrict__ piece,
    const int* __restrict__ nb, const unsigned short* __restrict__ w, const long long* __restrict__ ptr, const int* __restrict__ rev, const unsigned short* __restrict__ rev_w,
    const int* __restrict__ to, const long long* __restrict__ far_ptr, const int* __restrict__ far_rev, const unsigned char* __restrict__ far_level,
    const float* __restrict__ weight, const float* __restrict__ kept, const float* __restrict__ width2,
    float* __restrict__ out, const int n, const int k, const int m, const int s) {
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const long long i = row[r];
    const int own = piece[i];
    const float2 y = Y[i], q = Q[r];
    float e = 0.f;
    const long long n_rev = ptr[i + 1] - ptr[i];
    for (long long t = 0; t < k + n_rev; ++t) {
        const long long p = ptr[i] + t - k;
        const int j = t < k ? nb[i * k + t] : rev[p];
        if (piece[j] != own) e += decode(t < k ? w[i * k + t] : rev_w[p]) * longer(y, q, Y[j], 1.f);
    }
    const long long n_far = m ? m + far_ptr[i + 1] - far_ptr[i] : 0;
    for (long long t = 0; t < n_far; ++t) {
        const long long p = far_ptr[i] + t - m;
        const int l = t < m ? (int)t / s : far_level[p], j = t < m ? to[i * m + t] : far_rev[p];
        if (piece[j] == own) continue;
        if (weight[l] != 0.f) e += 0.5f / s * weight[l] * longer(y, q, Y[j], 1.f);
        if (kept[l] != 0.f) e += 0.5f / s * kept[l] * longer(y, q, Y[j], width2[l]);
    }
    out[r] = e;
}
// What the piece of a row adds to the sum of 1 / (1 + |.|^2 / s^2) at the row's old place A[r], less what it adds at the new place B[r].
// Rows sorted by piece; first/last: range of the piece.
extern "C" __global__ void own_part(const float2* __restrict__ A, const float2* __restrict__ B, const int* __restrict__ first, const int* __restrict__ last, float* __restrict__ out, const int n, const float s2) {
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    float s = 0.f;
    for (int j = first[r]; j < last[r]; ++j) {
        const float ax = A[r].x - A[j].x, ay = A[r].y - A[j].y, bx = B[r].x - A[j].x, by = B[r].y - A[j].y;
        if (j != r) s += s2 / (s2 + ax * ax + ay * ay);
        s -= s2 / (s2 + bx * bx + by * by);
    }
    out[r] = s;
}
"""


def _run(name, tensors, scalars, n):
    if not _launch_ex(_SRC, name, tensors, scalars, (n + 255) // 256, 256):
        raise RuntimeError("CUDA kernel launch failed")


class Moves:
    """graph: SharedNeighborGraph; links: FarLinks; order: GlobalOrder or None."""

    def __init__(self, graph, links, order, *, seed: int):
        self.graph, self.links, self.order = graph, links, order
        self.gen = torch.Generator(device=graph.idx.device).manual_seed(int(seed) + 59)

    @torch.no_grad()
    def pieces(self, Y: torch.Tensor, reach2: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows joined by near links shorter than sqrt(reach2): (piece of every row, size of every piece)."""
        N, dev = len(Y), Y.device
        parent = torch.arange(N, device=dev, dtype=torch.int32)
        _run(b"join", (Y, self.graph.idx, parent), (N, self.graph.k, float(reach2)), N)
        _run(b"flatten", (parent,), (N,), N)
        root = parent == torch.arange(N, device=dev, dtype=torch.int32)
        piece = (root.cumsum(0) - 1)[parent.long()].to(torch.int32)
        return piece, torch.bincount(piece)

    @torch.no_grad()
    def __call__(self, Y, vel, push, scales, count: float, rho: float, far: list[float], own: float, w_order: float) -> int:
        """Tries _TRIES places for half of the pieces, moves each to the best one if the objective falls there, and returns the number of rows moved.

        A place is beside a row that is linked to a row of the piece, both drawn at random. A piece holds together by near links that are intact: no longer
        than the radius that holds as many rows as an affinity shell. Pieces of more rows than the kernel holds stay: they were placed when it was wider.

        push: CauchyRepulsion2D; scales: CoarseScales or None; count: rows under the kernel at the median row. rho: factor of the attraction; far: weights
        of the levels of far links relative to the near ones. own: see GlobalOrder; w_order: factor of its force. A piece of m rows feels the global order
        as single rows do (own), and of the rest a share m / (m + affinity shell): what one row knows of the global order is mostly noise.
        """
        graph, links, gen, N, dev = self.graph, self.links, self.gen, len(Y), Y.device
        piece, size = self.pieces(Y, graph.k / count)
        P = len(size)
        center = torch.zeros((P, 2), device=dev).index_add_(0, piece, Y) / size[:, None]
        spread = torch.zeros(P, device=dev).index_add_(0, piece, (Y - center.index_select(0, piece)).square().sum(1)) / size
        radius = (2.0 * spread + 1.0 / count).sqrt_()                                            # of a disc with this spread, and at least the room of one row
        free = (size <= min(count, _MAX_PAIRS)) & (size < N) & (torch.rand(P, device=dev, generator=gen) < 0.5)       # half of them stay, so that two never swap places
        row = free.index_select(0, piece).nonzero().squeeze(1)
        n = len(row)
        if n == 0:
            return 0
        row = row[piece[row].argsort(stable=True)]
        of, row32 = piece[row].long(), row.to(torch.int32)
        ends = torch.zeros(P + 1, device=dev, dtype=torch.int32)
        ends[1:] = torch.bincount(of, minlength=P).cumsum(0)
        first, last = ends[of], ends[of + 1]
        A = Y[row].contiguous()
        share = own + (1.0 - own) * size / (size + graph.k)
        del size, spread, free, ends

        now = [(0.0, 1.0)] * links.levels if scales is None else scales.now
        far = far or [0.0] * links.levels
        far_mass = sum(far)
        weight, kept, width2 = (torch.tensor(v, device=dev, dtype=torch.float32) if links.levels else None for v in (far, [w / rho for w, _ in now], [s * s for _, s in now]))
        table = (links.to, links.ptr, links.rev, links.rev_level) if links.levels else (None,) * 4
        shape = (links.to.shape[1], links.s) if links.levels else (0, 1)
        steps, has = torch.zeros((_TRIES, P, 2), device=dev), torch.zeros((_TRIES, P), device=dev, dtype=torch.bool)
        for t in range(_TRIES):
            target = graph.idx[row, torch.randint(0, graph.k, (n,), device=dev, generator=gen)]
            if far_mass > 0.0:                                                                   # near or far in proportion to the weights
                level = torch.multinomial(weight, n, replacement=True, generator=gen)
                other = links.to[row, level * links.s + torch.randint(0, links.s, (n,), device=dev, generator=gen)]
                target = torch.where(torch.rand(n, device=dev, generator=gen) < far_mass / (1.0 + far_mass), other, target)
                del level, other
            ticket = (torch.randint(0, 1 << 31, (n,), device=dev, generator=gen) << 32) + torch.arange(n, device=dev)
            ticket = torch.where(piece.index_select(0, target) != of, ticket, -1)
            drawn = torch.full((P,), -1, device=dev, dtype=torch.int64).scatter_reduce_(0, of, ticket, "amax")           # one link of the piece that leaves it
            has[t] = drawn >= 0
            target = target[(drawn & 0xFFFFFFFF).clamp_max_(n - 1)]
            del ticket, drawn
            angle = 2.0 * torch.pi * torch.rand(P, device=dev, generator=gen)
            steps[t] = (Y.index_select(0, target) + radius[:, None] * torch.stack([angle.cos(), angle.sin()], 1) - center) * has[t][:, None]

        change, part = torch.empty((_TRIES, n), device=dev), torch.empty(n, device=dev)          # of the objective, times N / 2, by every row and place
        places = lambda: ((t, (A + steps[t][of]).contiguous()) for t in range(_TRIES))
        for t, B in places():
            _run(b"link_change", (Y, B, row32, piece, graph.idx, graph.w, graph.ptr, graph.rev, graph.rev_w, *table, weight, kept, width2, part), (n, graph.k, *shape), n)
            change[t] = rho * part
        for w, width, main in [(1.0, 1.0, True)] + [(w, width, False) for w, width in now if w > 0.0]:                  # one scale at a time: only one field is kept
            push(Y / width, keep=True, normalised=main)
            for t, B in places():
                _run(b"own_part", (A, B, first, last, part), (n, width * width), n)
                change[t].add_(push.cost(B / width, row, part), alpha=w)
            push.release()
        if self.order is not None:
            self.order.locate_patches(Y)
            for t, B in places():
                change[t].addcmul_(share[of], self.order.change(A, B, row32), value=0.5 * w_order)
        total = torch.zeros((_TRIES, P), device=dev).index_add_(1, of, change).masked_fill_(~has, 0.0)
        best, which = total.min(0)
        moved = (best < 0.0)[of]
        Y[row] = torch.where(moved[:, None], A + steps[which, torch.arange(P, device=dev)][of], A)
        vel[row[moved]] = 0.0
        return int(moved.sum())
