"""The rows of a map in a tree of cells: how dense the map is around every row, and which rows are nearest to a place."""
from __future__ import annotations

import math

import torch

from ._opt_cuda import _launch_ex

_LEAF = 16             # rows of a cell that is not divided any further in a search
_PART = 32             # neighbours that a search on a GPU finds at once
_SRC = r"""
// First position in [lo, hi) with a code of at least key.
__device__ __forceinline__ int first_at_least(const long long* __restrict__ code, int lo, int hi, const long long key) {
    while (lo < hi) { const int mid = lo + (hi - lo) / 2; if (code[mid] < key) lo = mid + 1; else hi = mid; }
    return lo;
}
// The k rows nearest to every place of Q, nearest first, equal ones by position; of these the m whose ranks are in `ranks`. S: the places of the rows in the order of
// their codes. Without Q the places are those of the rows themselves, each without the row, and in their order. slack: what rounding may add to the distance of a cell.
// A long list comes in parts, for a thread is slow once it has more to remember than the cache holds: only rows behind after[i], the last one of the part before, count.
extern "C" __global__ void nearest_in_tree(const float* __restrict__ Q, const float* __restrict__ S, const long long* __restrict__ code, const long long* __restrict__ order, const float* __restrict__ low,
    const int* __restrict__ ranks, long long* __restrict__ after, int* __restrict__ out, const int M, const int N, const int, const int k, const int m, const int width, const int depth, const int leaf, const float span, const float slack) {
    constexpr int dim = DIM, room = (1 << DIM) * 20;                // a stack for 20 levels
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    const float* q = Q ? Q + i * dim : S + i * dim;
    const int own = Q ? -1 : (int)i;
    const long long before = after ? after[i] : -1;
    long long best[KEEP];                                           // squared distance and position in one number, so that its order is that of the neighbours
    float gap[room];
    int lo[room], hi[room], level[room], cell[room][dim], top = 1;
    for (int a = 0; a < k; ++a) best[a] = 0x7f8000007fffffffLL;
    lo[0] = level[0] = 0; hi[0] = N; gap[0] = 0.f;
    for (int c = 0; c < dim; ++c) cell[0][c] = 0;
    while (top > 0) {
        --top;
        const float far = __int_as_float((int)(best[k - 1] >> 32));
        if (gap[top] > far) continue;
        const int a = lo[top], b = hi[top], l = level[top];
        if (b - a <= leaf || l == depth) {
            for (int p = a; p < b; ++p) {
                if (p == own) continue;
                float d = 0.f;
                for (int c = 0; c < dim; ++c) { const float e = q[c] - S[(long long)p * dim + c]; d += e * e; }
                const long long key = (long long)__float_as_int(fminf(d, __int_as_float(0x7f800000))) << 32 | p;
                if (key >= best[k - 1] || key <= before) continue;
                int s = k - 1;
                for (; s > 0 && best[s - 1] > key; --s) best[s] = best[s - 1];
                best[s] = key;
            }
            continue;
        }
        constexpr int parts = 1 << dim;
        const int shift = dim * (depth - l - 1);
        int x[dim];
        for (int c = 0; c < dim; ++c) x[c] = 2 * cell[top][c];
        const long long first = (code[a] >> (shift + dim)) << dim;
        const float h = ldexpf(span, -(l + 1));
        int from[parts + 1];
        float away[parts];
        from[0] = a; from[parts] = b;
        for (int z = 1; z < parts; ++z) from[z] = first_at_least(code, from[z - 1], b, (first + z) << shift);
        for (int z = 0; z < parts; ++z) {
            away[z] = 0.f;
            for (int c = 0; c < dim; ++c) {
                const float y = low[c] + h * (x[c] + ((z >> c) & 1)), e = fmaxf(fmaxf(y - q[c], q[c] - y - h) - slack, 0.f);
                away[z] += e * e;
            }
        }
        for (int t = 0; t < parts; ++t) {                 // the nearest part goes on the stack last and is searched first
            int z = 0;
            for (int o = 1; o < parts; ++o) if (away[o] > away[z]) z = o;
            if (from[z + 1] > from[z] && away[z] <= far) {
                lo[top] = from[z]; hi[top] = from[z + 1]; level[top] = l + 1; gap[top] = away[z];
                for (int c = 0; c < dim; ++c) cell[top][c] = x[c] + ((z >> c) & 1);
                ++top;
            }
            away[z] = -1.f;
        }
    }
    if (after) after[i] = best[k - 1];
    const long long at = (Q ? i : order[i]) * width;
    for (int a = 0; a < m; ++a) out[at + a] = (int)order[(int)best[ranks[a]]];
}
"""


def source(dim: int) -> str:
    return f"#define DIM {dim}\n#define KEEP {_PART}\n" + _SRC


def _column(table, c: int):
    """Where column c of a table begins."""
    if torch.is_tensor(table):
        return table[:, c:]
    from ._stream import Pointer
    return Pointer(table.device, table.data_ptr() + 4 * c)


class MapTree:
    """The rows of the map Y in the order of a tree that halves the bounding cube along every axis: the rows of any of its cells stand side by side."""

    def __init__(self, Y: torch.Tensor):
        N, dim = Y.shape
        self.low = Y.amin(dim=0) if N else Y.new_zeros(dim)
        self.span = float((Y.amax(dim=0) - self.low).max()) if N else 0.0
        self.depth = min(62 // max(dim, 1), 20) if self.span > 0.0 else 0               # float32 tells no finer cells apart
        code = torch.zeros(N, device=Y.device, dtype=torch.int64)
        if self.depth:
            cell = ((Y - self.low).double() / self.span * (1 << self.depth)).long().clamp_(0, (1 << self.depth) - 1)
            for bit in range(self.depth):
                for c in range(dim):
                    code |= ((cell[:, c] >> bit) & 1) << (bit * dim + c)
        self.code, self.order = code.sort(stable=True)
        self.places = Y[self.order].contiguous()

    def radius2(self, k: int) -> torch.Tensor:
        """For every row, the squared radius of a ball of the map that holds k rows at the density around it: that of the smallest cell with at least k rows."""
        N, dim = self.places.shape
        r2 = torch.ones(N, device=self.places.device, dtype=self.places.dtype)
        if not self.span > 0.0:
            return r2
        log_ball = 0.5 * dim * math.log(math.pi) - math.lgamma(0.5 * dim + 1.0)
        for level in range(self.depth + 1):
            _, of_row, size = torch.unique_consecutive(self.code >> (dim * (self.depth - level)), return_inverse=True, return_counts=True)
            rows = size[of_row]
            enough = rows >= (k if level else 0)
            if not bool(enough.any()):
                break
            finfo = torch.finfo(r2.dtype)
            log_span = math.log(self.span) - level * math.log(2.0)
            log_r2 = (2.0 / dim) * (math.log(k) - torch.log(rows.double()) - log_ball) + 2.0 * log_span
            r2 = torch.where(enough, torch.exp(log_r2.clamp(math.log(finfo.tiny), math.log(finfo.max))).to(r2.dtype), r2)
        return torch.empty_like(r2).index_copy_(0, self.order, r2)

    @torch.no_grad()
    def nearest(self, Q: torch.Tensor | None, k: int, ranks: list[int] | None = None, out=None):
        """The k rows nearest to every place of Q, nearest first; of every row, itself left out, if Q is None. ranks: only these of them, counted from 0, in ascending order.
        out: where to put them, a tensor or a table in main memory that the device writes (see `_stream`)."""
        (N, dim), dev = self.places.shape, self.places.device
        M, own = (N, 1) if Q is None else (len(Q), 0)
        assert k + own <= N
        ranks = list(range(k)) if ranks is None else ranks
        take = torch.tensor(ranks, device=dev, dtype=torch.int32)
        out = torch.empty((M, len(take)), device=dev, dtype=torch.int32) if out is None else out
        slack = 1e-6 * (float(self.low.abs().max()) + self.span) if dim in (2, 3) else 0.0
        done, part = 0, _PART if dev.type == "cuda" else k
        after = torch.full((M,), -1, device=dev) if part < k else None
        while M and done < k and dim in (2, 3):
            there = [c for c, r in enumerate(ranks) if done <= r < done + part]
            if not _launch_ex(source(dim), b"nearest_in_tree", (None if own else Q.contiguous(), self.places, self.code, self.order, self.low, take[there] - done, after, _column(out, there[0] if there else 0)),
                              (M, N, dim, min(part, k - done), len(there), len(ranks), self.depth, _LEAF, self.span, slack), (M + 127) // 128, 128):
                break
            done += part
        if done < k:
            for a in range(0, M, step := max(1, (1 << 26) // (N * dim))):
                d = torch.cdist((self.places if own else Q)[a:a + step], self.places, compute_mode="donot_use_mm_for_euclid_dist")
                if own:
                    d[torch.arange(len(d), device=dev), torch.arange(a, a + len(d), device=dev)] = float("inf")
                out[self.order[a:a + step] if own else slice(a, a + step)] = self.order[d.topk(k, largest=False).indices[:, take.long()]].to(torch.int32)
        return out
