"""Distances between rows, and the products of the rows of a chart, from their features where they lie: nothing is gathered, so wide rows cost no more than reading them.

Row j of a reference X of N rows is its row j, and from N on a row of the queries x themselves. X may be stored row by row or column by column. Differences come before
everything else: a copy is at the distance 0, and rows far from the origin lose nothing.
"""
from __future__ import annotations

import ctypes

import torch

from ._opt_cuda import _launch_ex

_CACHE = 1 << 23       # features of a part of X that is read again and again: they fit into the cache of a GPU
_WIDE = 64             # features that are summed at a time

_DISTANCES = r"""
// Adds the squares of the differences in the columns from `at` to `to` of x, which X holds from its first column on. In double precision no square overflows or vanishes.
extern "C" __global__ void row_distances(const float* __restrict__ x, const float* __restrict__ X, const long long* __restrict__ ids, double* __restrict__ out,
    const long long pairs, const int N, const int k, const int D, const int at, const int to, const long long down, const long long across) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= pairs) return;
    const long long i = e / k, j = ids[e], step = j < N ? across : 1;
    const float *q = x + i * D + at, *v = j < N ? X + j * down : x + (j - N) * D + at;
    double total = at ? out[e] : 0.0;
    for (int c = 0; c < to - at; ++c) { const double t = (double)q[c] - v[c * step]; total += t * t; }
    out[e] = total;
}
"""

_PRODUCTS = r"""
// One block of threads for every row. It reads WIDE features of the k rows at a time, relative to the row itself, and every thread sums some of the products.
extern "C" __global__ void row_products(const float* __restrict__ x, const float* __restrict__ X, const long long* __restrict__ ids, const float* __restrict__ weight, const float* __restrict__ reach, float* __restrict__ out,
    const int M, const int N, const int k, const int first, const int D, const int at, const int to, const long long down, const long long across) {
    __shared__ float u[K + 1][WIDE], h[K];
    const int i = blockIdx.x, me = threadIdx.x, all = blockDim.x;
    const long long* id = ids + (long long)i * K;
    const float *q = x + (long long)(first + i) * D, *w = weight + (long long)i * K, twice = 2.f / reach[i];
    float *S = out + (long long)i * K * (K + 1), sum[MINE];
    int left[MINE], right[MINE], mine = 0;
    for (int a = 0, p = 0; a < K; ++a) for (int e = 0; e <= a + 1; ++e, ++p) if (p % all == me) { left[mine] = a; right[mine] = e > a ? K : e; sum[mine] = at ? S[a * (K + 1) + right[mine]] : 0.f; ++mine; }
    if (me < K) h[me] = sqrtf(w[me]);
    for (int b = at; b < to; b += WIDE) {
        const int n = to - b < WIDE ? to - b : WIDE;
        for (int t = me; t < K * n; t += all) {
            const int a = t / n, c = t % n;
            const long long j = id[a];
            u[a][c] = (0.5f * (j < N ? X[j * down + (b - at + c) * across] : x[(j - N) * D + b + c]) - 0.5f * q[b + c]) * twice;
        }
        __syncthreads();
        for (int c = me; c < n; c += all) { float mean = 0.f; for (int a = 0; a < K; ++a) mean += w[a] * u[a][c]; u[K][c] = -mean; }
        __syncthreads();
        for (int t = me; t < K * n; t += all) { const int a = t / n, c = t % n; u[a][c] = h[a] * (u[a][c] + u[K][c]); }
        __syncthreads();
        for (int p = 0; p < mine; ++p) { const float *A = u[left[p]], *B = u[right[p]]; float s = 0.f; for (int c = 0; c < n; ++c) s += A[c] * B[c]; sum[p] += s; }
        __syncthreads();
    }
    for (int p = 0; p < mine; ++p) { S[left[p] * (K + 1) + right[p]] = sum[p]; if (right[p] < K) S[right[p] * (K + 1) + left[p]] = sum[p]; }
}
"""


def products_source(k: int) -> str:
    return f"#define K {k}\n#define WIDE {_WIDE}\n#define MINE {(k * (k + 3) // 2 + 127) // 128}\n" + _PRODUCTS


def _run(source: str, name: bytes, x, X, ids, others: tuple, out, sizes: tuple, blocks: int) -> torch.Tensor:
    x, ids, (N, D) = x.contiguous(), ids.contiguous(), X.shape
    if not x.is_cuda:
        X = X.contiguous()
    wide = D
    if X.stride(1) != 1 and D > _WIDE and ids.numel() > N:                               # X lies column by column, and every row is wanted about once or more often
        wide = min(D, _CACHE // N // _WIDE * _WIDE) or D
    for at in range(0, D, wide):
        part = X[:, at:at + wide]
        part = part.contiguous() if wide < D else part
        if not _launch_ex(source, name, (x, part, ids, *others, out), (*sizes, D, at, min(at + wide, D), *map(ctypes.c_longlong, part.stride())), blocks, 128):
            break
    else:
        return out
    from ._kernels_cpu import run                                                        # a GPU without its bindings: the rows that are needed go to the CPU
    rows, at = ids.unique(return_inverse=True)
    old = rows[rows < N]
    at = torch.where(at < len(old), at, rows[at] - N + len(old)).cpu()
    small, there = X[old].cpu().contiguous(), out.cpu()
    run(name, (x.cpu(), small, at, *(t.cpu() for t in others), there), (sizes[0], len(old), *sizes[2:], D, 0, D, D, 1))
    return out.copy_(there)


def distances(x: torch.Tensor, X: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The distances of every query to the rows ids, exact but for the last rounding to the precision of x."""
    M, k = ids.shape
    out = x.new_empty((M, k), dtype=torch.float64)
    if not out.numel() or not x.shape[1]:
        return out.zero_().to(x.dtype)
    return _run(_DISTANCES, b"row_distances", x, X, ids, (), out, (ctypes.c_longlong(M * k), len(X), k), (M * k + 127) // 128).sqrt_().to(x.dtype)


def nearest_first(x: torch.Tensor, X: torch.Tensor, ids: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The k nearest of the rows ids of every query, nearest first, and their distances. Equally near ones stay in the order given."""
    d, at = distances(x, X, ids).sort(dim=1, stable=True)
    return ids.gather(1, at[:, :k]), d[:, :k].contiguous()


def products(x: torch.Tensor, X: torch.Tensor, ids: torch.Tensor, weight: torch.Tensor, reach: torch.Tensor, first: int = 0) -> torch.Tensor:
    """For the queries from `first` on: the features of the k rows ids, less their weighted mean and times the root of their weight, multiplied with each other and, last,
    with those of the query less the mean; in units of reach. (rows, k, k + 1)."""
    M, k = ids.shape
    out = x.new_empty((M, k, k + 1))
    return _run(products_source(k), b"row_products", x, X, ids, (weight.contiguous(), reach.contiguous()), out, (M, len(X), k, first), M) if M else out
