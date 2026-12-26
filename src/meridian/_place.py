"""The place of a new row on a finished map.

First it goes where most of its k neighbours have it within reach: to the maximum of S(y) = sum_j w_j K(|y - y_j|^2 / r_j^2). Here r_j is the radius of the disc
around neighbour j that holds k rows, and K(u) = erfc(sqrt(k) ln(u) / 2) / 2 the chance that a disc of k rows around y reaches y_j: where the density is locally even,
the areas of the two discs are Gamma(k) variables, whose log ratio has the variance 2 / k. So S is the number of neighbours that y can expect to keep. A neighbour
at the distance d_j weighs (k / (k + N_j))^0.85 / d_j^2: the first factor keeps rows that are among the nearest of very many others (N_j of them) from collecting the
new rows.

From there a chart of the map takes over: the linear regression of places on features over the 2 k fitted rows nearest on the map, with the mean variance as its ridge.
A row counts 1 - r^2 / R^2, with R the radius of the disc that holds 2 k rows: the smallest of what the last of them, the k-th and the k / 2-th say. Where the density
is even this adds up to k; places change smoothly, and rows beyond a gap do not count. The chart moves a row only as far as its features tell: to its value there, where
the regression explains the places of the rows, and not at all where it explains nothing. So every row gets a place of its own, and rows on a sheet the right one. The
step fades for rows far away from all fitted ones. A row much nearer to its nearest row j than s_j, the mean distance of j to its neighbours, is taken for the same
observation: the share of its original in its place, exp(-k d_j^2 / s_j^2), grows from 0 to 1 at a copy.
"""
from __future__ import annotations

import math

import torch

from ._apart import _DISTANCES, products, products_source
from ._cuda import compile_ahead
from ._map_tree import MapTree, source
from ._opt_cuda import _get_driver, _launch_ex

_ROWS = 32             # of a chart, at most
_GAP = r"""
__device__ __forceinline__ float gap2(const float* a, const float* b, const int dim) { float s = 0.f; for (int c = 0; c < dim; ++c) { const float e = a[c] - b[c]; s += e * e; } return s; }
"""

_CLIMB = _GAP + r"""
// d: the distances to the k neighbours idx, inf where there is none; a copy must be at the distance 0. Rows from N on are new ones.
extern "C" __global__ void climb(const float* __restrict__ Y, const float* __restrict__ radius2, const float* __restrict__ spacing,
    const float* __restrict__ listed, const long long* __restrict__ idx, const float* __restrict__ d, float* __restrict__ out, float* __restrict__ origin, float* __restrict__ copy, float* __restrict__ near,
    const int M, const int N, const int k, const int dim, const int steps, const int plain, const float width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    const double half = 0.5 * sqrt((double)width);
    const float* P[K];
    float w[K], r2[K], apart[K];
    double value[K], y[DIM], z[DIM];
    int n = 0, first = 0;                                           // neighbours at a finite distance; if there is none, all count alike
    for (int a = 0; a < k; ++a) n += isfinite(d[(long long)i * k + a]);
    const bool blind = n == 0;
    bool fitted = false;
    float usual = 0.f;
    n = 0;
    for (int a = 0; a < k; ++a) {
        const long long j = idx[(long long)i * k + a];
        const float e = d[(long long)i * k + a];
        if (!blind && !isfinite(e)) continue;
        P[n] = Y + j * dim;
        r2[n] = radius2[j];
        apart[n] = powf(k / (k + listed[j]), 0.85f);
        w[n] = e;
        const bool old = j < N;
        if (n == 0 || e < w[first] || (e == w[first] && (old != fitted ? old : P[n][0] < P[first][0]))) { first = n; fitted = old; usual = spacing[j]; }       // the nearest; of several a fitted one, and of these the leftmost
        ++n;
    }
    const float least = w[first], t = least / usual;
    near[i] = least;
    copy[i] = blind ? 0.f : least > 0.f ? expf(-k * t * t) : 1.f;
    for (int c = 0; c < dim; ++c) origin[(long long)i * dim + c] = P[first][c];
    for (int a = 0; a < n; ++a) { const float q = blind ? 1.f : least > 0.f ? least / w[a] : w[a] == 0.f; w[a] = apart[a] * q * q; }
    for (int a = 0; a < n && n > 1; ++a) {                          // no wider than half of the other neighbours are away
        int m = 0;
        for (int b = 0; b < n; ++b) if (b != a) {
            const float s = gap2(P[a], P[b], dim);
            int q = m++;
            for (; q > 0 && apart[q - 1] > s; --q) apart[q] = apart[q - 1];
            apart[q] = s;
        }
        const float median = apart[(n - 2) / 2];
        if (median > 1.17549435e-38f) r2[a] = fminf(r2[a], median);
    }
    const auto apart2 = [&](const double* p, const int a) { double s = 0.; for (int c = 0; c < dim; ++c) { const double e = p[c] - P[a][c]; s += e * e; } return fmax(s / r2[a], 1e-30); };
    const auto kept = [&](const double* p) { double s = 0.; for (int a = 0; a < n; ++a) s += w[a] * erfc(half * log(apart2(p, a))); return s; };
    double best = -1., part = 1.;
    for (int a = 0; a < n; ++a) { for (int c = 0; c < dim; ++c) y[c] = P[a][c]; value[a] = kept(y); best = fmax(best, value[a]); }
    int at = -1;                                                    // of equal ones the leftmost: the order of the neighbours does not matter
    for (int a = 0; a < n; ++a) if (value[a] >= (1. - 1e-5) * best && (at < 0 || P[a][0] < P[at][0])) at = a;
    for (int c = 0; c < dim; ++c) y[c] = P[at][c];
    double now = value[at];
    for (int turn = 0; turn < steps; ++turn) {                      // in double precision: whether a step gains must not depend on rounding
        double sum = 0., edge = 0.;
        for (int c = 0; c < dim; ++c) z[c] = 0.;
        for (int a = 0; a < n; ++a) {
            const double u = apart2(y, a), l = half * log(u), e = w[a] * exp(-l * l), g = e / (u * r2[a]);
            edge += e; sum += g;
            for (int c = 0; c < dim; ++c) z[c] += g * (P[a][c] - y[c]);
        }
        if (!(edge > 1e-7 * now)) break;                            // no neighbour is near the edge of its reach: S is flat here
        for (int c = 0; c < dim; ++c) z[c] = y[c] + part * z[c] / sum;
        const double then = kept(z);
        if (then > now) { now = then; for (int c = 0; c < dim; ++c) y[c] = z[c]; }
        else part *= 0.5;
    }
    for (int turn = 0; turn < plain; ++turn) {                      // the kernel of k = 1, 1 / (1 + u), is flat nowhere
        double sum = 0.;
        for (int c = 0; c < dim; ++c) z[c] = 0.;
        for (int a = 0; a < n; ++a) {
            const double q = 1. / (1. + apart2(y, a)), g = w[a] * q * q / r2[a];
            sum += g;
            for (int c = 0; c < dim; ++c) z[c] += g * (P[a][c] - y[c]);
        }
        if (sum > 0. && isfinite(sum)) for (int c = 0; c < dim; ++c) y[c] += z[c] / sum;
    }
    for (int c = 0; c < dim; ++c) out[(long long)i * dim + c] = (float)(plain ? y[c] + copy[i] * (origin[(long long)i * dim + c] - y[c]) : y[c]);
}
"""

_CHART = _GAP + r"""
// Cholesky factor of the packed matrix A + ridge, in its place. No pivot is smaller than the ridge, but for rounding.
__device__ __forceinline__ void factor(float* A, const float ridge, const int k) {
    for (int a = 0; a < k; ++a) for (int e = 0; e <= a; ++e) {
        float t = A[a * (a + 1) / 2 + e] + (a == e ? ridge : 0.f);
        for (int q = 0; q < e; ++q) t -= A[a * (a + 1) / 2 + q] * A[e * (e + 1) / 2 + q];
        A[a * (a + 1) / 2 + e] = a == e ? sqrtf(fmaxf(t, ridge)) : t / A[e * (e + 1) / 2 + e];
    }
}
__device__ __forceinline__ void solve(const float* A, float* s, const int k) {
    for (int a = 0; a < k; ++a) { float t = s[a]; for (int q = 0; q < a; ++q) t -= A[a * (a + 1) / 2 + q] * s[q]; s[a] = t / A[a * (a + 1) / 2 + a]; }
    for (int a = k - 1; a >= 0; --a) { float t = s[a]; for (int q = a + 1; q < k; ++q) t -= A[q * (q + 1) / 2 + a] * s[q]; s[a] = t / A[a * (a + 1) / 2 + a]; }
}
// The deviations v of the k places along axis c from their mean, times h, and the solution s of (G + ridge) s = v from the Cholesky factor of the matrix. Returns the mean.
__device__ __forceinline__ float along(const float* __restrict__ Y, const long long* __restrict__ id, const float* __restrict__ h, const float* __restrict__ G, float* v, float* s, const int k, const int dim, const int c, const bool flat) {
    float mean = 0.f;
    for (int a = 0; a < k; ++a) mean += h[a] * h[a] * Y[id[a] * dim + c];
    for (int a = 0; a < k; ++a) { v[a] = h[a] * (Y[id[a] * dim + c] - mean); s[a] = flat ? 0.f : v[a]; }
    if (!flat) solve(G, s, k);
    return mean;
}
// ids: the k rows nearest on the map to the place in out; weight: how much each of them counts, 1 in all; products: of their features, less the weighted mean and times the
// root of the weight, with each other and, last, with those of the new row less the mean. Features are in units of reach.
extern "C" __global__ void chart(const float* __restrict__ products, const float* __restrict__ weight, const float* __restrict__ reach, const float* __restrict__ near, const float* __restrict__ Y,
    const long long* __restrict__ ids, const float* __restrict__ origin, const float* __restrict__ copy, float* __restrict__ out, float* __restrict__ gram, const int M, const int k, const int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    const long long* id = ids + (long long)i * k;
    const float* S = products + (long long)i * k * (k + 1);
    float* y = out + (long long)i * dim;
    float G[K * (K + 1) / 2], H[K * (K + 1) / 2], h[K], v[K], s[K], w[K], v2[K], s2[K], trace = 0.f, squares = 0.f, spread = 0.f;
    for (int a = 0; a < k; ++a) {
        const float t = weight[(long long)i * k + a];
        squares += t * t; h[a] = sqrtf(t); w[a] = 0.f; trace += S[a * (k + 1) + a];
        for (int e = 0; e <= a; ++e) { G[a * (a + 1) / 2 + e] = S[a * (k + 1) + e]; H[a * (a + 1) / 2 + e] = 0.f; }
    }
    const float ridge = trace * squares, own = 1.f - copy[i], away = near[i] / reach[i];       // the mean variance of the directions that the rows span: 1 / squares is their effective number
    const bool flat = !(ridge > 1.17549435e-38f) || !isfinite(ridge);
    const float share = flat ? 0.f : 1.f / (1.f + away * away * squares / trace);
    if (!flat) factor(G, ridge, k);
    for (int c = 0; c < dim; ++c) {                                 // the smallest weights w with which the deviations of the rows add up to that of y
        const float off = y[c] - along(Y, id, h, G, v, s, k, dim, c, true);
        for (int a = 0; a < k; ++a) { w[a] += off * v[a]; for (int e = 0; e <= a; ++e) H[a * (a + 1) / 2 + e] += v[a] * v[e]; }
    }
    for (int a = 0; a < k; ++a) spread += H[a * (a + 1) / 2 + a];
    if (1e-4f * spread > 1.17549435e-38f) { factor(H, 1e-4f * spread, k); solve(H, w, k); }
    else for (int a = 0; a < k; ++a) w[a] = 0.f;
    if (flat) {
        for (int c = 0; c < dim; ++c) {
            y[c] = copy[i] * origin[(long long)i * dim + c] + own * y[c];
            for (int e = 0; e < dim && gram; ++e) gram[((long long)i * dim + c) * dim + e] = 0.f;
        }
        return;
    }
    for (int c = 0; c < dim; ++c) {
        const float mean = along(Y, id, h, G, v, s, k, dim, c, false);
        float step = 0.f;                                           // what the features say, and what the chart itself says about y
        for (int a = 0; a < k; ++a) step += s[a] * (S[a * (k + 1) + k] + ridge * w[a]);
        for (int e = 0; e < dim && gram; ++e) {                     // s' G s2 = s' (v2 - ridge s2)
            along(Y, id, h, G, v2, s2, k, dim, e, false);
            float t = 0.f;
            for (int a = 0; a < k; ++a) t += s[a] * (v2[a] - ridge * s2[a]);
            const float f = own * share / reach[i];
            gram[((long long)i * dim + c) * dim + e] = f * f * t;
        }
        y[c] = copy[i] * origin[(long long)i * dim + c] + own * (y[c] + share * (mean - y[c] + step));
    }
}
"""


def _source(name: bytes, k: int, dim: int) -> str:
    return f"#define K {k}\n#define DIM {dim}\n" + {b"climb": _CLIMB, b"chart": _CHART}[name]


def kernel_sources(N: int, k: int, dim: int = 2) -> list[str]:
    """Source of the CUDA kernels that place rows on a finished map of N rows."""
    rows = max(1, min(2 * k, _ROWS, N))
    return [_source(b"chart", rows, dim), _source(b"climb", k, dim), source(dim), _DISTANCES, products_source(rows)]


def _run(name: bytes, k: int, dim: int, tensors: tuple, scalars: tuple) -> None:
    if _launch_ex(_source(name, k, dim), name, tensors, scalars, (scalars[0] + 127) // 128, 128):
        return
    from ._kernels_cpu import run                                                        # a GPU without its bindings
    host = [None if t is None else t.cpu().contiguous() for t in tensors]
    run(name, host, scalars)
    for t, h in zip(tensors, host):
        if t is not None:
            t.copy_(h)


class FinishedMap:
    """The places Y of the fitted rows on the map, their features X, and what a new row must know of its neighbours among them.

    spacing: the mean distance of every fitted row to its k neighbours in the data; listed: how many fitted rows have it among their k nearest. Rows of Y beyond those
    of X are the new rows themselves: a batch that joins the map (`batch=True` in `place`). copied: the share of its original in the place of every row that was placed last.
    """

    def __init__(self, X: torch.Tensor | None, Y: torch.Tensor, spacing: torch.Tensor, listed: torch.Tensor, k: int):
        self.X, self.Y, self.spacing, self.listed = X, Y.contiguous(), spacing.to(Y.dtype), listed.to(Y.dtype)
        if self.Y.is_cuda and _get_driver() is not None:
            compile_ahead(self.Y.get_device(), [(s, False) for s in kernel_sources(len(Y), k, Y.shape[1])])
        self.tree = MapTree(self.Y)
        self.radius2 = self.tree.radius2(k)
        self.largest = max(abs(float(v)) for v in X.aminmax()) if X is not None and X.numel() else 0.0

    @torch.no_grad()
    def place(self, x: torch.Tensor | None, idx: torch.Tensor, d: torch.Tensor, steps: int, *, gram: bool = False,
              batch: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Places of new rows with the features x, and, if asked for, dy/dx (dy/dx)^T there: the slope of the chart.

        idx, d: their k nearest fitted rows in the data and the distances, inf where there is none; a copy is at the distance 0. Without features there is no chart, and the kernel of the map itself,
        that of k = 1, settles the place.
        """
        (M, k), Y, dim = idx.shape, self.Y, self.Y.shape[1]
        out, origin, copy = Y.new_empty((M, dim)), Y.new_empty((M, dim)), Y.new_empty(M)
        if not M:
            return out, None
        near, X = Y.new_empty(M), self.X
        chart = x is not None and X is not None and x.shape[1] > 0
        idx = idx.long().contiguous()
        if chart:
            x, batch_max = x.contiguous(), x.abs().amax(1)
            reach = None if batch else (batch_max + self.largest).clamp_(1e-30)
        _run(b"climb", k, dim, (Y, self.radius2, self.spacing, self.listed, idx, d.contiguous(), out, origin, copy, near),
             (M, len(X) if chart else 0, k, dim, steps, 0 if chart else steps, float(k)))
        self.copied = copy
        if not chart:
            return out, None
        rows = min(2 * k, _ROWS, len(Y) - batch)
        ids = self.tree.nearest(out, rows + batch).long()
        if batch:                                                                        # a row is no witness for its own place
            other = ids != torch.arange(len(self.X), len(Y), device=Y.device)[:, None]
            other[:, -1] &= ~other.all(1)
            ids = ids[other].view(M, rows)
        slope = Y.new_empty((M, dim, dim)) if gram else None
        step = (1 << 26) // (rows * (rows + 1))                                          # products take a quarter of a gigabyte
        for a in range(0, M, step):
            s = slice(a, a + step)
            ids_s = ids[s].contiguous()
            if batch:
                neigh_max = torch.where(ids_s < len(X), self.largest, batch_max[(ids_s - len(X)).clamp_min(0)]).amax(1)
                reach_s = (batch_max[s] + neigh_max).clamp_(1e-30)
            else:
                reach_s = reach[s]
            weight = self._weights(out[s], ids_s)
            _run(b"chart", rows, dim, (products(x, X, ids_s, weight, reach_s, a), weight, reach_s, near[s], Y, ids_s, origin[s], copy[s], out[s], None if slope is None else slope[s]), (len(weight), rows, dim))
        return out, slope

    def _weights(self, place: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """How much every one of these rows, nearest first, counts in the chart at `place`, 1 in all; all alike if they are at the same distance."""
        rows = ids.shape[1]
        gap = (place[:, None] - self.Y[ids]).square().sum(2)
        far = gap[:, -1]
        for at in ((rows - 1) >> 1, (rows - 1) >> 2):
            r = rows / (at + 1) * gap[:, at]
            far = torch.where(r > 0.0, torch.minimum(far, r), far)
        weight = (1.0 - gap / far[:, None]).clamp_min(0.0)
        total = weight.sum(1, keepdim=True)
        return torch.where(total > 1e-6, weight / total, 1.0 / rows)
