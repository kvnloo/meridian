"""Cauchy repulsion between all pairs of a 2-D map, resolved at every map size (CUDA).

The kernel is split with a = 1 / (2 (S h)^2), h the mesh spacing:

    1 / (1 + r^2) = (1 - exp(-a (1 + r^2))) / (1 + r^2)   smooth on the scale of the mesh: one FFT convolution
                  +      exp(-a (1 + r^2))  / (1 + r^2)   short-ranged: direct pairs from a cell list

A mesh alone must resolve the unit-width kernel. On a map hundreds of kernel widths across it does not,
and rows settle on the mesh lines. The force is -1/2 the gradient of the potential, so a single scalar
field is enough. Cubic B-splines spread and gather it; zero padding gives open boundaries.

A few rows far outside the others would stretch the mesh until all pairs are direct ones. When direct
pairs pile up, outermost rows are left out of the mesh by cost comparison against direct pairs and summed exactly against all
others, provided this halves the width of the box; if that is not enough, the mesh is refined.

Normaliser. t-SNE divides every similarity by the same sum Z, which asks every row to take the same room: a
large group inflates, and the groups beside it are stretched until they crack. Dividing by the potential of
each row instead leaves the room free, but then a lone row is pushed away without bound, and so is a small
island. In between, every row is divided by the mean potential of its patch (see `PatchNormaliser`): a group is
no longer stretched by a larger one, and a lone row is pushed no harder than the rows it is linked to.
"""
from __future__ import annotations

import math

import torch

from ._opt_cuda import _launch_ex

_S = 1.25            # width of the split, in mesh spacings
_CUT = 4.0           # range of the direct pairs, in mesh spacings: exp(-_CUT^2 / (2 _S^2)) = 0.006
_H_RESOLVED = 0.3    # a mesh this fine resolves the kernel by itself (relative force error below 0.5%)
_MARGIN = 0.14       # free border on each side of the map, as a fraction of its width
_MAX_PAIRS = 8192    # direct pairs per row above which one of these is done
_MAX_MESH = 4096     # mesh points per side
_MIN_MESH = 8        # the mesh needs a free border of three points on every side

_SRC = r"""
__device__ __forceinline__ void spline(const float f, float* w) {
    const float f2 = f * f, f3 = f2 * f;
    w[0] = (1.f - 3.f * f + 3.f * f2 - f3) * (1.f / 6.f);
    w[1] = (4.f - 6.f * f2 + 3.f * f3) * (1.f / 6.f);
    w[2] = (1.f + 3.f * f + 3.f * f2 - 3.f * f3) * (1.f / 6.f);
    w[3] = f3 * (1.f / 6.f);
}
__device__ __forceinline__ void dspline(const float f, float* w) {
    const float f2 = f * f;
    w[0] = -0.5f * (1.f - 2.f * f + f2);
    w[1] = -2.f * f + 1.5f * f2;
    w[2] = 0.5f * (1.f + 2.f * f - 3.f * f2);
    w[3] = 0.5f * f2;
}
// is_far marks the rows left out of the mesh; the box is chosen so that all others lie at least two spacings inside it.
// charge may be null: then every row counts 1.
extern "C" __global__ void spread(const float2* __restrict__ Y, const unsigned char* __restrict__ is_far, const float* __restrict__ box, const float* __restrict__ charge, float* __restrict__ rho, const int N, const int stride) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || is_far[i]) return;
    const float ih = 1.f / box[2], u = (Y[i].x - box[0]) * ih, v = (Y[i].y - box[1]) * ih, c = charge ? charge[i] : 1.f;
    const int ix = (int)u, iy = (int)v;
    float wx[4], wy[4];
    spline(u - ix, wx); spline(v - iy, wy);
    for (int a = 0; a < 4; ++a) {
        float* row = rho + (long long)(ix - 1 + a) * stride + iy - 1;
        for (int b = 0; b < 4; ++b) atomicAdd(&row[b], c * wx[a] * wy[b]);
    }
}
extern "C" __global__ void gather(const float2* __restrict__ Y, const unsigned char* __restrict__ is_far, const float* __restrict__ box, const float* __restrict__ phi, float* __restrict__ grad, float* __restrict__ pot, const int N, const int stride) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (is_far[i]) { pot[i] = grad[2 * i] = grad[2 * i + 1] = 0.f; return; }
    const float ih = 1.f / box[2], u = (Y[i].x - box[0]) * ih, v = (Y[i].y - box[1]) * ih;
    const int ix = (int)u, iy = (int)v;
    float wx[4], wy[4], dx[4], dy[4], p = 0.f, gx = 0.f, gy = 0.f;
    spline(u - ix, wx); spline(v - iy, wy); dspline(u - ix, dx); dspline(v - iy, dy);
    for (int a = 0; a < 4; ++a) {
        const float* row = phi + (long long)(ix - 1 + a) * stride + iy - 1;
        float s = 0.f, t = 0.f;
        for (int b = 0; b < 4; ++b) { s += wy[b] * row[b]; t += dy[b] * row[b]; }
        p += wx[a] * s; gx += dx[a] * s; gy += wx[a] * t;
    }
    pot[i] = p; grad[2 * i] = gx * ih; grad[2 * i + 1] = gy * ih;
}
extern "C" __global__ void gather_value(const float2* __restrict__ Y, const unsigned char* __restrict__ is_far, const float* __restrict__ box, const float* __restrict__ phi, float* __restrict__ out, const int N, const int stride, const float self) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (is_far[i]) { out[i] = 0.f; return; }
    const float ih = 1.f / box[2], u = (Y[i].x - box[0]) * ih, v = (Y[i].y - box[1]) * ih;
    const int ix = (int)u, iy = (int)v;
    float wx[4], wy[4], p = 0.f;
    spline(u - ix, wx); spline(v - iy, wy);
    for (int a = 0; a < 4; ++a) {
        const float* row = phi + (long long)(ix - 1 + a) * stride + iy - 1;
        for (int b = 0; b < 4; ++b) p += wx[a] * wy[b] * row[b];
    }
    out[i] = p - self;
}
__device__ __forceinline__ int cell_of(const float y, const float origin, const float inv, const int nc) { return min(max((int)((y - origin) * inv), 0), nc - 1); }
extern "C" __global__ void count_cells(const float2* __restrict__ Y, const unsigned char* __restrict__ is_far, const float* __restrict__ box, int* __restrict__ count, int* __restrict__ slot, int* __restrict__ cell, const int N, const int nc, const float cut) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float inv = 1.f / (cut * box[2]);
    const int c = is_far[i] ? nc * nc : cell_of(Y[i].x, box[0], inv, nc) * nc + cell_of(Y[i].y, box[1], inv, nc);      // the last cell collects the far rows
    cell[i] = c; slot[i] = atomicAdd(&count[c], 1);
}
extern "C" __global__ void sort_cells(const float2* __restrict__ Y, const int* __restrict__ cell, const int* __restrict__ slot, const int* __restrict__ end, const int* __restrict__ count, float2* __restrict__ S, int* __restrict__ row, const int N) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int c = cell[i], p = end[c] - count[c] + slot[i];
    S[p] = Y[i]; row[p] = (int)i;
}
// charge: of the sorted rows, or null; with charges a second gradient and potential, in which row q counts charge[q].
extern "C" __global__ void near_pairs(const float2* __restrict__ S, const int* __restrict__ end, const int* __restrict__ row, const float* __restrict__ box, float* __restrict__ grad, float* __restrict__ pot, float* __restrict__ held,
    const float* __restrict__ charge, float* __restrict__ grad_c, float* __restrict__ pot_c, const int N, const int nc, const float cut, const float half_inv_s2) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= end[nc * nc - 1]) return;
    const float h = box[2], alpha = half_inv_s2 / (h * h), rc = cut * h, rc2 = rc * rc, inv = 1.f / rc;
    const float2 a = S[p];
    const int cx = cell_of(a.x, box[0], inv, nc), cy = cell_of(a.y, box[1], inv, nc), y0 = max(cy - 1, 0), y1 = min(cy + 1, nc - 1);
    float fx = 0.f, fy = 0.f, ph = 0.f, q2 = 0.f, fcx = 0.f, fcy = 0.f, phc = 0.f;
    for (int gx = max(cx - 1, 0); gx <= min(cx + 1, nc - 1); ++gx) {
        const int first = gx * nc + y0, lo = first ? end[first - 1] : 0, hi = end[gx * nc + y1];
        for (int q = lo; q < hi; ++q) {
            const float dx = a.x - S[q].x, dy = a.y - S[q].y, r2 = dx * dx + dy * dy;
            if (r2 >= rc2 || q == p) continue;
            const float iv = 1.f / (1.f + r2), e = expf(-alpha * (1.f + r2)) * iv, g = e * (alpha + iv);
            ph += e; q2 += g; fx += g * dx; fy += g * dy;
            if (charge) { const float c = charge[q], cg = c * g; phc += c * e; fcx += cg * dx; fcy += cg * dy; }
        }
    }
    const long long i = row[p];
    pot[i] += ph; grad[2 * i] -= 2.f * fx; grad[2 * i + 1] -= 2.f * fy;
    if (held) held[i] += q2;
    if (charge) { pot_c[i] += phc; grad_c[2 * i] -= 2.f * fcx; grad_c[2 * i + 1] -= 2.f * fcy; }
}
// sum_j q(Q_i - y_j) over the rows inside the mesh; infinity where Q_i lies outside.
extern "C" __global__ void potential_at(const float2* __restrict__ Q, const float2* __restrict__ S, const float* __restrict__ charge, const int* __restrict__ end, const float* __restrict__ box, const float* __restrict__ phi,
    float* __restrict__ out, const int n, const int G, const int stride, const int nc, const float cut, const float half_inv_s2, const int near) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float h = box[2], ih = 1.f / h, u = (Q[i].x - box[0]) * ih, v = (Q[i].y - box[1]) * ih;
    if (!(u >= 1.f && v >= 1.f && u < G - 2.f && v < G - 2.f)) { out[i] = __int_as_float(0x7f800000); return; }
    const int ix = (int)u, iy = (int)v;
    float wx[4], wy[4], p = 0.f;
    spline(u - ix, wx); spline(v - iy, wy);
    for (int a = 0; a < 4; ++a) {
        const float* row = phi + (long long)(ix - 1 + a) * stride + iy - 1;
        for (int b = 0; b < 4; ++b) p += wx[a] * wy[b] * row[b];
    }
    if (near) {
        const float alpha = half_inv_s2 / (h * h), rc = cut * h, rc2 = rc * rc, inv = 1.f / rc;
        const int cx = cell_of(Q[i].x, box[0], inv, nc), cy = cell_of(Q[i].y, box[1], inv, nc), y0 = max(cy - 1, 0), y1 = min(cy + 1, nc - 1);
        for (int gx = max(cx - 1, 0); gx <= min(cx + 1, nc - 1); ++gx) {
            const int first = gx * nc + y0, lo = first ? end[first - 1] : 0, hi = end[gx * nc + y1];
            for (int q = lo; q < hi; ++q) {
                const float dx = Q[i].x - S[q].x, dy = Q[i].y - S[q].y, r2 = dx * dx + dy * dy;
                if (r2 < rc2) p += (charge ? charge[q] : 1.f) * expf(-alpha * (1.f + r2)) / (1.f + r2);
            }
        }
    }
    out[i] = p;
}
// Rows outside the mesh (their ids in far, one block each) against every row, both ways.
extern "C" __global__ void far_on_all(const float2* __restrict__ Y, const int* __restrict__ far, float* __restrict__ grad, float* __restrict__ pot, float* __restrict__ held,
    const float* __restrict__ charge, float* __restrict__ grad_c, float* __restrict__ pot_c, const int N, const int n_far) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float fx = 0.f, fy = 0.f, ph = 0.f, q2 = 0.f, fcx = 0.f, fcy = 0.f, phc = 0.f;
    for (int a = 0; a < n_far; ++a) {
        const int j = far[a];
        if (j == i) continue;
        const float dx = Y[i].x - Y[j].x, dy = Y[i].y - Y[j].y, q = 1.f / (1.f + dx * dx + dy * dy);
        ph += q; q2 += q * q; fx += q * q * dx; fy += q * q * dy;
        if (charge) { const float c = charge[j], cg = c * q * q; phc += c * q; fcx += cg * dx; fcy += cg * dy; }
    }
    pot[i] += ph; grad[2 * i] -= 2.f * fx; grad[2 * i + 1] -= 2.f * fy;
    if (held) held[i] += q2;
    if (charge) { pot_c[i] += phc; grad_c[2 * i] -= 2.f * fcx; grad_c[2 * i + 1] -= 2.f * fcy; }
}
extern "C" __global__ void all_on_far(const float2* __restrict__ Y, const int* __restrict__ far, const unsigned char* __restrict__ is_far, float* __restrict__ grad, float* __restrict__ pot, float* __restrict__ held,
    const float* __restrict__ charge, float* __restrict__ grad_c, float* __restrict__ pot_c, const int N, const int n_far) {
    __shared__ float4 part[256];
    __shared__ float3 part_c[256];
    const int t = threadIdx.x;
    if ((int)blockIdx.x >= n_far) return;
    const long long i = far[blockIdx.x];
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    float3 sc = make_float3(0.f, 0.f, 0.f);
    for (int j = t; j < N; j += 256) {
        if (is_far[j]) continue;
        const float dx = Y[i].x - Y[j].x, dy = Y[i].y - Y[j].y, q = 1.f / (1.f + dx * dx + dy * dy);
        s.x += q; s.y += q * q * dx; s.z += q * q * dy; s.w += q * q;
        if (charge) { const float c = charge[j], cg = c * q * q; sc.x += c * q; sc.y += cg * dx; sc.z += cg * dy; }
    }
    part[t] = s; part_c[t] = sc;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (t < w) { part[t].x += part[t + w].x; part[t].y += part[t + w].y; part[t].z += part[t + w].z; part[t].w += part[t + w].w; part_c[t].x += part_c[t + w].x; part_c[t].y += part_c[t + w].y; part_c[t].z += part_c[t + w].z; }
        __syncthreads();
    }
    if (t) return;
    pot[i] += part[0].x; grad[2 * i] -= 2.f * part[0].y; grad[2 * i + 1] -= 2.f * part[0].z;
    if (held) held[i] += part[0].w;
    if (charge) { pot_c[i] += part_c[0].x; grad_c[2 * i] -= 2.f * part_c[0].y; grad_c[2 * i + 1] -= 2.f * part_c[0].z; }
}
"""


def finest_mesh(N: int) -> int:
    """Mesh points per side that a map of N rows may take: about two per row."""
    G = 1024
    while G < 4096 and G * G < 2 * N:
        G *= 2
    return G


class MeshCrowdingFallback(RuntimeError):
    """Raised when direct cell pairs remain unbounded at the finest mesh so _fit_large falls back to landmarks."""


class PatchNormaliser:
    """The mean potential of the patches of a row, each taken over at least a typical patch's worth of rows.

    With pot_P the mean potential of the m_P rows of patch P, S_PQ the share of the affinities of P that lead to Q, and M the
    rows of a typical patch, pot'_P solves m_P (pot'_P - pot_P) = M sum_Q S_PQ (pot'_Q - pot'_P): a patch with many rows keeps
    its own potential, one with few borrows from where its links lead. A row belongs to several patches, with weights B.
    """

    def __init__(self, idx: torch.Tensor, B: torch.Tensor, between: torch.Tensor):
        """idx, B: patches of every row and their weights, (N, 4). between: sums of the affinities between patches."""
        n, dev = len(between), B.device
        self.idx, self.B = idx, B
        self.mass = self._per_patch(torch.ones(len(B), device=dev), n).clamp_min(1e-6)
        eye, m = torch.eye(n, device=dev, dtype=torch.float64), torch.diag(self.mass)
        S = between.double() + 1e-12 * eye
        self.mix = torch.linalg.solve(m + (len(B) / n) * (eye - S / S.sum(1, keepdim=True)), m)

    def _per_patch(self, x, n):
        total = torch.zeros(n, device=x.device, dtype=torch.float64)
        for j in range(self.idx.shape[1]):
            total.index_add_(0, self.idx[:, j].long(), (self.B[:, j] * x).double())
        return total

    def __call__(self, pot: torch.Tensor) -> torch.Tensor:
        """a_i, with sum_i a_i dpot_i the change of sum_P m_P log pot'_P for a small change of the potentials."""
        m = self.mass
        mean = self.mix @ (self._per_patch(pot, len(m)) / m)
        a = ((m / mean.clamp_min(1e-300)) @ self.mix / m).float()
        out = torch.zeros_like(pot)
        for j in range(self.idx.shape[1]):
            out.addcmul_(self.B[:, j], a[self.idx[:, j].long()])
        return out


class CauchyRepulsion2D:
    """rep, Z = self(Y): the gradient of the push's part of the objective, and Z = sum_{i != j} q_ij, with q = 1 / (1 + r^2).

    That part is log Z, as in t-SNE: rep_i = -(4 / Z) sum_j (y_i - y_j) q_ij^2. With a PatchNormaliser it is the mean over the
    rows of log pot', pot' the mean potential of their patches. The normalisers are computed anew in calls with renew=True,
    for the calls that follow; in between they only follow Z.

    self(Y, normalised=False) is always that of t-SNE. self(Y, count=True) also fills self.held with sum_{j != i} q_ij^2, the
    number of rows held by the kernel at row i. self(Y, keep=True) prepares `cost`, until `release`.
    """

    def __init__(self, N: int, dev: torch.device, grid_size: int | None = None, normaliser: PatchNormaliser | None = None):
        self.N, self.dev, self.normaliser = int(N), dev, normaliser
        self.charge, self.Z = None, 1.0
        self.meshes = (1024, finest_mesh(N)) if grid_size is None else (max(int(grid_size), _MIN_MESH),) * 2
        self.grad = torch.empty((N, 2), device=dev)
        self.pot = torch.empty(N, device=dev)
        self.held = torch.empty(N, device=dev)
        self.cells = None
        self._set_mesh(self.meshes[0])

    def _run(self, name, tensors, scalars, blocks=None):
        if not _launch_ex(_SRC, name, tensors, scalars, blocks or (self.N + 255) // 256, 256, fast_math=True):
            raise RuntimeError("CUDA kernel launch failed")

    def _set_mesh(self, G: int) -> None:
        self.G, self.rho, self.kernel, self.kernel2, self.count, self.box = G, None, None, None, None, None
        self.nc = int(math.ceil(G / _CUT)) + 1
        self.rho = torch.zeros((2 * G, 2 * G), device=self.dev)
        o = torch.arange(2 * G, device=self.dev, dtype=torch.float32)
        self.offset2 = torch.where(o < G, o, o - 2 * G).square_()
        self.sharpen = (6.0 / (4.0 + 2.0 * torch.cos(math.pi * o / G))) ** 2                               # inverse of spreading and gathering with cubic splines

    def _set_box(self, lo, hi, max_far: int) -> None:
        self.max_far = max_far
        w = self.width = max(hi[0] - lo[0], hi[1] - lo[1])
        w += 2.0 * (_MARGIN * w + 1e-3)
        h = self.h = w / (self.G - 6)
        mid = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])]
        self.limits = torch.tensor([[m - 0.5 * w for m in mid], [m + 0.5 * w for m in mid]], device=self.dev)
        self.box = torch.tensor([m - 0.5 * h * (self.G - 1) for m in mid] + [h], device=self.dev, dtype=torch.float32)
        self.near = h > _H_RESOLVED
        self.kernel = self.kernel2 = None

    def _transform(self, order: int) -> tuple[torch.Tensor, float]:
        """Spectrum and value at 0 of the mesh part of q^order, order 1 or 2."""
        s = (self.offset2[:, None] + self.offset2[None]).mul_(self.h * self.h).add_(1.0)
        K, at_0 = s.pow(-order), 1.0
        if self.near:
            a = 1.0 / (2.0 * (_S * self.h) ** 2)
            K.mul_(-torch.expm1(-a * s) if order == 1 else 1.0 - torch.exp(-a * s).mul_(1.0 + a * s))
            at_0 = -math.expm1(-a) if order == 1 else 1.0 - math.exp(-a) * (1.0 + a)
        del s
        K = torch.fft.rfft2(K).real.clone()                                                                # a view would keep the imaginary half as well
        return K.mul_(self.sharpen[:, None]).mul_(self.sharpen[None, :self.G + 1]), at_0

    def _outside(self, Y: torch.Tensor) -> torch.Tensor:
        return ((Y < self.limits[0]) | (Y > self.limits[1])).any(1)

    def _count_cells(self, Y: torch.Tensor, out: torch.Tensor) -> None:
        i32 = dict(dtype=torch.int32, device=self.dev)
        if self.cells is None:
            self.cells = (torch.empty(self.N, **i32), torch.empty(self.N, **i32), torch.empty(self.N, **i32), torch.empty((self.N, 2), device=self.dev))
        if self.count is None:
            self.count = torch.empty(self.nc * self.nc + 1, **i32)
        self.count.zero_()
        self._run(b"count_cells", (Y, out, self.box, self.count, *self.cells[:2]), (self.N, self.nc, _CUT))

    def _direct_pairs(self, Y: torch.Tensor, out: torch.Tensor) -> float:
        if not self.near:
            return 0.0
        self._count_cells(Y, out)
        return 9.0 * float(self.count[:-1].double().square().sum())

    def _fit(self, Y: torch.Tensor, lo: list[float], hi: list[float]) -> torch.Tensor:
        """Choose the mesh, the box and, if direct pairs pile up, the far rows by cost. Returns the mask of far rows."""
        G, finest = self.meshes
        need = (1.0 + 2.0 * _MARGIN) * max(hi[0] - lo[0], hi[1] - lo[1]) / _H_RESOLVED + 6
        while G < finest and G < need:                                       # as fine as it takes to resolve the kernel, or as the number of rows allows
            G *= 2
        if G != self.G:
            self._set_mesh(G)

        pair_cap = float(_MAX_PAIRS) * self.N
        self._set_box(lo, hi, 0)
        out = self._outside(Y)
        pairs0 = self._direct_pairs(Y, out)
        if pairs0 <= pair_cap:
            return out

        # Cost-based far-row split: double trimmed tail size n while direct far work (2 * n_far * N) beats colliding pairs.
        best_cost, best_lo, best_hi, best_far, best_out, best_pairs = pairs0, lo, hi, 0, out, pairs0
        span0 = max(hi[0] - lo[0], hi[1] - lo[1])
        n_lim = min(self.N // 64, _MAX_PAIRS // 2)
        n = min(256, n_lim)
        while n > 0 and n <= n_lim:
            if 2.0 * float(n) * self.N >= best_cost:
                break
            a = Y.kthvalue(n + 1, dim=0).values.tolist()
            b = Y.kthvalue(self.N - n, dim=0).values.tolist()
            if 2.0 * max(b[0] - a[0], b[1] - a[1]) < span0:
                self._set_box(a, b, 4 * n)
                out_c = self._outside(Y)
                n_far = int(out_c.sum().item())
                pairs_c = self._direct_pairs(Y, out_c)
                cost_c = pairs_c + 2.0 * float(n_far) * self.N
                if cost_c < best_cost:
                    best_cost = cost_c
                    best_lo, best_hi = a, b
                    best_far = max(4 * n, n_far + 64)
                    best_out, best_pairs = out_c, pairs_c
                if pairs_c <= pair_cap:
                    break
            if n == n_lim:
                break
            n = min(2 * n, n_lim)

        lo, hi, far, out, pairs = best_lo, best_hi, best_far, best_out, best_pairs
        self._set_box(lo, hi, far)
        while self.G < _MAX_MESH and pairs > pair_cap:
            self._set_mesh(2 * self.G)
            self._set_box(lo, hi, far)
            out = self._outside(Y)
            pairs = self._direct_pairs(Y, out)
        if self.near and pairs > 4.0 * pair_cap and pairs > 2.0e10:
            raise MeshCrowdingFallback(
                f"extreme geometric crowding persisted at G={self.G} ({pairs / max(self.N, 1):.0f} direct pairs/row)"
            )
        return out

    def _potential_at(self, Q: torch.Tensor, charged: bool) -> torch.Tensor:
        """sum_j q(Q_i - y_j) over the rows inside the mesh, or sum_j charge_j q(Q_i - y_j); infinity outside the mesh."""
        out = torch.empty(len(Q), device=self.dev)
        phi, charge = (self.phi_c, self.sorted_charge) if charged else (self.phi, None)
        self._run(b"potential_at", (Q, self.cells[3] if self.near else None, charge, self.end, self.box, phi, out),
                  (len(Q), self.G, 2 * self.G, self.nc, _CUT, 1.0 / (2.0 * _S * _S), int(self.near)), (len(Q) + 255) // 256)
        return out

    def cost(self, Q: torch.Tensor, row: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        """Change of the push's part of the objective, times N / 2, if row[r] goes to Q[r]. own: the sum of q over the rows that go along, at the
        old place less at the new one. The last call must have been with keep=True."""
        here, here_c = self.here
        more = self._potential_at(Q, False) + own - here[row]
        if here_c is None:
            return (self.N / self.Z) * more
        a = self.charge[row]
        return 0.5 * (a * (more + own) + self._potential_at(Q, True) - here_c[row])

    def release(self) -> None:
        """Frees what keep=True has kept."""
        self.phi = self.phi_c = self.end = self.sorted_charge = self.here = None

    def _field(self, Y, out, charge, grad, pot, held=None):
        """Mesh part of sum_j charge_j q_ij at every row, into pot, and of its gradient; with held, also that of sum_j q_ij^2. Returns the field."""
        stride = 2 * self.G
        self.rho.zero_()
        self._run(b"spread", (Y, out, self.box, charge, self.rho), (self.N, stride))
        spectrum = torch.fft.rfft2(self.rho)
        if held is not None:
            phi = torch.fft.irfft2(spectrum * self.kernel2, s=(stride, stride))
            self._run(b"gather_value", (Y, out, self.box, phi, held), (self.N, stride, self.held_0))
            del phi
        phi = torch.fft.irfft2(spectrum.mul_(self.kernel), s=(stride, stride)).contiguous()
        self._run(b"gather", (Y, out, self.box, phi, grad, pot), (self.N, stride))
        return phi

    @torch.no_grad()
    def __call__(self, Y: torch.Tensor, count: bool = False, keep: bool = False, renew: bool = False, normalised: bool = True) -> tuple[torch.Tensor, float]:
        normalised = normalised and self.normaliser is not None
        if normalised and self.charge is None:                                   # the first normalisers come from a pass without them
            self(Y, keep=True, normalised=False)
            self.charge, self.Z_charge, self.Z_last = self.normaliser(self.here[0]), self.Z, self.Z
            self.grad_c, self.pot_c = torch.empty_like(self.grad), torch.empty_like(self.pot)
            self.release()
        if normalised:
            self.charge.mul_(self.Z_charge / self.Z_last)
            self.Z_charge = self.Z_last
        x0, y0, x1, y1 = torch.cat([Y.amin(0), Y.amax(0)]).tolist()
        if not math.isfinite(x0 + y0 + x1 + y1):
            raise FloatingPointError("The map contains non-finite coordinates")
        out = None if self.box is None else self._outside(Y)
        if out is None or 1.5 * max(x1 - x0, y1 - y0) < self.width or int(out.sum()) > self.max_far:
            out = self._fit(Y, [x0, y0], [x1, y1])
        if self.kernel is None:
            self.kernel, self.pot_0 = self._transform(1)
        if count and self.kernel2 is None:
            self.kernel2, self.held_0 = self._transform(2)
        N, held = self.N, self.held if count else None
        charge, grad_c, pot_c = (self.charge, self.grad_c, self.pot_c) if normalised else (None, None, None)
        phi = self._field(Y, out, None, self.grad, self.pot, held)
        self.phi, phi = phi if keep else None, None
        if charge is not None:
            phi = self._field(Y, out, charge, grad_c, pot_c)
            self.phi_c, phi = phi if keep else None, None
        self.end = self.sorted_charge = None
        if self.near:
            self._count_cells(Y, out)
            slot, cell, row, S = self.cells
            end = torch.cumsum(self.count, 0, dtype=torch.int32)
            self._run(b"sort_cells", (Y, cell, slot, end, self.count, S, row), (N,))
            sorted_charge = None if charge is None else charge[row.long()]
            self._run(b"near_pairs", (S, end, row, self.box, self.grad, self.pot, held, sorted_charge, grad_c, pot_c), (N, self.nc, _CUT, 1.0 / (2.0 * _S * _S)))
            if keep:
                self.end, self.sorted_charge = end, sorted_charge
        n_far = 0
        if self.max_far:
            far = out.nonzero().squeeze(1).to(torch.int32)
            n_far = len(far)
            if n_far:
                self._run(b"far_on_all", (Y, far, self.grad, self.pot, held, charge, grad_c, pot_c), (N, n_far))
                self._run(b"all_on_far", (Y, far, out, self.grad, self.pot, held, charge, grad_c, pot_c), (N, n_far), blocks=n_far)
        if count:
            held.clamp_min_(0.0)                                             # the mesh part is a difference of large numbers
        own = self.pot.sub_((~out) * self.pot_0)                             # without the row itself; rows outside the mesh have no part of their own in it
        self.Z = Z = max(float(own.sum(dtype=torch.float64)), 1e-300)
        if keep:
            self.here = own, None if charge is None else pot_c.sub_((~out) * charge * self.pot_0)
        if charge is None:
            return self.grad.mul_(2.0 / Z), Z
        rep, self.Z_last = self.grad.mul_(charge[:, None]).add_(grad_c).mul_(1.0 / N), Z
        if renew:
            self.charge, self.Z_charge = self.normaliser(own), Z
        return rep, Z
