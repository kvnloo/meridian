"""Bounded CUDA construction of population targets for every row.

All stage reductions range over exactly those (row, patch) pairs belonging to
the same component. We never form a dense coordinate tensor per incidence,
or a list of indices for each nonempty entry in a distance block.
"""
from __future__ import annotations

import ctypes
import math

import torch

from ._opt_cuda import _launch_ex
from ._population import _moment_basis, compute_patch_moments_x


_SRC = r"""
constexpr unsigned FULL = 0xffffffffu;
__device__ __forceinline__ double together(double a) {
    #pragma unroll
    for (int s=16; s; s/=2) a += __shfl_xor_sync(FULL, a, s);
    return a;
}

// One lane per coordinate, in strips; a warp visits one point at a time.
extern "C" __global__ void centered(const float* x, const long long* idx, const double* weight,
        const double* pivot, double* total, int n, int d, int k, int variance) {
    int i = blockIdx.x*(blockDim.x/32) + threadIdx.x/32, lane = threadIdx.x%32;
    if (i >= n) return;
    for (int j=0; j<k; ++j) {
        long long t = (long long)i*k+j, p = idx[t];
        double w = weight[t], sum = 0.;
        for (int a=lane; a<d; a+=32) {
            double v = (double)x[(long long)i*d+a] - pivot[p*d+a];
            if (variance) sum += v*v;
            else atomicAdd(total+p*d+a, w*v);
        }
        if (variance) {
            sum = together(sum);
            if (!lane) atomicAdd(total+p, sum*w);
        }
    }
}

__device__ __forceinline__ void extrema(float* at, float v, bool lower) {
    int* pos = (int*)at;
    int old = atomicCAS(pos, 0, 0);
    while (lower ? v < __int_as_float(old) : v > __int_as_float(old)) {
        int val = atomicCAS(pos, old, __float_as_int(v));
        if (val == old) break;
        old = val;
    }
}

// First and third passes collect ranges. The second pass also fills the
// histogram; the fourth stores the rounded targets in patch-major groups.
extern "C" __global__ void scan(const float* distance, const float* blend,
        const int* row, const int* patch, const float* prior,
        float* low, float* high, double* first, double* second,
        const float* floor, const float* scale, double* hist,
        const float* below, const float* mass, const float* i_rank, const float* i_root, const float* mean,
        const float* t_low, const float* spacing, const long long* slot, const long long* base, unsigned char* code,
        int n, int L, int phase, int start, int bins, float factor, float h, float g, long long offset) {
    int i=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, lane=threadIdx.x%32;
    if (i >= n) return;
    int r = start+i, c = row[r];
    if (c < 0) return;
    float lo = __int_as_float(0x7f800000), hi = -lo;
    double m1 = 0., m2 = 0.;
    for (int j=lane; j<L; j+=32) {
        if (patch[j] != c) continue;
        long long off = (long long)i*L+j;
        float a = distance[off];
        if (!phase) { lo = fminf(lo, a); hi = fmaxf(hi, a); continue; }
        float w = prior[j], root = sqrtf(a);
        float u = log1pf(fmaxf(0.f, a-floor[c])*scale[c])*factor;
        int b = min(max((int)u, 0), bins-1);
        long long id = (long long)c*bins+b;
        if (phase == 1) {
            atomicAdd(hist+id, (double)w);
            m1 += __fmul_rn(w, root); m2 += __fmul_rn(w, a);
            continue;
        }
        float rank = __fadd_rn(below[id], __fmul_rn(mass[id], fminf(1.f, fmaxf(0.f,u-b))));
        rank = (rank-0.5f)*i_rank[c];
        float left = blend ? 1.f-blend[off] : g, right = blend ? blend[off] : h;
        float t = __fadd_rn(__fmul_rn(__fmul_rn(left, root-mean[c]), i_root[c]), __fmul_rn(right,rank));
        if (phase == 2) {
            lo = fminf(lo,t); hi = fmaxf(hi,t);
            m1 += __fmul_rn(w,t); m2 += __fmul_rn(__fmul_rn(w,t),t);
        } else {
            float q = (t-t_low[c])/spacing[c];
            code[(base[r/256]-offset)+256LL*(slot[j]&-4)+4*(r%256)+(slot[j]&3)] = (unsigned char)__float2int_rn(fminf(255.f, fmaxf(0.f,q)));
        }
    }
    if (phase == 3) return;
    if (phase != 1) {
        #pragma unroll
        for (int s=16; s; s/=2) {
            lo = fminf(lo,__shfl_xor_sync(FULL,lo,s));
            hi = fmaxf(hi,__shfl_xor_sync(FULL,hi,s));
        }
        if (!lane) { extrema(low+c,lo,true); extrema(high+c,hi,false); }
    }
    if (phase) {
        m1=together(m1); m2=together(m2);
        if (!lane) { atomicAdd(first+c,m1); atomicAdd(second+c,m2); }
    }
}
"""


def _run(name, tensors, args, n):
    if not _launch_ex(_SRC, name, tensors, args, (n+7)//8, 256):
        raise RuntimeError("CUDA kernel launch failed")


def input_moments(X, idx, B, L):
    """The same pivot as compute_patch_moments_x, without expanding patches."""
    n, d = X.shape
    if not n or X.dtype != torch.float32 or X.device.type != "cuda":
        return compute_patch_moments_x(X, idx, B, L)
    ll, weight, q, start = _moment_basis(X, idx, B, L)
    ll, weight = ll.contiguous(), weight.contiguous()
    safe = torch.where(q>0., q, torch.ones_like(q))
    delta, variance = torch.zeros_like(start), torch.zeros_like(q)
    step = max(1, (1 << 24) // max(1, d))
    for var in (False, True):
        for a in range(0, n, step):
            iz = slice(a, a+step)
            x = X[iz].contiguous()
            _run(b"centered", (x, ll[iz], weight[iz], start, variance if var else delta),
                 (len(x), d, ll.shape[1], int(var)), len(x))
        if not var:
            start = (start + delta/safe[:, None]).contiguous()
    return start, (variance/safe).clamp_min_(0.), q


def pass_over(dist, step, row, patch, prior, bins, warp, phase, *,
              lo=None, hi=None, totals=(None, None), bounds=(None, None), hist=None,
              table=(None,)*5, layout=(None,)*5):
    """Reduce all component members, optionally writing the final compact table."""
    factor = (bins-1)/math.log1p(warp)
    from ._stream import Table
    dst = layout[-1]
    staged = isinstance(dst, Table)
    offset = 0
    if staged:
        # The formula for a target is independent for each pair, but
        # consecutive patches of one row lie in distinct words, interleaved
        # with 255 other rows. Fill a tile on device. Transfer whole blocks
        # of words in order; carry a partial block to the next tile without
        # changing any BLAS input or row ordering.
        head = layout[-2].tolist() + [len(dst)]
        pending = None
    for a in range(0, len(row), step):
        A, mix = dist(a)
        if staged:
            end = a+len(A)
            offset = head[a//256]
            stop = head[(end+255)//256]
            done = stop if end == len(row) else head[end//256]
            tile = torch.zeros(stop-offset, device=row.device, dtype=torch.uint8)
            if pending is not None:
                tile[:len(pending)].copy_(pending)
            layout = (*layout[:-1], tile)
        if torch.is_tensor(mix):
            h, g, blend = 0., 0., mix.float().contiguous()
        else:
            h, g, blend = float(mix), 1.0-float(mix), None
        _run(b"scan", (A.float().contiguous(), blend, row, patch, prior, lo, hi, *totals,
                       *bounds, hist, *table, *layout),
             (len(A), A.shape[1], phase, a, bins, factor, h, g, ctypes.c_int64(offset)), len(A))
        if staged:
            pending = tile[done-offset:] if done < stop else None
            if done != offset:
                dst.host[offset:done].copy_(tile[:done-offset], non_blocking=True)
