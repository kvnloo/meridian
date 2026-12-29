"""Native dense query blocks for a full-row reference."""
from __future__ import annotations

import ctypes as ct
import math

import numpy as np

from .. import _arrays as xp
from .reduce import sum_tile, moments


_QUERY = r"""
// Divide in double, exactly as before. No intermediate cast, reciprocal
// or clipping. Failure is reported before any distances are computed.
extern "C" __global__ void normalize(const void* rows, const double* shift,
        float* result, int* bad, long long size, int d, int wide, double scale) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    double x = wide ? ((const double*)rows)[i] : ((const float*)rows)[i];
    if (shift) x -= shift[i%d];
    if (scale > 0.) x /= scale;
    if (!(fabs(x) <= (double)__int_as_float(0x7f7fffff))) atomicExch(bad, 1);
    result[i] = x;
}


// The fitted rows are a private float32 upload. Each phase reads the
// raw values exactly once. Like the dense fit, square a centered double
// before summation, then use the rounded host reciprocal for the final
// pass. A query uses device division instead (above).
extern "C" __global__ void center(float* x, const double* mean,
        long long count, int d, double inv) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    double delta=(double)x[i]-mean[i%d];
    x[i]=(float)(delta*inv);
}

// With all lists probed the only remaining decision about centers is
// whether any is close enough. A single witness is sufficient; without
// that proof the regular distance calculation makes the decision.
extern "C" __global__ void witness(const float* q, const float* first,
        int* failed, long long size, int d, double bound) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    bool far = i < size && !(fabs((double)q[i]) + fabs((double)first[i%d]) < bound);
    if (__any_sync(0xffffffffu, far) && !(threadIdx.x & 31)) atomicExch(failed, 1);
}

// One warp per local chart. Use the same first and second quartiles,
// and the same sum_tile width and ordered reductions as the array code.
extern "C" __global__ void influence(const float2* y, const float2* place,
        const long long* ids, float* weight, int m, int n, int width) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, q = threadIdx.x % 32;
    if (i >= m) return;
    long long at = (long long)i*n+q;
    float2 p = place[i], a = q < n ? y[ids[at]] : p;
    float dx = p.x-a.x, dy = p.y-a.y;
    float gap = __fmul_rn(dx, dx) + __fmul_rn(dy, dy);
    float far = __shfl_sync(0xffffffffu, gap, n-1);
    for (int k=1; k<=2; ++k) {
        int rank = (n-1) >> k;
        float r = (float)((double)n/(rank+1))*__shfl_sync(0xffffffffu, gap, rank);
        if (r > 0.f) far = fminf(far, r);
    }
    float u = q < n ? 1.f - gap / far : 0.f;
    u = u < 0.f ? 0.f : u;
    float other = __shfl_sync(0xffffffffu, u, (q+width)&31);
    float z = u + (q+width < n ? other : 0.f);
    for (int s=width/2; s; s>>=1) z += __shfl_down_sync(0xffffffffu, z, s);
    float total = __shfl_sync(0xffffffffu, z, 0);
    if (q < n) weight[at] = total > 1.e-6f ? u / total : (float)(1. / n);
}
"""


def transfer(x, shift, scale, device):
    src = xp.as_tensor(x, device=device)
    m, d = src.shape
    if shift is not None:
        shift = xp.as_tensor(shift, device=device, dtype=xp.float64).contiguous()
        if shift.numel() != d:
            raise ValueError("Expected one shift per feature")
    out = src.new_empty(src.shape, dtype=xp.float32)
    bad = src.new_zeros((), dtype=xp.int32)
    args = src, shift, out, bad, ct.c_longlong(m*d), d, int(x.dtype == np.float64), ct.c_double(scale)
    src.gpu.launch(_QUERY, "normalize", args, (m*d+255)//256)
    return out, bool(bad)


def standard(q, centers, threshold):
    """All rows certified closer than threshold to center zero?"""
    d = q.shape[1]
    # |q|² + |c|² - 2 q·c <= d max_j(|q_j|+|c_j|)². Account for
    # rounding of the three double contractions, their additions, and
    # the final cast to float. A larger value gives no certificate.
    err = (d + 6) * np.finfo(np.float64).eps + np.finfo(np.float32).eps
    bound = threshold * (1.0 - err) / math.sqrt(d)
    failed = q.new_zeros((), dtype=xp.int32)
    args = q.contiguous(), centers[0].contiguous(), failed, ct.c_longlong(q.numel()), d, ct.c_double(bound)
    q.gpu.launch(_QUERY, "witness", args, (q.numel()+255)//256)
    return not bool(failed)


def weights(y, place, ids):
    m, n = ids.shape
    width = sum_tile(m, n)[0]
    out = place.new_empty((m,n))
    args = y, place.contiguous(), ids.contiguous(), out, m, n, width
    y.gpu.launch(_QUERY, "influence", args, (m+7)//8)
    return out


def resident(first, rest, n):
    """Finish a raw upload that cannot be stored losslessly in half.

    Reuse the first host tile and the original sum order. Widen each
    element at the point of use instead of creating double tensors, and
    round the normalized data back into the same private matrix.
    """
    size, d = first.shape
    rows = first if n == size else first.new_empty(n, d)
    if rows is not first:
        rows[:size].copy_(first)
    sums = moments(first)
    for a, block in rest:
        rows[a:a+len(block)].copy_(block)
        sums.add_(moments(block))
    # A sum of finite float32 values cannot overflow in double. Any
    # nonfinite input, even two opposite infinities, fails this check.
    mean = sums / float(n)
    if not bool(xp.isfinite(mean).all()):
        raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
    ss = sums.new_zeros(())
    for a in range(0, n, size):
        ss.add_(moments(rows[a:a+size], mean))
    scale = math.sqrt(max(float(ss) / float(n), 0.0)) or 1.0
    args = rows, mean, ct.c_longlong(n*d), d, ct.c_double(1.0 / scale)
    rows.gpu.launch(_QUERY, "center", args, (n*d + 255)//256)
    return rows, mean, scale
