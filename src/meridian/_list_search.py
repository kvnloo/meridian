"""Exact top k over the inverted lists selected for a new row (CUDA)."""
from __future__ import annotations

import torch

from ._opt_cuda import _launch_ex


_SCAN = r"""
constexpr int A = 4, L = 4;
constexpr unsigned FULL = 0xffffffffu;
constexpr long long PAD = 0x7fffffffffffffffll;
#define FINF (__uint_as_float(0x7f800000u))
#define DINF (__hiloint2double(0x7ff00000,0))

struct Page { int lo, hi, query; };

__device__ __forceinline__ unsigned warp_min(unsigned x) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(FULL, x);
#else
    #pragma unroll
    for (int s = 16; s; s /= 2) x = min(x, __shfl_xor_sync(FULL, x, s));
    return x;
#endif
}

__device__ __forceinline__ long long first_key(long long v) {
    unsigned hi = warp_min((unsigned)(v >> 32));
    unsigned lo = warp_min((unsigned)(v >> 32) == hi ? (unsigned)v : FULL);
    return ((long long)hi << 32) | lo;
}

// Emit at most k of the visible winners. The Lth key in each lane is a
// lower bound on all of its invisible keys, including that Lth key itself.
__device__ __forceinline__ void prefix(long long* best, long long* out, int* lower, int k) {
    const int lane = threadIdx.x & 31;
    unsigned lost = (unsigned)(best[L-1] >> 32);
    best[L-1] = PAD;
    for (int b = 0; b < k; ++b) {
        long long v = first_key(best[0]);
        if (v == PAD) {
            for (int z = b + lane; z < k; z += 32) out[z] = PAD;
            break;
        }
        if (lane == 0) out[b] = v;
        if (v == best[0]) {
            #pragma unroll
            for (int t = 0; t < L-1; ++t) best[t] = best[t+1];
        }
    }
    lost = warp_min(min(lost, (unsigned)(best[0] >> 32)));
    if (lane == 0) *lower = lost;
}

template<int B>
__device__ __forceinline__ void pages(const float* X, const float* Q, const Page* task, const int* order,
                                     long long* keys, int* lower, int r, int ld, int d, int k) {
    int lo = task[order[r]].lo, hi = task[order[r]].hi;
    const float* query[B];
    long long best[B][L];
    #pragma unroll
    for (int a = 0; a < B; ++a) {
        query[a] = Q + (long long)task[order[r+a]].query * d;
        #pragma unroll
        for (int b = 0; b < L; ++b) best[a][b] = PAD;
    }
    // Aligned vector loads from feature-major storage. Never admit another
    // page's key or a padding row, even at the two ends of an unaligned list.
    for (long long i = (long long)(lo & -4) + (threadIdx.x & 31) * 4; i < hi; i += 128) {
        float sums[B][4] = {};
        #pragma unroll 4
        for (int b = 0; b < d; ++b) {
            const float4 v = *reinterpret_cast<const float4*>(X + i + (long long)b * ld);
            float val[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int a = 0; a < B; ++a) {
                float coord = query[a][b];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float diff = coord - val[j];
                    sums[a][j] += diff * diff;
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            long long row = i+j;
            if (row < lo || row >= hi) continue;
            #pragma unroll
            for (int a = 0; a < B; ++a) {
                long long v = ((long long)__float_as_uint(sums[a][j]) << 32) | row;
                if (v < best[a][L-1]) {
                    #pragma unroll
                    for (int p = 0; p < L; ++p) {
                        long long before = best[a][p];
                        best[a][p] = min(before, v); v = max(before, v);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int a = 0; a < B; ++a) {
        int t = order[r+a];
        prefix(best[a], keys + (long long)t * k, lower+t, k);
    }
}

extern "C" __global__ void scan_pages(const float* __restrict__ X, const float* __restrict__ Q,
        const Page* __restrict__ task, const int* __restrict__ order, long long* __restrict__ keys,
        int* __restrict__ lower, int n, int ld, int d, int k) {
    // Assign a warp to A simultaneous queries of a page when possible, one
    // otherwise. Equal page starts imply equal ends for nonempty pages.
    int W = blockDim.x / 32, u = threadIdx.x / 32;
    int base = blockIdx.x / A * (A * W), r = blockIdx.x * W + u;
    if (r >= n) return;
    if (base + A * W <= n) {
        int first = base + u * A;
        if (task[order[first]].lo == task[order[first+A-1]].lo) {
            if (blockIdx.x % A == 0) pages<A>(X, Q, task, order, keys, lower, first, ld, d, k);
            return;
        }
        r = first + blockIdx.x % A;
    }
    pages<1>(X, Q, task, order, keys, lower, r, ld, d, k);
}

extern "C" __global__ void certify(const int* ptr, const long long* keys, const int* lower,
                                   long long* ids, float* limits, int m, int d, int k) {
    int lane = threadIdx.x & 31, q = blockIdx.x * (blockDim.x/32) + threadIdx.x / 32;
    if (q >= m) return;
    int lo = ptr[q], hi = ptr[q+1];
    unsigned hidden = (unsigned)(PAD >> 32);
    for (int t = lo + lane; t < hi; t += 32) hidden = min(hidden, (unsigned)lower[t]);
    hidden = warp_min(hidden);
    // The k-th visible distance supplies an upper bound, even if every true
    // winner happens to be in one lane. Include the first excluded visible key.
    long long last = -1;
    float cutoff = FINF;
    for (int b = 0; b <= k; ++b) {
        long long best = PAD;
        for (int t = lo * k + lane; t < hi * k; t += 32) {
            long long z = keys[t];
            if (z > last) best = min(best, z);
        }
        long long v = first_key(best);
        if (v == PAD) {
            for (int j = b + lane; j < k; j += 32) ids[(long long)q * k + j] = -1;
            break;
        }
        if (b == k) hidden = min(hidden, (unsigned)(v >> 32));
        else if (lane == 0) ids[(long long)q * k + b] = (unsigned)v;
        if (b == k-1) cutoff = __uint_as_float((unsigned)(v >> 32));
        last = v;
    }
    if (lane == 0) {
        // gap > g/(1-g)*(cut+other) + b is sufficient for separation;
        // round a conservative threshold outward. Treat overflow as a tie.
        double g = (d + 3.) * 0x1p-23, bias = (d + 3.) * 0x1p-126;
        float limit = g < .5 ? __double2float_ru((cutoff + bias) / (1 - 2*g)) : FINF;
        limits[q] = hidden <= __float_as_uint(limit) ? limit : -1.f;
    }
}

struct Result {
    double d;
    unsigned id;
    __device__ bool before(Result z) const { return d < z.d || (d == z.d && id < z.id); }
};

__device__ __forceinline__ Result smallest(Result v) {
    unsigned a = __double2hiint(v.d), b = __double2loint(v.d);
    unsigned h = warp_min(a), l = warp_min(a == h ? b : FULL);
    return {__hiloint2double(h, l), warp_min(a == h && b == l ? v.id : FULL)};
}

__device__ __forceinline__ double squared(const float* X, const float* q, int ld, int d, unsigned row) {
    double dist = 0;
    #pragma unroll 4
    for (int b = 0; b < d; ++b) {
        double t = (double)q[b] - X[row + (long long)b * ld];
        dist += t*t;
    }
    return dist;
}

// A lane may supply all k winners. Refill only that lane, strictly after
// the last emitted (distance, id). Repeating an exact comparison is safe.
__device__ __forceinline__ void next_keys(const float* X, const float* q, int ld, int d,
                                          Page page, Result after, Result* best) {
    #pragma unroll
    for (int i = 0; i < L; ++i) best[i] = {DINF, FULL};
    for (long long p = (long long)page.lo + (threadIdx.x & 31); p < page.hi; p += 32) {
        Result v = {squared(X, q, ld, d, p), (unsigned)p};
        if (!v.before(best[L-1]) || !after.before(v)) continue;
        #pragma unroll
        for (int i = 0; i < L; ++i) {
            if (v.before(best[i])) { Result t = best[i]; best[i] = v; v = t; }
        }
    }
}

extern "C" __global__ void refine_pages(const float* X, const float* Q, const Page* task, const float* limits,
        const int* lower, long long* keys, double* scores, int n, int ld, int d, int k) {
    int lane = threadIdx.x & 31, t = blockIdx.x * (blockDim.x/32) + threadIdx.x / 32;
    if (t >= n) return;
    Page page = task[t];
    if (limits[page.query] < 0) return;
    const unsigned limit = __float_as_uint(limits[page.query]);
    const float* q = Q + (long long)page.query * d;
    keys += t*k; scores += t*k;
    if ((unsigned)lower[t] > limit) {
        // The omitted rows are known losers. Read only possible winners.
        for (int j = lane; j < k; j += 32) {
            long long v = keys[j];
            scores[j] = (unsigned)(v >> 32) <= limit ? squared(X, q, ld, d, (unsigned)v) : DINF;
        }
        return;
    }
    Result best[L];
    next_keys(X, q, ld, d, page, {-1.,0}, best);
    int used = 0;
    for (int j = 0; j < k; ++j) {
        Result z = smallest(best[0]);
        if (z.id == FULL) {
            for (int u = j + lane; u < k; u += 32) scores[u] = DINF;
            break;
        }
        if (lane == 0) { keys[j] = z.id; scores[j] = z.d; }
        if (z.id == best[0].id) {
            if (++used == L && j + 1 < k) {
                next_keys(X, q, ld, d, page, z, best);
                used = 0;
            } else {
                #pragma unroll
                for (int i = 0; i < L-1; ++i) best[i] = best[i+1];
                best[L-1] = {DINF, FULL};
            }
        }
    }
}

extern "C" __global__ void exact_merge(const int* ptr, const long long* keys, const double* scores,
                                       const float* limits, long long* ids, int m, int k) {
    int lane = threadIdx.x & 31, q = blockIdx.x * (blockDim.x/32) + threadIdx.x / 32;
    if (q >= m || limits[q] < 0) return;
    int lo = ptr[q], hi = ptr[q+1];
    Result after = {-1.,0};
    for (int b = 0; b < k; ++b) {
        Result best = {DINF, FULL};
        for (int t = lo * k + lane; t < hi * k; t += 32) {
            Result v = {scores[t], (unsigned)keys[t]};
            if (v.d < DINF && v.before(best) && after.before(v)) best = v;
        }
        after = smallest(best);
        if (lane == 0) ids[(long long)q * k + b] = after.id == FULL ? -1ll : (long long)after.id;
    }
}
// For dense panels each thread witnesses one distinct row, not necessarily
// a nearest one. The kth smallest of those upper bounds still bounds the
// true kth distance from above. Retain *all* overlapping lower bounds.
extern "C" __global__ void intervals(const float* x2, const float* q2, float* dot,
        const int* address, const int* ends, const short* lists, float* upper,
        int w, int k, float gamma, float tiny) {
    constexpr int N = 256;
    int q = blockIdx.x, lane = threadIdx.x;
    float best = FINF;
    for (int j = 0; j < w; ++j) {
        int t = q*w + j, c = lists[t], lo = ends[c], hi = ends[c+1];
        for (int b = lane; b < hi-lo; b += N) {
            int at = address[t] + b;
            float sum = x2[lo+b] + q2[q];
            float mid = __fmaf_rn(-2.f, dot[at], sum);
            float error = __fmaf_ru(gamma, sum, tiny);
            float low = 0.f;  // nonfinite interval: retain, never use as a witness
            if (isfinite(mid) && isfinite(error)) {
                low = fmaxf(0.f, __fsub_rd(mid, error));
                best = fminf(best, fmaxf(0.f, __fadd_ru(mid, error)));
            }
            dot[at] = low;
        }
    }
    __shared__ float witness[N];
    witness[lane] = best;
    __syncthreads();
    if (lane >= 32) return;
    float local[N/32];
    #pragma unroll
    for (int i = 0; i < N/32; ++i) local[i] = witness[i*32+lane];
    float cutoff = FINF;
    for (int b = 0; b < k; ++b) {
        float v = FINF;
        int pos = 0;
        #pragma unroll
        for (int i = 0; i < N/32; ++i) {
            if (local[i] < v) { v = local[i]; pos = i; }
        }
        cutoff = __uint_as_float(warp_min(__float_as_uint(v)));
        if (cutoff == FINF || b + 1 == k) break;
        unsigned take = warp_min(v == cutoff ? (unsigned)lane : FULL);
        if (lane == take) local[pos] = FINF;
    }
    if (lane == 0) upper[q] = cutoff;
}

extern "C" __global__ void collect(const float* low, const int* address, const int* ends,
        const short* lists, const float* upper, int* count, long long* rows, int w, int capacity) {
    int t = blockIdx.x, q = t/w, c = lists[t], lo = ends[c], hi = ends[c+1];
    for (int b = threadIdx.x; b < hi-lo; b += blockDim.x) {
        if (low[address[t]+b] <= upper[q]) {
            int z = atomicAdd(count+q, 1);
            if (z < capacity) rows[q*capacity+z] = lo+b;
        }
    }
}

extern "C" __global__ void shortlist(const float* X, const float* Q, const int* count,
        const long long* rows, double* scores, int ld, int d, int capacity, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int q = i / capacity;
    scores[i] = i - q*capacity < count[q] && count[q] <= capacity
                ? squared(X, Q + (long long)q*d, ld, d, (unsigned)rows[i]) : DINF;
}

extern "C" __global__ void xnorm(const float* X, float* x2, int ld, int d, int n) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    double s = 0.;
    #pragma unroll 8
    for (int b = 0; b < d; ++b) { double x = X[r + (long long)b*ld]; s += x*x; }
    x2[r] = (float)s;
}
"""


def _strict_fp32_matmul(is_cuda: bool) -> bool:
    """Use a float-error bound only if no backend can lower the product precision."""
    if not is_cuda or torch.is_autocast_enabled():
        return False
    try:
        if (getattr(torch.backends.cuda.matmul, "fp32_precision", "none") not in ("ieee", "none")
                or getattr(torch.backends, "fp32_precision", "ieee") not in ("ieee", "none")):
            return False
        return torch.get_float32_matmul_precision() == "highest"
    except RuntimeError:
        # Some versions reject legacy precision queries after a backend-specific
        # setting. No certified lower-precision screen in that case.
        return False


def transfer_euclidean(rows, shift, scale, device):
    """Move dense queries before the pointwise double transform, not after.

    No row reductions here. Cosine and correlation keep the host reductions
    used by the public query API. Divide by a *device* double, not a rounded
    host reciprocal. Check the double result before converting to float.
    """
    import numpy as np

    assert device.type == "cuda"
    if not len(rows):
        return torch.empty((0, rows.shape[1]), device=device, dtype=torch.float32)
    dtype = np.float32 if rows.dtype == np.float32 else np.float64
    x = np.require(rows, dtype=dtype, requirements=["C", "W", "A"])
    out = torch.as_tensor(x, device=device).double()
    if shift is not None:
        out.sub_(torch.as_tensor(shift, device=device, dtype=torch.float64))
    if scale > 0:
        out.div_(torch.tensor(scale, device=device, dtype=torch.float64))
    lo, hi = torch.aminmax(out)
    bound = torch.finfo(torch.float32).max
    if not bool((lo >= -bound) & (hi <= bound)):
        if not np.isfinite(x).all():
            raise ValueError("Input contains NaN or Inf values; clean or impute before calling fit/transform().")
        raise ValueError("Input contains NaN, Inf or values outside the normalized range.")
    return out.float()


def transfer_reference(X: torch.Tensor, device: torch.device) -> torch.Tensor:
    """A single device copy in column-major order: each lane reads four adjacent rows at a time."""
    n, d = X.shape
    ref = torch.empty((d, (n + 3) // 4 * 4), device=device, dtype=X.dtype).T
    ref[n:].zero_()
    ref = ref[:n]
    step = max(1, (1 << 24) // max(d, 1))
    for a in range(0, n, step):
        ref[a:a + step].copy_(X[a:a + step].to(device))
    return ref


def _exact_lists(X, Q, tab, ends, k):
    """Direct double differences for unsupported layouts or without CUDA bindings."""
    ids = torch.empty((len(Q), k), device=Q.device, dtype=torch.long)
    if not len(Q):
        return ids
    starts = ends[tab.long()].long()
    sizes = ends[tab.long() + 1] - starts
    offsets = sizes.cumsum(1)
    width = int(offsets[:, -1].max())
    # Bound the feature gather and the int64 sorting buffers even for one column.
    capacity = max(1, (1 << 22) // (X.shape[1] + 8))
    block = max(1, capacity // max(1, width))
    for a in range(0, len(Q), block):
        sl = slice(a, a + block)
        q = Q[sl].double()
        best = q.new_full((len(q), k), float("inf"))
        keep = ids.new_full((len(q), k), -1)
        for b in range(0, width, capacity):
            at = torch.arange(b, min(b + capacity, width), device=X.device).expand(len(q), -1).contiguous()
            cols = torch.searchsorted(offsets[sl], at, right=True).clamp_max_(tab.shape[1] - 1)
            idx = at + (starts[sl] + sizes[sl] - offsets[sl]).gather(1, cols)
            idx.masked_fill_(at >= offsets[sl, -1:], -1)
            ds = (X[idx.clamp_min(0)].double() - q[:, None]).square_().sum(2).masked_fill_(idx < 0, float("inf"))
            merged, rows = torch.cat((keep, idx), 1).sort(1)
            dist = torch.cat((best, ds), 1).gather(1, rows)
            where = dist.argsort(dim=1, stable=True)[:, :k]
            best, keep = dist.gather(1, where), merged.gather(1, where)
        ids[sl] = keep
    return ids


def _page_search(X, Q, tab, ends, k, source, prefix, n_pages, page_size, ids):
    """Expand just this tile into disjoint work pages; some lists may be empty."""
    if not n_pages:
        ids.fill_(-1)
        return True
    m, w = tab.shape
    ptr = prefix[::w].contiguous()
    pairs = torch.repeat_interleave(prefix.diff(), output_size=n_pages).long()
    labels = tab.view(-1)[pairs].long()
    page = torch.arange(n_pages, device=X.device, dtype=torch.int32) - prefix[pairs]
    lo = ends[labels] + page * page_size
    hi = lo + (ends[labels + 1] - lo).clamp_max_(page_size)
    work = torch.stack((lo, hi, (pairs // w).int()), dim=1)
    order = lo.argsort(stable=True).int()
    keys = ids.new_empty((n_pages, k))
    lower = ptr.new_empty(n_pages)
    limits = X.new_empty(m)
    scores = X.new_empty(keys.shape, dtype=torch.float64)
    args = (n_pages, X.stride(1), X.shape[1], k)
    # Certification and exact refinement consume no query-to-host decisions.
    # The final two kernels return immediately for certified queries.
    return (_launch_ex(source, b"scan_pages", (X, Q, work, order, keys, lower),
                       args, (n_pages + 3) // 4, 128)
            and _launch_ex(source, b"certify", (ptr, keys, lower, ids, limits),
                           (m, X.shape[1], k), (m + 3) // 4, 128)
            and _launch_ex(source, b"refine_pages", (X, Q, work, limits, lower, keys, scores),
                           args, (n_pages + 3) // 4, 128)
            and _launch_ex(source, b"exact_merge", (ptr, keys, scores, limits, ids),
                           (m, k), (m + 3) // 4, 128))


def _matrix_tile(X, Q, lists, ends, k, source, x2, size, ids):
    """Group queries by probed list, compare each pair, then restore query order."""
    m, w = lists.shape
    d = X.shape[1]
    t = lists.view(-1)
    order = t.argsort(stable=True)
    labels = t[order].long()
    sizes = ends[labels + 1] - ends[labels]
    address = torch.empty_like(sizes)
    address[order] = sizes.cumsum(0, dtype=torch.int32) - sizes
    bounds = torch.searchsorted(labels, torch.arange(len(ends), device=X.device), out_int32=True)
    ranges, starts = torch.stack((bounds, ends)).tolist()
    queries = order // w
    dots = X.new_empty(size)
    at = 0
    for c in range(len(starts) - 1):
        a, b = ranges[c:c + 2]
        lo, hi = starts[c:c + 2]
        if a != b and lo != hi:
            block = (b - a) * (hi - lo)
            torch.mm(Q[queries[a:b]], X[lo:hi].T, out=dots[at:at + block].view(b - a, hi - lo))
            at += block
    # Bound the absolute sum of squared-norm and dot-product terms by
    # 2*(|x|^2 + |q|^2); eps is twice unit roundoff. Include underflow.
    q2 = Q.double().square_().sum(1).float()
    g = (d + 6) * torch.finfo(torch.float32).eps
    limit = X.new_empty(m)
    capacity = k * w  # no more ids than the ordinary k per list
    count = ends.new_zeros(m)
    rows = ids.new_zeros((m, capacity))
    scores = X.new_empty(rows.shape, dtype=torch.float64)
    ptr = torch.arange(m + 1, device=X.device, dtype=torch.int32) * w
    ok = (_launch_ex(source, b"intervals", (x2, q2, dots, address, ends, lists, limit),
                     (w, k, 2 * g / (1 - g), (d + 6) * torch.finfo(torch.float32).tiny), m, 256)
          and _launch_ex(source, b"collect", (dots, address, ends, lists, limit, count, rows),
                         (w, capacity), len(t), 128)
          and _launch_ex(source, b"shortlist", (X, Q, count, rows, scores),
                         (X.stride(1), d, capacity, rows.numel()), (rows.numel() + 127) // 128, 128)
          and _launch_ex(source, b"exact_merge", (ptr, rows, scores, limit, ids), (m, k), (m + 3) // 4, 128))
    if not ok:
        return None
    # Compaction was bounded in memory only. Redo overflows without a cap.
    return (count > capacity).nonzero().flatten()


def _products(X, Q, tab, ends, k, source, ids, x2_cache=None):
    """Choose the product layout where feature-weighted panel work fills a GPU wave."""
    from bisect import bisect_right

    m, w = tab.shape
    d = X.shape[1]
    if (k > 256 or tab.numel() > (1 << 23) or not _strict_fp32_matmul(True)
            or (d + 6) * torch.finfo(torch.float32).eps >= 1):
        return None
    # At most one matrix as large as the input, never above 512 MiB; scale the
    # per-list pair threshold inversely with width above 256 features so wide
    # inputs move to tiled matrix products as soon as feature bandwidth saturates.
    budget = min(X.numel(), 1 << 27)
    base_wave = torch.cuda.get_device_properties(X.device).multi_processor_count * 32 * 128
    wave = max(1, (base_wave * 256) // max(d, 256))
    if min(budget, m * len(X)) < (len(ends) - 1) * wave:
        return None
    sizes = ends.diff().index_select(0, tab.view(-1).int()).view(m, w)
    totals = [0] + sizes.sum(1).cumsum(0).tolist()
    if totals[-1] < (len(ends) - 1) * wave:
        return None
    x2 = x2_cache[0] if (x2_cache is not None and x2_cache[0] is not None and len(x2_cache[0]) == len(X) and x2_cache[0].device == X.device) else None
    if x2 is None:
        x2 = X.new_empty(len(X))
        if not _launch_ex(source, b"xnorm", (X, x2), (X.stride(1), d, len(X)),
                          (len(X) + 255) // 256, 256):
            return None
        if x2_cache is not None:
            x2_cache[0] = x2
    redo = []
    a = 0
    while a < m:
        b = min(bisect_right(totals, totals[a] + budget, lo=a+1) - 1,
                a + (1 << 23) // (w*k))
        if a == b:
            return None
        overflow = _matrix_tile(X, Q[a:b].contiguous(), tab[a:b], ends, k, source, x2,
                                totals[b] - totals[a], ids[a:b])
        if overflow is None:
            return None
        redo.append(overflow + a)
        a = b
    return torch.cat(redo)


def scan_lists(X, Q, tab, ends, k, source=_SCAN, x2_cache=None):
    """Top k in the selected lists, with -1 for missing rows.

    Each page supplies visible candidates and a bound on everything omitted.
    A kth visible candidate bounds the true kth distance from above after
    rounding. Only pages whose omission bound overlaps that upper bound need
    another scan. Exact ties use increasing reference id.
    """
    from bisect import bisect_right

    m, w = tab.shape
    assert w and k and X.shape[1] > 0 and X.shape[1] == Q.shape[1]
    stride, col_stride = X.stride()
    pitch = (len(X) + 3) // 4 * 4
    if (not Q.is_cuda or not torch.version.cuda or X.dtype != torch.float32 or Q.dtype != X.dtype
            or max(pitch, stride, col_stride, X.shape[1]) >= (1 << 31)):
        return _exact_lists(X, Q, tab, ends, k)
    assert ends.dtype == torch.int32 and tab.dtype == torch.int16
    assert ends.is_contiguous() and tab.is_contiguous() and ends.device == tab.device == X.device == Q.device
    # Never vector-load past the last backed element or from an unaligned pointer.
    end = X.storage_offset() + (X.shape[1] - 1) * col_stride + pitch
    if (stride != 1 or col_stride % 4 or col_stride < pitch or X.data_ptr() % 16
            or end * X.element_size() > X.untyped_storage().nbytes()):
        X = transfer_reference(X, X.device)
    ids = torch.empty((m, k), device=Q.device, dtype=torch.long)
    try:
        todo = _products(X, Q, tab, ends, k, source, ids, x2_cache=x2_cache)
    except torch.cuda.OutOfMemoryError:
        # Matrix scratch is optional. The page layout streams the same rows.
        todo = None
    if todo is not None:
        if not len(todo):
            return ids
        all_ids, Q, tab, m = ids, Q[todo], tab[todo], len(todo)
        ids = ids.new_empty((m, k))
    # A page holds up to a warp's 32 passes over four rows per lane. Split
    # oversized lists before dispatch; a single warp never owns a giant list.
    page_size = max(128, (((32 * 32 * 4) * 256) // max(X.shape[1], 256)) // 128 * 128)
    parts = torch.div(ends.diff().long() + page_size - 1, page_size, rounding_mode="floor").int()
    # Bound both the planning pass and the (packed key, double score) workspace.
    step = max(1, (1 << 23) // w)
    capacity = (1 << 23) // max(4, k)
    for a in range(0, m, step):
        plan = tab[a:a + step]
        counts = parts.index_select(0, plan.view(-1).int())
        prefix = torch.cat((counts.new_zeros(1, dtype=torch.long), counts.cumsum(0)))
        totals = prefix[::w].tolist()
        b = 0
        while b < len(plan):
            c = bisect_right(totals, totals[b] + capacity, lo=b+1) - 1
            if b == c:  # one exceptionally large k cannot fit even alone
                ids[a+b:a+b+1] = _exact_lists(X, Q[a+b:a+b+1], plan[b:b+1], ends, k)
                b += 1
                continue
            offset = (prefix[b*w:c*w+1] - totals[b]).int()
            sl = slice(a + b, a + c)
            if not _page_search(X, Q[sl].contiguous(), plan[b:c], ends, k, source, offset,
                                totals[c] - totals[b], page_size, ids[sl]):
                ids[sl] = _exact_lists(X, Q[sl], plan[b:c], ends, k)
            b = c
    if todo is not None:
        all_ids[todo] = ids
        return all_ids
    return ids


def exhaustive_ids(X, q, lengths, k):
    """Top k across *every* reference using the double-precision directional score.

    For far queries subtracting the same large |q|² from every distance preserves rank
    but avoids cancellation. A float product screens each block; only rows proved to be
    worse than k others can be discarded without evaluating the score in double.
    """
    from .primitives import far_rank_scores

    n, d = X.shape
    assert d > 0
    fi = torch.finfo(torch.float32)
    g = (d + 6) * fi.eps
    screen = g < 1 and _strict_fp32_matmul(q.is_cuda)
    if screen:
        queries = torch.cat((-2 * q / lengths[:, None], lengths.reciprocal()[:, None]), 1).float()
    ids = torch.zeros((len(q), k), device=q.device, dtype=torch.long)
    top = q.new_full((len(q), k), float("inf"))
    # Bound both a block of dense products and the gather of shortlisted coordinates.
    block = max(k, (1 << 23) // d)
    for a in range(0, n, block):
        x = X[a:a + block].double()
        x2 = x.square().sum(1)
        width = min(len(x), 2 * k)
        step = max(1, min((1 << 25) // len(x), (1 << 23) // (width * d)))
        if screen:
            ref = torch.cat((x, x2[:, None]), 1).float()
            r2 = x2.max()
            # Sum of absolute terms <= 2 |x| + |x|² / |q| by Cauchy-Schwarz.
            # Include rounded inputs, multiply-adds, final rounding and underflow.
            total = 2 * r2.sqrt() + r2 / lengths
            error = g / (1 - g) * total + (d + 6) * fi.tiny * (1 + r2.sqrt()).square()
            # A rounded norm or an intermediate sum might overflow before scaling.
            error.masked_fill_((r2 > fi.max) | (total + error > fi.max), float("inf"))
        for b in range(0, len(q), step):
            sl = slice(b, b + step)
            u, scale = q[sl], lengths[sl]
            if screen and width < len(x):
                values, j = (queries[sl] @ ref.T).topk(width, 1, largest=False)
                scores = (x2[j] - 2 * (u[:, None] * x[j]).sum(2)) / scale[:, None]
                # The last shortlisted value bounds every unselected score from below,
                # up to error. The k-th plus error bounds the true k-th from above.
                gap = values[:, -1].double() - values[:, k - 1].double()
                todo = (~(gap > 2 * error[sl])).nonzero().flatten()
                if len(todo):
                    vals, where = far_rank_scores(u[todo], x, x2, scale[todo]).topk(width, 1, largest=False)
                    j[todo], scores[todo] = where, vals
            else:
                scores, j = far_rank_scores(u, x, x2, scale).topk(width, 1, largest=False)
            vals, where = torch.cat((top[sl], scores), 1).topk(k, 1, largest=False)
            ids[sl] = torch.cat((ids[sl], j + a), 1).gather(1, where)
            top[sl] = vals
    return ids
