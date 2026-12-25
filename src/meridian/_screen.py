"""Range-screened, exact within-list nearest neighbours for the CUDA fit.

Approximate bytes serve only as lower and upper bounds. Every possible winner
is scored by direct squared differences in double; the only approximation in
the search remains which lists to visit. A full candidate queue is retried in
smaller pieces, never truncated. All probes are still made before the original
mean-distance test.
"""
from __future__ import annotations

import math

import torch

from ._affine import AffineRows
from ._stream import Rows
from ._graph_cuda import MAX_SHELL, _FIRST_LISTS, _squared_distances, ListSearch, _fit_centers, probe_knn
from ._opt_cuda import _launch_ex


_BYTES = r"""
constexpr unsigned FULL = 0xffffffffu;
constexpr int COLUMNS = 32;
constexpr int SUBJECTS = 16;

// Signed bytes for one reference relative to its own center, or for one
// query relative to the center of a list it visits. Each group of four
// lanes stores 32 columns in the layout of one tensor-core fragment.
__device__ __forceinline__ float4 vector(const float* x, long long i) {
    return *reinterpret_cast<const float4*>(x + i);
}

__device__ __forceinline__ long long address(int row, int t, int lane, int chunks) {
    return ((long long)(row & -8) * chunks + 8*t + (row & 7)) * 4 + lane;
}

extern "C" __global__ void encode(
        const float* x, const float* center, const int* row, const int* label,
        const float* radius, int2* code, float4* bound, int n, int first, int chunks) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 4, lane = threadIdx.x % 4;
    int a = min(i, n-1), r = row ? row[a] : a;
    int list = label[a];
    const long long base = (long long)r * (chunks*32), off = (long long)list * (chunks*32);
    float top = 0.f;
    for (int t=0; t<chunks*2; ++t) {
        int j = (4*t + lane)*4;
        float4 u = vector(x, base+j), v = vector(center, off+j);
        top = fmaxf(top, fmaxf(fmaxf(fabsf(u.x-v.x), fabsf(u.y-v.y)),
                                fmaxf(fabsf(u.z-v.z), fabsf(u.w-v.w))));
    }
    for (int b=2; b; b/=2) top = fmaxf(top, __shfl_xor_sync(FULL, top, b, 4));
    float p = top > 0.f ? 127.f/top : 1.f;
    if (!isfinite(p) || !(p > 0.f)) p = 1.f;
    int norm = 0;
    float loss = 0.f;
    for (int t=0; t<chunks; ++t) {
        int2 z;
        #pragma unroll
        for (int h=0; h<2; ++h) {
            int j = t*32 + h*16 + lane*4;
            float4 u = vector(x, base+j), v = vector(center, off+j);
            float val[4] = {u.x-v.x, u.y-v.y, u.z-v.z, u.w-v.w};
            unsigned bits = 0;
            #pragma unroll
            for (int k=0; k<4; ++k) {
                int q = max(-127, min(127, __float2int_rn(val[k]*p)));
                float error = __fmaf_rn(val[k], p, -(float)q);
                loss = __fmaf_ru(error, error, loss);
                norm += q*q;
                bits |= ((unsigned)q & 255u) << (8*k);
            }
            if (h) z.y = bits; else z.x = bits;
        }
        if (i < n) code[address(first+i, t, lane, chunks)] = z;
    }
    for (int b=2; b; b/=2) {
        norm += __shfl_xor_sync(FULL, norm, b, 4);
        loss = __fadd_ru(loss, __shfl_xor_sync(FULL, loss, b, 4));
    }
    if (i >= n || lane) return;
    // Inverse error of a rounded subtraction and a rounded fma is at
    // most eps * |rounded| + tiny. Norms are enclosed outwards too.
    const float eps = __int_as_float(0x34000000), tiny = __int_as_float(0x00800000);
    float rnd = __fmul_ru(p, __fadd_ru(__fmul_ru(top, eps), tiny));
    float delta = __fadd_ru(__fmul_ru(__fsqrt_ru(loss), 1.f + eps),
                           __fmul_ru(__fsqrt_ru((float)(chunks*32)), __fadd_ru(rnd, tiny)));
    float h = radius ? __fmaf_ru(p, radius[r], delta) : delta;
    float lo = __fmul_rd(0.5f, __fdiv_rd(__fmaf_rd(-h, h, __int2float_rd(norm)), p));
    float hi = __fmul_ru(0.5f, __fdiv_ru(__int2float_ru(norm), p));
    bound[first+i] = make_float4(p, delta, radius ? h : hi, lo);
}

// Integer products, with dimension and signed accumulator ranges checked
// by the caller. Each lane owns two rows by two columns of the result.
__device__ __forceinline__ void product(int* v, int2 a, int2 b, int2 x) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(v[0]), "+r"(v[1]), "+r"(v[2]), "+r"(v[3])
        : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(x.x), "r"(x.y));
}

"""

_SRC = _BYTES + r"""
// Four lanes per query; each stripe below contains distinct candidate
// rows. Its smallest upper bound witnesses one real neighbour. The kth
// smallest finite bound therefore covers at least k different neighbours.
extern "C" __global__ void witness(const int2* z, const float4* meta, const int* rows,
        const int4* tasks, float* upper, int first, int chunks) {
    int w = threadIdx.x/32, lane = threadIdx.x%32, group = lane/4, sub = lane%4;
    int4 task = tasks[blockIdx.x];
    int q[2];
    float4 x[2];
    float best[2][8];
    #pragma unroll
    for (int m=0; m<2; ++m) {
        int i = task.x + group + 8*m;
        q[m] = i < task.y ? first + rows[i] : -1;
        x[m] = meta[max(0, q[m])];
        x[m].y = __fdiv_ru(x[m].y, x[m].x);
        x[m].w = __fdiv_ru(1.f, x[m].x);
        #pragma unroll
        for (int b=0; b<8; ++b) best[m][b] = __int_as_float(0x7f800000);
    }
    for (int j=(task.z & -8) + w*COLUMNS; j<task.w; j+=blockDim.x) {
        int d[4][4] = {};
        for (int t=0; t<chunks; ++t) {
            int2 a = z[address(max(q[0],0), t, sub, chunks)];
            int2 b = z[address(max(q[1],0), t, sub, chunks)];
            #pragma unroll
            for (int c=0; c<4; ++c) {
                int r = min(j+c*8+group, task.w-1);
                product(d[c], a, b, z[address(r, t, sub, chunks)]);
            }
        }
        #pragma unroll
        for (int c=0; c<4; ++c) {
            #pragma unroll
            for (int u=0; u<2; ++u) {
                int r = j + c*8 + sub*2 + u;
                float4 y = meta[min(r, task.w-1)];
                y.w = __fdiv_ru(1.f, y.x);
                y.y = __fmul_ru(y.y, y.w);
                #pragma unroll
                for (int m=0; m<2; ++m) {
                    float h = __fmaf_ru(x[m].x, y.z,
                              __fmaf_ru(x[m].z, y.x, -__int2float_rd(d[c][2*m+u])));
                    float v = __fmul_ru(__fmul_ru(2.f*h, y.w), x[m].w);
                    float ub = __fadd_ru(__fsqrt_ru(v), __fadd_ru(y.y, x[m].y));
                    if (r < task.w && r >= task.z && r != q[m])
                        best[m][2*c+u] = fminf(best[m][2*c+u], ub);
                }
            }
        }
    }
    #pragma unroll
    for (int m=0; m<2; ++m) if (q[m]>=0) {
        long long a = (long long)(q[m]-first)*blockDim.x + w*COLUMNS + sub*8;
        #pragma unroll
        for (int b=0; b<8; ++b) upper[a+b] = best[m][b];
    }
}

// A possible winner satisfies
//   |z_x / p_x - z_y / p_y| <= (p_x*r + delta_x)/p_x + delta_y/p_y.
// Expanding both squares gives a lower bound on the integer dot product.
// Every operation on the bound rounds down; equality always survives.
constexpr int M = ROW_TILES;
constexpr int N = COL_TILES;
// Each warp holds its own query fragment in registers. Share the
// current reference panel while all warps prefetch the next one.
constexpr int KEEP=CACHE_BLOCKS;
constexpr int STEP=N*32*KEEP;
__device__ __forceinline__ void issue(int2* ptr,const int2* z,int start,int chunks){
    #pragma unroll
    for(int t=threadIdx.x;t<STEP/2;t+=THREADS){
        int b=t/(KEEP*16), p=t%(KEEP*16);
        const int2* src=z+(long long)(start+8*b)*chunks*4+2*p;
        unsigned addr=(unsigned)__cvta_generic_to_shared(ptr+2*t);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(src):"memory");
    }
}
extern "C" __global__ void screen(
        const int2* z, const float4* meta, const int2* query, const float4* bound,
        const int* rows, const int4* tasks, int* counts, int2* hits,
        unsigned long long* next, int capacity, int first, int chunks) {
    int warp = threadIdx.x/32, lane = threadIdx.x%32, group = lane/4, sub = lane%4;
    int4 task = tasks[blockIdx.x];
    int i0 = task.x + warp*SUBJECTS*M;
    if (task.x >= task.y || task.z >= task.w) return;
    __shared__ __align__(16) int2 table[2*STEP];
    int base=task.z & -8, side=0;
    issue(table,z,base,chunks);
    asm volatile("cp.async.commit_group;":::"memory");
    int q[2*M], src[2*M];
    float4 x[2*M];
    #pragma unroll
    for (int m=0; m<2*M; ++m) {
        int i = i0 + group + 8*m;
        src[m] = min(i, task.y - 1);
        q[m] = i < task.y ? rows[i] : -1;
        x[m] = bound[src[m]];
    }
    // Cache a prefix of query fragments in registers. Wider vectors
    // stream the remaining columns in precisely the same accumulation.
    int2 cache[2*M][KEEP];
    #pragma unroll
    for (int m=0; m<2*M; ++m) {
        #pragma unroll
        for (int t=0; t<KEEP; ++t) cache[m][t] = query[address(src[m], t, sub, chunks)];
    }
    for (int j=base; j<task.w; j+=8*N) {
        if(j+8*N<task.w)issue(table+(STEP-side),z,j+8*N,chunks);
        asm volatile("cp.async.commit_group;":::"memory");
        asm volatile("cp.async.wait_group 1;":::"memory");
        __syncthreads();
        if (i0 < task.y) {
            int d[M][N][4] = {};
            #pragma unroll
            for (int t=0; t<KEEP; ++t) {
                #pragma unroll
                for (int n=0; n<N; ++n) {
                    int2 b=table[side+32*(n*KEEP+t)+lane];
                    #pragma unroll
                    for (int m=0; m<M; ++m) product(d[m][n], cache[2*m][t], cache[2*m+1][t], b);
                }
            }
            #pragma unroll 1
            for (int t=KEEP; t<chunks; ++t) {
                int2 a[2*M];
                #pragma unroll
                for (int m=0; m<2*M; ++m) a[m] = query[address(src[m], t, sub, chunks)];
                #pragma unroll
                for (int n=0; n<N; ++n) {
                    int r = min(j+8*n+group, task.w-1);
                    int2 b = z[address(r, t, sub, chunks)];
                    #pragma unroll
                    for (int m=0; m<M; ++m) product(d[m][n], a[2*m], a[2*m+1], b);
                }
            }
            unsigned mask[2*M] = {};
            #pragma unroll
            for (int n=0; n<N; ++n) {
                #pragma unroll
                for (int b=0; b<2; ++b) {
                    int r = j + n*8 + sub*2 + b;
                    float4 y = meta[r];
                    #pragma unroll
                    for (int m=0; m<2*M; ++m) {
                        int dot = d[m/2][n][(m%2)*2+b];
                        float lo = __fmaf_rd(-x[m].z, y.y,
                                   __fmaf_rd(x[m].x, y.w, __fmul_rd(x[m].w, y.x)));
                        if (!(lo > __int2float_ru(dot)) && r >= task.z && r < task.w &&
                                q[m] >= 0 && r != q[m]+first) mask[m] |= 1u << (n*2+b);
                    }
                }
            }
            #pragma unroll
            for (int m=0; m<2*M; ++m) if(mask[m]) {
                unsigned v=mask[m]; int i=q[m];
                atomicAdd(counts+i,__popc(v));
                while (v) {
                    int b=__ffs(v)-1;v&=v-1;
                    int r=j+4*(b&-2)+sub*2+(b&1);
                    unsigned long long slot=atomicAdd(next,1ull);
                    if(slot<capacity)hits[slot]=make_int2(i,r);
                }
            }
        }
        __syncthreads();
        side=STEP-side;
    }
}

// One extra float ulp covers any change of ordering inside the much
// narrower double accumulation interval (at most 2^17 coordinates).
__device__ __forceinline__ float outward(double d) {
    float r = __double2float_ru(sqrt(d));
    return isfinite(r) ? __uint_as_float(__float_as_uint(r)+1) : r;
}

constexpr int L = ORDER_SIZE;
struct Hit {
    double d;
    int id;
    __device__ bool before(const Hit& b) const {
        return d < b.d || (d == b.d && id < b.id);
    }
    __device__ Hit choose(const Hit& b, bool smaller) const {
        return before(b) == smaller ? *this : b;
    }
};

// One sorted block of L*32 candidates lives in the registers of one warp.
__device__ __forceinline__ void swap_stage(Hit* x, int stride, int width, int lane, bool up) {
    Hit y[L];
    #pragma unroll
    for (int p=0; p<L; ++p) {
        int j = p*32+lane;
        Hit other;
        if (stride < 32) {
            other.d = __shfl_xor_sync(FULL, x[p].d, stride);
            other.id = __shfl_xor_sync(FULL, x[p].id, stride);
        } else other = x[p ^ (stride/32)];
        y[p] = x[p].choose(other, up ^ bool(j&stride) ^ bool(j&width));
    }
    #pragma unroll
    for (int p=0; p<L; ++p) x[p] = y[p];
}

extern "C" __global__ void merge(
        const double* score, const int* id, const int* ends, double* distances,
        int* ids, float* radius, int rows, int k) {
    int row = blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
    if (row >= rows) return;
    int last = ends[row], first = row ? ends[row-1] : 0;
    if (last == first) return;
    int lane = threadIdx.x%32;
    long long base = (long long)row*k;
    const Hit empty = {__hiloint2double(0x7ff00000, 0), -1};
    Hit best[L];
    #pragma unroll
    for (int p=0; p<L; ++p) {
        int s = lane+p*32;
        best[p] = s < k ? Hit{distances[base+s], ids[base+s]} : empty;
    }
    for (int lo=first; lo<last; lo+=32*L) {
        Hit v[L];
        #pragma unroll
        for (int p=0; p<L; ++p) {
            int s = lo + lane + p*32;
            v[p] = s < last ? Hit{score[s], id[s]} : empty;
        }
        // Descending batch against ascending prefix: the smaller half of
        // their bitonic concatenation still contains every possible winner.
        #pragma unroll
        for (int t=2; t<=L*32; t*=2) {
            #pragma unroll
            for (int j=t/2; j>0; j/=2) swap_stage(v, j, t, lane, false);
        }
        #pragma unroll
        for (int p=0; p<L; ++p) best[p] = best[p].choose(v[p], true);
        #pragma unroll
        for (int j=L*16; j>0; j/=2) swap_stage(best, j, L*32, lane, true);
    }
    #pragma unroll
    for (int p=0; p<L; ++p) {
        int s = lane + p*32;
        if (s < k) { distances[base+s] = best[p].d; ids[base+s] = best[p].id; }
        if (s == k-1) radius[row] = outward(best[p].d);
    }
}

__device__ __forceinline__ float value(const void* x, const double* shift,
        const double* factor, long long off, int col) {
    if (!shift) return ((const float*)x)[off+col];
    unsigned short a = ((const unsigned short*)x)[off+col];
    float b;
    asm volatile("cvt.f32.f16 %0,%1;" : "=f"(b) : "h"(a));
    return (float)(((double)b - shift[col]) * factor[0]);
}

// With hits: group exact scores by query. Without: evaluate a saved set
// of ids again to resume a doubling or materialize the final distances.
extern "C" __global__ void distance(
        const float* query, const void* x, const double* shift, const double* factor,
        const int2* hits, const int* ends, int* step, double* score, int* ids,
        float* radius, float* out, int count, int k, int d, int pitch, int first, int rows) {
    int r = blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
    if (r >= count) return;
    int lane = threadIdx.x%32, row, id;
    if (hits) { int2 p = hits[r]; row = p.x; id = p.y; }
    else { row = r/k; id = ids[r]; }
    long long a = (long long)row * pitch, b = (long long)max(id, 0) * d;
    // Members of this same query tile have already been reconstructed
    // exactly once in the padded float buffer. One warp reads one pair.
    int nearby = id-first;
    bool ready = (unsigned)nearby < (unsigned)rows;
    long long local = (long long)nearby*pitch;
    double s = 0.;
    #pragma unroll 4
    for (int j=lane; j<d; j+=32) {
        double t = (double)query[a+j] - (ready ? query[local+j] : value(x, shift, factor, b, j));
        s += t*t;
    }
    for (int j=16; j; j/=2) s += __shfl_xor_sync(FULL, s, j);
    if (lane) return;
    if (hits) {
        int j = atomicAdd(step+row, 1) + (row ? ends[row-1] : 0);
        score[j] = s;
        ids[j] = id;
    } else if (out) out[r] = (float)sqrt(s);
    else {
        if (id < 0) s = __hiloint2double(0x7ff00000, 0);
        score[r] = s;
        if (r%k == k-1) radius[row] = outward(s);
    }
}
"""


# Infrastructure only. Work queues are subdivided, not sampled. At most one
# query tile and one batch of compressed query/list combinations are live.
_ROWS = 1 << 16
_HITS = 1 << 25
_TABLE = 1 << 29
_QUERY_BYTES = 1 << 28
_WARPS = 4
_ROW_TILES = 2
_COL_TILES = 8
# Two shared buffers of 8 rows per column tile, 32 bytes per fragment.
_CACHE_BLOCKS = (48 << 10) // (2 * _COL_TILES * 8 * 32)


def supported(n: int, d: int, device: torch.device) -> bool:
    """Hardware instruction and indexing limits, including signed dot products."""
    padded = (d + 63) // 64 * 64
    return (torch.cuda.get_device_capability(device)[0] >= 8
            and 0 < d and padded * 128**2 < 1 << 31 and n <= (1 << 31) - 256)


def screen_fast(n: int, d: int, device: torch.device, *, streamed: bool = False) -> bool:
    """Use the int8-MMA candidate screen when its 128-row coded tile fits the 128 KiB SMEM/L1 budget.

    Above padded > 1024 bytes per row (128 * padded > 128 KiB), exact scalar dot-product
    verification spills L1 and loses to cuBLAS Tensor-Core GEMM (`probe_knn`) for in-core inputs.
    Streamed out-of-core inputs (`Rows`) always use the screen path whenever `supported()` holds.
    """
    if not supported(n, d, device):
        return False
    if streamed:
        return True
    padded = (d + 63) // 64 * 64
    return 128 * padded <= 1 << 17


_RANK = r"""
// A minimum from each column of the tile witnesses a different center.
// So any actual winner lies at or below the kth column minimum. Rank the
// survivors by (squared distance, center id), including ties at zero.
using Key = unsigned long long;
constexpr int LANES=128, SPACE=2*LANES;
__device__ __forceinline__ Key rank_key(float x, int i) {
    unsigned y=x==0.f ? 0u : __float_as_uint(x);
    return ((Key)(y^(int(y)<0 ? ~0u : 0x80000000u))<<32) | i;
}
extern "C" __global__ void order(const float* scores, short* tab, int n, int k) {
    const int t=threadIdx.x;
    const float* src=scores+(long long)blockIdx.x*n;
    short* dst=tab+(long long)blockIdx.x*k;
    Key first=~Key(0);
    for(int j=t;j<n;j+=LANES)first=min(first,rank_key(src[j],j));
    __shared__ Key compact[SPACE], cutoff;
    __shared__ int used;
    compact[t]=first;
    if(!t)used=0;
    __syncthreads();
    if(t<32) {
        constexpr int T=LANES/32;
        Key list[T];
        #pragma unroll
        for(int q=0;q<T;q++)list[q]=compact[q*32+t];
        #pragma unroll
        for(int d=2;d<=LANES;d*=2) {
            #pragma unroll
            for(int s=d/2;s;s>>=1) {
                Key tmp[T];
                #pragma unroll
                for(int q=0;q<T;q++) {
                    int pos=q*32+t;
                    Key b=s<32?__shfl_xor_sync(0xffffffffu,list[q],s):list[q^(s/32)];
                    tmp[q]=(bool(pos&d)^bool(pos&s)) ? max(list[q],b) : min(list[q],b);
                }
                #pragma unroll
                for(int q=0;q<T;q++)list[q]=tmp[q];
            }
        }
        #pragma unroll
        for(int q=0;q<T;q++)if(t+q*32==k-1)cutoff=list[q];
    }
    __syncthreads();
    for(int j=t;j<n;j+=LANES) {
        Key h=rank_key(src[j],j);
        if(h<=cutoff){int q=atomicAdd(&used,1);if(q<SPACE)compact[q]=h;}
    }
    __syncthreads();
    if(used>SPACE) {
        // Counts alone cannot certify a winner after a spill. Signal a
        // complete replay of this row, never commit a partial result.
        if(!t)dst[0]=-1;
        return;
    }
    for(int j=t;j<used;j+=LANES) {
        Key h=compact[j];int pos=0;
        #pragma unroll 8
        for(int u=0;u<used;u++)pos+=compact[u]<h;
        if(pos<k)dst[pos]=(short)h;
    }
}
"""


def _ranked(d2, start, stop):
    """Same lexicographic ordering at every doubling, including boundary ties."""
    # The register sort witnesses one center from each lane; use a
    # stable sort for larger panels or a row whose survivors did not fit.
    if stop > 128:
        return d2.argsort(dim=1, stable=True)[:, start:stop].short()
    result = torch.empty((len(d2), stop), dtype=torch.int16, device=d2.device)
    if not _launch_ex(_RANK, b"order", (d2.contiguous(), result), (d2.shape[1], stop), len(d2), 128):
        raise RuntimeError("CUDA kernel launch failed")
    redo = (result[:, 0] < 0).nonzero().flatten()
    if len(redo):
        result[redo] = d2[redo].argsort(dim=1, stable=True)[:, :stop].short()
    return result[:, start:]


def _tile(X, a, b):
    rows = X[a:b]
    pad = (-X.shape[1]) % 64
    return torch.nn.functional.pad(rows, (0, pad)) if pad else rows


def _tasks(tab, ends, tile):
    """For each visited list: ranges of queries and the list's reference range."""
    w = tab.shape[1]
    labels, perm = tab.flatten().sort(stable=True)
    rows = torch.div(perm, w, rounding_mode="floor").int()
    del perm
    size = torch.bincount(labels.long(), minlength=len(ends)-1)
    count = (size + tile - 1) // tile
    start = size.cumsum(0) - size
    lists = torch.repeat_interleave(count)
    offset = torch.arange(len(lists), device=tab.device) - (count.cumsum(0)-count)[lists]
    work = torch.stack((start[lists] + offset*tile, (start+size)[lists], ends[lists], ends[lists+1]), 1)
    return rows, labels.int(), work.int()


class _Order:
    """List plans in bounded host panels, built with a fixed summation order."""

    def __init__(self, X, centers):
        self.X, self.centers = X, centers
        self.width = min(len(centers), max(1, _TABLE // len(X)))
        self.pool = X.pool if isinstance(X, Rows) else None
        if self.pool is not None:
            # A single pass can produce the first two probe prefixes even
            # when those int16 table columns do not fit the device.
            self.width = min(len(centers), max(self.width, 2*_FIRST_LISTS - 1))
        self.start, self.stop = 0, min(self.width, 2*_FIRST_LISTS - 1)
        tab = self._make(self.start, self.stop)
        labels = tab[:, 0].to(device=X.device, dtype=torch.int64)
        self.order = labels.argsort(stable=True)
        self.labels = labels[self.order]
        self.panel = self._sort(tab)
        del tab, labels
        if isinstance(X, (AffineRows, Rows)):
            X.reorder(self.order)
        else:
            X.copy_(X[self.order])
        self.undo = None

    def _sort(self, tab):
        if tab.is_cuda:
            return tab[self.order].cpu()
        self.pool.join()
        return tab.index_select(0, self.order.cpu())

    def _make(self, start, stop, undo=None):
        # Distance evaluation always visits the same rows in the same block
        # shapes, even after sorting. No boundary can be counted twice.
        X, C = self.X, self.centers
        tab = torch.empty((len(X), stop-start), device=X.device if self.pool is None else "cpu", dtype=torch.int16)
        if undo is None:
            for a, d2 in _squared_distances(X, C):
                tab[a:a+len(d2)] = _ranked(d2, start, stop)
        else:
            step = max(1, (1 << 25) // len(C))
            for a in range(0, len(X), step):
                _, d2 = next(_squared_distances(X[undo[a:a+step]], C))
                tab[a:a+len(d2)] = _ranked(d2, start, stop)
        return tab

    def next(self, start, goal):
        if not self.start <= start < self.stop:
            if self.undo is None:
                self.undo = self.order.argsort()
            self.start, self.stop = start, min(start+self.width, goal)
            self.panel = self._sort(self._make(self.start, self.stop, self.undo))
        return self.panel[:, start-self.start:min(goal, self.stop)-self.start]


class _Join:
    """One workspace for all list doublings. Only neighbour ids persist."""

    def __init__(self, plan, k):
        self.X, self.k = plan.X, k
        n, d = self.X.shape
        dev = self.X.device
        # A pair of matrix fragments per 64-byte feature panel.
        self.chunks = 2*((d+63)//64)
        self.pitch = self.chunks*32
        self.rows = min(_ROWS, max(1, _QUERY_BYTES // (4*self.pitch)))
        self.search = ListSearch(self.X, plan.labels, plan.centers, len(plan.centers))
        self.centers = torch.nn.functional.pad(plan.centers, (0, self.pitch-d))
        self.data = ((self.X.raw, self.X.shift, self.X.factor) if isinstance(self.X, AffineRows)
                     else (self.X, None, None))
        width = max(1, (1 << (k-1).bit_length()) // 32)
        self.source = (_SRC.replace("ORDER_SIZE", str(width)).replace("ROW_TILES", str(_ROW_TILES))
                       .replace("COL_TILES", str(_COL_TILES)).replace("THREADS", str(_WARPS*32))
                       .replace("CACHE_BLOCKS", str(min(self.chunks, _CACHE_BLOCKS))))
        # A prefetched tile includes the padding past the last row.
        # Initialize it; only rows in the task's range may be emitted.
        self.code, self.meta = self.allocate(n + 8*_COL_TILES)
        self.code[n & -8:].zero_()
        self.meta[n:].zero_()
        for a in range(0, n, self.rows):
            b = min(a+self.rows, n)
            self.encode(_tile(self.X, a, b), None, plan.labels[a:b].int(), None, self.code, self.meta, a)
        capacity = min(_HITS, n*k)
        self.hits = torch.empty((capacity, 2), dtype=torch.int32, device=dev)
        self.pool = plan.pool
        if self.pool is None:
            self.ids = torch.full((n, k), -1, dtype=torch.int32, device=dev)
        else:
            self.ids = self.pool.host((n, k), torch.int32)

    def run(self, name, tensors, scalars, blocks, threads=128):
        if not _launch_ex(self.source, name, tensors, scalars, blocks, threads):
            raise RuntimeError("CUDA kernel launch failed")

    def allocate(self, n):
        code = torch.empty((n+(-n)%8, self.pitch), dtype=torch.int8, device=self.X.device)
        return code, torch.empty((n, 4), dtype=torch.float32, device=self.X.device)

    def encode(self, q, rows, labels, radius, code, meta, first):
        n = len(labels)
        self.run(b"encode", (q, self.centers, rows, labels, radius, code, meta),
                 (n, first, self.chunks), (4*n+127)//128)

    def distance(self, q, ids, first, *, scores=None, radius=None, out=None, hits=None, ends=None, step=None):
        self.run(b"distance", (q, *self.data, hits, ends, step, scores, ids, radius, out),
                 (ids.numel(), self.k, self.X.shape[1], self.pitch, first, len(q)), (ids.numel()+3)//4)

    def witness(self, tab, first):
        rows, _, work = _tasks(tab[:, :1], self.search.ends, 16)
        slots = 256                          # one stripe per lane of a block; k never exceeds its width
        upper = torch.empty((len(tab), slots), dtype=torch.float32, device=tab.device)
        self.run(b"witness", (self.code, self.meta, rows, work, upper), (first, self.chunks), len(work), slots)
        kth = upper.kthvalue(self.k, 1).values
        return torch.nextafter(kth, torch.full_like(kth, float("inf")))

    def merge(self, a, q, tab, ids, ds, radius, lower=0, upper=None):
        n = len(ids)
        upper = len(self.X) if upper is None else upper
        rows, labels, work = _tasks(tab, self.search.ends, _WARPS*16*_ROW_TILES)
        if lower or upper != len(self.X):
            work[:, 2].clamp_min_(lower)
            work[:, 3].clamp_max_(upper)
        code, meta = self.allocate(len(rows))
        self.encode(q, rows, labels, radius, code, meta, 0)
        count = torch.zeros(n, device=q.device, dtype=torch.int32)
        position = torch.zeros(1, device=q.device, dtype=torch.int64)
        self.run(b"screen", (self.code, self.meta, code, meta, rows, work, count, self.hits, position),
                 (len(self.hits), a, self.chunks), len(work), _WARPS*32)
        del rows, labels, work, code, meta
        length = int(position)
        if not length:
            return
        if length > len(self.hits):
            # No state was updated. Bisect rows; at a single row, bisect
            # the candidate range instead. No candidate is discarded.
            if n > 1:
                mid = n // 2
                self.merge(a, q[:mid], tab[:mid], ids[:mid], ds[:mid], radius[:mid])
                self.merge(a+mid, q[mid:], tab[mid:], ids[mid:], ds[mid:], radius[mid:])
            else:
                mid = (lower + upper)//2
                self.merge(a, q, tab, ids, ds, radius, lower, mid)
                self.merge(a, q, tab, ids, ds, radius, mid, upper)
            return
        ends = count.cumsum(0, dtype=torch.int32)
        exact = torch.empty(length, dtype=torch.float64, device=q.device)
        key = torch.empty(length, dtype=torch.int32, device=q.device)
        self.distance(q, key, a, scores=exact, hits=self.hits, ends=ends, step=count.zero_())
        self.run(b"merge", (exact, key, ends, ds, ids, radius), (n, self.k), (n+3)//4)

    def visit(self, start, table, *, record_first=False):
        # Tighten the witnesses after successively larger prefixes. Changing
        # how many lists to merge at once affects work only, never the probe
        # budget or which candidates can enter the nearest k.
        early, parts = [], []
        for a in range(0, len(self.X), self.rows):
            b = min(len(self.X), a+self.rows)
            if self.pool is not None and not start:
                ids = torch.full((b-a, self.k), -1, device=self.X.device, dtype=torch.int32)
            else:
                ids = self.ids[a:b]
            q = _tile(self.X, a, b)
            ds = torch.empty_like(ids, dtype=torch.float64)
            if not start:
                ds.fill_(float("inf"))
                radius = self.witness(table[a:b, :1].to(q.device), a)
            else:
                radius = torch.empty(b-a, device=q.device, dtype=torch.float32)
                self.distance(q, ids, a, scores=ds, radius=radius)
            capacity = max(1, _QUERY_BYTES // ((b-a)*(self.pitch + 16)))
            end = start + table.shape[1]
            lo = start
            while lo < end:
                # 1 owner list, then one, four, ... additional lists.
                hi = min(end, lo+capacity, 1 if not lo else max(2, 1+4*(lo-1)))
                if lo < _FIRST_LISTS:
                    hi = min(hi, _FIRST_LISTS)
                t = table[a:b, lo-start:hi-start].to(q.device)
                self.merge(a, q, t, ids, ds, radius)
                lo = hi
                if record_first and lo == _FIRST_LISTS:
                    early.append(ds.sqrt().float().sum(dtype=torch.float64))
            parts.append(ds.sqrt().float().sum(dtype=torch.float64))
            if self.pool is not None:
                self.ids.host[a:b].copy_(ids, non_blocking=True)
        denom = len(self.X)*self.k
        return float(torch.stack(parts).sum()) / denom, float(torch.stack(early).sum()) / denom if early else None

    def output(self):
        del self.code, self.meta, self.hits
        if self.pool is None:
            d = torch.empty_like(self.ids, dtype=torch.float32)
        else:
            d = self.pool.host(self.ids.shape, torch.float32)
        valid = torch.ones((), device=self.X.device, dtype=torch.bool)
        for a in range(0, len(self.X), self.rows):
            b = min(a+self.rows, len(self.X))
            ids = self.ids[a:b]
            valid.logical_and_(ids.min() >= 0)
            dst = d[a:b] if self.pool is None else torch.empty_like(ids, dtype=torch.float32)
            self.distance(_tile(self.X, a, b), ids, a, out=dst)
            if self.pool is not None:
                d.host[a:b].copy_(dst, non_blocking=True)
        if not bool(valid):
            raise RuntimeError("Incomplete within-list neighbour search")
        return self.ids, d


@torch.no_grad()
def fit_knn(X, k, *, seed, plan=None):
    """Like probe_knn, with integer bounds on devices with signed byte MMA."""
    if not 1 <= k <= min(MAX_SHELL, len(X) - 1):
        raise ValueError(f"Expected between 1 and {min(MAX_SHELL, len(X) - 1)} neighbours, got {k}")
    if not screen_fast(*X.shape, X.device, streamed=isinstance(X, Rows)):
        return probe_knn(X, k, seed=seed)
    if plan is None:
        plan = _Order(X, _fit_centers(X, seed))
    search = _Join(plan, k)
    # The first check compares with infinity, so a second prefix is
    # mandatory. Record the first sum at the same boundary even when
    # both fit together in this tile. No pair needs scoring twice.
    seen, goal, before = 0, 2*_FIRST_LISTS - 1, math.inf
    while seen < len(plan.centers):
        goal = min(goal, len(plan.centers))
        while seen < goal:
            panel = plan.next(seen, goal)
            now, first = search.visit(seen, panel, record_first=seen < _FIRST_LISTS)
            if first is not None:
                before = first
            seen += panel.shape[1]
        if math.isfinite(now) and before - now <= now / k:
            break
        before, goal = now, 2*goal - 1
    search.search.probes = seen
    idx, dist = search.output()
    return plan.order, idx, dist, plan.labels, search.search


@torch.no_grad()
def fit_graph(X, shell, local, seed):
    """Share the row order; never keep both search workspaces resident."""
    from ._far_links import FarLinks
    if not 1 <= local <= shell <= min(MAX_SHELL, len(X) - 1):
        raise ValueError("Invalid CUDA neighbour count")
    plan = _Order(X, _fit_centers(X, seed)) if screen_fast(*X.shape, X.device, streamed=isinstance(X, Rows)) else None
    if plan is None:
        order, ids, dist, labels, found = probe_knn(X, shell, seed=seed)
    else:
        labels = plan.labels
    if isinstance(X, Rows):
        from ._far_links import level_sizes
        depth, count = level_sizes(len(X), local)
        X.prepare(depth*count)
    links = FarLinks(X, labels, local, seed=seed, defer_reverse=True)
    if links.levels:
        links.to = X.pool.save(links.to) if isinstance(X, Rows) else links.to.cpu()
    if plan is not None:
        order, ids, dist, labels, found = fit_knn(X, shell, seed=seed, plan=plan)
    if isinstance(X, Rows):
        X.cache = None
    return order, ids, dist, labels, found, links
