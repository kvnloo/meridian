"""Cauchy repulsion between all pairs of a 2-D map, resolved at every map size.

On CUDA, uses the two-grid C^5 compact-support split with 8th-order Padé centered differentiation,
warp-segmented spline deposit, and Parseval multi-scale wide-field aggregation. On CPU, runs the
Gaussian-split and exact no-mesh Numba kernels in `_kernels_cpu` with full out-of-mesh fringe and
per-partner charge accounting.
"""
from __future__ import annotations

import math
import struct

import torch

from ._opt_cuda import _launch_ex

_S = 1.25            # width of the CPU Gaussian split, in mesh spacings
_CUT_CPU = 4.0       # range of CPU direct pairs, in mesh spacings
_CUT = 6.0           # range of CUDA C^5 direct pairs, in mesh spacings
_H_RESOLVED = 0.3
_MARGIN = 0.14
_MAX_MESH = 4096
_MIN_MESH = 8
_MAX_PAIRS = 8192
_PARTS = int(_CUT)
_LANES = 4
_SIZES = {
    "cuda": (1024, 2048, _MAX_MESH),
    "cpu": tuple(sorted(f * 2**a for a in range(4, 13) for f in (1, 3, 5) if 64 <= f * 2**a <= _MAX_MESH)),
}
_POINT = {"cuda": 2.0, "cpu": 0.5}
_START = {"cuda": 3e7, "cpu": 3e4}

_SRC = r"""
// Subtract a common float32 origin first. This keeps a narrow cloud at
// a large offset from losing all of its low-order cell coordinates.
__device__ __forceinline__ float local(float x, const float* box, int axis) {
    return (x - box[axis + 3]) - box[axis];
}
// F(s) is the open part at one resolution. The formula inside T is
// the Taylor polynomial of 1/s at T; use its derivative, not subtraction
// of two numbers of order one at the center of a very wide map.
template<int Order> __device__ __forceinline__ float smooth(float s, float inv) {
    float w = 1.f - s*inv;
    if (w <= 0.f) { float q=1.f/s; return Order==1 ? q : q*q; }
    if (Order==1) return inv*(1.f+w*(1.f+w*(1.f+w*(1.f+w*(1.f+w)))));
    return inv*inv*(1.f+w*(2.f+w*(3.f+w*(4.f+w*5.f))));
}
template<int K> __device__ __forceinline__ float band(float s, float inv, float coarse) {
    return smooth<K>(s,inv) - (coarse ? smooth<K>(s,coarse) : 0.f);
}
extern "C" __global__ void radial(float* dst, int n, int k, float h2, float inv, float coarse) {
    long long p=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (p>=(long long)n*n) return;
    int x=p/n,y=p%n;
    float a=min(x,n-x), b=min(y,n-y);
    float s=1.f+h2*(a*a+b*b);
    dst[p] = k==1 ? band<1>(s,inv,coarse) : band<2>(s,inv,coarse);
}
extern "C" __global__ void spectrum(const float2* freq,const float* weight, float* out,int n) {
    int w=n;
    long long p=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(p<(long long)n*(n/2+1))out[p]=freq[p].x*weight[p/w]*weight[p%w];
}
extern "C" __global__ void condition(float2* freq, const float* kernel, const float* q, int n) {
    int w=n;
    long long p=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(p<(long long)n*(n/2+1)) {
        float v=kernel[p];
        if(q)v*=q[p/w]*q[p%w];
        float2 z=freq[p];freq[p]=make_float2(z.x*v,z.y*v);
    }
}
__device__ __forceinline__ void spline(const float f, float* w) {
    const float f2 = f * f, f3 = f2 * f;
    w[0] = (1.f - 3.f * f + 3.f * f2 - f3) * (1.f / 6.f);
    w[1] = (4.f - 6.f * f2 + 3.f * f3) * (1.f / 6.f);
    w[2] = (1.f + 3.f * f + 3.f * f2 - 3.f * f3) * (1.f / 6.f);
    w[3] = f3 * (1.f / 6.f);
}
// is_far marks the rows left out of the mesh; the box is chosen so that all others lie at least two spacings inside it.
// charge may be null: then every row counts 1.
extern "C" __global__ void spread(const float2* __restrict__ Y, const unsigned char* __restrict__ is_far, const float* __restrict__ box, const float* __restrict__ charge, float* __restrict__ rho, const int N, const int stride) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || is_far[i]) return;
    const float ih = 1.f / box[2], u = local(Y[i].x,box,0) * ih, v = local(Y[i].y,box,1) * ih, c = charge ? charge[i] : 1.f;
    const int ix = (int)u, iy = (int)v;
    float wx[4], wy[4];
    spline(u - ix, wx); spline(v - iy, wy);
    for (int a = 0; a < 4; ++a) {
        float* row = rho + (long long)(ix - 1 + a) * stride + iy - 1;
        for (int b = 0; b < 4; ++b) atomicAdd(&row[b], c * wx[a] * wy[b]);
    }
}
// The same sorted cell strips serve short-range forces and the
// mesh. Fold consecutive particles at the same lattice origin into
// one atomic update per spline site. A run need not fit in one warp.
extern "C" __global__ void deposit(const float2* S, const float* box, const float* charge,
        const int* stop, float* rho, int stride) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned all = 0xffffffffu;
    int lane=threadIdx.x%32;
    bool ok=i<stop[0];
    float ih=1.f/box[2];
    float2 y=ok ? S[i] : make_float2(box[3],box[4]);
    float u=local(y.x,box,0)*ih, v=local(y.y,box,1)*ih;
    int x=(int)u, b=(int)v;
    float wx[4], wy[4];
    spline(u-x,wx); spline(v-b,wy);
    float c=charge && ok ? charge[i] : 1.f;
    long long at=ok ? (long long)(x-1)*stride+(b-1) : -1;
    long long next=__shfl_down_sync(all,at,1);
    unsigned tails=__ballot_sync(all,at!=next || lane==31);
    int last=__ffs(tails&(all<<lane))-1;
    bool head=lane==0 || (tails&(1u<<((lane+31)%32)));
    #pragma unroll
    for(int a=0; a<4; ++a) {
        #pragma unroll
        for(int j=0; j<4; ++j) {
            float z=c*wx[a]*wy[j];
            #pragma unroll
            for(int s=1; s<32; s*=2) {
                float other=__shfl_down_sync(all,z,s);
                if (last>=lane+s) z+=other;
            }
            if(ok && head) atomicAdd(rho+at+(long long)a*stride+j,z);
        }
    }
}

__device__ __forceinline__ void comp(float f, float* w, float* d) {
    // Eighth-order centered difference. The denominator Q is inverted
    // once in frequency space. Even taps recover the scalar at the same
    // sites, odd taps its first derivative, so a particle never pushes itself.
    const float cov[5]={18.f/35.f,8.f/35.f,1.f/70.f,8.f/21.f,5.f/84.f};
    float base[4]; spline(f,base);
    #pragma unroll
    for (int j=0;j<8;++j) { w[j]=0.f;d[j]=0.f; }
    #pragma unroll
    for(int a=0;a<4;++a) {
        int x=a+2;
        w[x]+=base[a]*cov[0];
        #pragma unroll
        for(int t=1;t<=2;++t) {
            float p=base[a]*cov[t],q=base[a]*cov[2+t];
            w[x-t]+=p;w[x+t]+=p;d[x-t]-=q;d[x+t]+=q;
        }
    }
}
extern "C" __global__ void compact(const float2* Y,const unsigned char* out,const float* box,const float* phi,
        float2* grad,float* pot,int n,int stride,int add){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    if(out[i]){pot[i]=0.f;grad[i]=make_float2(0.,0.);return;}
    float ih=1.f/box[2],u=local(Y[i].x,box,0)*ih,v=local(Y[i].y,box,1)*ih;
    float wx[8],wy[8],dx[8],dy[8],p=0.f,g=0.f,h=0.f;
    int x=(int)u,y=(int)v;
    comp(u-x,wx,dx);comp(v-y,wy,dy);
    #pragma unroll
    for(int a=0;a<8;++a){
        int row=x+a-3;if(row<0)row+=stride;if(row>=stride)row-=stride;
        const float* l=phi+(long long)row*stride;
        float ps=0.f,ds=0.f;
        #pragma unroll
        for(int b=0;b<8;++b){
            int col=y+b-3;if(col<0)col+=stride;if(col>=stride)col-=stride;
            float z=l[col];ps+=z*wy[b];ds+=z*dy[b];
        }
        p+=wx[a]*ps;g+=dx[a]*ps;h+=wx[a]*ds;
    }
    float2 a=add?grad[i]:make_float2(0.f,0.f);
    grad[i]=make_float2(a.x+g*ih,a.y+h*ih);pot[i]=(add?pot[i]:0.f)+p;
}
extern "C" __global__ void gather_value(const float2* __restrict__ Y, const unsigned char* __restrict__ is_far, const float* __restrict__ box, const float* __restrict__ phi, float* __restrict__ out, const int N, const int stride, const float self, int add) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (is_far[i]) { out[i] = 0.f; return; }
    const float ih = 1.f / box[2], u = local(Y[i].x,box,0) * ih, v = local(Y[i].y,box,1) * ih;
    const int ix = (int)u, iy = (int)v;
    float wx[4], wy[4], p = 0.f;
    spline(u - ix, wx); spline(v - iy, wy);
    for (int a = 0; a < 4; ++a) {
        const float* row = phi + (long long)(ix - 1 + a) * stride + iy - 1;
        for (int b = 0; b < 4; ++b) p += wx[a] * wy[b] * row[b];
    }
    out[i] = (add ? out[i] : 0.f) + (p - self);
}
__device__ __forceinline__ int cell_of(const float y, const float inv, const int nc) { return min(max((int)(y * inv), 0), nc - 1); }
extern "C" __global__ void count_cells(const float2* __restrict__ Y, const unsigned char* __restrict__ is_far, const float* __restrict__ box, int* __restrict__ count, int* __restrict__ slot, int* __restrict__ cell, const int N, const int nc, const float cut) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float inv = 1.f / (cut * box[2]);
    const int c = is_far[i] ? nc * nc : cell_of(local(Y[i].x,box,0), inv, nc) * nc + cell_of(local(Y[i].y,box,1), inv, nc);      // the last cell collects the far rows
    cell[i] = c; slot[i] = atomicAdd(&count[c], 1);
}
extern "C" __global__ void sort_cells(const float2* __restrict__ Y, const int* __restrict__ cell,
        const int* __restrict__ slot, const int* __restrict__ end, const float* __restrict__ charge,
        float2* __restrict__ S, int* __restrict__ row, float* __restrict__ sorted_charge, int N) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int c = cell[i], p = (c ? end[c - 1] : 0) + slot[i];
    S[p] = Y[i]; row[p] = (int)i;
    if (charge) sorted_charge[p] = charge[i];
}

// Match each bin to one lattice square so that spread contributions
// at identical addresses can be combined before updating memory.
// Keep only subcells intersecting the disk, subject to the same 3x3
// stencil; the actual distance test below is still strict and unchanged.
constexpr int PARTS = SUBDIVISIONS;
struct Disk {
    float u, v, guard, radius;
    int size, begin, limit, left, right;
    __device__ __forceinline__ Disk(float2 p, const float* box, float inv, int nc) {
        size = nc*PARTS;
        u = local(p.x,box,0)*inv*PARTS;
        v = local(p.y,box,1)*inv*PARTS;
        int cx = min(max((int)(u/PARTS),0),nc-1), cy = min(max((int)(v/PARTS),0),nc-1);
        // Inflate the bounding box, not the interaction. 16 eps times
        // the grid diameter covers both points' rounded shifts and
        // division, the fast reciprocal, the cutoff and residual squares.
        guard = 16.f*0x1p-23f*(size + 1);
        // s=1+r^2 rather than r^2: the direct support is no larger than
        // the cell width. The guard affects work only.
        radius = PARTS*__fsqrt_rn(fmaxf(0.f,(1.f+8.f*0x1p-23f)-inv*inv))+guard;
        begin = max((int)(u-radius),max(0,(cx-1)*PARTS));
        limit = min((int)(u+radius)+1,min(size,(cx+2)*PARTS));
        left = max(0,(cy-1)*PARTS);
        right = min(size,(cy+2)*PARTS);
    }
    __device__ __forceinline__ int2 strip(int x, const int* end) const {
        float dx = fmaxf(0.f, fabsf((float)x+.5f-u)-.5f-guard);
        float reach = __fsqrt_rn(fmaxf(0.f,radius*radius-dx*dx))+guard;
        int a = x*size + max(left,(int)(v-reach));
        int b = x*size + min(right,(int)(v+reach)+1);
        return make_int2(a ? end[a-1] : 0, end[b-1]);
    }
};

template<bool C, int W> __device__ __forceinline__ void accumulate(
        const float2* __restrict__ S, const int* __restrict__ end, const int* __restrict__ row, const float* __restrict__ box,
        float2* __restrict__ grad, float* __restrict__ pot, float* __restrict__ held, const float* __restrict__ charge,
        float* __restrict__ pot_c, int nc, float cut, float unused) {
    const int lane = threadIdx.x%W;
    const long long p = ((long long)blockIdx.x*blockDim.x+threadIdx.x)/W;
    const int bound = end[nc*PARTS*nc*PARTS-1];
    const unsigned mask = __ballot_sync(0xffffffffu,p<bound);
    if (p>=bound) return;
    const float2 a = S[p];
    const float h=box[2], rc=cut*h, rc2=rc*rc, ci=C ? charge[p] : 0.f;
    float invT=1.f/rc2;
    Disk disk(a,box,1.f/rc,nc);
    float fx=0.f, fy=0.f, ph=0.f, phc=0.f, q2=0.f;
    for(int x=disk.begin; x<disk.limit; ++x) {
        int2 span=disk.strip(x,end);
        int j=span.x+lane;
        // Stream whole packets and finish each strip with a bounded tail.
        #pragma unroll 1
        for(; j+7*W<span.y; j+=8*W) {
            #pragma unroll
            for(int b=0;b<8;++b) {
                int q=j+b*W;
                float dx=a.x-S[q].x, dy=a.y-S[q].y, rr=dx*dx+dy*dy, t=1.f+rr, iv=1.f/t;
                float w=(p!=q ? fmaxf(0.f,(rc2-t)*invT) : 0.f),w2=w*w,u=w2*w2*w*iv;
                float e=u*w;
                float c=C ? charge[q] : 1.f, g=u*(iv+5.f*invT), f=C ? (ci+c)*g : g;
                ph+=e; q2+=g; fx+=f*dx; fy+=f*dy;
                if(C && pot_c) phc+=c*e;
            }
        }
        #pragma unroll 2
        for(int q=j;q<span.y;q+=W) {
            float dx=a.x-S[q].x, dy=a.y-S[q].y, rr=dx*dx+dy*dy, t=1.f+rr, iv=1.f/t;
            float w=(p!=q ? fmaxf(0.f,(rc2-t)*invT) : 0.f),w2=w*w,u=w2*w2*w*iv;
                float e=u*w;
            float c=C ? charge[q] : 1.f, g=u*(iv+5.f*invT), f=C ? (ci+c)*g : g;
            ph+=e; q2+=g; fx+=f*dx; fy+=f*dy;
            if(C && pot_c) phc+=c*e;
        }
    }
    #pragma unroll
    for(int t=W/2;t;t/=2) {
        fx+=__shfl_xor_sync(mask,fx,t,W); fy+=__shfl_xor_sync(mask,fy,t,W);
        ph+=__shfl_xor_sync(mask,ph,t,W); q2+=__shfl_xor_sync(mask,q2,t,W);
        if(C) phc+=__shfl_xor_sync(mask,phc,t,W);
    }
    if (!lane) {
        int i=row[p];
        pot[i]+=ph;
        if(held) held[i]+=q2;
        grad[i].x-=2.f*fx; grad[i].y-=2.f*fy;
        if(C && pot_c) pot_c[i]+=phc;
    }
}

extern "C" __global__ void near_pairs(const float2* S, const int* end, const int* row, const float* box,
        float2* grad, float* pot, float* held, const float* charge, float2* grad_c, float* pot_c,
        int nc, float cut, float unused) {
    // charge_i*grad_i + grad_c_i has a common factor (charge_i + charge_j)
    // for each pair. Add that one force to the second buffer, leaving the
    // mesh (and any outer rows) to the usual combination on return.
    if(charge) accumulate<true,LANES>(S,end,row,box,grad_c,pot,held,charge,pot_c,nc,cut,unused);
    else accumulate<false,LANES>(S,end,row,box,grad,pot,held,nullptr,nullptr,nc,cut,unused);
}
// A trial needs the same neighbours and the same spline samples for
// both ordinary and charged potentials. With no short-range pairs each
// lane owns a spline row. Otherwise a warp also divides the direct sum.
template<int W> __device__ __forceinline__ float rollup(float x, unsigned mask) {
    #pragma unroll
    for (int j=W/2; j>0; j/=2) x+=__shfl_xor_sync(mask,x,j,W);
    return x;
}

template<int W> __device__ __forceinline__ void sample(float2 q, const float* box, int stride,
        const float* phi,const float* phi_c, int lane, float& value, float& charged) {
    float ih=1.f/box[2],u=local(q.x,box,0)*ih,v=local(q.y,box,1)*ih;
    int ix=(int)u,iy=(int)v;
    float wx[4], wy[4];
    spline(u-ix,wx);spline(v-iy,wy);
    #pragma unroll
    for (int b=lane;b<16;b+=W){
        long long j=(long long)(ix-1+b/4)*stride + iy-1+b%4;
        float w=wx[b/4]*wy[b%4];
        value+=w*phi[j];
        if(phi_c)charged+=w*phi_c[j];
    }
}

template<int W> __device__ __forceinline__ void evaluate(
        const float2* __restrict__ at, const long long* __restrict__ row, const float* __restrict__ given,
        const float2* __restrict__ displacement, const long long* __restrict__ member,
        const int* __restrict__ first, const int* __restrict__ last,
        const float2* __restrict__ S, const int* __restrict__ end, const float* __restrict__ box,
        const float* __restrict__ phi, const float* __restrict__ phi_c, const float* __restrict__ sorted_charge,
        const float* __restrict__ here, const float* __restrict__ here_c, const float* __restrict__ charge,
        const float* window, const float* outer, const float* far_phi, const float* far_phi_c,
        const float2* __restrict__ fringe, const float* __restrict__ fringe_charge, int n_far,
        float* __restrict__ out, int n, int n_trials, int pieces, float iw, float w2, float weight,
        float factor, int G, int nc, float cut, int G2) {
    long long slot = ((long long)blockIdx.x*blockDim.x + threadIdx.x)/W;
    int lane = threadIdx.x%W;
    if (slot >= (long long)n*n_trials) return;
    int r = (int)(slot%n), trial = (int)(slot/n);
    unsigned mask = (~0u >> (32-W)) << (threadIdx.x%32/W*W);
    float2 p = at[r], y = p;
    if (displacement) {
        float2 d = displacement[(long long)trial*pieces+member[r]];
        y.x+=d.x; y.y+=d.y;
    }
    if (displacement && y.x==p.x && y.y==p.y) return;
    float2 q = make_float2(y.x*iw,y.y*iw);
    float ih=1.f/window[2],u=local(q.x,window,0)*ih,v=local(q.y,window,1)*ih;
    if (!(u>=1.f && v>=1.f && u<G-2.f && v<G-2.f)) {
        if (!lane) out[slot]=__int_as_float(0x7f800000);
        return;
    }
    float value=0.f,charged=0.f;
    sample<W>(q,box,2*G,phi,phi_c,lane,value,charged);
    if (outer)sample<W>(q,outer,2*G2,far_phi,far_phi_c,lane,value,charged);
    if (S) {
        float rc=cut*box[2],rc2=rc*rc,inv=1.f/rc;
        Disk disk(q,box,inv,nc);
        for(int gx=disk.begin;gx<disk.limit;++gx) {
            int2 range=disk.strip(gx,end);
            int lo=range.x, hi=range.y;
            #pragma unroll 4
            for (int j=lo+lane; j<hi; j+=W) {
                float x=q.x-S[j].x, y=q.y-S[j].y, r2=x*x+y*y;
                if (r2<rc2) {
                    float t=1.f+r2,w=fmaxf(0.f,(rc2-t)/rc2),w3=w*w*w;
                    float e=w3*w3/t;
                    value+=e;
                    if (sorted_charge) charged+=sorted_charge[j]*e;
                }
            }
        }
    }
    // The old position includes interactions with every row outside
    // the mesh. Neither a mesh sample nor a near pair includes these
    // rows at the new position; add their unsplit Cauchy terms once.
    for (int j=lane; j<n_far; j+=W) {
        float dx=q.x-fringe[j].x, dy=q.y-fringe[j].y;
        float e=1.f/(1.f+dx*dx+dy*dy);
        value+=e;
        if (phi_c) charged+=fringe_charge[j]*e;
    }
    // Interaction with the moving piece: at its old position, excluding
    // the row itself, less at the trial position, including that row.
    float own = 0.f, own_c = 0.f;
    if (displacement) {
        #pragma unroll 4
        for (int j=first[r]+lane; j<last[r]; j+=W) {
            float ax=p.x-at[j].x, ay=p.y-at[j].y, bx=y.x-at[j].x, by=y.y-at[j].y;
            float before=j==r ? 0.f : __fdividef(w2,w2+ax*ax+ay*ay);
            float e=before-__fdividef(w2,w2+bx*bx+by*by);
            own+=e;
            // Half of the pair force is weighted by the moving point,
            // half by its partner. A piece can span several patches.
            if(phi_c)own_c+=charge[row[j]]*e;
        }
        own = rollup<W>(own,mask);
        if(phi_c) own_c = rollup<W>(own_c,mask);
    } else {
        own = given[r];
        if(phi_c) own_c=charge[row[r]]*own;
    }
    value = rollup<W>(value,mask);
    if (phi_c) charged = rollup<W>(charged,mask);
    if (!lane) {
        long long i=row[r];
        float more = value + own - here[i];
        float delta = phi_c ? 0.5f*(charge[i]*more + (own_c + charged - here_c[i])) : factor*more;
        out[slot] = displacement ? out[slot] + weight*delta : delta;
    }
}

extern "C" __global__ void trials(
        const float2* at, const long long* row, const float* given, const float2* displacement,
        const long long* member, const int* first, const int* last, const float2* S, const int* end,
        const float* box, const float* phi, const float* phi_c, const float* sorted_charge,
        const float* here, const float* here_c, const float* charge,
        const float* window, const float* outer, const float* far_phi, const float* far_phi_c,
        const float2* fringe, const float* fringe_charge, float* out,
        int n_far, int n, int n_trials, int pieces, float iw, float w2, float weight, float factor,
        int G, int nc, float cut, int G2) {
    #define ARGS at,row,given,displacement,member,first,last,S,end,box,phi,phi_c,sorted_charge, \
                 here,here_c,charge,window,outer,far_phi,far_phi_c,fringe,fringe_charge,n_far,out,n,n_trials,pieces,iw,w2,weight,factor,G,nc,cut,G2
    if (S) evaluate<32>(ARGS); else evaluate<4>(ARGS);
    #undef ARGS
}

// Open continuous family on a common physical box. Deflate by the
// minimum q across the lattice before the Fourier transform: constant
// offsets disappear from both the gradient and the trial difference.
extern "C" __global__ void resolved(float* plane, int n, float sh2) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=(long long)n*n) return;
    int a=i/n,b=i%n;
    float x=min(a,n-a), y=min(b,n-b);
    float r=x*x+y*y,D=.5f*n*n;
    plane[i]=(D-r)/(sh2+D)*(sh2/(sh2+r));
}

__device__ __forceinline__ double block_sum(double x){
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    __shared__ double tmp[32];
    #pragma unroll
    for(int s=16;s;s/=2)x+=__shfl_down_sync(0xffffffffu,x,s);
    if(!lane)tmp[warp]=x;
    __syncthreads();
    double total=0.;
    if(!warp){
        total=lane<blockDim.x/32 ? tmp[lane] : 0.;
        #pragma unroll
        for(int s=16;s;s/=2)total+=__shfl_down_sync(0xffffffffu,total,s);
    }
    return total;
}
extern "C" __global__ void inner(const float2* freq,const float2* rho,const float* weight,
                                float* kernel,double* partial,int n) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    double v=0.;
    if(i<(long long)n*(n/2+1)){
        int a=i%n,b=i/n;
        float h=freq[i].x*weight[a]*weight[b];
        kernel[i]=h;
        float2 z=rho[i];
        v=((double)z.x*z.x+(double)z.y*z.y)*(double)h;
        if(b && b<n/2)v+=v;
    }
    double amount=block_sum(v);
    if(!threadIdx.x)partial[blockIdx.x]=amount;
}
extern "C" __global__ void scale_amplitude(const double* partial,double* Z,float2* gain,
                                int length, int j,int G2,int count,float width2,float b,float sh2) {
    double s=0.;
    for(int i=threadIdx.x;i<length;i+=blockDim.x)s+=partial[i];
    s=block_sum(s);
    if(!threadIdx.x){
        double D=.5*G2*G2,c=sh2/(D+sh2),n=count;
        double z=s/((double)G2*G2)+n*(n-1.)*c-n*(1.-c);
        Z[j]=z;
        gain[j]=make_float2(width2,(float)(b*n/fmax(z,1e-300)));
    }
}
extern "C" __global__ void aggregate(const float* part,const float2* gain,float* mix,int n,int j){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<(long long)n*(n/2+1))mix[i]=(j ? mix[i] : 0.f)+gain[j].y*part[i];
}

// Only the difference is needed. For a translated piece its moving
// sources, including the row itself, are removed at BOTH positions.
// For each level use q(a)-q(b)=s^2 (b-a)/((s^2+a)(s^2+b)).
extern "C" __global__ void broad_cost(const float2* at, const float2* displacement, const long long* member,
        const int* first,const int* last,const float* box, const float* phi,const float2* gain,
        float* out,int n,int trials,int pieces,int G,int L) {
    constexpr int W=4;
    long long slot=((long long)blockIdx.x*blockDim.x+threadIdx.x)/W;
    if(slot>=(long long)n*trials)return;
    int i=slot%n,t=slot/n,lane=threadIdx.x%W;
    float2 x=at[i],d=displacement[(long long)t*pieces+member[i]];
    float2 y=make_float2(x.x+d.x,x.y+d.y);
    if (y.x==x.x && y.y==x.y) return;
    float u=local(y.x,box,0)/box[2],v=local(y.y,box,1)/box[2];
    if(!(u>=1.f && v>=1.f && u<G-2.f && v<G-2.f)){
        if(!lane)out[slot]=__int_as_float(0x7f800000);
        return;
    }
    float before=0.f,after=0.f,unused=0.f;
    sample<W>(x,box,2*G,phi,nullptr,lane,before,unused);
    sample<W>(y,box,2*G,phi,nullptr,lane,after,unused);
    float own=0.f;
    #pragma unroll 2
    for(int j=first[i]+lane;j<last[i];j+=W){
        float2 p=at[j];
        float a=(x.x-p.x)*(x.x-p.x)+(x.y-p.y)*(x.y-p.y);
        float b=(y.x-p.x)*(y.x-p.x)+(y.y-p.y)*(y.y-p.y);
        for(int l=0;l<L;++l){
            float2 f=gain[l];
            own+=f.y*(f.x/(f.x+a))*((b-a)/(f.x+b));
        }
    }
    unsigned mask=(~0u >> (32-W)) << (threadIdx.x%32/W*W);
    float delta=rollup<W>((after-before)+own,mask);
    if(!lane)out[slot]+=delta;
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
""".replace("SUBDIVISIONS", str(_PARTS)).replace("LANES", str(_LANES))



def _transforms(G: int, device: str) -> float:
    return 5.0 * (_START[device] + _POINT[device] * (2 * G) ** 2 * math.log2(2 * G))


def finest_mesh(N: int, device: str = "cuda") -> int:
    """The finest mesh that a map of N rows can take (0 on CPU when exact pairs are faster)."""
    if device == "cuda":
        G = 1024
        while 2 * G <= _MAX_MESH and G * G < 2 * N:
            G *= 2
        return G
    return max((G for G in _SIZES[device] if _transforms(G, device) < float(N) ** 2), default=0)


class MeshCrowdingFallback(RuntimeError):
    """Raised when even the best choice of a mesh leaves too many direct pairs; the fit then falls back to landmarks."""


class PatchNormaliser:
    """Mean potential of the patches of a row, each taken over at least a typical patch's worth of rows."""

    def __init__(self, idx: torch.Tensor, B: torch.Tensor, between: torch.Tensor, projection=None):
        n, dev = len(between), B.device
        self.idx, self.B, self.projection = idx, B, projection
        self.mass = self._per_patch(torch.ones(len(B), device=dev), n).clamp_min(1e-6)
        eye, m = torch.eye(n, device=dev, dtype=torch.float64), torch.diag(self.mass)
        S = between.double() + 1e-12 * eye
        lhs = m + (len(B) / n) * (eye - S / S.sum(1, keepdim=True))
        if dev.type == "cpu":
            from ._cpu import det_solve
            self.mix = det_solve(lhs, m)
        else:
            self.mix = torch.linalg.solve(lhs, m)

    def _per_patch(self, x, n, step: int = 1 << 20):
        if self.projection is not None:
            return self.projection.total(x)
        total = torch.zeros(n, device=x.device, dtype=torch.float64)
        for a in range(0, len(x), step):
            total.index_add_(0, self.idx[a:a + step].reshape(-1).long(), (self.B[a:a + step] * x[a:a + step, None]).reshape(-1).double())
        return total

    def __call__(self, pot: torch.Tensor, step: int = 1 << 20) -> torch.Tensor:
        m = self.mass
        p_vec = self._per_patch(pot, len(m)) / m
        if pot.device.type == "cpu":
            from ._cpu import mm_bt
            mean = mm_bt(self.mix, p_vec.unsqueeze(0)).squeeze(1)
            a = (mm_bt((m / mean.clamp_min(1e-300)).unsqueeze(0), self.mix.T.contiguous()).squeeze(0) / m).float()
        else:
            mean = self.mix @ p_vec
            a = ((m / mean.clamp_min(1e-300)) @ self.mix / m).float()
        if self.projection is not None:
            out = torch.empty_like(pot)
            self.projection.spread(a, out, 0.0, 1.0)
            return out
        out = torch.empty_like(pot)
        for i in range(0, len(pot), step):
            idx = self.idx[i:i + step].long()
            out[i:i + step] = (a.index_select(0, idx.reshape(-1)).view_as(idx) * self.B[i:i + step]).sum(1)
        return out


def _box(mid, sites, h, dev):
    anchor = struct.unpack("ff", struct.pack("ff", *mid))
    half = 0.5 * (sites - 1) * h
    local = [(m - a) - half for m, a in zip(mid, anchor)]
    return torch.tensor([*local, h, *anchor], device=dev, dtype=torch.float32)


class _Grid:
    """A real plane, its scalar Green function and optionally its held-count channel (CUDA)."""

    def __init__(self, n, dev):
        self.n = n
        self.rho = torch.empty((n, n), device=dev)
        x = torch.fft.fftfreq(n, dtype=torch.float64, device=dev)
        t = 2.0 * math.pi * x
        mass = (2416.0 + 2.0 * (1191.0 * t.cos() + 120.0 * (2 * t).cos() + (3 * t).cos())) / 5040.0
        self.weight = (torch.sinc(x).pow(4) / mass).square().float()
        self.condition = (35.0 / (18.0 + 16.0 * t.cos() + (2 * t).cos())).float()

    def position(self, box, h, outer=0.0):
        self.box, self.h, self.outer = box, h, outer
        self.kernel = self.kernel2 = None

    def _forward(self):
        spec = torch.fft.rfft2(self.rho)
        return spec if spec.stride() == (1, self.n) else spec.T.contiguous().T

    def transform(self, owner, k):
        n, plane = self.n, self.rho
        inv = 1.0 / (_CUT * self.h) ** 2
        owner._run(b"radial", (plane,), (n, k, self.h ** 2, inv, self.outer), (n * n + 255) // 256)
        spec = self._forward()
        out = torch.empty_strided(spec.shape, spec.stride(), dtype=spec.real.dtype, device=spec.device)
        owner._run(b"spectrum", (spec, self.weight, out), (n,), (out.numel() + 255) // 256)
        return out

    def apply(self, owner, Y, out, charge, grad, pot, held, sorted_rows, add, value_only, keep):
        n, N = self.n, owner.N
        if self.kernel is None:
            self.kernel = self.transform(owner, 1)
        if held is not None and self.kernel2 is None:
            self.kernel2 = self.transform(owner, 2)
        self.rho.zero_()
        if sorted_rows is None:
            owner._run(b"spread", (Y, out, self.box, charge, self.rho), (N, n))
        else:
            S, stop = sorted_rows
            owner._run(b"deposit", (S, self.box, charge, stop, self.rho), (n,))
        spectrum = self._forward()
        if held is not None:
            phi = torch.fft.irfft2(spectrum * self.kernel2).contiguous()
            owner._run(b"gather_value", (Y, out, self.box, phi, held), (N, n, 0.0 if add else owner.held_0, add))
            del phi
        data = torch.fft.irfft2(spectrum * self.kernel).contiguous() if keep and not value_only else None
        condition = None if value_only else self.condition
        owner._run(b"condition", (spectrum, self.kernel, condition), (n,), (spectrum.numel() + 255) // 256)
        phi = torch.fft.irfft2(spectrum).contiguous()
        if value_only:
            owner._run(b"gather_value", (Y, out, self.box, phi, pot), (N, n, 0.0, add))
            return phi
        owner._run(b"compact", (Y, out, self.box, phi, grad, pot), (N, n, add))
        return data


def _box_tails(Y, limit, block=1 << 22):
    """Both coordinate tails used by the cost comparison, in exact rank order."""
    k = limit + 1
    tails = [None, None]
    for a in range(0, len(Y), block):
        x = Y[a:a + block].T.contiguous()
        for j, high in enumerate((False, True)):
            edge = x.topk(min(x.shape[1], k), dim=1, largest=high).values
            if tails[j] is not None:
                both = torch.cat((tails[j], edge), dim=1)
                edge = both.topk(min(both.shape[1], k), dim=1, largest=high).values
            tails[j] = edge
    return tuple(t.T.tolist() for t in tails)


class CauchyRepulsion2D:
    """rep, Z = self(Y): gradient of the push's part of the objective, and Z (1-element device float64 tensor)."""

    def __init__(self, N: int, dev: torch.device, grid_size: int | None = None, normaliser: PatchNormaliser | None = None, share: "CauchyRepulsion2D | None" = None):
        self.N, self.dev, self.normaliser, self.share = int(N), dev, normaliser, share
        self.is_cuda = dev.type == "cuda"
        self.exact_only = False
        self.charge, self.Z = None, 1.0
        self.nobody = torch.zeros(N, device=dev, dtype=torch.bool) if share is None else share.nobody
        self.grad = torch.empty((N, 2), device=dev) if share is None else share.grad
        self.pot = torch.empty(N, device=dev) if share is None else share.pot
        self.held = torch.empty(N, device=dev) if share is None else share.held
        self.cells = None if share is None else share.cells
        self.box = self.count = self.fringe = self.fringe_charge = None
        if self.is_cuda:
            self.pinned = grid_size is not None
            self.meshes = (1024, finest_mesh(N, "cuda")) if grid_size is None else (max(int(grid_size), _MIN_MESH),) * 2
            self.for_trial = False
            self._set_mesh(self.meshes[0])
        else:
            self.sizes, self.exact = (_SIZES["cpu"], True) if grid_size is None else ((max(int(grid_size), _MIN_MESH),), False)
            self.G = 0

    def _run(self, name, tensors, scalars, blocks=None):
        if not _launch_ex(_SRC, name, tensors, scalars, blocks or (self.N + 255) // 256, 256, fast_math=True):
            raise RuntimeError("CUDA kernel launch failed")

    # ---- CUDA two-grid C^5 path ----
    def _set_mesh(self, G: int) -> None:
        if self.is_cuda:
            self.G = G
            self.mesh = self.outer = self.count = self.box = None
            self.mesh = _Grid(2 * G, self.dev)
        else:
            self.G, self.rho, self.kernel, self.kernel2, self.count, self.box = G, None, None, None, None, None
            self.nc, self.reach, self.sharp = int(math.ceil(G / _CUT_CPU)) + 1, _CUT_CPU, 1.0 / (2.0 * _S * _S)
            o = torch.arange(2 * G, device=self.dev, dtype=torch.float32)
            self.offset2 = torch.where(o < G, o, o - 2 * G).square_()
            self.sharpen = (6.0 / (4.0 + 2.0 * torch.cos(math.pi * o / G))) ** 2

    def _set_box(self, lo, hi, max_far: int) -> None:
        self.max_far = max_far
        if not self.is_cuda:
            w = self.width = max(hi[0] - lo[0], hi[1] - lo[1])
            w += 2.0 * (_MARGIN * w + 1e-3)
            h = self.h = w / (self.G - 6)
            mid = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])]
            self.limits = torch.tensor([[m - 0.5 * w for m in mid], [m + 0.5 * w for m in mid]], device=self.dev)
            self.bounds = [m - 0.4999 * w for m in mid] + [m + 0.4999 * w for m in mid]
            self.box = torch.tensor([m - 0.5 * h * (self.G - 1) for m in mid] + [h], device=self.dev, dtype=torch.float32)
            self.near = h > _H_RESOLVED
            self.kernel = self.kernel2 = None
            return
        G = self.G
        width = self.width = max(hi[0] - lo[0], hi[1] - lo[1])
        mid = [float(a + (b - a) * 0.5) for a, b in zip(lo, hi)]
        w = width + 2.0 * (_MARGIN * width + 1.0e-3)
        t = w / (G - 6)
        self.window = _box(mid, G, t, self.dev)
        if self.for_trial:
            extent = w + 3.0 * t
        else:
            w = max(width + 2.0e-3, min(w, (G - 6) / _CUT))
            extent = w
        self.limits = torch.tensor([[m - 0.5 * w for m in mid], [m + 0.5 * w for m in mid]], device=self.dev, dtype=torch.float64)
        n = 2 * G
        guard = int(_CUT) + 2
        a = 2 * guard

        def cells(x):
            return (n * n + 4 * x * x) / (1.0 - guard / x) ** 2

        while 2 * a <= G and cells(2 * a) < cells(a):
            a *= 2
        if extent * _CUT > G - 6 and 2 * a <= G:
            H = extent / (a - guard)
            if self.outer is None or self.outer.n != 2 * a:
                self.outer = _Grid(2 * a, self.dev)
            self.outer.position(_box(mid, a, H, self.dev), H)
            h, sites, inverse = H * a / n, n, 1.0 / (_CUT * H) ** 2
        else:
            self.outer = None
            h, sites, inverse = extent / (G - 6), G, 0.0
        self.h = h
        self.box = _box(mid, sites, h, self.dev)
        self.mesh.position(self.box, h, inverse)
        self.nc = int(math.ceil(sites / _CUT)) + 1
        self.near = _CUT * h > 1.0
        b = min(1.0, 1.0 / (_CUT * h) ** 2)
        q = 1.0 - b
        self.pot_0 = b * (1.0 + q * (1.0 + q * (1.0 + q * (1.0 + q * (1.0 + q)))))
        self.held_0 = b * b * (1.0 + q * (2.0 + q * (3.0 + q * (4.0 + q * 5.0))))

    def _outside(self, Y: torch.Tensor) -> torch.Tensor:
        return ((Y < self.limits[0]) | (Y > self.limits[1])).any(1)

    def _count_cells(self, Y: torch.Tensor, out: torch.Tensor, parts: int = 1):
        i32 = dict(dtype=torch.int32, device=self.dev)
        if self.cells is None and self.share is not None:
            self.cells = self.share.cells
        if self.cells is None:
            self.cells = (torch.empty(self.N, **i32), torch.empty(self.N, **i32), torch.empty(self.N, **i32), torch.empty((self.N, 2), device=self.dev))
            if self.share is not None:
                self.share.cells = self.cells
        if not self.is_cuda:
            if self.count is None:
                self.count = torch.empty(self.nc * self.nc + 1, **i32)
            self.count.zero_()
            self._run(b"count_cells", (Y, out, self.box, self.count, *self.cells[:2]), (self.N, self.nc, self.reach))
            return self.count
        size = parts * self.nc
        if size * size >= 1 << 31:
            raise MeshCrowdingFallback("cell table exceeds 32-bit indexing")
        if self.count is None or len(self.count) < size * size + 1:
            self.count = torch.empty(size * size + 1, **i32)
        counts = self.count[:size * size + 1].zero_()
        self._run(b"count_cells", (Y, out, self.box, counts, *self.cells[:2]), (self.N, size, _CUT / parts))
        return counts

    def _direct_pairs(self, Y: torch.Tensor, out: torch.Tensor) -> float:
        if not self.near:
            return 0.0
        counts = self._count_cells(Y, out)
        return 9.0 * float(counts[:-1].double().square().sum())

    def _direct_pairs_at(self, Y: torch.Tensor, out: torch.Tensor, G: int, lo, hi) -> float:
        """Estimate direct near-pair count at mesh size G without reallocating self.mesh or cuFFT plans."""
        width = max(hi[0] - lo[0], hi[1] - lo[1])
        mid = [float(a + (b - a) * 0.5) for a, b in zip(lo, hi)]
        w = width + 2.0 * (_MARGIN * width + 1.0e-3)
        t = w / (G - 6)
        if self.for_trial:
            extent = w + 3.0 * t
        else:
            w = max(width + 2.0e-3, min(w, (G - 6) / _CUT))
            extent = w
        n = 2 * G
        guard = int(_CUT) + 2
        a = 2 * guard
        while 2 * a <= G and (n * n + 4 * (2 * a) ** 2) / (1.0 - guard / (2 * a)) ** 2 < (n * n + 4 * a * a) / (1.0 - guard / a) ** 2:
            a *= 2
        if extent * _CUT > G - 6 and 2 * a <= G:
            H = extent / (a - guard)
            h, sites = H * a / n, n
        else:
            h, sites = extent / (G - 6), G
        if not (_CUT * h > 1.0):
            return 0.0
        nc = int(math.ceil(sites / _CUT)) + 1
        if nc * nc >= 1 << 31:
            return math.inf
        old_box, old_nc = self.box, getattr(self, "nc", 0)
        self.box, self.nc = _box(mid, sites, h, self.dev), nc
        try:
            counts = self._count_cells(Y, out)
            return 9.0 * float(counts[:-1].double().square().sum())
        finally:
            self.box, self.nc = old_box, old_nc

    def _set_exact_cpu(self) -> None:
        self.G, self.nc, self.near, self.reach, self.sharp, self.max_far, self.width = 0, 1, True, 1e18, 0.0, 0, math.inf
        self.rho = self.kernel = self.kernel2 = self.count = None
        self.box = torch.tensor([0.0, 0.0, 1.0], device=self.dev)
        self.order = torch.arange(self.N, device=self.dev, dtype=torch.int32), torch.tensor([self.N], device=self.dev, dtype=torch.int32)

    def _fit(self, Y: torch.Tensor, lo: list[float], hi: list[float]) -> torch.Tensor:
        if not self.is_cuda:
            N, start, exact = self.N, _START["cpu"], float(self.N) ** 2
            best, n, pairs = (exact if self.exact else math.inf, 0, None, None, 0, None), 0, exact
            while 2.0 * n * N < best[0] and n <= N // 64:
                a, b = (lo, hi) if n == 0 else (Y.kthvalue(n + 1, dim=0).values.tolist(), Y.kthvalue(N - n, dim=0).values.tolist())
                out, worth = None, n == 0 or 2.0 * max(b[0] - a[0], b[1] - a[1]) < max(hi[0] - lo[0], hi[1] - lo[1])
                for G in self.sizes if worth else ():
                    t_est = _transforms(G, "cpu") + 4.0 * start
                    if t_est >= best[0]:
                        break
                    self._set_mesh(G)
                    self._set_box(a, b, 4 * n)
                    if out is None:
                        out = self._outside(Y)
                        far = 2.0 * float(out.sum()) * N
                    direct = self._direct_pairs(Y, out)
                    if t_est + far + direct < best[0]:
                        best, pairs = (t_est + far + direct, G, a, b, max(4 * n, int(far / N)), out), direct
                    if direct == 0.0:
                        break
                n = max(2 * n, 64)
            _, G, a, b, far, out = best
            if pairs > 32768.0 * N and pairs > 2e10:
                raise MeshCrowdingFallback(f"extreme geometric crowding ({pairs / N:.0f} direct pairs per row)")
            if G == 0:
                self._set_exact_cpu()
                return self.nobody
            self._set_mesh(G)
            self._set_box(a, b, far)
            return out if far else self.nobody

        G_lo, finest = self.meshes
        cand_sizes = []
        g_cur = G_lo
        g_hi = max(_MAX_MESH, finest) if G_lo < finest or finest >= _MAX_MESH else finest
        if self.pinned:
            cand_sizes = [G_lo]
        else:
            while g_cur <= max(_MAX_MESH, finest):
                cand_sizes.append(g_cur)
                g_cur *= 2
        N, start = self.N, _START["cuda"]
        span0 = max(hi[0] - lo[0], hi[1] - lo[1])
        n_lim = min(N // 64, _MAX_PAIRS // 2)
        lows = highs = None
        best = (math.inf, cand_sizes[0], lo, hi, 0, self.nobody)
        best_pairs = float(N) ** 2
        min_mesh_cost = _transforms(cand_sizes[0], "cuda") + 4.0 * start
        n = 0
        while (n == 0 or min_mesh_cost + 2.0 * float(n) * N < best[0]) and n <= n_lim:
            if n == 0:
                a, b = lo, hi
                worth = True
            else:
                if lows is None:
                    lows, highs = _box_tails(Y, n_lim)
                a, b = lows[n], highs[n]
                worth = 2.0 * max(b[0] - a[0], b[1] - a[1]) < span0
            if worth:
                mid = [float(u + (v - u) * 0.5) for u, v in zip(a, b)]
                w_c = max(b[0] - a[0], b[1] - a[1])
                w_c += 2.0 * (_MARGIN * w_c + 1.0e-3)
                lim = torch.tensor([[m - 0.5 * w_c for m in mid], [m + 0.5 * w_c for m in mid]], device=self.dev, dtype=torch.float64)
                out_c = ((Y < lim[0]) | (Y > lim[1])).any(1)
                n_far = int(out_c.sum().item())
                far_cost = 2.0 * float(n_far) * N
                for G in cand_sizes:
                    t_est = _transforms(G, "cuda") + 4.0 * start
                    if t_est + far_cost >= best[0]:
                        break
                    direct = self._direct_pairs_at(Y, out_c, G, a, b)
                    if t_est + far_cost + direct < best[0]:
                        best = (t_est + far_cost + direct, G, a, b, max(4 * n, n_far + 64) if n_far else 0, out_c)
                        best_pairs = direct
                    if direct == 0.0:
                        break
            if n == n_lim:
                break
            n = min(max(2 * n, 256), n_lim)

        _, G, lo, hi, far, out = best
        if G != self.G:
            self._set_mesh(G)
        self._set_box(lo, hi, far)
        out = self._outside(Y) if far else self.nobody
        pairs = best_pairs
        while self.near and pairs > 32768.0 * self.N and pairs > 2.0e10:
            next_side = 4 * self.G
            table_side = _PARTS * (math.ceil(next_side / _CUT) + 1)
            if table_side ** 2 >= 1 << 31:
                raise MeshCrowdingFallback(
                    f"extreme geometric crowding persisted at G={self.G} ({pairs / max(self.N, 1):.0f} direct pairs/row)"
                )
            self._set_mesh(2 * self.G)
            self.meshes = self.meshes[0], self.G
            self._set_box(lo, hi, far)
            out = self._outside(Y)
            pairs = self._direct_pairs(Y, out)
        return out

    def _trials(self, Q, row, out, given, displacement, member, first, last, width, weight):
        here, here_c = self.here
        phi_c = (None, None) if here_c is None else self.phi_c
        trials, pieces = displacement.shape[:2] if displacement is not None else (1, 0)
        block = 32 if self.near else 4
        if len(row):
            self._run(b"trials", (Q, row, given, displacement, member, first, last, self.cells[3] if self.near else None,
                                  self.end, self.box, self.phi[0], phi_c[0], self.sorted_charge, here, here_c, self.charge,
                                  self.window, self.outer.box if self.outer else None, self.phi[1], phi_c[1],
                                  self.fringe, self.fringe_charge, out),
                      (0 if self.fringe is None else len(self.fringe), len(row), trials, pieces, 1.0 / width, width * width, weight, self.N / self.Z,
                       self.G, self.nc, _CUT, self.outer.n // 2 if self.outer else 0), (len(row) * trials * block + 255) // 256)

    def add_cost(self, A, row, displacement, member, first, last, width, weight, out):
        self._trials(A, row, out, None, displacement, member, first, last, width, weight)

    def _potential_at_cpu(self, Q: torch.Tensor, charged: bool) -> torch.Tensor:
        out = torch.empty(len(Q), device=self.dev)
        phi, charge = (self.phi_c, self.sorted_charge) if charged else (self.phi, None)
        self._run(b"potential_at", (Q, self.sorted if self.near else None, charge, self.end, self.box, phi, out),
                  (len(Q), self.G, 2 * self.G, self.nc, self.reach, self.sharp, int(self.near)), (len(Q) + 255) // 256)
        if self.fringe is not None and len(self.fringe) > 0:
            from ._kernels_cpu import add_fringe
            fc = self.fringe_charge if charged else None
            add_fringe(Q.numpy(), self.fringe.numpy(),
                       fc.numpy() if fc is not None else torch.empty(0, dtype=torch.float32).numpy(),
                       out.numpy(), len(Q), len(self.fringe))
        return out

    def cost(self, Q: torch.Tensor, row: torch.Tensor, own: torch.Tensor, own_c: torch.Tensor | None = None) -> torch.Tensor:
        if self.is_cuda:
            out = torch.empty(len(Q), device=self.dev)
            self._trials(Q.contiguous(), row.long().contiguous(), out, own.float().contiguous(), None, None, None, None, 1.0, 1.0)
            return out
        here, here_c, scale = self.here
        more = self._potential_at_cpu(Q, False) + own - here[row]
        if here_c is None:
            return (scale * more).float()
        oc = own_c if own_c is not None else self.charge[row] * own
        return (0.5 * scale * (self.charge[row] * more + self._potential_at_cpu(Q, True) + oc - here_c[row])).float()

    def release(self) -> None:
        self.phi = self.phi_c = self.end = self.sorted = self.sorted_charge = self.here = None
        self.fringe = self.fringe_charge = None

    def _spectrum_cpu(self) -> torch.Tensor:
        return torch.fft.fft(torch.fft.rfft(self.rho, dim=1), n=2 * self.G, dim=0)

    def _values_cpu(self, spectrum: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfft(torch.fft.ifft(spectrum, dim=0)[:self.G], n=2 * self.G, dim=1)

    def _transform_cpu(self, order: int) -> tuple[torch.Tensor, float]:
        s = (self.offset2[:, None] + self.offset2[None]).mul_(self.h * self.h).add_(1.0)
        K, at_0 = s.pow(-order), 1.0
        if self.near:
            a = 1.0 / (2.0 * (_S * self.h) ** 2)
            K.mul_(-torch.expm1(-a * s) if order == 1 else 1.0 - torch.exp(-a * s).mul_(1.0 + a * s))
            at_0 = -math.expm1(-a) if order == 1 else 1.0 - math.exp(-a) * (1.0 + a)
        del s
        K = torch.fft.rfft2(K).real.clone()
        return K.mul_(self.sharpen[:, None]).mul_(self.sharpen[None, :self.G + 1]), at_0

    def _field_cpu(self, Y, out, charge, grad, pot, held=None):
        stride = 2 * self.G
        if self.rho is None:
            self.rho = torch.empty((self.G, stride), device=self.dev)
        self.rho.zero_()
        self._run(b"spread", (Y, out, self.box, charge, self.rho), (self.N, stride))
        spectrum = self._spectrum_cpu()
        if held is not None:
            phi = self._values_cpu(spectrum * self.kernel2)
            self._run(b"gather_value", (Y, out, self.box, phi, held), (self.N, stride, self.held_0))
            del phi
        phi = self._values_cpu(spectrum.mul_(self.kernel)).contiguous()
        self._run(b"gather", (Y, out, self.box, phi, grad, pot), (self.N, stride))
        return phi

    def _field_cuda(self, Y, out, charge, grad, pot, held=None, *, sorted_rows=None, keep=False, value_only=False):
        args = self, Y, out, charge, grad, pot, held, sorted_rows
        first = self.mesh.apply(*args, 0, value_only, keep)
        second = None if self.outer is None else self.outer.apply(*args, 1, value_only, keep)
        return first, second

    def _wide(self, Y, scales, trial):
        active = [(float(w), float(s)) for w, s in scales if w > 0.0]
        if not active:
            return [], None
        x0, y0, x1, y1 = torch.cat([Y.amin(0), Y.amax(0)]).tolist()
        width = max(x1 - x0, y1 - y0)
        mid = [x0 + (x1 - x0) * 0.5, y0 + (y1 - y0) * 0.5]
        G = self.meshes[0]
        n = 2 * G

        def spacing(s):
            return ((1.0 + 2.0 * _MARGIN) * width + 2.0e-3 * s) / (G - 6)

        rest = [(w, s) for w, s in active if _CUT * spacing(s) > s]
        wide = [(w, s) for w, s in active if _CUT * spacing(s) <= s]
        if not wide:
            return rest, None
        h = spacing(min(s for _, s in wide))
        box = _box(mid, G, h, self.dev)
        out = torch.zeros(len(Y), dtype=torch.bool, device=Y.device)
        grid = self.mesh if self.mesh.n == n else _Grid(n, self.dev)
        grid.rho.zero_()
        if G * G <= len(Y):
            save = self.box, getattr(self, "nc", None)
            try:
                self.box, self.nc = box, (G + int(_CUT) - 1) // int(_CUT) + 1
                offset = self._count_cells(Y, out, _PARTS)
            finally:
                self.box, self.nc = save
            slot, cell, row, S = self.cells
            torch.cumsum(offset, 0, dtype=torch.int32, out=offset)
            self._run(b"sort_cells", (Y, cell, slot, offset, None, S, row, None), (len(Y),))
            self._run(b"deposit", (S, box, None, offset[-2:], grid.rho), (n,))
        else:
            self._run(b"spread", (Y, out, box, None, grid.rho), (len(Y), n))
        spec = grid._forward()
        num = (spec.numel() + 255) // 256
        kernel = torch.empty_strided(spec.shape, spec.stride(), dtype=spec.real.dtype, device=self.dev)
        mix = torch.empty_like(kernel)
        partial = torch.empty(num, dtype=torch.float64, device=self.dev)
        Z = torch.empty(len(wide), device=self.dev, dtype=torch.float64)
        gain = Y.new_empty(len(wide), 2)
        for j, (w, s) in enumerate(wide):
            sh2 = (s / h) ** 2
            self._run(b"resolved", (grid.rho,), (n, sh2), (n * n + 255) // 256)
            green = grid._forward()
            self._run(b"inner", (green, spec, grid.weight, kernel, partial), (n,), num)
            del green
            self._run(b"scale_amplitude", (partial, Z, gain), (num, j, n, len(Y), s * s, w, sh2), 1)
            self._run(b"aggregate", (kernel, gain, mix), (n, j), num)
        del partial, kernel
        self._run(b"condition", (spec, mix, None if trial else grid.condition), (n,), num)
        phi = torch.fft.irfft2(spec).contiguous()
        if trial:
            return rest, (box, phi, gain, Z)
        self._run(b"compact", (Y, out, box, phi, self.grad, self.pot), (len(Y), n, 0))
        return rest, (self.grad, Z)

    def combine(self, Y, scales, dest):
        rest, data = self._wide(Y, scales, False)
        if data is not None:
            dest.add_(data[0], alpha=2.0 / len(Y))
        for w, s in rest:
            dest.add_(self(Y / s, normalised=False)[0], alpha=w / s)

    def add_scales(self, Y, scales, A, row, steps, member, first, last, change):
        rest, data = self._wide(Y, scales, True)
        if data is not None:
            box, phi, gain, Z = data
            del data
            self._run(b"broad_cost", (A, steps, member, first, last, box, phi, gain, change),
                      (len(A), len(steps), steps.shape[1], self.meshes[0], len(gain)), (len(A) * len(steps) + 63) // 64)
            del phi
        for w, s in rest:
            self.prepare(Y / s, normalised=False)
            self.add_cost(A, row, steps, member, first, last, s, w, change)
            self.release()

    def prepare(self, Y, *, normalised):
        self(Y, keep=True, normalised=normalised, _value_only=True)

    @torch.no_grad()
    def __call__(self, Y: torch.Tensor, count: bool = False, keep: bool = False, renew: bool = False, normalised: bool = True, _value_only: bool = False):
        if not self.is_cuda:
            normalised = normalised and self.normaliser is not None
            if normalised and self.charge is None:
                self.renewed = self.before = self(Y, normalised=False)[1]
                self.charge = self.normaliser(self.pot)
                self.grad_c, self.pot_c = torch.empty_like(self.grad), torch.empty_like(self.pot)
            out = self.nobody
            if self.G or self.box is None:
                x0, y0, x1, y1 = torch.cat([Y.amin(0), Y.amax(0)]).tolist()
                if not math.isfinite(x0 + y0 + x1 + y1):
                    raise FloatingPointError("The map contains non-finite coordinates")
                fits = self.box is not None and 1.5 * max(x1 - x0, y1 - y0) >= self.width
                if fits and not (x0 > self.bounds[0] and y0 > self.bounds[1] and x1 < self.bounds[2] and y1 < self.bounds[3]):
                    out = self._outside(Y)
                    fits = int(out.sum()) <= self.max_far
                if not fits:
                    out = self._fit(Y, [x0, y0], [x1, y1])
            N, held = self.N, self.held if count else None
            charge, grad_c, pot_c, renewed, before = (self.charge, self.grad_c, self.pot_c, self.renewed, self.before) if normalised else (None,) * 5
            self.phi = self.phi_c = self.end = self.sorted = self.sorted_charge = self.fringe = self.fringe_charge = None
            if self.G:
                if self.kernel is None:
                    self.kernel, self.pot_0 = self._transform_cpu(1)
                if count and self.kernel2 is None:
                    self.kernel2, self.held_0 = self._transform_cpu(2)
                phi = self._field_cpu(Y, out, None, self.grad, self.pot, held)
                self.phi, phi = phi if keep else None, None
                if charge is not None:
                    phi = self._field_cpu(Y, out, charge, grad_c, pot_c)
                    self.phi_c, phi = phi if keep else None, None
            if self.near:
                if self.G:
                    self._count_cells(Y, out)
                    slot, cell, row, S = self.cells
                    end = torch.cumsum(self.count, 0, dtype=torch.int32)
                    self._run(b"sort_cells", (Y, cell, slot, end, self.count, S, row), (N,))
                    sorted_charge = None if charge is None else charge[row.long()]
                else:
                    (row, end), S, sorted_charge = self.order, Y.contiguous(), charge
                self._run(b"near_pairs", (S, end, row, self.box, self.grad, self.pot, held, sorted_charge, grad_c, pot_c), (N, self.nc, self.reach, self.sharp, int(not self.G)))
                if keep:
                    self.end, self.sorted, self.sorted_charge = end, S, sorted_charge
            if out is not self.nobody:
                far = out.nonzero().squeeze(1).to(torch.int32)
                if len(far):
                    if keep:
                        self.fringe = Y[far.long()].contiguous()
                        self.fringe_charge = None if charge is None else charge[far.long()].contiguous()
                    self._run(b"far_on_all", (Y, far, self.grad, self.pot, held, charge, grad_c, pot_c), (N, len(far)))
                    self._run(b"all_on_far", (Y, far, out, self.grad, self.pot, held, charge, grad_c, pot_c), (N, len(far)), blocks=len(far))
            total = torch.zeros(1, device=self.dev, dtype=torch.float64)
            self._run(b"finish", (out, self.grad, self.pot, held, charge, grad_c, pot_c, renewed, before, total), (N, float(self.pot_0) if self.G else 0.0))
            safe_total = total.clamp_min(1e-300)
            safe_before = None if before is None else before.clamp_min(1e-300)
            self.Z = float(safe_total.item())
            if keep:
                self.here = self.pot, pot_c, N / safe_total if charge is None else renewed / safe_before
            if charge is None:
                return self.grad.mul_(2.0 / safe_total), total
            self.before = total
            if renew:
                self.charge, self.renewed = self.normaliser(self.pot), total
            return self.grad, total

        normalised = normalised and self.normaliser is not None
        if normalised and self.charge is None:
            self(Y, keep=True, normalised=False, _value_only=True)
            self.charge, self.Z_charge, self.Z_last = self.normaliser(self.here[0]), self.Z, self.Z
            self.grad_c, self.pot_c = torch.empty_like(self.grad), torch.empty_like(self.pot)
            self.release()
        if normalised:
            self.charge.mul_(self.Z_charge / max(self.Z_last, 1e-300))
            self.Z_charge = self.Z_last
        x0, y0, x1, y1 = torch.cat([Y.amin(0), Y.amax(0)]).tolist()
        if not math.isfinite(x0 + y0 + x1 + y1):
            raise FloatingPointError("The map contains non-finite coordinates")
        if self.box is None or self.for_trial != keep:
            self.for_trial = keep
            out = None
        else:
            out = self._outside(Y)
        if out is None or 1.5 * max(x1 - x0, y1 - y0) < self.width or int(out.sum()) > self.max_far:
            out = self._fit(Y, [x0, y0], [x1, y1])
        N, held = self.N, self.held if count else None
        charge, grad_c, pot_c = (self.charge, self.grad_c, self.pot_c) if normalised else (None, None, None)
        self.end = self.sorted_charge = None
        sorted_rows = None
        sorted_charge = charge
        if self.near or (_PARTS * self.nc) ** 2 <= N:
            end = self._count_cells(Y, out, _PARTS)
            slot, cell, row, S = self.cells
            torch.cumsum(end, 0, dtype=torch.int32, out=end)
            sorted_charge = torch.empty_like(charge) if charge is not None else None
            self._run(b"sort_cells", (Y, cell, slot, end, charge, S, row, sorted_charge), (N,))
            sorted_rows = S, end[-2:]
        phi = self._field_cuda(Y, out, None, self.grad, self.pot, held, sorted_rows=sorted_rows, keep=keep, value_only=_value_only)
        self.phi, phi = phi if keep else None, None
        if charge is not None:
            phi = self._field_cuda(Y, out, sorted_charge, grad_c, pot_c, sorted_rows=sorted_rows, keep=keep, value_only=_value_only)
            self.phi_c, phi = phi if keep else None, None
        if self.near:
            self._run(b"near_pairs", (S, end, row, self.box, self.grad, self.pot, held, sorted_charge, grad_c, pot_c if keep else None),
                      (self.nc, _CUT, 0.0), (N * _LANES + 255) // 256)
            if keep:
                self.end, self.sorted_charge = end, sorted_charge
        self.fringe = self.fringe_charge = None
        if self.max_far:
            far = out.nonzero().squeeze(1).to(torch.int32)
            n_far = len(far)
            if n_far:
                if keep:
                    self.fringe = Y[far]
                    self.fringe_charge = None if charge is None else charge[far]
                self._run(b"far_on_all", (Y, far, self.grad, self.pot, held, charge, grad_c, pot_c), (N, n_far))
                self._run(b"all_on_far", (Y, far, out, self.grad, self.pot, held, charge, grad_c, pot_c), (N, n_far), blocks=n_far)
        if count:
            held.clamp_min_(0.0)
        own = self.pot.sub_((~out) * self.pot_0)
        self.Z = Z = max(float(own.sum(dtype=torch.float64)), 1e-300)
        Z_t = torch.tensor([Z], device=self.dev, dtype=torch.float64)
        if keep:
            self.here = own, None if charge is None else pot_c.sub_((~out) * charge * self.pot_0)
        if _value_only:
            if charge is not None:
                self.Z_last = Z
            return None, Z_t
        if charge is None:
            return self.grad.mul_(2.0 / Z), Z_t
        rep, self.Z_last = self.grad.mul_(charge[:, None]).add_(grad_c).mul_(1.0 / N), Z
        if renew:
            self.charge, self.Z_charge = self.normaliser(own), Z
        return rep, Z_t
