"""CUDA one-sided affinities on complete shells of up to 256 neighbours.

The two log-bisections here mirror ``_bisect_gaussian_shell`` and
``calibrate_local_affinities`` for a full shell. A warp retains the row through
the upper-range search, all 24 bisections, and the final normalisation. The
column sums use a warp tree; larger shells need more than one add per lane.
"""
from __future__ import annotations

import math

import torch

from ._opt_cuda import _launch_ex


_SRC = r"""
constexpr unsigned ALL = 0xffffffffu;
__device__ __forceinline__ float sum(float a) {
    #pragma unroll
    for(int i=16;i;i/=2) a+=__shfl_xor_sync(ALL,a,i);
    return a;
}
__device__ __forceinline__ void limits(float& low, float& high) {
    #pragma unroll
    for(int i=16;i;i/=2) {
        low=fminf(low,__shfl_xor_sync(ALL,low,i));
        high=fmaxf(high,__shfl_xor_sync(ALL,high,i));
    }
}
__device__ __forceinline__ unsigned short code(float x) {
    return (unsigned short)__float2int_rn(sqrtf(fminf(1.f,fmaxf(0.f,x)))*65535.f);
}

template<int U> __device__ __forceinline__ void relative(float* v, int k, bool gaussian, float& span) {
    float a=__int_as_float(0x7f800000), b=0.f;
    #pragma unroll
    for(int p=0;p<U;p++) if (threadIdx.x%32+32*p<k) {
        a=fminf(a,v[p]);b=fmaxf(b,v[p]);
    }
    limits(a,b);
    span=b-a;
    #pragma unroll
    for(int p=0;p<U;p++) {
        float y=v[p];
        v[p]=span>0.f?(y-a)/span:0.f;
        if (gaussian && span>0.f) v[p]*=(y/b+a/b)/(1.f+a/b);
    }
}

// A shifted squared distance has its minimum at zero, so no additional
// translation of the logits is needed. Inactive columns do not enter a sum.
template<int U, bool GAUSS> __device__ __forceinline__ void solve(float* v,int k,float goal,float* scale=nullptr) {
    int lane=threadIdx.x%32;
    float span; relative<U>(v,k,GAUSS,span);
    float high=10.f,a=GAUSS?logf(1.e-24f):logf(1.e-12f),b=0.f;
    float p[U];
    #pragma unroll 1
    for (int j=0; j<=30; j++) {
        if(j==6)b=logf(high);
        float mid=(a+b)*.5f, beta=expf(-mid), s=0.f;
        #pragma unroll
        for(int u=0;u<U;u++) {
            p[u]=lane+u*32>=k?0.f:expf(j<6?-v[u]/high:-v[u]*beta);
            s+=p[u];
        }
        s=sum(s);
        if(GAUSS){
            float h=0.f;
            #pragma unroll
            for(int u=0;u<U;u++) {
                p[u]/=s;
                h+=__fmul_rn(p[u],logf(fmaxf(1.e-12f,p[u])));
            }
            s=-sum(h);
        }
        if(j<6) { if (span>0.f && s<goal) high*=4.f; }
        else if(j==30){
            if(GAUSS){
                #pragma unroll
                for(int u=0;u<U;u++) v[u]=p[u];
            } else {
                float t=fmaxf(expf(mid),1.e-30f);
                if(scale && !lane) *scale=span>0.f?fminf(0x1.fffffep127f,fmaxf(0x1p-126f,t*span)):1.e-30f;
                #pragma unroll
                for(int u=0;u<U;u++) v[u]=lane+32*u<k?fminf(1.f,fmaxf(1.e-6f,expf(-v[u]/t))):0.f;
            }
        } else if(s<goal)a=mid;else b=mid;
    }
}

template<int U> __device__ __forceinline__ void affinities(const float* d, const float* shared,
    unsigned short* output,float* sigma, int n,int k,int kl,float target,float local) {
    int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,lane=threadIdx.x%32;
    if (row>=n)return;
    long long start=(long long)row*k+lane;
    float v[U], w[U], h=0.f;
    #pragma unroll
    for(int i=0;i<U;i++) {
        v[i]=w[i]=lane+32*i<k?d[start+i*32]:0.f;
        h=fmaxf(h,v[i]);
    }
    if(shared) {
        if(sigma) solve<U,false>(w,kl,local,sigma+row);
        #pragma unroll
        for(int j=16;j;j/=2)h=fmaxf(h,__shfl_xor_sync(ALL,h,j));
        #pragma unroll
        for(int i=0;i<U;i++) if(lane+32*i<k){
            float q=powf(fmaxf(1.e-6f,shared[start+32*i]),.25f);
            w[i]=v[i]=(h>0.f?v[i]/h:0.f)/q;
        }
        solve<U,false>(w,kl,local);
    }
    solve<U,true>(v,k,target);
    float z=0.f;
    #pragma unroll
    for(int i=0;i<U;i++) z+=shared?w[i]:__fmul_rn(v[i],v[i]);
    z=sum(z); z=fmaxf(1.e-12f,shared?z:sqrtf(z));
    #pragma unroll
    for(int i=0;i<U;i++) if (lane+32*i<k) {
        float u=shared?__fmaf_rn(1.f/3.f,w[i]/z,__fmul_rn(2.f/3.f,v[i])):v[i]/z;
        output[start+i*32]=code(u);
    }
}

extern "C" __global__ void calibrate(const float* d,const float* shared,unsigned short* out,float* sigma,
                                     int n,int k,int kl,float target,float local){
    if(k<=32)affinities<1>(d,shared,out,sigma,n,k,kl,target,local);
    else if(k<=64)affinities<2>(d,shared,out,sigma,n,k,kl,target,local);
    else if(k<=128)affinities<4>(d,shared,out,sigma,n,k,kl,target,local);
    else affinities<8>(d,shared,out,sigma,n,k,kl,target,local);
}

// For each reference, hash its neighbours to a bitset of positions. The
// first agreeing bit gives the same weight as a forward scan of that row.
constexpr int HASH=128, WORDS=8;
constexpr int L=8;
extern "C" __global__ void overlap(const int* nb,const unsigned short* prof,float* out,int first,int n,int k) {
    __shared__ int ids[256];
    __shared__ float weights[256];
    __shared__ unsigned mark[HASH*WORDS];
    int r=blockIdx.x,t=threadIdx.x,slots=(k+31)/32;
    long long row=(long long)(r+first)*k;
    for(int j=t;j<HASH*slots;j+=blockDim.x) mark[j]=0;
    __syncthreads();
    for(int j=t;j<k;j+=blockDim.x){
        ids[j]=nb[row+j];
        float w=(float)prof[row+j]*(1.f/65535.f);weights[j]=w*w;
        atomicOr(&mark[(ids[j]&(HASH-1))+j/32*HASH],1u<<(j%32));
    }
    __syncthreads();
    unsigned mask=(0xffffffffu>>(32-L))<<((t%32)/L*L);
    int lane=t%L;
    for(int col=t/L;col<k;col+=blockDim.x/L){
        long long base=(long long)ids[col]*k;
        float sum=0.f;
        for(int j=0;j<k;j+=L) {
            int v=j+lane<k ? nb[base+j+lane] : -1;
            int hash=v&(HASH-1), at=-1;
            for(int c=0;c<slots && at<0;++c){
                unsigned m=mark[hash+c*HASH];
                while(m){int x=32*c+__ffs(m)-1;if(ids[x]==v){at=x;break;}m&=m-1;}
            }
            unsigned bits=__ballot_sync(mask,at>=0) & mask;
            float a=0.f,b=0.f;
            if(at>=0){a=weights[at];b=(float)prof[base+j+lane]*(1.f/65535.f);b*=b;}
            while(bits){int x=__ffs(bits)-1;bits&=bits-1;
                sum=__fmaf_rn(__shfl_sync(mask,a,x),__shfl_sync(mask,b,x),sum);
            }
        }
        if(!lane)out[(long long)r*k+col]=sum;
    }
}
"""


def _run(name, tensors, scalars, blocks):
    if not _launch_ex(_SRC, name, tensors, scalars, blocks, 128):
        raise RuntimeError("CUDA kernel launch failed")


def _calibrate(d, kl, dest, *, shared=None, sigma=None):
    n, k = d.shape
    target = math.log(min((2 if shared is None else 3)*kl, max(1, k-1)))
    _run(b"calibrate", (d.contiguous(), shared, dest, sigma),
         (n, k, kl, target, math.log2(max(kl, 2))), (n + 3)//4)


def affinities(idx, dist, kl, step, reuse_distances):
    """Return 16-bit square-root codes of the weights, plus the unscaled local sigmas."""
    n, k = idx.shape
    if idx.dtype != torch.int32 or not idx.is_contiguous() or dist.shape != idx.shape or dist.dtype != torch.float32:
        raise ValueError("Expected dense int32 neighbours and matching float32 distances")
    if dist.device != idx.device or not idx.is_cuda or not 1 <= kl <= k <= 256:
        raise ValueError("Invalid device or neighbour count for CUDA affinity calibration")
    prof = torch.empty_like(idx, dtype=torch.int16)
    for a in range(0, n, step):
        _calibrate(dist[a:a+step], kl, prof[a:a+step])
    # The front of the distance array becomes the transient output, but
    # even the first block must finish reading d before any write to it.
    if reuse_distances:
        if not dist.is_contiguous():
            raise ValueError("Expected dense float32 neighbour distances")
        p = dist.view(torch.int16).view(-1)[:n*k].view(n, k)
    else:
        p = torch.empty_like(prof)
    tmp = torch.empty_like(prof[:step])
    shared = torch.empty_like(dist[:step], memory_format=torch.contiguous_format)
    sigma = torch.empty(n, device=dist.device, dtype=torch.float32)
    for a in range(0, n, step):
        d = dist[a:a+step]
        _run(b"overlap", (idx, prof, shared), (a, len(d), k), len(d))
        _calibrate(d, kl, tmp, shared=shared, sigma=sigma[a:a+step])
        p[a:a+step].copy_(tmp[:len(d)])
    return (prof.copy_(p) if reuse_distances else p), sigma


def stream_affinities(idx, dist, kl, pool, step=1 << 16):
    """Calibrate one row stripe at a time. Read the full independent
    profile, never a previously updated affinity, for each shared pair.
    """
    n, k = idx.shape
    p = pool.host(idx.shape, torch.int16)
    dev = pool.device
    storage = 6*n*k
    if pool.borrow(storage + 4*step*k*4):
        nb = idx[:]
        prof = torch.empty(idx.shape, device=dev, dtype=torch.int16)
    else:
        nb = idx
        prof = pool.host(idx.shape, torch.int16)
    tmp = torch.empty((min(n, step), k), device=dev, dtype=torch.int16)
    for a in range(0, n, step):
        d = dist[a:a+step]
        if nb is idx:
            _calibrate(d, kl, tmp)
            prof.host[a:a+step].copy_(tmp[:len(d)], non_blocking=True)
        else:
            _calibrate(d, kl, prof[a:a+step])
    shared = torch.empty_like(tmp, dtype=torch.float32)
    for a in range(0, n, step):
        d = dist[a:a+step]
        _run(b"overlap", (nb, prof, shared), (a, len(d), k), len(d))
        _calibrate(d, kl, tmp, shared=shared)
        p.host[a:a+step].copy_(tmp[:len(d)], non_blocking=True)
    if nb is idx:
        pool.drop(prof)
    return p
