"""Apply a fixed matrix of soft patch memberships in both directions.

The row lists and their transpose point into the same weights. A patch
collects moments, force averages and potential sums from the same sorted
batches throughout the optimization. Each batch reduces in double, with
one cross-warp addition per column rather than one for every membership.
"""
from __future__ import annotations

import torch

from ._opt_cuda import _launch_ex


_BATCH = 2048  # members per block: 8 per thread
_SRC = r"""
constexpr int THREADS=256;
constexpr int PIECE=BLOCK_SIZE;
using Slot = SLOT_TYPE;
extern "C" __global__ void from_patches(const float* const patch,const int* const ix,const float* const B,float* out,
        int n,int k,int d,float w1,float w2){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    for(int j=0;j<d;++j){
        float x=0.f;
        for(int b=0;b<k;++b)x+=B[i*k+b]*patch[(long long)ix[i*k+b]*d+j];
        if(w1==0.f)out[i*d+j]=w2*x;else out[i*d+j]=w1*out[i*d+j]+w2*x;
    }
}

template<int WHAT> __device__ __forceinline__ void to_patches(const float* __restrict__ x,const float* __restrict__ B,
        const Slot* __restrict__ slots,const long long* __restrict__ ends,const int2* __restrict__ batches,
        double* __restrict__ out,int k){
    constexpr int N=WHAT==0?4:(WHAT==1?2:1);
    const int2 job=batches[blockIdx.x];
    const int lane=threadIdx.x%32;
    const long long begin=ends[job.x]+(long long)job.y*PIECE;
    const long long limit=min(ends[job.x+1],begin+PIECE);
    double v[N]={};
    #pragma unroll
    for(int i=0;i<PIECE/THREADS;++i){
        long long t=begin+threadIdx.x+(long long)i*THREADS;
        if(t<limit){
            Slot addr=slots[t]; long long row=addr/k;
            float w=B[addr];
            if(WHAT==2)v[0]+=(double)__fmul_rn(x[row],w);
            else {
                float2 z=((const float2*)x)[row];
                v[0]+=(double)w*z.x;v[1]+=(double)w*z.y;
                if(WHAT==0){v[2]+=(double)w*((double)z.x*z.x+(double)z.y*z.y);v[3]+=w;}
            }
        }
    }
    #pragma unroll
    for(int b=0;b<N;++b){
        double sum=v[b];
        #pragma unroll
        for(int s=16;s;s/=2)sum+=__shfl_down_sync(0xffffffffu,sum,s);
        if(lane==0)atomicAdd(out+job.x*N+b,sum);
    }
}
extern "C" __global__ void project(const float* x,const float* B,const Slot* slots,const long long* ends,
                                const int2* batches,double* out,int k,int mode) {
    if(mode==0)to_patches<0>(x,B,slots,ends,batches,out,k);
    if(mode==1)to_patches<1>(x,B,slots,ends,batches,out,k);
    if(mode==2)to_patches<2>(x,B,slots,ends,batches,out,k);
}
"""


class Projection:
    def __init__(self, idx, B, patches):
        self.patch_count, self.k, self.B = patches, idx.shape[1], B.contiguous()
        self.idx = idx.int().contiguous()
        self.slots = self.idx.flatten().argsort(stable=True)
        if self.slots.numel() <= torch.iinfo(torch.int32).max:
            self.slots = self.slots.int()
        kind = "int" if self.slots.dtype == torch.int32 else "long long"
        self.source = _SRC.replace("BLOCK_SIZE", str(_BATCH)).replace("SLOT_TYPE", kind)
        counts = torch.bincount(self.idx.flatten(), minlength=patches)
        self.ends = torch.zeros(patches + 1, dtype=torch.long, device=idx.device)
        self.ends[1:] = counts.cumsum(0)
        spans = (counts + _BATCH - 1) // _BATCH
        patch = torch.repeat_interleave(spans)
        offset = torch.arange(len(patch), device=idx.device) - (spans.cumsum(0)-spans)[patch]
        self.jobs = torch.stack((patch, offset), 1).int().contiguous()

    def _reduce(self, values, mode):
        out = torch.zeros((self.patch_count, (4, 2, 1)[mode]), device=values.device, dtype=torch.float64)
        tensors = values.contiguous(), self.B, self.slots, self.ends, self.jobs, out
        if not _launch_ex(self.source, b"project", tensors, (self.k, mode), len(self.jobs), 256):
            raise RuntimeError("CUDA kernel launch failed")
        return out

    def locate(self, Y, inv_mass, z, var):
        moments = self._reduce(Y, 0)
        mass = moments[:, 3]
        inv = torch.where(mass > 1e-12, mass.reciprocal(), inv_mass.double())
        center = moments[:, :2] * inv[:, None]
        z.copy_(center)
        var.copy_((moments[:, 2] * inv - center.square().sum(1)).clamp_min_(0.0))

    def average(self, Y, inv_mass, out):
        out.copy_(self._reduce(Y, 1) * inv_mass[:, None])

    def total(self, x):
        return self._reduce(x, 2)[:, 0]

    def spread(self, patch, out, kept, share):
        tensors = patch.contiguous(), self.idx, self.B, out
        args = len(out), self.k, patch.numel() // self.patch_count, float(kept), float(share)
        if not _launch_ex(self.source, b"from_patches", tensors, args, (len(out)+255)//256, 256):
            raise RuntimeError("CUDA kernel launch failed")
