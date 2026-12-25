"""CUDA selection of mates in the same random teams and inverted lists.

A row's candidates are the intersection of a contiguous ticket interval
with the same list prefix the serial search would visit. For dense lists
we can rule out non-winners by the same byte enclosures as in the main
near-neighbour graph. Sparse lists simply enumerate that intersection.
Survivors are scored in original column order, then compared by (float
sum of squares, list visit order, ticket). A full queue retries the same
rows in halves; even a single job can use the scalar traversal.
"""
from __future__ import annotations

import math

import torch

from ._affine import AffineRows
from ._opt_cuda import _launch_ex
from ._screen import _BYTES, supported


_SCALAR = r"""
__device__ __forceinline__ float read_val(const void* X,const double* shift,const double* factor,int d,int row,int t){
    long long j=(long long)row*d+t;
    if(!shift)return ((const float*)X)[j];
    unsigned short h=((const unsigned short*)X)[j];float a;asm volatile("cvt.f32.f16 %0,%1;":"=f"(a):"h"(h));
    return (float)(((double)a-shift[t])*factor[0]);
}
// The s nearest team mates of row i in the inverted lists nearest to its own, until these hold `enough` rows. Tickets are a random numbering of all rows, a team is a range of
// tickets, and member holds the rows of every list by ascending ticket. A place without a mate gets i itself: such a link exerts no force.
extern "C" __global__ void team_mates(const void* X, const double* shift, const double* factor, const int* __restrict__ list, const int* __restrict__ start, const int* __restrict__ near,
    const int* __restrict__ member, const int* __restrict__ member_ticket, int* __restrict__ to,
    const int N, const int D, const int n_near, const int first, const float enough, const int n_team, const int s, const int offset, const int m, int begin, int end_row) {
    const long long r = begin + (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= end_row) return;
    const long long i = member[r];                       // neighbouring threads: rows of one list and mostly of one team, which read the same candidates
    float best[64];
    int id[64];
    for (int a = 0; a < s; ++a) { best[a] = __int_as_float(0x7f800000); id[a] = (int)i; }
    const long long team = (long long)member_ticket[r] * n_team / N;
    const int lo = (int)((team * N + n_team - 1) / n_team), hi = (int)(((team + 1) * N + n_team - 1) / n_team);
    float seen = 0.f;
    for (int a = 0; a < n_near && (a < first || seen < enough); ++a) {
        const int l = near[(long long)list[i] * n_near + a], end = start[l + 1];
        seen += (float)(end - start[l]);
        int p = start[l], q = end;
        while (p < q) { const int mid = p + (q - p) / 2; if (member_ticket[mid] < lo) p = mid + 1; else q = mid; }
        for (; p < end && member_ticket[p] < hi; ++p) {
            const int c = member[p];
            if (c == i) continue;
            float d = 0.f;
            for (int b = 0; b < D; ++b) { const float e = read_val(X,shift,factor,D,i,b) - read_val(X,shift,factor,D,c,b); d = __fmaf_rn(e,e,d); }
            if (d >= best[s - 1]) continue;
            int b = s - 1;
            for (; b > 0 && best[b - 1] > d; --b) { best[b] = best[b - 1]; id[b] = id[b - 1]; }
            best[b] = d; id[b] = c;
        }
    }
    for (int a = 0; a < s; ++a) to[i * m + offset + a] = id[a];
}
"""


_SCREEN = _BYTES + _SCALAR + r"""
__device__ __forceinline__ int rank_low(const int* sorted,int a,int b,int v){
    while(a<b){int m=a+(b-a)/2;if(sorted[m]<v)a=m+1;else b=m;}return a;
}

constexpr int STRIPES=NSUB, KEEP=NCACHED;
template<bool REPORT> __device__ __forceinline__ void sweep(const int2* __restrict__ z,const float4* __restrict__ bound,
    const int* __restrict__ list,const int* __restrict__ start,const int* __restrict__ near,const int* __restrict__ member,
    const int* __restrict__ mt,const int2* __restrict__ jobs, float* __restrict__ rad, int* __restrict__ count,
    int2* __restrict__ output, unsigned long long* next, int capacity, int begin, int N,int D,int n_near,int first,float enough,int n_team,int s,int off,int stride,int njobs,int chunks){
    int task=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;if(task>=njobs)return;
    int lane=threadIdx.x%32,group=lane/4,sub=lane%4;
    int2 seg=jobs[task];int R=seg.x,stop=seg.y;int l0=list[member[R]];
    long long team=(long long)mt[R]*n_team/N;
    int lo=(int)((team*N+n_team-1)/n_team),hi=(int)(((team+1)*N+n_team-1)/n_team);
    int q[2];int2 cache[2][KEEP];float4 x[2];int nh[2]={};float best[2][STRIPES];
    #pragma unroll
    for(int m=0;m<2;m++){
        int i=R+group+8*m;q[m]=i<stop?i:-1;int r=max(q[m],0);x[m]=bound[r];
        #pragma unroll
        for(int t=0;t<KEEP;t++)if (t<chunks) cache[m][t]=z[address(r,t,sub,chunks)];
        if(REPORT){
            float h=__fmaf_ru(x[m].x,rad[max(0,r-begin)],x[m].y);
            float extra=__fmul_ru(__fadd_ru(h,x[m].y),rad[max(0,r-begin)]);
            x[m].w=__fmaf_rd(-0.5f,extra,x[m].w);
            x[m].z=h;
        }else{
            x[m].y=__fdiv_ru(x[m].y,x[m].x);x[m].w=__fdiv_ru(1.f,x[m].x);
            #pragma unroll
            for(int k=0;k<STRIPES;k++)best[m][k]=__int_as_float(0x7f800000);
        }
    }
    float seen=0.f;
    for(int a=0;a<n_near && (a<first || seen<enough);a++){
        int li=near[(long long)l0*n_near+a],left=start[li],right=start[li+1];seen+=(float)(right-left);
        int b=rank_low(mt,left,right,lo);if(b==right||mt[b]>=hi)continue;
        int end=rank_low(mt,b,right,hi);
        for(int j=b&-8;j<end;j+=32){
            int d[4][4]={};
            #pragma unroll
            for(int t=0;t<KEEP;t++) if(t<chunks){
                #pragma unroll
                for(int u=0;u<4;u++){
                    int r=min(j+u*8+group,end-1);product(d[u],cache[0][t],cache[1][t],z[address(r,t,sub,chunks)]);
                }
            }
            #pragma unroll 1
            for(int t=KEEP;t<chunks;t++){
                int2 xx=z[address(max(0,q[0]),t,sub,chunks)],yy=z[address(max(0,q[1]),t,sub,chunks)];
                #pragma unroll
                for(int u=0;u<4;u++){
                    int r=min(j+u*8+group,end-1);product(d[u],xx,yy,z[address(r,t,sub,chunks)]);
                }
            }
            #pragma unroll
            for(int u=0;u<4;u++){
                #pragma unroll
                for(int o=0;o<2;o++){
                    int r=j+u*8+sub*2+o;float4 y=bound[min(r,end-1)];
                    if(!REPORT){y.w=__fdiv_ru(1.f,y.x);y.y=__fmul_ru(y.y,y.w);}
                    #pragma unroll
                    for(int m=0;m<2;m++){
                        if(q[m]<0||r<b||r>=end||r==q[m])continue;
                        int dot=d[u][2*m+o];
                        if(!REPORT){
                            float h=__fmaf_ru(x[m].x,y.z,__fmaf_ru(x[m].z,y.x,-__int2float_rd(dot)));
                            float v=__fmul_ru(__fmul_ru(2.f*h,y.w),x[m].w);
                            float ub=__fadd_ru(__fsqrt_ru(v),__fadd_ru(y.y,x[m].y));
                            int slot=(2*u+o)%STRIPES;
                            best[m][slot]=fminf(best[m][slot],ub);
                        }else{
                            float cut=__fmaf_rd(-x[m].z,y.y,__fmaf_rd(x[m].x,y.w,__fmul_rd(x[m].w,y.x)));
                            if(!(cut>__int2float_ru(dot))) {
                                nh[m]++;
                                unsigned long long p=atomicAdd(next,1ull);
                                if(p<capacity)output[p]=make_int2(q[m]-begin,r);
                            }
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for(int m=0;m<2;m++){
        if(!REPORT){
            if(q[m]>=0){
                #pragma unroll
                for(int h=0;h<STRIPES;h++)rad[(((long long)q[m]-begin)*4+sub)*STRIPES+h]=best[m][h];
            }
        }else{
            int n=nh[m];n+=__shfl_xor_sync(FULL,n,2);n+=__shfl_xor_sync(FULL,n,1);
            if(!sub&&q[m]>=0)count[q[m]-begin]=n;
        }
    }
}
#define ENTRY(name,v) extern "C" __global__ void name(const int2* z,const float4* bound,const int* list,const int* start,const int* near, \
    const int* member,const int* mt,const int2* jobs,float* rad,int* count,int2* output,unsigned long long* next,int capacity,int begin, \
    int N,int D,int n_near,int first,float enough,int n_team,int s,int off,int stride,int njobs,int chunks){ \
    sweep<v>(z,bound,list,start,near,member,mt,jobs,rad,count,output,next,capacity,begin,N,D,n_near,first,enough,n_team,s,off,stride,njobs,chunks);}
ENTRY(wit,false)
ENTRY(hit,true)

extern "C" __global__ void active(const int* start,const int* near,int* end,int L,int m,int first,float enough){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=L)return;
    int n=0;float seen=0.f;
    while(n<m && (n<first||seen<enough)){
        int a=near[(long long)i*m+n++];seen+=(float)(start[a+1]-start[a]);
    }end[i]=n;
}
// For a short team, enumerate its rows in ticket order and use the inverse
// map of ordered neighbour lists to recover the exact reference order.
extern "C" __global__ void sparse(const int* list,const int* start,const int* near,const int* member,const int* mt,const int* inv,
    const short* rank,const int* nvisit,int* count,int2* output,unsigned long long* next,int cap,int begin,int rows,int N,int nt,int L,int m){
    int r=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;if(r>=rows)return;
    int i=begin+r,home=list[member[i]],lane=threadIdx.x%32,nv=nvisit[home];
    long long team=(long long)mt[i]*nt/N;
    int lo=(int)((team*N+nt-1)/nt),hi=(int)(((team+1)*N+nt-1)/nt);
    int nn=0;
    if(hi-lo < (long long)nv*(32-__clz(N/L))){
        const short* ranks=rank+(long long)home*L;
        for(int a=lo+lane;a<hi;a+=32){
            int j=inv[a];if(i==j||ranks[list[member[j]]]>=nv)continue;
            unsigned long long p=atomicAdd(next,1ull);if(p<cap)output[p]=make_int2(r,j);nn++;
        }
    }else{
        for(int a=lane;a<nv;a+=32){
            int l=near[(long long)home*m+a],b=start[l],e=start[l+1];
            for(int j=rank_low(mt,b,e,lo);j<e&&mt[j]<hi;j++)if(j!=i){
                unsigned long long p=atomicAdd(next,1ull);if(p<cap)output[p]=make_int2(r,j);nn++;
            }
        }
    }
    for(int j=16;j;j/=2)nn+=__shfl_xor_sync(FULL,nn,j);
    if(!lane)count[r]=nn;
}

constexpr int H=BLOCK;
extern "C" __global__ void direct(const void* X,const double* shift,const double* factor,const int* member,const int2* pairs,
     const int* end,int* step,int2* scores,int n,int begin,int d){
    __shared__ float diff[128][H+1];
    int id=blockIdx.x*blockDim.x+threadIdx.x;int t=threadIdx.x;
    int2 match=pairs[min(id,n-1)];int i=member[match.x+begin],j=member[match.y];
    float s=0.f;
    for(int a=0;a<d;a+=H){
        int b=a+t%H;
        #pragma unroll 4
        for(int p=0;p<H;p++){
            int u=__shfl_sync(0xffffffffu,i,p,H),v=__shfl_sync(0xffffffffu,j,p,H);
            float delta=b<d?read_val(X,shift,factor,d,u,b)-read_val(X,shift,factor,d,v,b):0.f;
            diff[t/H*H+p][t%H]=delta;
        }
        __syncwarp();
        #pragma unroll
        for(int p=0;p<H;p++)s=__fmaf_rn(diff[t][p],diff[t][p],s);
        __syncwarp();
    }
    if(id<n){
        int p=(match.x?end[match.x-1]:0)+atomicAdd(step+match.x,1);
        scores[p]=make_int2(__float_as_int(s),match.y);
    }
}
constexpr int S=NSLOT, GROUP=PICK;
extern "C" __global__ void pick(const int2* scores,const int* ends,const int* member,const int* list,const short* rank,
    int* out,int first,int n,int L,int stride,int off,int need){
    int r=blockIdx.x*(blockDim.x/GROUP)+threadIdx.x/GROUP;
    unsigned mask=__ballot_sync(FULL,r<n);if(r>=n)return;
    int i=member[first+r],lane=threadIdx.x%GROUP,lo=r?ends[r-1]:0,hi=ends[r];const short* seq=rank+(long long)list[i]*L;
    float best[S]; int h[S],idx[S];
    #pragma unroll
    for(int j=0;j<S;j++){best[j]=__int_as_float(0x7f800000);h[j]=0x7fffffff;idx[j]=first+r;}
    for(int u=lo+lane;u<hi;u+=GROUP){
        int2 x=scores[u];float d=__int_as_float(x.x);int j=x.y;if(!isfinite(d)||d>best[S-1])continue;
        int l=seq[list[member[j]]];
        #pragma unroll
        for(int t=0;t<S;t++)if(d<best[t]||(d==best[t]&&(l<h[t]||(l==h[t]&&j<idx[t])))){
            float od=best[t];int ol=h[t],oj=idx[t];best[t]=d;h[t]=l;idx[t]=j;d=od;l=ol;j=oj;
        }
    }
    for(int p=0;p<need;p++){
        float a=best[0];int b=h[0],c=idx[0];
        #pragma unroll
        for(int k=GROUP/2;k;k/=2){
            float d=__shfl_xor_sync(mask,a,k,GROUP);int l=__shfl_xor_sync(mask,b,k,GROUP),j=__shfl_xor_sync(mask,c,k,GROUP);
            if(d<a||(d==a&&(l<b||(l==b&&j<c)))){a=d;b=l;c=j;}
        }
        if(lane==p%GROUP)out[(long long)i*stride+off+p]=member[c];
        if(idx[0]==c){
            #pragma unroll
            for(int j=0;j<S-1;j++){best[j]=best[j+1];h[j]=h[j+1];idx[j]=idx[j+1];}
            best[S-1]=__int_as_float(0x7f800000);h[S-1]=0x7fffffff;idx[S-1]=first+r;
        }
    }
}
"""


# Queue and thread-block shapes affect storage and traffic only.
_CAPACITY = 1 << 24
_THREADS = 128
_FRAGMENT = 16
_GROUP = 8


def _run(source, name, tensors, scalars, threads):
    if threads and not _launch_ex(source, name, tensors, scalars, (threads + _THREADS-1) // _THREADS, _THREADS):
        raise RuntimeError("CUDA kernel launch failed")


def _jobs(table, teams):
    """Subdivide each (list, team) run into 16-query matrix fragments."""
    labels, _, _, member, ticket = table
    key = labels[member].long()*teams + torch.div(ticket.long()*teams, len(labels), rounding_mode="floor")
    size = torch.unique_consecutive(key, return_counts=True)[1]
    del key
    end = size.cumsum(0)
    count = (size+_FRAGMENT-1) // _FRAGMENT
    group = torch.repeat_interleave(count)
    column = torch.arange(len(group), device=labels.device) - (count.cumsum(0)-count)[group]
    return torch.stack(((end-size)[group]+column*_FRAGMENT, end[group]), 1).int().contiguous()


def _radius(upper, s, d):
    # Each finite entry witnesses a different candidate. Enlarge the bound
    # for both sides of a comparison in the serial float sum of squares:
    # subtraction, d positive FMAs and potential underflow in the sum.
    r = upper.kthvalue(s, 1).values
    eps = (d+8)*torch.finfo(torch.float32).eps
    tiny = math.sqrt((d+8)*torch.finfo(torch.float32).tiny)
    bound = ((r.double()+2*tiny)/(1.-eps)).float()
    return torch.nextafter(bound, torch.full_like(bound, math.inf))


def mates(X, table, to, levels):
    n, d = X.shape
    dev = X.device
    labels, ptr, near, member, ticket = table
    size, m = near.shape
    s = to.shape[1] // len(levels)
    data = (X.raw, X.shift, X.factor) if isinstance(X, AffineRows) else (X, None, None)

    def scalar(sc, a, b):
        _run(_SCALAR, b"team_mates", (*data, *table, to), (*sc, a, b), b-a)

    # One matrix strip has 32 columns, so cannot witness more than 32
    # distinct mates. The scalar order statistic supports the whole shell.
    if s > 32 or not supported(n, d, dev) or size > torch.iinfo(torch.int16).max:
        for sc in levels:
            scalar(sc, 0, n)
        return

    chunks = (d+31)//32
    pitch = chunks*32
    # In one 32-column strip, each of four lanes owns eight columns.
    stripes = 8
    source = (_SCREEN.replace("NSUB", str(stripes)).replace("NCACHED", str(_FRAGMENT))
              .replace("BLOCK", str(_FRAGMENT)).replace("NSLOT", str(max(s, _GROUP))).replace("PICK", str(_GROUP)))

    def run(name, arrays, scalars, count):
        _run(source, name, arrays, scalars, count)

    inv = torch.empty_like(ticket)
    inv[ticket] = torch.arange(n, device=dev, dtype=torch.int32)
    rank = torch.full((size, size), m, device=dev, dtype=torch.int16)
    rank.scatter_(1, near.long(), torch.arange(m, dtype=torch.int16, device=dev).expand(size, m))
    active = torch.empty(size, device=dev, dtype=torch.int32)
    cap = min(_CAPACITY, n*32)
    queue = torch.empty((cap, 2), device=dev, dtype=torch.int32)
    pos = torch.empty(1, device=dev, dtype=torch.long)
    code = meta = None

    def encode():
        z = torch.empty((n+(-n)%8, pitch), device=dev, dtype=torch.int8)
        bound = torch.empty((n, 4), device=dev)
        step = max(1, (1 << 24) // pitch)
        zero = torch.zeros(pitch, device=dev)
        origin = torch.zeros(min(n, step), device=dev, dtype=torch.int32)
        for a in range(0, n, step):
            x = X[member[a:a+step].long()]
            x = torch.nn.functional.pad(x, (0, pitch-d)) if pitch>d else x
            run(b"encode", (x, zero, None, origin, None, z, bound), (len(x), a, chunks), 4*len(x))
        return z, bound

    for sc in levels:
        first, enough, teams, off = sc[3], sc[4], sc[5], sc[7]
        # If even the average list holds less than one ticket from a team,
        # enumerate directly rather than multiplying largely empty tiles.
        dense = teams*size <= n
        if dense:
            if code is None:
                code, meta = encode()
            jobs = _jobs(table, teams)
            total, step = len(jobs), max(1, cap // (32*_FRAGMENT))
            starts = list(range(0, total, step))
            edges = jobs[::step, 0].tolist() + [n]
        else:
            code = meta = jobs = None
            run(b"active", (ptr, near, active), (size, m, first, enough), size)
            total, step = n, max(1, cap // 32)
            starts = list(range(0, n, step))
            edges = starts + [n]

        def visit(a, b, lo, hi, radius=None):
            count = torch.empty(hi-lo, device=dev, dtype=torch.int32)
            pos.zero_()
            if dense:
                shared = (code, meta, *table, jobs[a:b])
                args = (cap, lo, *sc, b-a, chunks)
                if radius is None:
                    upper = torch.empty((hi-lo, 4*stripes), device=dev)
                    run(b"wit", (*shared, upper, None, None, None), args, (b-a)*32)
                    radius = _radius(upper, s, d)
                    del upper
                run(b"hit", (*shared, radius, count, queue, pos), args, (b-a)*32)
            else:
                run(b"sparse", (*table, inv, rank, active, count, queue, pos),
                    (cap, lo, hi-lo, n, teams, size, m), (hi-lo)*32)
            length = int(pos)
            if length > cap:
                if b-a == 1:
                    scalar(sc, lo, hi)
                    return
                mid = (a+b)//2
                j = int(jobs[mid, 0]) if dense else mid
                visit(a, mid, lo, j, radius[:j-lo] if dense else None)
                visit(mid, b, j, hi, radius[j-lo:] if dense else None)
                return
            ends = count.cumsum(0, dtype=torch.int32)
            scores = torch.empty((length, 2), device=dev, dtype=torch.int32)
            run(b"direct", (*data, member, queue, ends, count.zero_(), scores), (length, lo, d), length)
            run(b"pick", (scores, ends, member, labels, rank, to),
                (lo, hi-lo, size, to.shape[1], off, s), (hi-lo)*_GROUP)

        for i, a in enumerate(starts):
            visit(a, min(a+step, total), edges[i], edges[i+1])
        del visit, jobs
