"""Row-to-patch distance correlation on the device: the global-order force of `optimize_all_rows`."""
from __future__ import annotations

import math

import torch

from ._opt_cuda import _launch_ex
from ._population import _normalize_b_rows, compute_patch_moments_x

_BINS = 1 << 14
_WARP = 64.0

_SRC = r"""
extern "C" __global__ void patch_pull(const float2* __restrict__ Y, const float4* __restrict__ patch,
    const unsigned char* __restrict__ code, const long long* __restrict__ base,
    const int* __restrict__ comp_row, const int* __restrict__ first,
    const float* __restrict__ decode, const float* __restrict__ fit, const float* __restrict__ weight,
    float* __restrict__ out, double* __restrict__ sums, const int N, const float b2, const float root, int parts, int nc) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    const unsigned mask = __ballot_sync(0xffffffffu, i < N);
    if (i >= N) return;
    const int c = comp_row ? comp_row[i] : 0;
    if (c < 0) return;
    const unsigned char* at = code + base[blockIdx.x] + threadIdx.x * 4;
    const float lo = decode[2 * c], step = decode[2 * c + 1];
    const float r0 = sqrtf(b2), a0 = sqrtf(r0);
    const float mean_T = fit[3 * c], slope = fit[3 * c + 1] / root, mean_a = root * (fit[3 * c + 2] + a0) - a0;
    const float2 y = Y[i];
    const int begin = first[c], n = first[c + 1] - begin;
    float gx = 0.f, gy = 0.f, s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    #pragma unroll 2
    for (int block = 0; block < n; block += 4) {
        unsigned cs = *(const unsigned*)(at + 256LL * block);
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            int j = block + jj;
            if (j >= n) continue;
            float4 z = patch[begin + j];
            float dx = y.x - z.x, dy = y.y - z.y, e = fmaxf(dx * dx + dy * dy + z.z, 0.f);
            float r = sqrtf(e + b2), sr = sqrtf(r), a = e / ((r + r0) * (sr + a0)), w = z.w;
            float T = lo + step * (float)((cs >> (8 * jj)) & 255u);
            float g = -0.5f * w * (T - mean_T - slope * (a - mean_a)) / (sr * r);
            gx += g * dx; gy += g * dy;
            s0 += w * a; s1 += w * a * a; s2 += w * T; s3 += w * T * a;
        }
    }
    const float m = (weight ? weight[i] : 1.f) / (float)N;
    out[2 * i] += m * gx; out[2 * i + 1] += m * gy;
    double partial[4] = {s0, s1, s2, s3};
    if (comp_row) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) atomicAdd(sums + 4LL * (nc * (blockIdx.x % parts) + c) + b, partial[b]);
    } else {
        int lane = threadIdx.x % 32;
        #pragma unroll
        for (int k = 16; k; k /= 2) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                double other = __shfl_down_sync(mask, partial[b], k);
                if (lane + k < __popc(mask)) partial[b] += other;
            }
        }
        if (!lane) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) sums[4 * (i / 32) + b] = partial[b];
        }
    }
}
extern "C" __global__ void patch_change(const float2* __restrict__ A, const float2* __restrict__ B, const int* __restrict__ row, const float2* __restrict__ Z, const float* __restrict__ var,
    const float* __restrict__ q, const unsigned char* __restrict__ code, const long long* __restrict__ base, const int* __restrict__ comp_row, const int* __restrict__ first,
    const int* __restrict__ member, const float* __restrict__ decode, const float* __restrict__ fit, const float* __restrict__ weight, float* __restrict__ out, const int n_row, const float b2, const float root) {
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_row) return;
    const int i = row[r], c = comp_row ? comp_row[i] : 0;
    if (c < 0) return;
    const unsigned char* at = code + base[i / 256] + 4 * (i % 256);
    const float lo = decode[2 * c], step = decode[2 * c + 1], mean_T = fit[3 * c], slope = fit[3 * c + 1] / root;
    const float mean = root * (fit[3 * c + 2] + sqrtf(sqrtf(b2)));
    const int begin = first[c], n = first[c + 1] - begin;
    float s = 0.f;
    for (int m = 0; m < n; ++m) {
        const int l = member[begin + m];
        const float ax = A[r].x - Z[l].x, ay = A[r].y - Z[l].y, bx = B[r].x - Z[l].x, by = B[r].y - Z[l].y;
        const float a = sqrtf(sqrtf(fmaxf(ax * ax + ay * ay + var[l], 0.f) + b2)), b = sqrtf(sqrtf(fmaxf(bx * bx + by * by + var[l], 0.f) + b2));
        const float T = lo + step * (float)at[256LL * (m & -4) + (m & 3)] - mean_T;
        s -= q[l] * (b - a) * (T - 0.5f * slope * (a + b - 2.f * mean));
    }
    out[r] += (weight ? weight[i] : 1.f) * s;
}
extern "C" __global__ void regress(const double* __restrict__ m, const double* __restrict__ n_row, float* __restrict__ fit, const int nc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    const double inv = 1.0 / n_row[c], ma = m[4 * c] * inv, ma2 = m[4 * c + 1] * inv, mT = m[4 * c + 2] * inv, mTa = m[4 * c + 3] * inv;
    const double spread = ma2 - ma * ma;
    fit[3 * c] = (float)mT;
    fit[3 * c + 1] = spread <= 1e-10 * fmax(ma2, 1e-24) ? 0.f : (float)((mTa - mT * ma) / spread);
    fit[3 * c + 2] = (float)ma;
}
"""



_CHANGES = r"""
constexpr int OFFERS=COUNT_OFFERS;
extern "C" __global__ void changes(const float2* __restrict__ A, const float2* __restrict__ steps,
    const long long* __restrict__ own, const int* __restrict__ rank,
    const float2* __restrict__ Z, const float* __restrict__ var,
    const float* __restrict__ q, const unsigned char* __restrict__ code, const long long* __restrict__ base,
    const int* __restrict__ comp_row, const int* __restrict__ first,
    const int* __restrict__ member, const float* __restrict__ decode, const float* __restrict__ fit,
    const float* __restrict__ weight, float* __restrict__ out,
    const int n_row, const int n, const int pieces, const float b2, const float root) {
    const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n_row) return;
    const int r=rank[i];
    if (r<0) return;
    const int c=comp_row ? comp_row[i] : 0;
    if (c<0) return;
    const unsigned char* at=code+base[i/256]+4*(i%256);
    const float lo=decode[2*c], step=decode[2*c+1];
    const float mean_T=fit[3*c], slope=fit[3*c+1]/root, mean=root*(fit[3*c+2]+sqrtf(sqrtf(b2)));
    const int begin=first[c], count=first[c+1]-begin;
    float2 B[OFFERS];
    float sum[OFFERS]={};
    #pragma unroll
    for(int t=0;t<OFFERS;t++) {
        const float2 d=steps[(long long)t*pieces+own[r]];
        B[t]=make_float2(__fadd_rn(A[r].x,d.x),__fadd_rn(A[r].y,d.y));
    }
    for (int m=0;m<count;m+=4) {
        const unsigned cs=*(const unsigned*)(at+256LL*m);
        #pragma unroll 1
        for (int j=0;j<4 && m+j<count;j++) {
            const int l=member[begin+m+j];
            const float ax=A[r].x-Z[l].x, ay=A[r].y-Z[l].y;
            const float a=sqrtf(sqrtf(fmaxf(ax*ax+ay*ay+var[l],0.f)+b2));
            const float T=lo+step*(float)((cs>>(8*j))&255u)-mean_T;
            #pragma unroll
            for(int t=0;t<OFFERS;t++) {
                const float bx=B[t].x-Z[l].x, by=B[t].y-Z[l].y;
                const float b=sqrtf(sqrtf(fmaxf(bx*bx+by*by+var[l],0.f)+b2));
                sum[t]-=q[l]*(b-a)*(T-0.5f*slope*(a+b-2.f*mean));
            }
        }
    }
    #pragma unroll
    for(int t=0;t<OFFERS;t++) out[(long long)t*n+r]+=(weight?weight[i]:1.f)*sum[t];
}
"""


class PatchTargets:
    """Standardised targets of every level of the global-order hierarchy, built once and reused in every epoch."""

    @torch.no_grad()
    def __init__(self, X, lm_idx, B_vals, L, w_iso, levels, D_init=None, alpha_pt=None, b2=1.0, block=1 << 22):
        from ._stream import Rows
        self.pool = X.pool if isinstance(X, Rows) else None
        self.N, self.L, self.b2, self.root = len(X), int(L), float(b2), 1.0
        self.is_cuda = X.device.type == "cuda"
        step = max(1, block // self.L)
        self.sums = None if self.is_cuda else torch.empty((self.N, 4), device=X.device)
        dist, q = self._input_distances(X, lm_idx, B_vals, float(w_iso), D_init, alpha_pt, step)
        self.levels = [self._encode(dist, q, lv, step) for lv in levels if lv["n_comp"] > 0]

    def rescaled(self, factor: float) -> None:
        self.root *= factor ** 0.5

    def _input_distances(self, X, lm_idx, B_vals, w_iso, D_init, alpha_pt, step):
        N, L, dev = self.N, self.L, X.device
        if self.is_cuda:
            from ._target_builder import input_moments
            z, v, q = input_moments(X, lm_idx, B_vals, L)
        else:
            z, v, q = compute_patch_moments_x(X, lm_idx, B_vals, L)
        mu = z.float().mean(0, keepdim=True)
        zc = (z.float() - mu).contiguous()
        z2 = zc.square().sum(1) + v.float()
        _addmm = _mm = None
        if not self.is_cuda:
            from ._cpu import addmm_bt as _addmm, mm_bt as _mm
        if D_init is None or alpha_pt is None:
            def dist(a):
                x = X[a:a + step] - mu
                if _addmm is None:
                    return torch.addmm(z2, x, zc.T, alpha=-2.0).add_(x.square().sum(1, keepdim=True)).clamp_min_(0.0).sqrt_(), 1.0 - w_iso
                return _addmm(z2, x, zc, alpha=-2.0).add_(x.square().sum(1, keepdim=True)).clamp_min_(0.0).sqrt_(), 1.0 - w_iso
            return dist, q
        idx, B = lm_idx.long(), _normalize_b_rows(B_vals)
        qs = torch.where(q > 0.0, q, torch.ones_like(q))
        P = torch.zeros(L * L, device=dev, dtype=torch.float64)
        for a in range(0, N, step):
            i, b = idx[a:a + step], B[a:a + step]
            P.index_add_(0, (i[:, :, None] * L + i[:, None]).reshape(-1), (b[:, :, None] * b[:, None] / N).reshape(-1))
        if _mm is None:
            d2 = (D_init.double().square() @ (P.view(L, L) / qs[:, None]).T).contiguous()
        else:
            d2 = _mm(D_init.double().square(), (P.view(L, L) / qs[:, None]).contiguous()).contiguous()
        a_patch = torch.zeros(L, device=dev, dtype=torch.float64).index_add_(0, idx.reshape(-1), (B / N * alpha_pt.double()[:, None]).reshape(-1)) / qs

        def dist(a):
            x = X[a:a + step] - mu
            if _addmm is None:
                A = torch.addmm(z2, x, zc.T, alpha=-2.0).add_(x.square().sum(1, keepdim=True)).clamp_min_(0.0).sqrt_()
            else:
                A = _addmm(z2, x, zc, alpha=-2.0).add_(x.square().sum(1, keepdim=True)).clamp_min_(0.0).sqrt_()
            G = torch.zeros_like(A)
            for s in range(idx.shape[1]):
                G.add_((d2[idx[a:a + step, s]] * B[a:a + step, s:s + 1]).float())
            mix = (0.5 * (alpha_pt[a:a + step].double()[:, None] + a_patch[None])).float()
            return A + mix * (G.clamp_min_(0.0).sqrt_() - A), (1.0 - w_iso) * (1.0 - mix)
        return dist, q

    def _encode(self, dist, q, lv, step):
        N, L, nc, dev, f64 = self.N, self.L, int(lv["n_comp"]), q.device, torch.float64
        row = torch.zeros(N, device=dev, dtype=torch.int32) if lv["cp"] is None else lv["cp"]
        patch = torch.zeros(L, device=dev, dtype=torch.int32) if lv["cl"] is None else lv["cl"]
        patch = torch.where((q > 0.0) & (patch >= 0), patch, torch.full_like(patch, -2)).contiguous()
        on = patch >= 0
        qc = torch.zeros(nc, device=dev, dtype=f64).index_add_(0, patch[on].long(), q[on])
        qn = torch.zeros(L, device=dev, dtype=f64)
        qn[on] = q[on] / qc[patch[on].long()]
        n_row = torch.bincount(row[row >= 0].long(), minlength=nc).double()
        used = (n_row > 0) & (qc > 0)

        if self.is_cuda:
            from ._target_builder import pass_over
            row, patch = row.int().contiguous(), patch.int().contiguous()
            shared = dist, step, row, patch, qn.float().contiguous(), _BINS, _WARP
            lo = torch.full((nc,), float("inf"), device=dev)
            hi = torch.zeros(nc, device=dev)
            pass_over(*shared, 0, lo=lo, hi=hi)
            lo = torch.where(used, lo, torch.zeros_like(lo))
            bounds = lo, _WARP / (hi - lo).clamp_min(1e-12)
            H = torch.zeros(nc * _BINS, device=dev, dtype=f64)
            m1, m2 = torch.zeros(nc, device=dev, dtype=f64), torch.zeros(nc, device=dev, dtype=f64)
            pass_over(*shared, 1, bounds=bounds, hist=H, totals=(m1, m2))
            n1 = n_row.clamp_min(1.0)
            m1 /= n1
            sd_root = (m2 / n1 - m1 * m1).clamp_min(0.0).sqrt()
            H = H.view(nc, _BINS) / n1[:, None]
            below = H.cumsum(1) - H
            sd_rank = (H * ((below - 0.5) * (below - 0.5 + H) + H * H / 3.0)).sum(1).clamp_min(0.0).sqrt()

            def inv(sd):
                return torch.where(sd > 1e-9, 1.0 / sd.clamp_min(1e-9), torch.zeros_like(sd)).float()
            i_root, i_rank, m1f, belowf, Hf = inv(sd_root), inv(sd_rank), m1.float(), below.float().view(-1), H.float().view(-1)
            table = belowf, Hf, i_rank, i_root, m1f
            t1, t2 = torch.zeros(nc, device=dev, dtype=f64), torch.zeros(nc, device=dev, dtype=f64)
            t_lo, t_hi = torch.full((nc,), float("inf"), device=dev), torch.full((nc,), -float("inf"), device=dev)
            pass_over(*shared, 2, bounds=bounds, table=table, totals=(t1, t2), lo=t_lo, hi=t_hi)
            t_lo, t_hi = torch.where(used, t_lo, torch.zeros_like(t_lo)), torch.where(used, t_hi, torch.zeros_like(t_hi))
            width = (t_hi - t_lo).clamp_min(1e-12) / 255.0
            size = torch.bincount(patch[on], minlength=nc)
            first = torch.zeros(nc + 1, device=dev, dtype=torch.int64)
            first[1:] = size.cumsum(0)
            member = on.nonzero().squeeze(1)
            member = member[patch[member].argsort(stable=True)]
            slot = torch.zeros(L, device=dev, dtype=torch.int64)
            slot[member] = torch.arange(len(member), device=dev) - first[patch[member].long()]
            per_row = torch.zeros((N + 255) // 256 * 256, device=dev, dtype=torch.int32)
            per_row[:N] = torch.where(row >= 0, size[row.clamp_min(0).long()], 0)
            per_block = ((per_row.view(-1, 256).amax(1).long() + 3) // 4) * (256 * 4)
            base = per_block.cumsum(0) - per_block
            count = int(per_block.sum())
            code = torch.zeros(count, device=dev, dtype=torch.uint8) if self.pool is None else self.pool.host((count,), torch.uint8)
            pass_over(*shared, 3, bounds=bounds, table=table, layout=(t_lo, width, slot, base, code))
            t1 /= n1
            i_T = inv((t2 / n1 - t1 * t1).clamp_min(0.0).sqrt()).double()
            decode = torch.stack([(t_lo - t1) * i_T, width * i_T], 1).float().contiguous()
            weight = None if lv["pt_w"] is None else lv["pt_w"].reshape(-1).contiguous()
            return {"code": code, "base": base, "row": None if lv["cp"] is None else row, "first": first.to(torch.int32),
                    "member": member.to(torch.int32), "q": qn.float().contiguous(), "decode": decode, "weight": weight,
                    "n_row": n1, "nc": nc, "fit": torch.zeros((nc, 3), device=dev), "fresh": False}

        def blocks():
            for a in range(0, N, step):
                c = row[a:a + step].long()
                ok = (patch[None] == c[:, None]) & (c >= 0)[:, None]
                yield a, c.clamp_min(0), ok

        def total(c, x):
            return torch.zeros(nc, device=dev, dtype=f64).index_add_(0, c, x.double().sum(1))
        qf = qn.float()[None]
        lo = torch.full((nc,), float("inf"), device=dev)
        hi = torch.zeros(nc, device=dev)
        for a, c, ok in blocks():
            A, _ = dist(a)
            lo.scatter_reduce_(0, c, torch.where(ok, A, torch.full_like(A, float("inf"))).amin(1), "amin")
            hi.scatter_reduce_(0, c, torch.where(ok, A, torch.zeros_like(A)).amax(1), "amax")
        lo = torch.where(used, lo, torch.zeros_like(lo))
        scale = _WARP / (hi - lo).clamp_min(1e-12)

        def warp(A, c):
            return torch.log1p((A - lo[c][:, None]).clamp_min_(0.0) * scale[c][:, None]).mul_((_BINS - 1) / math.log1p(_WARP))
        H = torch.zeros(nc * _BINS, device=dev, dtype=f64)
        m1, m2 = torch.zeros(nc, device=dev, dtype=f64), torch.zeros(nc, device=dev, dtype=f64)
        for a, c, ok in blocks():
            A, _ = dist(a)
            w = qf * ok
            m1 += total(c, w * A.sqrt())
            m2 += total(c, w * A)
            H.index_add_(0, (c[:, None] * _BINS + warp(A, c).long().clamp_(0, _BINS - 1)).reshape(-1), w.reshape(-1).double())
        n1 = n_row.clamp_min(1.0)
        m1 /= n1
        sd_root = (m2 / n1 - m1 * m1).clamp_min(0.0).sqrt()
        H = H.view(nc, _BINS) / n1[:, None]
        below = H.cumsum(1) - H
        sd_rank = (H * ((below - 0.5) * (below - 0.5 + H) + H * H / 3.0)).sum(1).clamp_min(0.0).sqrt()

        def inv(sd):
            return torch.where(sd > 1e-9, 1.0 / sd.clamp_min(1e-9), torch.zeros_like(sd)).float()
        i_root, i_rank, m1f, belowf, Hf = inv(sd_root), inv(sd_rank), m1.float(), below.float().view(-1), H.float().view(-1)

        def target(a, c):
            A, h = dist(a)
            u = warp(A, c)
            b = u.long().clamp_(0, _BINS - 1)
            f = c[:, None] * _BINS + b
            rank = (belowf[f] + Hf[f] * (u - b).clamp_(0.0, 1.0) - 0.5) * i_rank[c][:, None]
            return (1.0 - h) * (A.sqrt() - m1f[c][:, None]) * i_root[c][:, None] + h * rank
        t1, t2 = torch.zeros(nc, device=dev, dtype=f64), torch.zeros(nc, device=dev, dtype=f64)
        t_lo, t_hi = torch.full((nc,), float("inf"), device=dev), torch.full((nc,), -float("inf"), device=dev)
        for a, c, ok in blocks():
            T = target(a, c)
            t_lo.scatter_reduce_(0, c, torch.where(ok, T, t_lo.new_tensor(float("inf"))).amin(1), "amin")
            t_hi.scatter_reduce_(0, c, torch.where(ok, T, t_hi.new_tensor(-float("inf"))).amax(1), "amax")
            T = torch.where(ok, T, T.new_zeros(()))
            t1 += total(c, qf * T)
            t2 += total(c, qf * T * T)
        t_lo, t_hi = torch.where(used, t_lo, torch.zeros_like(t_lo)), torch.where(used, t_hi, torch.zeros_like(t_hi))
        width = (t_hi - t_lo).clamp_min(1e-12) / 255.0
        size = torch.bincount(patch[on], minlength=nc)
        first = torch.zeros(nc + 1, device=dev, dtype=torch.int64)
        first[1:] = size.cumsum(0)
        member = on.nonzero().squeeze(1)
        member = member[patch[member].argsort(stable=True)]
        slot = torch.zeros(L, device=dev, dtype=torch.int64)
        slot[member] = torch.arange(len(member), device=dev) - first[patch[member].long()]
        per_row = torch.zeros((N + 255) // 256 * 256, device=dev, dtype=torch.int32)
        per_row[:N] = torch.where(row >= 0, size[row.clamp_min(0).long()], 0)
        per_block = per_row.view(-1, 256).amax(1).long() * 256
        base = per_block.cumsum(0) - per_block
        code = torch.zeros(int(per_block.sum()), device=dev, dtype=torch.uint8)
        for a, c, ok in blocks():
            u = ((target(a, c) - t_lo[c][:, None]) / width[c][:, None]).round_().clamp_(0, 255).to(torch.uint8)
            i, l = ok.nonzero(as_tuple=True)
            r = i + a
            code[base[r // 256] + 256 * slot[l] + r % 256] = u[i, l]
        t1 /= n1
        i_T = inv((t2 / n1 - t1 * t1).clamp_min(0.0).sqrt()).double()
        decode = torch.stack([(t_lo - t1) * i_T, width * i_T], 1).float().contiguous()
        weight = torch.ones(N, device=dev) if lv["pt_w"] is None else lv["pt_w"].reshape(-1).contiguous()
        return {"code": code, "base": base, "row": row.contiguous(), "first": first.to(torch.int32), "member": member.to(torch.int32),
                "q": qn.float().contiguous(), "decode": decode, "weight": weight, "n_row": n1, "nc": nc,
                "fit": torch.zeros((nc, 3), device=dev), "fresh": False}

    @torch.no_grad()
    def __call__(self, Y: torch.Tensor, Z: torch.Tensor, var: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for lv in self.levels:
            if not lv["fresh"]:
                self._pass(lv, Y, Z, var, torch.empty_like(out))
        out.zero_()
        for lv in self.levels:
            self._pass(lv, Y, Z, var, out, self.root)
        self.root = 1.0
        return out

    @staticmethod
    def _table(lv):
        return tuple(lv[key] for key in ("q", "code", "base", "row", "first", "member", "decode", "fit", "weight"))

    @torch.no_grad()
    def change(self, A: torch.Tensor, B: torch.Tensor, row: torch.Tensor, Z: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(len(row), device=A.device)
        for lv in self.levels:
            if not _launch_ex(_SRC, b"patch_change", (A, B, row, Z, var, *self._table(lv), out),
                              (len(row), self.b2, self.root), (len(row) + 255) // 256, 256, fast_math=True):
                raise RuntimeError("CUDA kernel launch failed")
        return out

    @torch.no_grad()
    def trials(self, A: torch.Tensor, steps: torch.Tensor, own: torch.Tensor, row: torch.Tensor, Z: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        """One energy change for every (proposal, moving row), in proposal order."""
        offers, pieces = steps.shape[:2]
        out = torch.zeros((offers, len(row)), device=A.device)
        rank = torch.full((self.N,), -1, device=A.device, dtype=torch.int32)
        rank[row.long()] = torch.arange(len(row), dtype=torch.int32, device=A.device)
        source = _CHANGES.replace("COUNT_OFFERS", str(offers))
        for lv in self.levels:
            args = A, steps, own, rank, Z, var, *self._table(lv), out
            if not _launch_ex(source, b"changes", args,
                              (self.N, len(row), pieces, self.b2, self.root), (self.N + 255) // 256, 256, fast_math=True):
                raise RuntimeError("CUDA kernel launch failed")
        return out

    def _pass(self, lv, Y, Z, var, out, root: float = 1.0) -> None:
        nc = lv["nc"]
        if self.is_cuda:
            whole = lv["row"] is None
            parts = (self.N + 31) // 32 if whole else (((self.N + 255) // 256) + nc - 1) // nc
            sums = torch.zeros((parts, nc, 4), device=Y.device, dtype=torch.float64)
            patch = torch.cat((Z, var[:, None], lv["q"][:, None]), 1)[lv["member"]].float().contiguous()
            table = tuple(lv[key] for key in ("code", "base", "row", "first", "decode", "fit", "weight"))
            if not _launch_ex(_SRC, b"patch_pull", (Y, patch, *table, out, sums), (self.N, self.b2, root, parts, nc),
                              (self.N + 255) // 256, 256, fast_math=True):
                raise RuntimeError("CUDA kernel launch failed")
            total = sums.sum(0)
            if not _launch_ex(_SRC, b"regress", (total, lv["n_row"], lv["fit"]), (nc,), (nc + 255) // 256, 256, fast_math=True):
                raise RuntimeError("CUDA kernel launch failed")
        else:
            if not _launch_ex(_SRC, b"patch_pull", (Y, Z, var, *self._table(lv), out, self.sums), (self.N, self.b2, root),
                              (self.N + 255) // 256, 256, fast_math=True):
                raise RuntimeError("CUDA kernel launch failed")
            total = torch.zeros((nc, 4), device=Y.device, dtype=torch.float64)
            ok = nc > 512 or _launch_ex(_SRC, b"component_sums", (self.sums, lv["row"], total), (self.N, nc), (self.N + 255) // 256, 256, fast_math=True)
            if nc > 512:
                for a in range(0, self.N, 1 << 22):
                    total.index_add_(0, lv["row"][a:a + (1 << 22)].clamp_min(0), self.sums[a:a + (1 << 22)].double())
            if not (ok and _launch_ex(_SRC, b"regress", (total, lv["n_row"], lv["fit"]), (nc,), (nc + 255) // 256, 256, fast_math=True)):
                raise RuntimeError("CUDA kernel launch failed")
        lv["fresh"] = True
