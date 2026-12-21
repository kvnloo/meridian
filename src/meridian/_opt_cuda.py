"""Fused CUDA kernels for MERIDIAN GPU optimization loop (attraction, CIC mesh, LMC, Jacobs, Adam)."""
from __future__ import annotations

import ctypes
import numpy as np
import torch

from ._cuda import _checked, _compiled


_CUDA_DRIVER = None
_CUDA_UNAVAILABLE = False
_KERNEL_CACHE: dict[tuple[int, str, bytes, bool], object] = {}


def _get_driver():
    global _CUDA_DRIVER, _CUDA_UNAVAILABLE
    if _CUDA_DRIVER is not None:
        return _CUDA_DRIVER
    if _CUDA_UNAVAILABLE:
        return None
    try:
        from cuda.bindings import driver, nvrtc  # noqa: F401
        _CUDA_DRIVER = driver
        return driver
    except ImportError:
        _CUDA_UNAVAILABLE = True
        return None


def _launch_ex(source, name, tensors, scalars, blocks, threads, *, fast_math=False):
    """Launch CUDA kernel accepting int, float, or ctypes scalar arguments."""
    driver = _get_driver()
    if driver is None:
        return False
    dev = tensors[0].device
    dev_idx = dev.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    kkey = (dev_idx, source, name, fast_math)
    kernel = _KERNEL_CACHE.get(kkey)
    if kernel is None:
        with torch.cuda.device(dev):
            _, kernel = _compiled(dev_idx, source, name, fast_math)
        _KERNEL_CACHE[kkey] = kernel
    args = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
    for s in scalars:
        if isinstance(s, ctypes._SimpleCData):
            args.append(s)
        elif isinstance(s, float):
            args.append(ctypes.c_float(s))
        else:
            args.append(ctypes.c_int(s))
    arr_t = ctypes.c_void_p * len(args)
    ptrs = arr_t(*(ctypes.addressof(a) for a in args))
    with torch.cuda.device(dev):
        stream = torch.cuda.current_stream(dev).cuda_stream
        _checked(driver.cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0,
                                       stream, ctypes.addressof(ptrs), 0))
    return True


_CSR_ATT_2D_SRC = r"""
extern "C" __global__ void csr_att_2d(
    const float* Y, const long long* indptr, const int* indices, const float* weights,
    float* out, const int N, const float scale, const float c_tail
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float x0 = Y[2 * i];
    const float y0 = Y[2 * i + 1];
    float fx = 0.f, fy = 0.f;
    const long long start = indptr[i];
    const long long stop = indptr[i + 1];
    for (long long p = start; p < stop; ++p) {
        const long long j = indices[p];
        const float dx = x0 - Y[2 * j];
        const float dy = y0 - Y[2 * j + 1];
        const float inv = 1.f / (1.f + dx * dx + dy * dy);
        const float c = weights[p] * (inv + c_tail * sqrtf(inv));
        fx += c * dx;
        fy += c * dy;
    }
    out[2 * i] = fx * scale;
    out[2 * i + 1] = fy * scale;
}
"""

_CSR_ATT_3D_SRC = r"""
extern "C" __global__ void csr_att_3d(
    const float* Y, const long long* indptr, const int* indices, const float* weights,
    float* out, const int N, const float scale, const float c_tail
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float x0 = Y[3 * i];
    const float y0 = Y[3 * i + 1];
    const float z0 = Y[3 * i + 2];
    float fx = 0.f, fy = 0.f, fz = 0.f;
    const long long start = indptr[i];
    const long long stop = indptr[i + 1];
    for (long long p = start; p < stop; ++p) {
        const long long j = indices[p];
        const float dx = x0 - Y[3 * j];
        const float dy = y0 - Y[3 * j + 1];
        const float dz = z0 - Y[3 * j + 2];
        const float inv = 1.f / (1.f + dx * dx + dy * dy + dz * dz);
        const float c = weights[p] * (inv + c_tail * sqrtf(inv));
        fx += c * dx;
        fy += c * dy;
        fz += c * dz;
    }
    out[3 * i] = fx * scale;
    out[3 * i + 1] = fy * scale;
    out[3 * i + 2] = fz * scale;
}
"""

_CSR_ATT_CAUCHY_P3M_3D_SRC = r"""
extern "C" __global__ void csr_att_cauchy_p3m_3d(
    const float* Y, const long long* indptr, const int* indices, const float* weights,
    const float* h_ptr, const float* rep_scale_ptr,
    float* att_out, float* rep_inout, const int N, const float att_scale, const float c_tail
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float h = h_ptr[0];
    const float h2 = h * h;
    const float rscale = rep_scale_ptr[0];
    const float x0 = Y[3 * i];
    const float y0 = Y[3 * i + 1];
    const float z0 = Y[3 * i + 2];
    float ax = 0.f, ay = 0.f, az = 0.f;
    float rx = 0.f, ry = 0.f, rz = 0.f;
    const long long start = indptr[i];
    const long long stop = indptr[i + 1];
    for (long long p = start; p < stop; ++p) {
        const long long j = indices[p];
        const float dx = x0 - Y[3 * j];
        const float dy = y0 - Y[3 * j + 1];
        const float dz = z0 - Y[3 * j + 2];
        const float r2 = dx * dx + dy * dy + dz * dz;
        const float inv = 1.f / (1.f + r2);
        const float ca = weights[p] * (inv + c_tail * sqrtf(inv));
        ax += ca * dx; ay += ca * dy; az += ca * dz;
        const float invh = 1.f / (1.f + h2 + r2);
        const float ksub = inv * inv - invh * invh;
        rx += ksub * dx; ry += ksub * dy; rz += ksub * dz;
    }
    att_out[3 * i] = ax * att_scale;
    att_out[3 * i + 1] = ay * att_scale;
    att_out[3 * i + 2] = az * att_scale;
    rep_inout[3 * i] += rx * rscale;
    rep_inout[3 * i + 1] += ry * rscale;
    rep_inout[3 * i + 2] += rz * rscale;
}
"""

_CIC_SCATTER_2D_SRC = r"""
extern "C" __global__ void cic_scatter_2d(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    float* rho_pad, float* m2_out, const int N, const int G, const int G2, const int has_mass, const int has_m2
) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float top = float(G) - 1.0001f;
    const float ux = (Y[2 * p] - origin[0]) * inv_h;
    const float uy = (Y[2 * p + 1] - origin[1]) * inv_h;
    if (!(ux >= 0.f && ux <= top && uy >= 0.f && uy <= top)) return;
    const int ix = int(ux);
    const int iy = int(uy);
    const float fx = ux - float(ix);
    const float fy = uy - float(iy);
    const float m = has_mass ? mass[p] : 1.f;
    const float ox = (1.f - fx) * m;
    const float mx = fx * m;
    const int row0 = ix * G2 + iy;
    const int row1 = (ix + 1) * G2 + iy;
    atomicAdd(&rho_pad[row0],     ox * (1.f - fy));
    atomicAdd(&rho_pad[row0 + 1], ox * fy);
    atomicAdd(&rho_pad[row1],     mx * (1.f - fy));
    atomicAdd(&rho_pad[row1 + 1], mx * fy);
    if (has_m2) atomicAdd(m2_out, m * m);
}
"""

_CIC_GATHER_2D_SRC = r"""
extern "C" __global__ void cic_gather_2d(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    const float* Fx, const float* Fy, const float* scale_ptr,
    float* out, const int N, const int G, const int stride_f, const int has_mass
) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float h = 1.f / inv_h;
    const float top = float(G) - 1.0001f;
    const float ux = (Y[2 * p] - origin[0]) * inv_h;
    const float uy = (Y[2 * p + 1] - origin[1]) * inv_h;
    const float u = fmaxf(0.f, fminf(ux, top));
    const float v = fmaxf(0.f, fminf(uy, top));
    const float dux = ux - u;
    const float duy = uy - v;
    const float inv_d = 1.f / (1.f + (dux * dux + duy * duy) * (h * h));
    const float decay = inv_d * sqrtf(inv_d);
    const int ix = int(u);
    const int iy = int(v);
    const float fx = u - float(ix);
    const float fy = v - float(iy);
    const float w00 = (1.f - fx) * (1.f - fy);
    const float w01 = (1.f - fx) * fy;
    const float w10 = fx * (1.f - fy);
    const float w11 = fx * fy;
    const int r0 = ix * stride_f + iy;
    const int r1 = (ix + 1) * stride_f + iy;
    const float gx = w00 * Fx[r0] + w01 * Fx[r0 + 1] + w10 * Fx[r1] + w11 * Fx[r1 + 1];
    const float gy = w00 * Fy[r0] + w01 * Fy[r0 + 1] + w10 * Fy[r1] + w11 * Fy[r1 + 1];
    const float sc = scale_ptr[0] * decay * (has_mass ? mass[p] : 1.f);
    out[2 * p] = gx * sc;
    out[2 * p + 1] = gy * sc;
}
"""

_CIC_SCATTER_3D_SRC = r"""
extern "C" __global__ void cic_scatter_3d(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    float* rho_pad, float* m2_out, const int N, const int G, const int G2, const int has_mass, const int has_m2
) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float top = float(G) - 1.0001f;
    const float ux = (Y[3 * p] - origin[0]) * inv_h;
    const float uy = (Y[3 * p + 1] - origin[1]) * inv_h;
    const float uz = (Y[3 * p + 2] - origin[2]) * inv_h;
    if (!(ux >= 0.f && ux <= top && uy >= 0.f && uy <= top && uz >= 0.f && uz <= top)) return;
    const int ix = int(ux), iy = int(uy), iz = int(uz);
    const float fx = ux - float(ix), fy = uy - float(iy), fz = uz - float(iz);
    const float ox = 1.f - fx, oy = 1.f - fy, oz = 1.f - fz;
    const float m = has_mass ? mass[p] : 1.f;
    const int s0 = G2 * G2;
    const int b00 = ix * s0 + iy * G2 + iz;
    const int b01 = b00 + G2;
    const int b10 = b00 + s0;
    const int b11 = b01 + s0;
    const float w00 = m * ox * oy, w01 = m * ox * fy, w10 = m * fx * oy, w11 = m * fx * fy;
    atomicAdd(&rho_pad[b00],     w00 * oz);
    atomicAdd(&rho_pad[b00 + 1], w00 * fz);
    atomicAdd(&rho_pad[b01],     w01 * oz);
    atomicAdd(&rho_pad[b01 + 1], w01 * fz);
    atomicAdd(&rho_pad[b10],     w10 * oz);
    atomicAdd(&rho_pad[b10 + 1], w10 * fz);
    atomicAdd(&rho_pad[b11],     w11 * oz);
    atomicAdd(&rho_pad[b11 + 1], w11 * fz);
    if (has_m2) atomicAdd(m2_out, m * m);
}
"""

_CIC_GATHER_3D_SRC = r"""
extern "C" __global__ void cic_gather_3d(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    const float* Fx, const float* Fy, const float* Fz, const float* scale_ptr,
    float* out, const int N, const int G, const int has_mass
) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float h = 1.f / inv_h;
    const float top = float(G) - 1.0001f;
    const float ux = (Y[3 * p] - origin[0]) * inv_h;
    const float uy = (Y[3 * p + 1] - origin[1]) * inv_h;
    const float uz = (Y[3 * p + 2] - origin[2]) * inv_h;
    const float u = fmaxf(0.f, fminf(ux, top));
    const float v = fmaxf(0.f, fminf(uy, top));
    const float w = fmaxf(0.f, fminf(uz, top));
    const float dux = ux - u, duy = uy - v, duz = uz - w;
    const float inv_d = 1.f / (1.f + (dux * dux + duy * duy + duz * duz) * (h * h));
    const float decay = inv_d * sqrtf(inv_d);
    const int ix = int(u), iy = int(v), iz = int(w);
    const float fx = u - float(ix), fy = v - float(iy), fz = w - float(iz);
    const float ox = 1.f - fx, oy = 1.f - fy, oz = 1.f - fz;
    const float w000 = ox*oy*oz, w001 = ox*oy*fz, w010 = ox*fy*oz, w011 = ox*fy*fz;
    const float w100 = fx*oy*oz, w101 = fx*oy*fz, w110 = fx*fy*oz, w111 = fx*fy*fz;
    const int G2 = G * G;
    const int b00 = ix * G2 + iy * G + iz;
    const int b01 = b00 + G;
    const int b10 = b00 + G2;
    const int b11 = b01 + G2;
    const float gx = w000*Fx[b00] + w001*Fx[b00+1] + w010*Fx[b01] + w011*Fx[b01+1]
                   + w100*Fx[b10] + w101*Fx[b10+1] + w110*Fx[b11] + w111*Fx[b11+1];
    const float gy = w000*Fy[b00] + w001*Fy[b00+1] + w010*Fy[b01] + w011*Fy[b01+1]
                   + w100*Fy[b10] + w101*Fy[b10+1] + w110*Fy[b11] + w111*Fy[b11+1];
    const float gz = w000*Fz[b00] + w001*Fz[b00+1] + w010*Fz[b01] + w011*Fz[b01+1]
                   + w100*Fz[b10] + w101*Fz[b10+1] + w110*Fz[b11] + w111*Fz[b11+1];
    const float sc = scale_ptr[0] * decay * (has_mass ? mass[p] : 1.f);
    out[3 * p] = gx * sc;
    out[3 * p + 1] = gy * sc;
    out[3 * p + 2] = gz * sc;
}
"""

_LMC_STATS_2D_SRC = r"""
extern "C" __global__ void lmc_stats_2d(
    const float* Y, const float* Y_lm, const float* B_tgt, const float* w_row,
    double* sums3, const int N, const int L, const int has_w
) {
    __shared__ double sA[256], sA2[256], sAB[256];
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    double a_sum = 0.0, a2_sum = 0.0, ab_sum = 0.0;
    if (i < N) {
        const double wi = has_w ? (double)w_row[i] : 1.0;
        const float y0 = Y[2 * i], y1 = Y[2 * i + 1];
        const float* brow = B_tgt + i * (long long)L;
        for (int m = 0; m < L; ++m) {
            const float dx = y0 - Y_lm[2 * m];
            const float dy = y1 - Y_lm[2 * m + 1];
            const float r = sqrtf(dx * dx + dy * dy + 1e-6f);
            const double a = (double)sqrtf(r + 1e-2f);
            a_sum += a; a2_sum += a * a; ab_sum += a * (double)brow[m];
        }
        a_sum *= wi; a2_sum *= wi; ab_sum *= wi;
    }
    sA[tid] = a_sum; sA2[tid] = a2_sum; sAB[tid] = ab_sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sA[tid] += sA[tid + st];
            sA2[tid] += sA2[tid + st];
            sAB[tid] += sAB[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&sums3[0], sA[0]);
        atomicAdd(&sums3[1], sA2[0]);
        atomicAdd(&sums3[2], sAB[0]);
    }
}
"""

_LMC_GRAD_BAL_2D_SRC = r"""
extern "C" __global__ void lmc_grad_bal_2d(
    const float* Y, const float* Y_lm, const float* B_tgt,
    const double* sums3, float* out_pt, const int N, const int L
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double inv_nl_d = 1.0 / ((double)N * (double)L);
    const double mu_a_d = sums3[0] * inv_nl_d;
    const double var_d = sums3[1] * inv_nl_d - mu_a_d * mu_a_d;
    const float inv_nl = (float)inv_nl_d;
    const float mu_a = (float)mu_a_d;
    const float sig_a = (float)sqrt(var_d > 1e-12 ? var_d : 1e-12);
    const float inv_sig = 1.f / sig_a;
    const float r_corr = (float)((sums3[2] * inv_nl_d) / (double)sig_a);
    const float r_inv_sig = r_corr * inv_sig;
    const float y0 = Y[2 * i], y1 = Y[2 * i + 1];
    const float* brow = B_tgt + i * L;
    float gx = 0.f, gy = 0.f;
    for (int m = 0; m < L; ++m) {
        const float dx = y0 - Y_lm[2 * m];
        const float dy = y1 - Y_lm[2 * m + 1];
        const float r = sqrtf(dx * dx + dy * dy + 1e-6f);
        const float a = sqrtf(r + 1e-2f);
        const float gA = -(brow[m] - r_inv_sig * (a - mu_a)) * inv_nl;
        const float wp = gA / (2.f * a * (r + 1e-2f));
        gx += wp * dx; gy += wp * dy;
    }
    out_pt[2 * i] = gx;
    out_pt[2 * i + 1] = gy;
}
"""

_LMC_STATS_3D_SRC = r"""
extern "C" __global__ void lmc_stats_3d(
    const float* Y, const float* Y_lm, const float* B_tgt, const float* w_row,
    double* sums3, const int N, const int L, const int has_w
) {
    __shared__ double sA[256], sA2[256], sAB[256];
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    double a_sum = 0.0, a2_sum = 0.0, ab_sum = 0.0;
    if (i < N) {
        const double wi = has_w ? (double)w_row[i] : 1.0;
        const float y0 = Y[3 * i], y1 = Y[3 * i + 1], y2 = Y[3 * i + 2];
        const float* brow = B_tgt + i * (long long)L;
        for (int m = 0; m < L; ++m) {
            const float dx = y0 - Y_lm[3 * m];
            const float dy = y1 - Y_lm[3 * m + 1];
            const float dz = y2 - Y_lm[3 * m + 2];
            const float r = sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
            const double a = (double)sqrtf(r + 1e-2f);
            a_sum += a; a2_sum += a * a; ab_sum += a * (double)brow[m];
        }
        a_sum *= wi; a2_sum *= wi; ab_sum *= wi;
    }
    sA[tid] = a_sum; sA2[tid] = a2_sum; sAB[tid] = ab_sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sA[tid] += sA[tid + st];
            sA2[tid] += sA2[tid + st];
            sAB[tid] += sAB[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&sums3[0], sA[0]);
        atomicAdd(&sums3[1], sA2[0]);
        atomicAdd(&sums3[2], sAB[0]);
    }
}
"""

_LMC_GRAD_BAL_3D_SRC = r"""
extern "C" __global__ void lmc_grad_bal_3d(
    const float* Y, const float* Y_lm, const float* B_tgt,
    const double* sums3, float* out_pt, const int N, const int L
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double inv_nl_d = 1.0 / ((double)N * (double)L);
    const double mu_a_d = sums3[0] * inv_nl_d;
    const double var_d = sums3[1] * inv_nl_d - mu_a_d * mu_a_d;
    const float inv_nl = (float)inv_nl_d;
    const float mu_a = (float)mu_a_d;
    const float sig_a = (float)sqrt(var_d > 1e-12 ? var_d : 1e-12);
    const float inv_sig = 1.f / sig_a;
    const float r_corr = (float)((sums3[2] * inv_nl_d) / (double)sig_a);
    const float r_inv_sig = r_corr * inv_sig;
    const float y0 = Y[3 * i], y1 = Y[3 * i + 1], y2 = Y[3 * i + 2];
    const float* brow = B_tgt + i * L;
    float gx = 0.f, gy = 0.f, gz = 0.f;
    for (int m = 0; m < L; ++m) {
        const float dx = y0 - Y_lm[3 * m];
        const float dy = y1 - Y_lm[3 * m + 1];
        const float dz = y2 - Y_lm[3 * m + 2];
        const float r = sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
        const float a = sqrtf(r + 1e-2f);
        const float gA = -(brow[m] - r_inv_sig * (a - mu_a)) * inv_nl;
        const float wp = gA / (2.f * a * (r + 1e-2f));
        gx += wp * dx; gy += wp * dy; gz += wp * dz;
    }
    out_pt[3 * i] = gx;
    out_pt[3 * i + 1] = gy;
    out_pt[3 * i + 2] = gz;
}
"""

_JACOBS_STEP_SRC = r"""
extern "C" __global__ void jacobs_step(
    float* Y, float* vel, float* gains, const float* grad,
    const long long ND, const float lr, const float mom
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ND) return;
    const float g = grad[i];
    const float v = vel[i];
    float gn = gains[i];
    gn = ((g * v) < 0.f) ? (gn + 0.2f) : fmaxf(gn * 0.8f, 0.01f);
    const float vn = mom * v - lr * gn * g;
    gains[i] = gn;
    vel[i] = vn;
    Y[i] += vn;
}
"""

class CudaAttraction:
    """Zero-atomic CSR attraction on CUDA (2D & 3D + fused 3D Cauchy P3M)."""
    def __init__(self, N: int, src: torch.Tensor, dst: torch.Tensor, w: torch.Tensor):
        dev = src.device
        order = torch.argsort(src)
        src_s = src[order]
        self.indices = dst[order].to(torch.int32).contiguous()
        self.weights = w[order].to(torch.float32).contiguous()
        counts = torch.bincount(src_s, minlength=N)
        indptr = torch.zeros(N + 1, device=dev, dtype=torch.int64)
        indptr[1:] = torch.cumsum(counts, dim=0).to(torch.int64)
        self.indptr = indptr.contiguous()
        self.N = int(N)

    def __call__(self, Y: torch.Tensor, scale: float, out: torch.Tensor, c_tail: float = 0.01) -> bool:
        d = Y.shape[1]
        if d == 2:
            return _launch_ex(_CSR_ATT_2D_SRC, b"csr_att_2d",
                              (Y, self.indptr, self.indices, self.weights, out),
                              (self.N, float(scale), float(c_tail)), (self.N + 255) // 256, 256, fast_math=True)
        if d == 3:
            return _launch_ex(_CSR_ATT_3D_SRC, b"csr_att_3d",
                              (Y, self.indptr, self.indices, self.weights, out),
                              (self.N, float(scale), float(c_tail)), (self.N + 255) // 256, 256, fast_math=True)
        return False

    def with_cauchy_p3m_3d(self, Y, att_scale, c_tail, rep_scale_t, h_t, att_out, rep_inout) -> bool:
        return _launch_ex(
            _CSR_ATT_CAUCHY_P3M_3D_SRC, b"csr_att_cauchy_p3m_3d",
            (Y, self.indptr, self.indices, self.weights, h_t, rep_scale_t, att_out, rep_inout),
            (self.N, float(att_scale), float(c_tail)), (self.N + 255) // 256, 256, fast_math=True,
        )


def cic_scatter_2d_cuda(Y, origin, inv_h_t, mass, rho_pad, G, m2_out=None):
    if rho_pad.ndim != 2 or not rho_pad.is_contiguous() or rho_pad.shape[0] < int(G) or rho_pad.shape[1] < int(G):
        return False
    N = len(Y)
    has_m = 1 if mass is not None else 0
    has_m2 = 1 if m2_out is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    m2_t = m2_out if has_m2 else rho_pad
    return _launch_ex(_CIC_SCATTER_2D_SRC, b"cic_scatter_2d",
                      (Y, origin, inv_h_t, m_t, rho_pad, m2_t),
                      (N, int(G), int(rho_pad.shape[1]), has_m, has_m2), (N + 255) // 256, 256, fast_math=True)


def cic_gather_2d_cuda(Y, origin, inv_h_t, mass, Fx, Fy, scale_t, out, G):
    G = int(G)
    if (
        Fx.ndim != 2 or Fy.ndim != 2
        or not Fx.is_contiguous() or not Fy.is_contiguous()
        or Fx.shape[0] < G or Fx.shape[1] < G
        or Fy.shape != Fx.shape
    ):
        return False
    N = len(Y)
    has_m = 1 if mass is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    return _launch_ex(_CIC_GATHER_2D_SRC, b"cic_gather_2d",
                      (Y, origin, inv_h_t, m_t, Fx, Fy, scale_t, out),
                      (N, G, int(Fx.shape[1]), has_m), (N + 255) // 256, 256, fast_math=True)


def cic_scatter_3d_cuda(Y, origin, inv_h_t, mass, rho_pad, G, m2_out=None):
    N = len(Y)
    has_m = 1 if mass is not None else 0
    has_m2 = 1 if m2_out is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    m2_t = m2_out if has_m2 else rho_pad
    return _launch_ex(_CIC_SCATTER_3D_SRC, b"cic_scatter_3d",
                      (Y, origin, inv_h_t, m_t, rho_pad, m2_t),
                      (N, int(G), int(2 * G), has_m, has_m2), (N + 255) // 256, 256, fast_math=True)


def cic_gather_3d_cuda(Y, origin, inv_h_t, mass, Fx, Fy, Fz, scale_t, out, G):
    N = len(Y)
    has_m = 1 if mass is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    return _launch_ex(_CIC_GATHER_3D_SRC, b"cic_gather_3d",
                      (Y, origin, inv_h_t, m_t, Fx, Fy, Fz, scale_t, out),
                      (N, int(G), has_m), (N + 255) // 256, 256, fast_math=True)


_SUMS3_F64_CACHE: dict[int, torch.Tensor] = {}


def lmc_grad_bal_cuda(Y, Y_lm, B_tgt, sums3, out_pt, w_row=None, b_col: bool = False):
    """Balanced landmark-correlation point gradient; callers providing w_row must ensure sum(w_row) == N."""
    N, D = Y.shape
    L = Y_lm.shape[0]
    if D not in (2, 3) or N == 0 or L == 0:
        return False
    if b_col:
        if D != 2 or (not B_tgt.is_contiguous()) or B_tgt.shape != (L, N) or Y.dtype != torch.float32 or Y_lm.dtype != torch.float32 or B_tgt.dtype != torch.float32:
            return False
    elif B_tgt.shape != (N, L):
        return False
    if sums3.dtype != torch.float64:
        di = Y.device.index if Y.device.index is not None else torch.cuda.current_device()
        buf = _SUMS3_F64_CACHE.get(di)
        if buf is None:
            buf = torch.empty(3, device=Y.device, dtype=torch.float64)
            _SUMS3_F64_CACHE[di] = buf
        sums3 = buf
    sums3.zero_()
    has_w = 1 if w_row is not None else 0
    w_t = w_row.contiguous() if w_row is not None else Y
    blocks = (N + 255) // 256
    if D == 2:
        if b_col:
            ok1 = _launch_ex(_LMC_STATS_2D_COL_SRC, b"lmc_stats_2d_col",
                             (Y, Y_lm, B_tgt, w_t, sums3), (N, L, has_w), blocks, 256, fast_math=True)
            if not ok1:
                return False
            return _launch_ex(_LMC_GRAD_BAL_2D_COL_SRC, b"lmc_grad_bal_2d_col",
                              (Y, Y_lm, B_tgt, sums3, out_pt), (N, L), blocks, 256, fast_math=True)
        ok1 = _launch_ex(_LMC_STATS_2D_SRC, b"lmc_stats_2d",
                         (Y, Y_lm, B_tgt, w_t, sums3), (N, L, has_w), blocks, 256, fast_math=True)
        if not ok1:
            return False
        return _launch_ex(_LMC_GRAD_BAL_2D_SRC, b"lmc_grad_bal_2d",
                          (Y, Y_lm, B_tgt, sums3, out_pt), (N, L), blocks, 256, fast_math=True)
    ok1 = _launch_ex(_LMC_STATS_3D_SRC, b"lmc_stats_3d",
                     (Y, Y_lm, B_tgt, w_t, sums3), (N, L, has_w), blocks, 256, fast_math=True)
    if not ok1:
        return False
    return _launch_ex(_LMC_GRAD_BAL_3D_SRC, b"lmc_grad_bal_3d",
                      (Y, Y_lm, B_tgt, sums3, out_pt), (N, L), blocks, 256, fast_math=True)


def jacobs_step_cuda(Y, vel, gains, grad, lr: float, mom: float) -> bool:
    nd = int(Y.numel())
    return _launch_ex(_JACOBS_STEP_SRC, b"jacobs_step",
                      (Y, vel, gains, grad), (ctypes.c_longlong(nd), float(lr), float(mom)),
                      (nd + 255) // 256, 256, fast_math=True)


_BARY_SPREAD_SRC = r"""
extern "C" __global__ void bary_spread_nd(
    const float* Z, const long long* lm_idx, const float* B_vals,
    float* out, const int N, const int K, const int D,
    const float alpha_self, const float alpha_spread
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const long long* id_row = lm_idx + i * K;
    const float* bw_row = B_vals + i * K;
    float* oi = out + i * D;
    for (int d = 0; d < D; ++d) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
            acc += bw_row[k] * Z[id_row[k] * D + d];
        }
        oi[d] = alpha_self * oi[d] + alpha_spread * acc;
    }
}
"""


def bary_spread_cuda(
    Z: torch.Tensor, lm_idx: torch.Tensor, B_vals: torch.Tensor, out: torch.Tensor,
    alpha_self: float = 0.0, alpha_spread: float = 1.0,
) -> bool:
    """Fused in-place out = alpha_self * out + alpha_spread * sum_k B[i, k] Z[lm_idx[i, k]]."""
    N, D = out.shape
    K = lm_idx.shape[1]
    return _launch_ex(
        _BARY_SPREAD_SRC, b"bary_spread_nd",
        (Z.contiguous(), lm_idx.contiguous(), B_vals.contiguous(), out),
        (int(N), int(K), int(D), float(alpha_self), float(alpha_spread)),
        (N + 255) // 256, 256, fast_math=True,
    )


_BARY_REDUCE_SRC = r"""
extern "C" __global__ void bary_reduce_nd(
    const float* Y, const long long* lm_idx, const float* B_vals,
    float* Z_out, const int N, const int K, const int D
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const long long* id_row = lm_idx + i * K;
    const float* bw_row = B_vals + i * K;
    const float* yi = Y + i * D;
    for (int k = 0; k < K; ++k) {
        const float w = bw_row[k];
        float* zk = Z_out + id_row[k] * D;
        for (int d = 0; d < D; ++d) {
            atomicAdd(&zk[d], w * yi[d]);
        }
    }
}
"""


def bary_reduce_cuda(
    Y: torch.Tensor, lm_idx: torch.Tensor, B_vals: torch.Tensor, inv_mass: torch.Tensor,
    Z_out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Fused Z = (B^T Y) / mass on CUDA without per-slot index_add_ loops."""
    N, D = Y.shape
    M = inv_mass.shape[0]
    K = lm_idx.shape[1]
    if Z_out is None:
        Z_out = torch.zeros((M, D), device=Y.device, dtype=Y.dtype)
    else:
        Z_out.zero_()
    ok = _launch_ex(
        _BARY_REDUCE_SRC, b"bary_reduce_nd",
        (Y.contiguous(), lm_idx.contiguous(), B_vals.contiguous(), Z_out),
        (int(N), int(K), int(D)),
        (N + 255) // 256, 256, fast_math=True,
    )
    if not ok:
        return None
    Z_out.mul_(inv_mass.unsqueeze(1))
    return Z_out


_RFFT_SPEC_2D_SRC = r"""
extern "C" __global__ void rfft_spec_2d(
    const float* rho_fft, const float* ker_fft, float* spec_out, double* z_raw_out,
    const int G2, const int W, const int sr0, const int sr1
) {
    __shared__ double sz[256];
    const int tid = threadIdx.x;
    const long long idx = (long long)blockIdx.x * blockDim.x + tid;
    const long long plane = (long long)G2 * W;
    double acc = 0.0;
    if (idx < plane) {
        const long long row = idx / W;
        const long long col = idx - row * W;
        const long long r_off = 2LL * (row * sr0 + col * sr1);
        const float rr = rho_fft[r_off];
        const float ri = rho_fft[r_off + 1];
        const float k0r = ker_fft[2 * idx];
        const float w_col = (col == 0 || col == W - 1) ? 1.0f : 2.0f;
        acc = (double)(w_col * (rr * rr + ri * ri) * k0r);

        const long long o1 = 2LL * (plane + idx);
        const float k1r = ker_fft[o1], k1i = ker_fft[o1 + 1];
        spec_out[2 * idx] = rr * k1r - ri * k1i;
        spec_out[2 * idx + 1] = rr * k1i + ri * k1r;

        const long long o2 = 2LL * (2LL * plane + idx);
        const float k2r = ker_fft[o2], k2i = ker_fft[o2 + 1];
        spec_out[o1] = rr * k2r - ri * k2i;
        spec_out[o1 + 1] = rr * k2i + ri * k2r;
    }
    sz[tid] = acc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sz[tid] += sz[tid + off];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(z_raw_out, sz[0]);
}
"""


_CIC_GATHER_2D_Z_SRC = r"""
extern "C" __global__ void cic_gather_2d_z(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    const float* Fx, const float* Fy, const double* z_raw_ptr, const float* m2_ptr,
    const float* s_cic_ptr, float* z_t_out, float* out,
    const int N, const int G, const int stride_f, const int has_mass,
    const float inv_g2sq, const float neg4_beta
) {
    const float z_raw = (float)(z_raw_ptr[0]) * inv_g2sq;
    const float z_t = fmaxf(z_raw - s_cic_ptr[0] * m2_ptr[0], 1e-12f);
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p == 0) z_t_out[0] = z_t;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float h = 1.f / inv_h;
    const float top = float(G) - 1.0001f;
    const float ux = (Y[2 * p] - origin[0]) * inv_h;
    const float uy = (Y[2 * p + 1] - origin[1]) * inv_h;
    const float u = fmaxf(0.f, fminf(ux, top));
    const float v = fmaxf(0.f, fminf(uy, top));
    const float dux = ux - u;
    const float duy = uy - v;
    const float inv_d = 1.f / (1.f + (dux * dux + duy * duy) * (h * h));
    const float decay = inv_d * sqrtf(inv_d);
    const int ix = int(u);
    const int iy = int(v);
    const float fx = u - float(ix);
    const float fy = v - float(iy);
    const float w00 = (1.f - fx) * (1.f - fy);
    const float w01 = (1.f - fx) * fy;
    const float w10 = fx * (1.f - fy);
    const float w11 = fx * fy;
    const int r0 = ix * stride_f + iy;
    const int r1 = (ix + 1) * stride_f + iy;
    const float gx = w00 * Fx[r0] + w01 * Fx[r0 + 1] + w10 * Fx[r1] + w11 * Fx[r1 + 1];
    const float gy = w00 * Fy[r0] + w01 * Fy[r0 + 1] + w10 * Fy[r1] + w11 * Fy[r1 + 1];
    const float sc = (neg4_beta / z_t) * decay * (has_mass ? mass[p] : 1.f);
    out[2 * p] = gx * sc;
    out[2 * p + 1] = gy * sc;
}
"""


def cic_gather_2d_z_cuda(Y, origin, inv_h_t, mass, Fx, Fy, z_raw_buf, m2_buf, s_cic_t, z_t_out, out, G, inv_g2sq, neg4_beta):
    """Fused cic_gather_2d computing z_t and (-4*beta)/z_t directly on GPU (eliminates scalar PyTorch ops)."""
    G = int(G)
    if (
        Fx.ndim != 2 or Fy.ndim != 2
        or not Fx.is_contiguous() or not Fy.is_contiguous()
        or Fx.shape[0] < G or Fx.shape[1] < G
        or Fy.shape != Fx.shape
    ):
        return False
    N = len(Y)
    has_m = 1 if mass is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    return bool(_launch_ex(
        _CIC_GATHER_2D_Z_SRC, b"cic_gather_2d_z",
        (Y, origin, inv_h_t, m_t, Fx, Fy, z_raw_buf, m2_buf, s_cic_t, z_t_out, out),
        (N, G, int(Fx.shape[1]), has_m, float(inv_g2sq), float(neg4_beta)),
        max(1, (N + 255) // 256), 256, fast_math=True,
    ))

def rfft_spec_2d_cuda(rho_fft, ker_fft, spec_out, z_raw_out, *, clear_z=True):
    """Fused rho_fft * ker_fft[1:] spectral multiply + Parseval z_raw reduction (handles non-contiguous cuFFT rho_fft)."""
    if _get_driver() is None:
        return False
    if (
        rho_fft.ndim != 2 or rho_fft.dtype != torch.complex64
        or not ker_fft.is_contiguous() or ker_fft.dtype != torch.complex64
        or not spec_out.is_contiguous() or spec_out.dtype != torch.complex64
    ):
        return False
    G2, W = int(rho_fft.shape[0]), int(rho_fft.shape[1])
    if ker_fft.shape != (3, G2, W) or spec_out.shape != (2, G2, W):
        return False
    sr0, sr1 = int(rho_fft.stride(0)), int(rho_fft.stride(1))
    if clear_z:
        z_raw_out.zero_()
    return bool(_launch_ex(
        _RFFT_SPEC_2D_SRC, b"rfft_spec_2d",
        (rho_fft, ker_fft, spec_out, z_raw_out),
        (G2, W, sr0, sr1), (G2 * W + 255) // 256, 256, fast_math=True,
    ))


_LMC_STATS_2D_COL_SRC = r"""
extern "C" __global__ void lmc_stats_2d_col(
    const float* __restrict__ Y,
    const float* __restrict__ Y_lm,
    const float* __restrict__ B_tgt_T,
    const float* __restrict__ w_row,
    double* __restrict__ sums3,
    const int N, const int L, const int has_w
) {
    __shared__ double sA[256], sA2[256], sAB[256];
    __shared__ float syx[256], syy[256];
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    const bool valid = (i < N);
    const float y0 = valid ? Y[2 * i] : 0.f;
    const float y1 = valid ? Y[2 * i + 1] : 0.f;
    double a_sum = 0.0, a2_sum = 0.0, ab_sum = 0.0;
    for (int base = 0; base < L; base += 256) {
        const int ml = base + tid;
        if (ml < L) {
            syx[tid] = Y_lm[2 * ml];
            syy[tid] = Y_lm[2 * ml + 1];
        }
        __syncthreads();
        const int lim = (L - base < 256) ? (L - base) : 256;
        if (valid) {
            float ta = 0.f, ta2 = 0.f, tab = 0.f;
            const float* bp = B_tgt_T + (long long)base * (long long)N + i;
            for (int k = 0; k < lim; ++k) {
                const float dx = y0 - syx[k];
                const float dy = y1 - syy[k];
                const float r = sqrtf(dx * dx + dy * dy + 1e-6f);
                const float rp = r + 1e-2f;
                const float af = sqrtf(rp);
                ta += af;
                ta2 += rp;
                tab += af * bp[(long long)k * (long long)N];
            }
            a_sum += (double)ta;
            a2_sum += (double)ta2;
            ab_sum += (double)tab;
        }
        __syncthreads();
    }
    if (valid && has_w) {
        const double wi = (double)w_row[i];
        a_sum *= wi; a2_sum *= wi; ab_sum *= wi;
    }
    sA[tid] = a_sum; sA2[tid] = a2_sum; sAB[tid] = ab_sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sA[tid] += sA[tid + st];
            sA2[tid] += sA2[tid + st];
            sAB[tid] += sAB[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&sums3[0], sA[0]);
        atomicAdd(&sums3[1], sA2[0]);
        atomicAdd(&sums3[2], sAB[0]);
    }
}
"""

_LMC_GRAD_BAL_2D_COL_SRC = r"""
extern "C" __global__ void lmc_grad_bal_2d_col(
    const float* __restrict__ Y,
    const float* __restrict__ Y_lm,
    const float* __restrict__ B_tgt_T,
    const double* __restrict__ sums3,
    float* __restrict__ out_pt,
    const int N, const int L
) {
    __shared__ float syx[256], syy[256];
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    const bool valid = (i < N);
    const double inv_nl_d = 1.0 / ((double)N * (double)L);
    const double mu_a_d = sums3[0] * inv_nl_d;
    const double var_d = sums3[1] * inv_nl_d - mu_a_d * mu_a_d;
    const float inv_nl = (float)inv_nl_d;
    const float mu_a = (float)mu_a_d;
    const float sig_a = (float)sqrt(var_d > 1e-12 ? var_d : 1e-12);
    const float r_inv_sig = (float)((sums3[2] * inv_nl_d) / (double)sig_a) / sig_a;
    const float y0 = valid ? Y[2 * i] : 0.f;
    const float y1 = valid ? Y[2 * i + 1] : 0.f;
    float gx = 0.f, gy = 0.f;
    for (int base = 0; base < L; base += 256) {
        const int ml = base + tid;
        if (ml < L) {
            syx[tid] = Y_lm[2 * ml];
            syy[tid] = Y_lm[2 * ml + 1];
        }
        __syncthreads();
        const int lim = (L - base < 256) ? (L - base) : 256;
        if (valid) {
            for (int k = 0; k < lim; ++k) {
                const float dx = y0 - syx[k];
                const float dy = y1 - syy[k];
                const float r = sqrtf(dx * dx + dy * dy + 1e-6f);
                const float a = sqrtf(r + 1e-2f);
                const float b = B_tgt_T[(long long)(base + k) * (long long)N + i];
                const float gA = -(b - r_inv_sig * (a - mu_a)) * inv_nl;
                const float wp = gA / (2.f * a * (r + 1e-2f));
                gx += wp * dx;
                gy += wp * dy;
            }
        }
        __syncthreads();
    }
    if (valid) {
        out_pt[2 * i] = gx;
        out_pt[2 * i + 1] = gy;
    }
}
"""

_EXACT_CAUCHY_2D_SRC = r"""
extern "C" __global__ void exact_cauchy_rep_2d(
    const float* __restrict__ Y,
    const float* __restrict__ mass,
    float* __restrict__ F_out,
    double* __restrict__ z_out,
    const int N, const int has_m, const int bx_n
) {
    __shared__ float sx[128], sy[128], sm[128];
    __shared__ double sz[128];
    const int bx = blockIdx.x % bx_n;
    const int by = blockIdx.x / bx_n;
    const int tid = threadIdx.x;
    const int i = bx * 128 + tid;
    const int base = by * 128;
    const bool valid = (i < N);
    const float y0 = valid ? Y[2 * i] : 0.f;
    const float y1 = valid ? Y[2 * i + 1] : 0.f;
    const float mi = (valid && has_m) ? mass[i] : 1.f;
    const int j = base + tid;
    if (j < N) {
        sx[tid] = Y[2 * j];
        sy[tid] = Y[2 * j + 1];
        sm[tid] = has_m ? mass[j] : 1.f;
    }
    __syncthreads();
    float fx = 0.f, fy = 0.f, zi = 0.f;
    const int lim = (N - base < 128) ? (N - base) : 128;
    if (valid) {
        #pragma unroll 8
        for (int k = 0; k < lim; ++k) {
            const float dx = y0 - sx[k];
            const float dy = y1 - sy[k];
            const float inv = __frcp_rn(1.f + dx * dx + dy * dy);
            const float kw = inv * sm[k];
            zi += kw;
            const float dk = inv * kw;
            fx += dk * dx;
            fy += dk * dy;
        }
        // Subtract self-term k == i when i falls inside this tile (dx=dy=0 -> inv=1, kw=mi)
        if (i >= base && i < base + lim) zi -= mi;
        atomicAdd(&F_out[2 * i], fx * mi);
        atomicAdd(&F_out[2 * i + 1], fy * mi);
    }
    sz[tid] = valid ? ((double)zi * (double)mi) : 0.0;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) sz[tid] += sz[tid + st];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(&z_out[0], sz[0]);
}

extern "C" __global__ void scale_by_inv_z(
    float* __restrict__ F_out,
    const double* __restrict__ z_out,
    float* __restrict__ z_f32_out,
    const float num_scale,
    const int N2
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const double z = z_out[0] > 1e-12 ? z_out[0] : 1e-12;
    if (idx == 0) z_f32_out[0] = (float)z;
    if (idx < N2) F_out[idx] *= (float)((double)num_scale / z);
}
"""

_PATCH_GRAD_2D_SRC = r"""
extern "C" __global__ void patch_stats_2d(
    const float* __restrict__ Z,
    const float* __restrict__ W_p,
    const float* __restrict__ Bp,
    double* __restrict__ sums3,
    const int M
) {
    __shared__ double s0[256], s1[256], s2[256];
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    const float z0 = Z[2 * i], z1 = Z[2 * i + 1];
    const long long row = (long long)i * (long long)M;
    double a_s = 0.0, a2_s = 0.0, ab_s = 0.0;
    for (int j = tid; j < M; j += 256) {
        const float w = W_p[row + j];
        if (w != 0.f) {
            const float dx = z0 - Z[2 * j];
            const float dy = z1 - Z[2 * j + 1];
            const float rz = sqrtf(dx * dx + dy * dy + 1e-6f);
            const double a = (double)sqrtf(rz + 1e-2f);
            const double wd = (double)w;
            a_s += wd * a;
            a2_s += wd * a * a;
            ab_s += wd * a * (double)Bp[row + j];
        }
    }
    s0[tid] = a_s; s1[tid] = a2_s; s2[tid] = ab_s;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) { s0[tid] += s0[tid + st]; s1[tid] += s1[tid + st]; s2[tid] += s2[tid + st]; }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&sums3[0], s0[0]);
        atomicAdd(&sums3[1], s1[0]);
        atomicAdd(&sums3[2], s2[0]);
    }
}

extern "C" __global__ void patch_grad_2d(
    const float* __restrict__ Z,
    const float* __restrict__ W_p,
    const float* __restrict__ Bp,
    const float* __restrict__ inv_m_norm,
    const double* __restrict__ sums3,
    float* __restrict__ gz_out,
    const int M
) {
    __shared__ float sx[256], sy[256];
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    const double mu = sums3[0];
    const double var = sums3[1] - mu * mu;
    const float mu_f = (float)mu;
    const float sz = (float)sqrt(var > 1e-12 ? var : 1e-12);
    const float inv_sz = 1.f / sz;
    const float rc = (float)(sums3[2] / (double)sz);
    const float r_inv = rc * inv_sz;
    const float z0 = Z[2 * i], z1 = Z[2 * i + 1];
    const long long row = (long long)i * (long long)M;
    float gx = 0.f, gy = 0.f;
    for (int j = tid; j < M; j += 256) {
        const float w = W_p[row + j];
        if (w != 0.f && j != i) {
            const float dx = z0 - Z[2 * j];
            const float dy = z1 - Z[2 * j + 1];
            const float rz = sqrtf(dx * dx + dy * dy + 1e-6f);
            const float az = sqrtf(rz + 1e-2f);
            const float wz = (-w * (Bp[row + j] - r_inv * (az - mu_f))) / (az * (rz + 1e-2f));
            gx += wz * dx;
            gy += wz * dy;
        }
    }
    sx[tid] = gx; sy[tid] = gy;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) { sx[tid] += sx[tid + st]; sy[tid] += sy[tid + st]; }
        __syncthreads();
    }
    if (tid == 0) {
        const float sc = inv_m_norm[i];
        gz_out[2 * i] = sx[0] * sc;
        gz_out[2 * i + 1] = sy[0] * sc;
    }
}
"""


def exact_cauchy_repulsion_2d_cuda(Y, beta_rep: float, mass_pt, F_out, z_f64_buf, z_f32_buf) -> bool:
    """Shared-memory-tiled exact O(N^2) 2D Cauchy repulsion (excludes j == i, zero N x N matrix)."""
    if Y.dtype != torch.float32 or not Y.is_contiguous() or Y.shape[1] != 2:
        return False
    N = int(Y.shape[0])
    if N == 0 or (mass_pt is not None and mass_pt.dtype != torch.float32):
        return False
    has_m = 1 if mass_pt is not None else 0
    m_t = mass_pt.contiguous() if mass_pt is not None else Y
    F_out.zero_()
    z_f64_buf.zero_()
    bx_n = (N + 127) // 128
    ok1 = _launch_ex(
        _EXACT_CAUCHY_2D_SRC, b"exact_cauchy_rep_2d",
        (Y, m_t, F_out, z_f64_buf), (N, has_m, bx_n), bx_n * bx_n, 128, fast_math=True,
    )
    if not ok1:
        return False
    n2 = 2 * N
    return bool(_launch_ex(
        _EXACT_CAUCHY_2D_SRC, b"scale_by_inv_z",
        (F_out, z_f64_buf, z_f32_buf), (float(-4.0 * beta_rep), n2),
        (n2 + 255) // 256, 256, fast_math=True,
    ))


def patch_grad_2d_cuda(zl, W_p, Bp_mat, inv_m_norm, sums3, gz_out) -> bool:
    """Fused 2-pass 2D patch-centroid distance correlation gradient."""
    if zl.dtype != torch.float32 or not zl.is_contiguous() or zl.shape[1] != 2:
        return False
    M = int(zl.shape[0])
    if M == 0 or not W_p.is_contiguous() or not Bp_mat.is_contiguous() or not inv_m_norm.is_contiguous():
        return False
    if W_p.dtype != torch.float32 or Bp_mat.dtype != torch.float32 or inv_m_norm.dtype != torch.float32:
        return False
    sums3.zero_()
    ok1 = _launch_ex(
        _PATCH_GRAD_2D_SRC, b"patch_stats_2d",
        (zl, W_p, Bp_mat, sums3), (M,), M, 256, fast_math=True,
    )
    if not ok1:
        return False
    return bool(_launch_ex(
        _PATCH_GRAD_2D_SRC, b"patch_grad_2d",
        (zl, W_p, Bp_mat, inv_m_norm, sums3, gz_out), (M,), M, 256, fast_math=True,
    ))
