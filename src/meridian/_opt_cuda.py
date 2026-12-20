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


def lmc_grad_bal_cuda(Y, Y_lm, B_tgt, sums3, out_pt, w_row=None):
    """Balanced landmark-correlation point gradient; callers providing w_row must ensure sum(w_row) == N."""
    N, D = Y.shape
    L = Y_lm.shape[0]
    if D not in (2, 3):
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
    const int idx = blockIdx.x * blockDim.x + tid;
    const int plane = G2 * W;
    double acc = 0.0;
    if (idx < plane) {
        const int row = idx / W;
        const int col = idx - row * W;
        const int r_off = 2 * (row * sr0 + col * sr1);
        const float rr = rho_fft[r_off];
        const float ri = rho_fft[r_off + 1];
        const float k0r = ker_fft[2 * idx];
        const float w_col = (col == 0 || col == W - 1) ? 1.0f : 2.0f;
        acc = (double)(w_col * (rr * rr + ri * ri) * k0r);

        const int o1 = 2 * (plane + idx);
        const float k1r = ker_fft[o1], k1i = ker_fft[o1 + 1];
        spec_out[2 * idx] = rr * k1r - ri * k1i;
        spec_out[2 * idx + 1] = rr * k1i + ri * k1r;

        const int o2 = 2 * (2 * plane + idx);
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


_CAP_2OCT_SRC = r"""
extern "C" __global__ void cap_pool_mom_2oct_2d(
    const float* rho_in, float* rc_l, float* rc_h, double* mom12,
    const int stride_in, const int s_lo, const int Gc_l, const int bl,
    const int s_hi, const int Gc_h, const int use_hi
) {
    __shared__ double sm[256], sx[256], sy[256], sxx[256], syy[256], sxy[256];
    const int tid = threadIdx.x;
    const bool is_hi = (use_hi != 0) && (blockIdx.x >= bl);
    const int b_loc = is_hi ? (blockIdx.x - bl) : blockIdx.x;
    const int Gc = is_hi ? Gc_h : Gc_l;
    const int s = is_hi ? s_hi : s_lo;
    float* rc = is_hi ? rc_h : rc_l;
    double* mom = is_hi ? (mom12 + 6) : mom12;
    const int idx = b_loc * blockDim.x + tid;
    double lm = 0.0, lx = 0.0, ly = 0.0, lxx = 0.0, lyy = 0.0, lxy = 0.0;
    if (idx < Gc * Gc) {
        const int i = idx / Gc;
        const int j = idx - i * Gc;
        float val = 0.0f;
        if (s == 1) {
            val = rho_in[i * stride_in + j];
        } else {
            const int r0 = i * s, c0 = j * s;
            for (int dr = 0; dr < s; ++dr) {
                const float* row = rho_in + (r0 + dr) * stride_in + c0;
                for (int dc = 0; dc < s; ++dc) val += row[dc];
            }
        }
        rc[idx] = val;
        const double dv = (double)val, di = (double)i, dj = (double)j;
        lm = dv; lx = dv * di; ly = dv * dj; lxx = lx * di; lyy = ly * dj; lxy = lx * dj;
    }
    sm[tid] = lm; sx[tid] = lx; sy[tid] = ly; sxx[tid] = lxx; syy[tid] = lyy; sxy[tid] = lxy;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            sm[tid] += sm[tid + off]; sx[tid] += sx[tid + off]; sy[tid] += sy[tid + off];
            sxx[tid] += sxx[tid + off]; syy[tid] += syy[tid + off]; sxy[tid] += sxy[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(mom + 0, sm[0]); atomicAdd(mom + 1, sx[0]); atomicAdd(mom + 2, sy[0]);
        atomicAdd(mom + 3, sxx[0]); atomicAdd(mom + 4, syy[0]); atomicAdd(mom + 5, sxy[0]);
    }
}

extern "C" __global__ void cap_pressure_2oct_2d(
    const float* rc_l, const float* rc_h, const double* mom12,
    float* pr_l, float* pr_h, int* has_ex,
    const int Gc_l, const int bl, const int Gc_h, const int use_hi
) {
    const bool is_hi = (use_hi != 0) && (blockIdx.x >= bl);
    const int b_loc = is_hi ? (blockIdx.x - bl) : blockIdx.x;
    const int Gc = is_hi ? Gc_h : Gc_l;
    const int idx = b_loc * blockDim.x + threadIdx.x;
    if (idx >= Gc * Gc) return;
    const float* rc = is_hi ? rc_h : rc_l;
    float* pres = is_hi ? pr_h : pr_l;
    const double* mom = is_hi ? (mom12 + 6) : mom12;
    int* hx = is_hi ? (has_ex + 1) : has_ex;
    const double mt_raw = mom[0];
    if (mt_raw <= 0.0) { pres[idx] = 0.0f; return; }
    const double mt = mt_raw > 1e-12 ? mt_raw : 1e-12;
    const double inv_m = 1.0 / mt;
    const double mx = mom[1] * inv_m, my = mom[2] * inv_m;
    const double c00 = mom[3] * inv_m - mx * mx, c11 = mom[4] * inv_m - my * my, c01 = mom[5] * inv_m - mx * my;
    const double tr = c00 + c11;
    const double det_raw = c00 * c11 - c01 * c01;
    const double det = det_raw > 0.0 ? det_raw : 0.0;
    if (det <= 1e-12 * tr * tr) { pres[idx] = 0.0f; return; }
    const double a_ell = 12.566370614359172 * sqrt(det + 1e-12);
    double m_max = 2.0 * mt / (a_ell > 1e-6 ? a_ell : 1e-6);
    if (m_max < 1e-6) m_max = 1e-6;
    const float inv_mmax = (float)(1.0 / m_max);
    const int i = idx / Gc, j = idx - i * Gc;
    float rs = 0.0f;
    for (int dr = -1; dr <= 1; ++dr) {
        const int r = i + dr;
        if (r < 0 || r >= Gc) continue;
        const float wr = (dr == 0) ? 0.5f : 0.25f;
        const float* row = rc + r * Gc;
        float acc = 0.5f * row[j];
        if (j > 0) acc += 0.25f * row[j - 1];
        if (j + 1 < Gc) acc += 0.25f * row[j + 1];
        rs += wr * acc;
    }
    const float ratio = rs * inv_mmax;
    float p = 0.0f;
    if (ratio > 1.0f) {
        const float u = logf(ratio);
        p = (u * u) / (1.0f + u);
        if (p > 0.0f && hx[0] == 0) atomicExch(hx, 1);
    }
    pres[idx] = p;
}

__device__ __forceinline__ float _cap_row_b2(const float* p, const int Gc, const int r, const int c) {
    if (r < 0 || r >= Gc) return 0.0f;
    const float* row = p + r * Gc;
    float v = 0.0f;
    if (c >= 0 && c < Gc) v += 0.5f * row[c];
    if (c - 1 >= 0 && c - 1 < Gc) v += 0.25f * row[c - 1];
    if (c + 1 >= 0 && c + 1 < Gc) v += 0.25f * row[c + 1];
    return v;
}
__device__ __forceinline__ float _cap_ps_at2(const float* p, const int Gc, const int r, const int c) {
    if (r < 0 || r >= Gc || c < 0 || c >= Gc) return 0.0f;
    return 0.25f * _cap_row_b2(p, Gc, r - 1, c)
         + 0.50f * _cap_row_b2(p, Gc, r,     c)
         + 0.25f * _cap_row_b2(p, Gc, r + 1, c);
}
extern "C" __global__ void cap_grad_2oct_2d(
    const float* pr_l, const float* pr_h, const int* has_ex,
    float* dpx_l, float* dpy_l, float* dpx_h, float* dpy_h,
    const int Gc_l, const int bl, const int Gc_h, const int use_hi
) {
    const bool is_hi = (use_hi != 0) && (blockIdx.x >= bl);
    if (has_ex[is_hi ? 1 : 0] == 0) return;
    const int b_loc = is_hi ? (blockIdx.x - bl) : blockIdx.x;
    const int Gc = is_hi ? Gc_h : Gc_l;
    const int idx = b_loc * blockDim.x + threadIdx.x;
    if (idx >= Gc * Gc) return;
    const float* pres = is_hi ? pr_h : pr_l;
    float* dpx = is_hi ? dpx_h : dpx_l;
    float* dpy = is_hi ? dpy_h : dpy_l;
    const int i = idx / Gc, j = idx - i * Gc;
    dpx[idx] = _cap_ps_at2(pres, Gc, i + 1, j) - _cap_ps_at2(pres, Gc, i - 1, j);
    dpy[idx] = _cap_ps_at2(pres, Gc, i, j + 1) - _cap_ps_at2(pres, Gc, i, j - 1);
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

_CAP_GATHER_ADD_SRC = r"""
__device__ __forceinline__ void _bilerp_coarse(
    const float* gx, const float* gy, const int Gc, const float u, const float v, const float inv_s,
    float& ox, float& oy
) {
    float uc = (u + 0.5f) * inv_s - 0.5f;
    float vc = (v + 0.5f) * inv_s - 0.5f;
    const float hi = (float)(Gc - 1);
    if (uc < 0.0f) uc = 0.0f; else if (uc > hi) uc = hi;
    if (vc < 0.0f) vc = 0.0f; else if (vc > hi) vc = hi;
    int ix = (int)uc; if (ix >= Gc - 1) ix = Gc - 2; if (ix < 0) ix = 0;
    int iy = (int)vc; if (iy >= Gc - 1) iy = Gc - 2; if (iy < 0) iy = 0;
    const float fx = (Gc > 1) ? (uc - (float)ix) : 0.0f;
    const float fy = (Gc > 1) ? (vc - (float)iy) : 0.0f;
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w10 = fx * (1.0f - fy);
    const float w11 = fx * fy;
    const int r0 = ix * Gc + iy;
    const int r1 = (Gc > 1) ? (r0 + Gc) : r0;
    const int c1 = (Gc > 1) ? 1 : 0;
    ox = w00 * gx[r0] + w01 * gx[r0 + c1] + w10 * gx[r1] + w11 * gx[r1 + c1];
    oy = w00 * gy[r0] + w01 * gy[r0 + c1] + w10 * gy[r1] + w11 * gy[r1 + c1];
}
extern "C" __global__ void cap_gather_add_2d(
    float* Y, const float* origin, const float* inv_h_t, const float* h_t,
    const float* dpx_l, const float* dpy_l, const int* has_l,
    const float* dpx_h, const float* dpy_h, const int* has_h,
    const int N, const int G, const int Gc_l, const int Gc_h,
    const float inv_sl, const float inv_sh, const float wl, const float wh, const float coeff
) {
    const bool use_l = (has_l[0] != 0) && (wl != 0.0f);
    const bool use_h = (has_h[0] != 0) && (wh != 0.0f);
    if (!use_l && !use_h) return;
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_t[0];
    const float h = h_t[0];
    const float ur = (Y[2 * p] - origin[0]) * inv_h;
    const float vr = (Y[2 * p + 1] - origin[1]) * inv_h;
    const float top = (float)G - 1.0001f;
    const float u = fminf(fmaxf(ur, 0.0f), top);
    const float v = fminf(fmaxf(vr, 0.0f), top);
    const float du = ur - u, dv = vr - v;
    const float d2_out = (du * du + dv * dv) * (h * h);
    const float t = 1.0f + d2_out;
    const float decay = rsqrtf(t * t * t);
    float gx = 0.0f, gy = 0.0f;
    const int ix = (int)u, iy = (int)v;
    const float fx = u - (float)ix, fy = v - (float)iy;
    const float w00 = (1.0f - fx) * (1.0f - fy), w01 = (1.0f - fx) * fy;
    const float w10 = fx * (1.0f - fy), w11 = fx * fy;
    if (use_l) {
        if (Gc_l == G) {
            const int r0 = ix * G + iy, r1 = r0 + G;
            gx += wl * (w00 * dpx_l[r0] + w01 * dpx_l[r0 + 1] + w10 * dpx_l[r1] + w11 * dpx_l[r1 + 1]);
            gy += wl * (w00 * dpy_l[r0] + w01 * dpy_l[r0 + 1] + w10 * dpy_l[r1] + w11 * dpy_l[r1 + 1]);
        } else {
            float x00, y00, x01, y01, x10, y10, x11, y11;
            _bilerp_coarse(dpx_l, dpy_l, Gc_l, (float)ix,       (float)iy,       inv_sl, x00, y00);
            _bilerp_coarse(dpx_l, dpy_l, Gc_l, (float)ix,       (float)(iy + 1), inv_sl, x01, y01);
            _bilerp_coarse(dpx_l, dpy_l, Gc_l, (float)(ix + 1), (float)iy,       inv_sl, x10, y10);
            _bilerp_coarse(dpx_l, dpy_l, Gc_l, (float)(ix + 1), (float)(iy + 1), inv_sl, x11, y11);
            gx += wl * (w00 * x00 + w01 * x01 + w10 * x10 + w11 * x11);
            gy += wl * (w00 * y00 + w01 * y01 + w10 * y10 + w11 * y11);
        }
    }
    if (use_h) {
        float x00, y00, x01, y01, x10, y10, x11, y11;
        _bilerp_coarse(dpx_h, dpy_h, Gc_h, (float)ix,       (float)iy,       inv_sh, x00, y00);
        _bilerp_coarse(dpx_h, dpy_h, Gc_h, (float)ix,       (float)(iy + 1), inv_sh, x01, y01);
        _bilerp_coarse(dpx_h, dpy_h, Gc_h, (float)(ix + 1), (float)iy,       inv_sh, x10, y10);
        _bilerp_coarse(dpx_h, dpy_h, Gc_h, (float)(ix + 1), (float)(iy + 1), inv_sh, x11, y11);
        gx += wh * (w00 * x00 + w01 * x01 + w10 * x10 + w11 * x11);
        gy += wh * (w00 * y00 + w01 * y01 + w10 * y10 + w11 * y11);
    }
    const float sc = coeff * h * decay;
    Y[2 * p] += gx * sc;
    Y[2 * p + 1] += gy * sc;
}
"""


def density_cap_apply_2d_cuda(
    Y_c, rho_in, origin, inv_h_t, h_t, box_cache, G, s_lo, s_hi, wl, wh, coeff
):
    """Fused 2-octave density-cap moments, C^1 pressure, gradient, and in-place gather-add on CUDA."""
    if _get_driver() is None:
        return False
    dev = Y_c.device
    G = int(G)
    stride_in = int(rho_in.shape[1])
    if rho_in.ndim != 2 or not rho_in.is_contiguous() or rho_in.shape[0] < G or stride_in < G:
        return False
    Gc_l = G // int(s_lo)
    use_hi = (float(wh) != 0.0) and (int(s_hi) != int(s_lo))
    Gc_h = G // int(s_hi) if use_hi else Gc_l
    key = (Gc_l, Gc_h, use_hi, dev.index)
    bufs = box_cache.get("_cap_fbuf")
    if bufs is None or bufs[0] != key:
        state = torch.empty(13, device=dev, dtype=torch.float64)
        mom12 = state[:12]
        has_ex = state[12:13].view(torch.int32)
        has_l = has_ex[:1]
        has_h = has_ex[1:2] if use_hi else has_l
        rc_l = torch.empty((Gc_l, Gc_l), device=dev, dtype=torch.float32)
        pr_l = torch.empty((Gc_l, Gc_l), device=dev, dtype=torch.float32)
        dpx_l = torch.empty((Gc_l, Gc_l), device=dev, dtype=torch.float32)
        dpy_l = torch.empty((Gc_l, Gc_l), device=dev, dtype=torch.float32)
        if use_hi:
            rc_h = torch.empty((Gc_h, Gc_h), device=dev, dtype=torch.float32)
            pr_h = torch.empty((Gc_h, Gc_h), device=dev, dtype=torch.float32)
            dpx_h = torch.empty((Gc_h, Gc_h), device=dev, dtype=torch.float32)
            dpy_h = torch.empty((Gc_h, Gc_h), device=dev, dtype=torch.float32)
        else:
            rc_h = pr_h = dpx_h = dpy_h = rc_l
        bl = (Gc_l * Gc_l + 255) // 256
        bt = bl + ((Gc_h * Gc_h + 255) // 256 if use_hi else 0)
        bufs = (key, state, mom12, has_ex, has_l, has_h, rc_l, pr_l, dpx_l, dpy_l, rc_h, pr_h, dpx_h, dpy_h, bl, bt)
        box_cache["_cap_fbuf"] = bufs
    _, state, mom12, has_ex, has_l, has_h, rc_l, pr_l, dpx_l, dpy_l, rc_h, pr_h, dpx_h, dpy_h, bl, bt = bufs

    state.zero_()
    uhi = 1 if use_hi else 0
    if not _launch_ex(_CAP_2OCT_SRC, b"cap_pool_mom_2oct_2d",
                      (rho_in, rc_l, rc_h, mom12),
                      (stride_in, int(s_lo), Gc_l, bl, int(s_hi), Gc_h, uhi), bt, 256):
        return False
    if not _launch_ex(_CAP_2OCT_SRC, b"cap_pressure_2oct_2d",
                      (rc_l, rc_h, mom12, pr_l, pr_h, has_ex),
                      (Gc_l, bl, Gc_h, uhi), bt, 256, fast_math=True):
        return False
    if not _launch_ex(_CAP_2OCT_SRC, b"cap_grad_2oct_2d",
                      (pr_l, pr_h, has_ex, dpx_l, dpy_l, dpx_h, dpy_h),
                      (Gc_l, bl, Gc_h, uhi), bt, 256, fast_math=True):
        return False
    N = int(Y_c.shape[0])
    return bool(_launch_ex(
        _CAP_GATHER_ADD_SRC, b"cap_gather_add_2d",
        (Y_c, origin, inv_h_t, h_t, dpx_l, dpy_l, has_l, dpx_h, dpy_h, has_h),
        (N, G, Gc_l, Gc_h, 1.0 / float(s_lo), 1.0 / float(s_hi), float(wl), float(wh) if use_hi else 0.0, float(coeff)),
        (N + 255) // 256, 256, fast_math=True,
    ))
