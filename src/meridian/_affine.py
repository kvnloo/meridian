"""Lossless staging for normalized Euclidean rows in an every-row CUDA fit.

A half stores a raw input coordinate only if the input round-trips through it.
Normalized coordinates are *not* rounded to half. As in dense preprocessing,
subtract and scale in double, then round once to float. The stored reference
of a finished map is the usual dense float32 tensor.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import math

import numpy as np
import torch

from ._opt_cuda import _launch_ex


_READ = r"""
__device__ __forceinline__ float from_half(unsigned short a) {
    float b;
    asm volatile("cvt.f32.f16 %0,%1;" : "=f"(b) : "h"(a));
    return b;
}

extern "C" __global__ void read_rows(
        const unsigned short* raw, const long long* index, const double* shift,
        const double* factor, float* result, int d, int n, int off, int stride) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)n * d) return;
    int i = t / d, j = t % d;
    long long row = index ? index[i] : i + off;
    double delta = (double)from_half(raw[row*stride+j]) - shift[j];
    result[t] = (float)(delta * factor[0]);
}
"""


def _step(d: int) -> int:
    # Same summation tree as the dense fit.
    return max(512, (1 << 24) // max(d, 1))


def _upload(src, dev):
    """Stream CPU rows on the caller's CUDA stream; reuse a tile only after its transfer."""
    n, d = src.shape
    step = _step(d)
    if n <= step or torch.device(dev).type != "cuda":
        for i in range(0,n,step):
            block = src[i:i+step]
            t = block if isinstance(block, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(block), device="cpu")
            yield i, t.to(dev)
        return
    stream = torch.cuda.current_stream(dev)
    slots = [None, None]
    events = [torch.cuda.Event(), torch.cuda.Event()]
    for t, i in enumerate(range(0,n,step)):
        block = src[i:i+step]
        host = block if isinstance(block, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(block), device="cpu")
        j = t % len(slots)
        if slots[j] is None:
            slots[j] = torch.empty((step,d), dtype=host.dtype, device="cpu", pin_memory=True)
        else:
            events[j].synchronize()
        tile = slots[j][:len(host)]
        tile.copy_(host)
        data = tile.to(dev, non_blocking=True)
        events[j].record(stream)
        yield i, data


class AffineRows:
    """Private read-only row source. Gather indices are produced by the fitter."""

    def __init__(self, raw, shift, scale, index=None):
        self.raw, self.shift, self.scale, self.index = raw, shift, scale, index
        self.factor = shift.new_tensor(1.0 / scale)
        self.device, self.dtype = raw.device, torch.float32
        self.shape = (len(index) if index is not None else len(raw), len(shift))

    def __len__(self):
        return self.shape[0]

    def select(self, index):
        if self.index is not None:
            index = self.index[index]
        return AffineRows(self.raw, self.shift, self.scale, index)

    def reorder(self, order):
        """Apply deduplication and list sorting in one gather."""
        if self.index is not None:
            order = self.index[order]
        n, d = self.shape
        dst = torch.empty((n, d), dtype=self.raw.dtype, device=self.device)
        for a in range(0, n, _step(d)):
            idx = order[a:a + _step(d)]
            torch.index_select(self.raw, 0, idx, out=dst[a:a + len(idx)])
        self.raw, self.index = dst, None

    def __getitem__(self, index):
        if self.index is not None:
            index = self.index[index]
        if isinstance(index, slice):
            off, stop, step = index.indices(len(self.raw))
            if step != 1:
                raise ValueError("Expected a contiguous range of rows")
            n = max(0, stop - off)
            shape, index = (n,), None
        else:
            off, shape = 0, index.shape
            index = index.reshape(-1).long().contiguous()
            n = len(index)
        d = self.shape[1]
        out = torch.empty((n, d), dtype=self.dtype, device=self.device)
        if n and not _launch_ex(_READ, b"read_rows", (self.raw, index, self.shift, self.factor, out),
                                (d, n, off, self.raw.shape[1]), (n*d + 255) // 256, 256):
            raise RuntimeError("CUDA kernel launch failed")
        return out.view(*shape, d)

    def index_select(self, dim, index):
        if dim != 0:
            raise ValueError("Expected a gather of whole rows")
        return self[index]

    def detach(self):
        return self

    def cpu(self):
        """Materialize normalized float32 rows on CPU in bounded chunks."""
        n, d = self.shape
        out = torch.empty((n, d), dtype=torch.float32, device="cpu")
        step = _step(d)
        for a in range(0, n, step):
            out[a:a + step].copy_(self[a:a + step].to("cpu"))
        return out

    def float(self):
        return self.cpu() if self.device.type == "cpu" else self[:self.shape[0]]

    def to(self, device):
        if self.index is not None:
            raise ValueError("Expected physically ordered rows")
        if self.raw.device.type == "cpu" and torch.device(device).type == "cuda":
            raw = torch.empty_like(self.raw, device=device)
            for i, tile in _upload(self.raw, device):
                raw[i:i+len(tile)].copy_(tile)
        else:
            raw = self.raw.to(device)
        return AffineRows(raw, self.shift.to(device), self.scale)


def _materialize(source, rows, shift, scale):
    # Packing proved every raw value round-trips through half. Stream directly
    # into the float32 reference without holding a duplicate float16 host copy.
    n, d = len(rows), len(shift)
    reference = torch.empty((n, d), dtype=torch.float32, device="cpu")
    step = max(1, (1 << 22) // max(d, 1))
    factor = 1.0 / scale
    for a in range(0, n, step):
        i = rows[a:a + step]
        block = torch.as_tensor(np.ascontiguousarray(source[i]), device="cpu").double()
        reference[a:a + len(i)].copy_(block.sub_(shift).mul_(factor))
    return reference


def upload_packed(source, rows, shift, scale, dev):
    """Stream packed float16 rows directly from host source to GPU without a host copy."""
    n, d = len(rows), len(shift)
    raw = torch.empty((n, d), dtype=torch.float16, device=dev)
    step = _step(d)
    for a in range(0, n, step):
        i = rows[a:a + step]
        host = torch.as_tensor(np.ascontiguousarray(source[i]), device="cpu")
        raw[a:a + len(i)].copy_(host.to(dev, dtype=torch.float16))
    return AffineRows(raw, shift.to(dev), scale)


@contextmanager
def materialize(saved):
    """Expand compact inputs while the map no longer needs their features.

    No GPU object is captured. Exit joins the worker even if the solver
    fails and the caller has to free space before retrying.
    """
    if not isinstance(saved, tuple):
        yield None
        return
    with ThreadPoolExecutor(max_workers=1) as worker:
        yield worker.submit(_materialize, *saved)


def pack_rows(X, dev):
    """Use compact rows only if all values and the final normalization agree exactly."""
    n, d = X.shape
    step = _step(d)
    total = torch.zeros(d, device=dev, dtype=torch.float64)
    raw = None
    for a, block in _upload(X, dev):
        x = block.double()
        h = x.half()
        exact = (x.isfinite() & (x == h)).all()
        if raw is None:
            if not bool(exact):
                return None
            valid = exact
            raw = torch.empty((n, d), device=dev, dtype=torch.float16)
        else:
            valid.logical_and_(exact)
        raw[a:a+len(x)].copy_(h)
        total.add_(x.sum(0))
    if not bool(valid):
        return None
    del block, x, h
    shift = total / float(n)
    ss = torch.zeros((), device=dev, dtype=torch.float64)
    for a in range(0, n, step):
        delta = raw[a:a + step].double() - shift
        ss.add_((delta * delta).sum())
    scale = math.sqrt(max(float(ss) / (n * d), 0.0)) or 1.0
    # Some backends divide by a scalar through a precomputed reciprocal. Require
    # agreement at the float32 output even on values at a rounding boundary.
    for a in range(0, n, step):
        delta = raw[a:a + step].double() - shift
        valid.logical_and_(((delta / scale).float() == (delta * (1.0 / scale)).float()).all())
    return AffineRows(raw, shift, scale) if bool(valid) else None
