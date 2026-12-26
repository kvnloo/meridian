"""The room of new rows in a finished map: one CUDA kernel for every epoch of the relaxation in `_incremental`.

New rows are pulled along their links and pushed by the fitted rows, whose field is read from a mesh, and by each other. The kernel sums the pairs of new rows one by
one, up to _EXACT rows; above, their push comes from a mesh as well. The total of the similarities, by which the push is divided, is the one of the epoch before: so the
device never has to wait.

A finished map is at rest, and so are new rows that are like its own: what these have moved in common is taken back (`at_rest`).
"""
from __future__ import annotations

import math

import torch

from ._map_tree import MapTree
from ._opt_cuda import _launch_ex

_EXACT = 16384         # new rows whose pairs are summed one by one
_LOOK = 8              # epochs between two looks at how far the rows still move, and whether they are still on the mesh
_FRESH = 3             # epochs for which the push of the new rows on each other is kept, if it comes from a mesh

_SRC = r"""
extern "C" __global__ void relax(const float2* __restrict__ Y, const float2* __restrict__ y, float2* __restrict__ next, const long long* __restrict__ from, const int* __restrict__ to, const float* __restrict__ weight,
    const float* __restrict__ Phi, const float* __restrict__ Fx, const float* __restrict__ Fy, const float2* __restrict__ among, float2* __restrict__ m, float2* __restrict__ v, double* __restrict__ Z, double* __restrict__ moved,
    const int M, const int N, const int G, const int core, const float left, const float low, const float h, const float fixed, const float pull, const float push, const float tail,
    const float b1, const float b2, const float c1, const float c2, const float rate, const float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    const float2 p = y[i];
    const float top = G - 1.0001f, ur = (p.x - left) / h, vr = (p.y - low) / h, u = fminf(fmaxf(ur, 0.f), top), t = fminf(fmaxf(vr, 0.f), top);
    const int a = (int)u, b = (int)t;
    const float fx = u - a, fy = t - b, w00 = (1.f - fx) * (1.f - fy), w10 = fx * (1.f - fy), w01 = (1.f - fx) * fy, w11 = fx * fy;
    const long long at = (long long)a * G + b;
    const float out = ((ur - u) * (ur - u) + (vr - t) * (vr - t)) * h * h, fade = 1.f / (1.f + out), slope = fade * sqrtf(fade);
    float rx = slope * (w00 * Fx[at] + w10 * Fx[at + G] + w01 * Fx[at + 1] + w11 * Fx[at + G + 1]), ry = slope * (w00 * Fy[at] + w10 * Fy[at + G] + w01 * Fy[at + 1] + w11 * Fy[at + G + 1]);
    double z = out == 0.f ? 2.0 * (w00 * Phi[at] + w10 * Phi[at + G] + w01 * Phi[at + 1] + w11 * Phi[at + G + 1]) : 0.0;
    if (among) { rx += among[i].x; ry += among[i].y; }
    else {
        float held = 0.f;
        for (int j = 0; j < M; ++j) {
            const float dx = p.x - y[j].x, dy = p.y - y[j].y, r2 = dx * dx + dy * dy, q = j == i ? 0.f : 1.f / (1.f + r2), k = core && j != i ? q / (h * h + r2) : q * q;
            held += q; rx += k * dx; ry += k * dy;
        }
        z += held;
    }
    atomicAdd(Z + 1, z);                                           // Z[0]: the total of the epoch before, Z[1]: of this one
    if (rate == 0.f) return;                                       // before the first step only the total is wanted
    float gx = 0.f, gy = 0.f;
    for (long long e = from[i]; e < from[i + 1]; ++e) {
        const int j = to[e];
        const float2 o = j < N ? Y[j] : y[j - N];
        const float dx = p.x - o.x, dy = p.y - o.y, q = 1.f / (1.f + dx * dx + dy * dy), k = weight[e] * (q + tail * sqrtf(q));
        gx += k * dx; gy += k * dy;
    }
    const float scale = push / fmaxf(fixed + (float)Z[0], 1e-12f);
    gx = pull * gx + scale * rx; gy = pull * gy + scale * ry;
    const float norm = sqrtf(gx * gx + gy * gy), clip = norm > 50.f ? 50.f / norm : 1.f;
    gx *= clip; gy *= clip;
    m[i].x = b1 * m[i].x + (1.f - b1) * gx; m[i].y = b1 * m[i].y + (1.f - b1) * gy;
    v[i].x = b2 * v[i].x + (1.f - b2) * gx * gx; v[i].y = b2 * v[i].y + (1.f - b2) * gy * gy;
    float sx = rate * m[i].x * c1 / (sqrtf(v[i].x * c2) + 1e-8f), sy = rate * m[i].y * c1 / (sqrtf(v[i].y * c2) + 1e-8f);
    const float length = sqrtf(sx * sx + sy * sy), less = length > cap ? cap / length : 1.f;
    sx *= less; sy *= less;
    next[i] = make_float2(p.x - sx, p.y - sy);
    atomicAdd(moved, (double)(sx * sx + sy * sy));
}
"""


@torch.no_grad()
def relax(Y: torch.Tensor, y: torch.Tensor, field, source: torch.Tensor, to: torch.Tensor, weight: torch.Tensor, *, pull: float, push: float, tail: float, steps: int, together: int,
          settles: bool, rate, cap: float, b1: float, b2: float, still: float) -> torch.Tensor:
    """The places y of the new rows after at most `steps` epochs in the map Y, whose rows stay.

    field: the push of Y on a mesh (`_FrozenRefField2D`); source, to, weight: the links, from new rows to rows of Y and, from len(Y) on, to new ones; rate(epoch): the longest
    step; together: epochs in which links pull twice as hard; settles: whether to stop once the root mean square of the steps stays below `still` for three epochs.
    """
    from .primitives import fft_cauchy_repulsion_2d
    N, M, dev, G = len(Y), len(y), y.device, field.G
    order, start = source.argsort(stable=True), torch.zeros(M + 1, device=dev, dtype=torch.int64)
    start[1:] = torch.bincount(source, minlength=M).cumsum(0)
    to, weight = to[order].to(torch.int32), weight[order].float().contiguous()
    Y, y = Y.float().contiguous(), y.float().clone(memory_format=torch.contiguous_format)
    spare, m, v = torch.empty_like(y), torch.zeros_like(y), torch.zeros_like(y)
    Z, moved, calm, box, among, own = torch.zeros(steps + 2, device=dev, dtype=torch.float64), torch.zeros(steps + 1, device=dev, dtype=torch.float64), 0, {}, None, 0.0
    for epoch in range(steps + 1):
        if epoch % _LOOK == 1:
            field.follow(y)
        if M > _EXACT and epoch % _FRESH == 0:
            among, own = fft_cauchy_repulsion_2d(y, grid_size=G, beta_rep=1.0, core=field.core, step_size=rate(max(epoch, 1)), box_cache=box)
            own = float(own)
            among = (among * (-own / 4.0)).contiguous()
        if not _launch_ex(_SRC, b"relax", (Y, y, spare, start, to, weight, field.Phi_flat, field.Fx_flat, field.Fy_flat, among, m, v, Z[epoch:], moved[epoch:]),
                          (M, N, G, int(field.core), *field.corner, field.h, float(field.Z_ref_ref + own), pull * (2.0 if epoch <= together else 1.0), push, tail, b1, b2,
                           1.0 / (1.0 - b1 ** max(epoch, 1)), 1.0 / (1.0 - b2 ** max(epoch, 1)), rate(epoch) if epoch else 0.0, cap), (M + 127) // 128, 128, fast_math=True):
            raise RuntimeError("MERIDIAN needs cuda-bindings to add rows to a map on a GPU")
        if not epoch:
            continue
        y, spare = spare, y
        if settles and epoch > together + 8 and epoch % _LOOK == 0:
            for square in moved[max(epoch - _LOOK + 1, together + 9):epoch + 1].tolist():
                calm = calm + 1 if math.sqrt(square / M) < still else 0
                if calm >= 3:
                    return y
    return y


@torch.no_grad()
def at_rest(placed: torch.Tensor, moved: torch.Tensor, near: torch.Tensor, N: int) -> torch.Tensor:
    """The places `moved` of new rows after a relaxation that began at `placed`, less what those of a known kind have moved in common.

    The links and the push of a relaxation are not all that holds a finished map: under them alone its own rows would move, in noise far inwards, and new rows that are like
    them do. So around every place the mean move of the known rows is taken back: on balance none of them flow in or out, and their density stays what the fitted rows have
    given them. How a row moves against the others around it is its own. Rows of a new kind are free, for they need room that the map does not have.

    near: the k nearest rows of every new one in the data, the new ones counted from N, the number of fitted rows, on. In a batch that is drawn like the fitted rows, N of
    N + M of them are fitted ones, give or take. What a row and the new rows among its neighbours lack of that share is compared with what chance would do: `known` is how
    often it would leave them as few fitted neighbours or fewer. The mean is one over the row and the k new ones around it, and it is shrunk by its own error (James and
    Stein): a move that all share counts in full, one that cannot be told from 0 does not count.
    """
    (M, k), new = near.shape, near >= N
    several, lack = 1.0 + new.sum(1), 1.0 - (~new).to(placed.dtype).mean(1) * (N + M) / N
    lack = (lack + torch.where(new, lack[(near - N).clamp_min(0)], 0.0).sum(1)) / several
    known = torch.erfc(lack.clamp_min(0.0) * (0.5 * several * k * N / M).sqrt())
    around = torch.cat([torch.arange(M, device=near.device)[:, None], MapTree(placed).nearest(None, min(k, M - 1)).long()], 1)
    weight, move = known[around], (moved - placed)[around]
    total = weight.sum(1).clamp_min(1e-12)
    mean = (weight[:, :, None] * move).sum(1) / total[:, None]
    spread = (weight * (move - mean[:, None]).square().sum(2)).sum(1) / total
    others = (total.square() / weight.square().sum(1).clamp_min(1e-24) - 1.0).clamp_min(1e-6)     # rows in the mean, by their weights, but one
    sure = (1.0 - spread / (others * mean.square().sum(1)).clamp_min(1e-30)).clamp_min(0.0)
    return moved - (known * sure)[:, None] * mean
