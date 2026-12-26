"""The end of a fit: every row moves so that its nearest rows in the data are its nearest rows on the map, for neighbourhoods of all sizes at once.

The recall of row i at size s is the share of its s nearest rows that are among the s nearest on the map. Row j is among them if the disc around i that holds s rows
reaches it. With u = |y_i - y_j|^2 / R^2, R the present radius of that disc, the chance of it is I(s, s) at 1 / (1 + u), the regularised incomplete beta function: the
areas of two discs with s rows each are Gamma(s) variables where the density is even. For s = 1 this is the kernel 1 / (1 + u) of the map itself. A fit ends with an
ascent of the mean of these recalls over the sizes 1, 2, 4, ... 4 k, all weighted alike, which is the area under the curve of the recall over the logarithm of the size.

The gradient has two parts. Neighbours near the edge of a disc are pulled inwards. The rows that stand at the edge, which determine R, are pushed outwards by the same
amount, so that neighbours take the places of strangers. Neighbours well inside a disc and those far out of reach feel nothing. The map as a whole keeps its scale and
its arrangement, which come from the optimisation before.

Ranks do not keep two rows apart that have the same neighbours: the best place of one is that of the other. What is raised is therefore the mean recall plus a thousandth of
the entropy of the map, which for a scatter of points is the mean of log r^2, r the distance of a row from the nearest one. In the gradient this is a push of constant
strength at the size 1. It grows as 1 / r, so that no two rows meet.

Nor do ranks say how much room a group of rows needs: the recalls are the same if a tight group shrinks as a whole. Left alone the rows of such groups end close to each
other, around the rows that are neighbours of many. So no place loses the room it had, room being the logarithm of the radius of the disc of k rows. What a place lacks is
the mean over the k rows around of the room it had less the room it has. If it lacks any, that is added to the push at the edge of the disc of k rows: a single row moves as
it likes, a place that closes up as a whole is pushed apart again, one that has more room than before is left alone. The room that a place had is the mean over all rows up
to the edge of the largest disc, so that small holes in a sheet still close.

A row moves by a share |f| / (1 + |f|) of the longest step, f being its force in units of its own disc. On real data and on sheets the median force is about 0.4 at first
and 0.2 later. In noise, where hardly a neighbour is within reach, it is 5 to 15 times weaker, and the map stays as even as it was.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ._map_tree import MapTree
from ._opt_cuda import _launch_ex

_STEPS = 2.0 / 7.0      # of the ascent, for every epoch of the optimisation before
_RATE = 0.3            # longest first step in radii of the disc that holds k rows; the steps shrink to 0
_LISTS = 8             # searches for the rows that are nearest on the map, evenly spaced
_PER = 4               # rows that stand for the edge of a disc with more than k rows
_ENTROPY = 1e-3        # weight of the entropy of the map beside the mean recall: small, but no two rows may end on one place

_SRC = r"""
extern "C" __global__ void rank_forces(const float* __restrict__ Y, const int* __restrict__ T, const int* __restrict__ W, const int* __restrict__ ladder, const float* __restrict__ share,
    const int* __restrict__ rank, const float* __restrict__ weight, float* __restrict__ g, float* __restrict__ radius, const float* __restrict__ lack, const int N, const int first, const int m, const int w, const int near, const int sizes, const int middle, const float entropy) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float x = Y[2 * (first + i)], y = Y[2 * (first + i) + 1];  // the rows before `first` stay where they are: no force on them is kept
    float s[COLUMNS], back[COLUMNS], inverse[SIZES], held[SIZES], fx = 0.f, fy = 0.f;
    int id[COLUMNS];
    for (int q = 0; q < w; ++q) {                                   // the first `near` in the order of their present distances
        const int j = W[(long long)i * w + q];
        const float dx = x - Y[2 * j], dy = y - Y[2 * j + 1], d = fmaxf(dx * dx + dy * dy, 1e-30f);
        int p = q;
        if (q < near) for (; p > 0 && s[p - 1] > d; --p) { s[p] = s[p - 1]; id[p] = id[p - 1]; }
        s[p] = d; id[p] = j;
        back[q] = 0.f;
    }
    for (int z = 0; z < sizes; ++z) {                               // R^2 of every size: the geometric mean of the squared distances of the rows at the edge
        const int from = ladder[3 * z + 1], to = ladder[3 * z + 2];
        float mean = 0.f;
        for (int q = from; q < to; ++q) mean += logf(s[q]);
        mean /= to - from;
        inverse[z] = expf(-mean); held[z] = 0.f;
        if (z == middle) radius[i] = expf(0.5f * mean);
    }
    for (int q = 0; q < m; ++q) {
        const int j = T[(long long)i * m + q];
        const float dx = x - Y[2 * j], dy = y - Y[2 * j + 1], d = fmaxf(dx * dx + dy * dy, 1e-30f);
        float pull = 0.f;
        for (int z = sizes - 1; z >= 0 && ladder[3 * z] >= rank[q]; --z) {
            const float u = d * inverse[z];
            float p = share[z] * weight[q], t = 4.f / (u + 2.f + 1.f / u);
            for (int e = ladder[3 * z]; e; e >>= 1, t *= t) if (e & 1) p *= t;
            pull += p; held[z] += p;
        }
        pull /= d;
        fx += pull * dx; fy += pull * dy;
        if (j >= first) { atomicAdd(g + 2 * (j - first), -pull * dx); atomicAdd(g + 2 * (j - first) + 1, -pull * dy); }
    }
    if (lack) {                                                     // the rows of the disc that gives the radius have less room than they had, on average: its edge is pushed out as well
        const int inside = ladder[3 * middle];
        float mean = lack[first + i];
        for (int q = 0; q < inside; ++q) mean += lack[id[q]];
        held[middle] += fmaxf(mean, 0.f) / (1 + inside);
    }
    if (ladder[0] == 1) held[0] += entropy;
    for (int z = 0; z < sizes; ++z) { const int from = ladder[3 * z + 1], to = ladder[3 * z + 2]; for (int q = from; q < to; ++q) back[q] += held[z] / (to - from); }
    for (int q = 0; q < w; ++q) {
        const int j = id[q];
        const float dx = x - Y[2 * j], dy = y - Y[2 * j + 1], push = back[q] / s[q];
        fx -= push * dx; fy -= push * dy;
        if (j >= first) { atomicAdd(g + 2 * (j - first), push * dx); atomicAdd(g + 2 * (j - first) + 1, push * dy); }
    }
    atomicAdd(g + 2 * i, fx); atomicAdd(g + 2 * i + 1, fy);
}
extern "C" __global__ void rank_step(float* __restrict__ Y, float* __restrict__ g, const float* __restrict__ radius, const int N, const float typical, const float rate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float unit = fminf(radius[i], typical), x = g[2 * i] * unit, y = g[2 * i + 1] * unit;             // the row's own disc, but not one that is wider than usual
    const float step = rate * unit / (1.f + sqrtf(x * x + y * y));
    Y[2 * i] -= step * x; Y[2 * i + 1] -= step * y;
    g[2 * i] = g[2 * i + 1] = 0.f;
}
"""


def edge(size: int) -> tuple[int, int]:
    """The ranks, counted from 0, of the rows around the edge of a disc that holds `size` rows: from 2 / 3 to 4 / 3 of it."""
    return max(1, math.ceil(2 * size / 3)) - 1, max(1, 4 * size // 3)


def kept_ranks(k: int, known: int) -> tuple[list[int], list[float]]:
    """Which of the `known` nearest rows of every row the ascent uses, counted from 0, and what each counts: the first k, and every third of the others."""
    far = list(range(k + 1, known, 3)) if known - k > k else list(range(k, known))
    return list(range(min(k, known))) + far, [1.0] * min(k, known) + [(known - k) / max(len(far), 1)] * len(far)


def ladder(N: int, k: int, known: int, sizes: tuple[int, ...] | None = None) -> tuple[list[tuple[int, int, int]], list[int], int]:
    """The sizes (1, 2, 4, ... 4 k if not given), each with the columns of the rows at its edge; the ranks on the map that the columns stand for; and how many of them, the first, are ranked anew in every step."""
    sizes = sorted(set(sizes or (max(1, round(4 * k / 2**z)) for z in range(2 + math.ceil(math.log2(4 * k))))))
    ranked = min(edge(k)[1], N - 1)
    columns, steps = list(range(ranked)), []
    for s in sizes:
        if s >= N - 1 or s > known:
            continue
        a, b = edge(s)
        b = min(b, N - 1)
        if b > ranked:                                                                   # some rows stand for the edge
            some = list(range(a, b)) if b - a <= _PER else [a + int((q + 0.5) * (b - a) / _PER) for q in range(_PER)]
            a, b = len(columns), len(columns) + len(some)
            columns += some
        steps.append((s, a, b))
    return steps, columns, ranked


def source(steps: list, columns: list) -> str:
    return f"#define COLUMNS {len(columns)}\n#define SIZES {len(steps)}\n" + _SRC


class _Recall:
    """The recall of the last rows of a map, those from `first` on, at the sizes given or at all. near: their nearest rows in the data, those of kept_ranks(k, known).
    around: room for the rows around every one of them on the map; it and near can be tables in main memory (see `_paged`)."""

    def __init__(self, near, first: int, k: int, known: int, sizes: tuple[int, ...] | None = None, around=None):
        self.rows, self.first, self.around, dev = len(near), first, around, near.device
        self.near = near.to(torch.int32).contiguous() if torch.is_tensor(near) else near
        self.sizes, self.columns, self.ranked = ladder(first + self.rows, k, known, sizes)
        if self.sizes:
            ints, floats = (lambda v: torch.tensor(v, device=dev, dtype=torch.int32)), (lambda v: torch.tensor(v, device=dev, dtype=torch.float32))
            ranks, weight = kept_ranks(k, known)
            share = [math.exp(math.lgamma(2 * s) - 2 * math.lgamma(s) - s * math.log(4.0)) / s for s, _, _ in self.sizes]
            self.fixed = ints(self.sizes), floats(share), ints(ranks) + 1, floats(weight)
            self.middle = max(z for z, (s, _, _) in enumerate(self.sizes) if s <= k)              # the size that gives a row its unit of length
            self.code, self.radius = source(self.sizes, self.columns), torch.empty(self.rows, device=dev)

    def search(self, Y: torch.Tensor) -> None:
        """The rows around every one of them on the map. A row is not its own neighbour."""
        if not self.first:
            self.around = MapTree(Y).nearest(None, max(self.columns) + 1, self.columns, self.around)
            return
        around = MapTree(Y).nearest(Y[self.first:].contiguous(), max(self.columns) + 2)
        own = around == torch.arange(self.first, self.first + self.rows, device=Y.device)[:, None]
        own[:, -1] |= ~own.any(1)
        self.around = around[~own].view(self.rows, -1)[:, self.columns].to(torch.int32).contiguous()

    def forces(self, Y: torch.Tensor, g: torch.Tensor, lack: torch.Tensor | None = None) -> None:
        """Adds the downhill direction to g. lack: how much less room every row of the map has than it should keep, as the logarithm of a radius."""
        _run(self.code, b"rank_forces", (Y, self.near, self.around, *self.fixed, g, self.radius, lack), (self.rows, self.first, self.near.shape[1], len(self.columns), self.ranked, len(self.sizes), self.middle, _ENTROPY), self.rows)

    def mean_around(self, x: torch.Tensor, step: int = 1 << 20) -> torch.Tensor:
        """For every row the mean of x over the rows up to the edge of its largest disc."""
        ranks = torch.tensor([-1, *self.columns, 2 * self.columns[-1] - self.columns[-2]], device=x.device, dtype=x.dtype)
        share = 0.5 * (ranks[2:] - ranks[:-2])                                           # the ranks that every column stands for
        share, out = share / share.sum(), torch.empty_like(x)
        if not torch.is_tensor(self.around):
            torch.cuda.synchronize(x.device)                                             # the device may still be writing the table
        for a in range(0, len(x), step):
            out[a:a + step] = (x[self.around[a:a + step].long()] * share).sum(1)             # row by row: the same for any number of threads
        return out


def _climb(y: torch.Tensor, terms: list, epochs: int, copied: torch.Tensor | None = None, keep: bool = False) -> bool:
    """Moves the rows y uphill on the sum of `terms`: recalls, each with the map it looks at, of which y is a part. keep: every place keeps its room; all rows move then. False
    if there is nothing to do."""
    terms, steps = [(term, at) for term, at in terms if term.sizes], round(_STEPS * epochs)
    if not terms or steps < 1:
        return False
    g, typical, search = torch.zeros_like(y), 0.0, {steps * z // _LISTS for z in range(_LISTS)}
    room = wanted = lack = None
    for step in range(steps):
        for term, at in terms:
            if step in search:
                term.search(at)
                if room is not None:
                    wanted = term.mean_around(room)
            term.forces(at, g, lack)
        radius = terms[0][0].radius
        if step == 0:
            typical = float(radius.median())
        if keep:
            lack = radius.log()
            if room is None:
                room = lack.clone()
                wanted = terms[0][0].mean_around(room)
            lack = lack.neg_().add_(wanted)
        if copied is not None:
            radius = radius * (1.0 - copied)
        _run(terms[0][0].code, b"rank_step", (y, g, radius), (len(y), typical, _RATE * (1.0 - step / steps)), len(y))
    return True


def _paged(table, k: int, known: int, pages, step: int = 1 << 18) -> tuple:
    """The columns kept_ranks(k, known) of a table in main memory, and room for the rows around every one on the map. Both lie on the device if there is space for them and for the
    rest of the ascent, else in main memory, where the kernels read them row by row."""
    N, ranks = len(table), kept_ranks(k, known)[0]
    free, tables = pages.available() - 128 * N, []
    for width in (len(ranks), len(ladder(N, k, known)[1])):
        there = 4 * N * width <= free
        free -= 4 * N * width * there
        tables.append(torch.empty((N, width), device=pages.device, dtype=torch.int32) if there else pages.host((N, width), torch.int32))
    near, known_rows = (tables[0], table) if torch.is_tensor(tables[0]) else (tables[0].host, table.host)
    torch.cuda.synchronize(pages.device)                                                 # which may still be writing the table
    for a in range(0, N, step):
        near[a:a + step] = known_rows[a:a + step][:, ranks]
    return tuple(tables)


@torch.no_grad()
def ascend(Y: torch.Tensor, near, k: int, known: int, epochs: int, pages=None) -> torch.Tensor:
    """The map Y after the ascent. near: the nearest rows of every row in the data, those of kept_ranks(k, known); epochs: those of the optimisation before. pages: the main memory
    of a fit that does not fit on the device (see `_stream`); near is then the table of all known neighbours in it."""
    Y = Y.clone(memory_format=torch.contiguous_format)
    near, around = (near, None) if pages is None else _paged(near, k, known, pages)
    if not _climb(Y, [(_Recall(near, 0, k, known, around=around), Y)], epochs, keep=True):
        return Y
    mu = Y.mean(0, keepdim=True, dtype=torch.float64).to(Y.dtype) if Y.is_cuda else torch.from_numpy(np.mean(Y.numpy(), axis=0, dtype=np.float64, keepdims=True)).to(Y.dtype)
    return Y - mu


@torch.no_grad()
def join(Y: torch.Tensor, new: torch.Tensor, near: torch.Tensor, among: torch.Tensor, k: int, epochs: int, copied: torch.Tensor | None = None) -> torch.Tensor:
    """The places of the rows `new` that join the finished map Y, whose rows all stay where they are: an ascent like that at the end of a fit.

    near: the 4 k nearest rows of every new one in the data, those of Y counted first; among: its k nearest among the new ones alone. Raised is the recall at every
    second size of a fit among all rows, 1, sqrt(k), k and 4 k, and at the size k within the batch, so that new rows find each other as well as the rows that were there
    before. All sizes of a fit would cost recall to the rows of Y, which do not make room. copied: how far every new row is a copy of its nearest row (see `_place`): so much smaller is the disc in
    which it moves, and a copy stays with its original.
    """
    n, Y = len(Y), torch.cat([Y, new]).contiguous()
    terms = [_Recall(rows[:, kept_ranks(k, rows.shape[1])[0]], first, k, rows.shape[1], sizes) for rows, first, sizes in ((near, n, (1, round(math.sqrt(k)), k, 4 * k)), (among, 0, (k,)))]
    _climb(Y[n:], [(term, Y if term.first else Y[n:]) for term in terms], epochs, copied)
    return Y[n:].clone()


def _run(code, name, tensors, scalars, N):
    if not _launch_ex(code, name, tensors, scalars, (N + 127) // 128, 128):
        raise RuntimeError("MERIDIAN needs cuda-bindings to optimise every row on a GPU")
