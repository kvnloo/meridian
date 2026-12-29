"""CPU twins of the CUDA kernels behind fits over every row.

Such a fit runs the same code on both devices: `_opt_cuda._launch_ex` takes the CUDA kernel for tensors on a GPU, and for tensors on
the CPU the function of the same name in this file. The arguments are the same and, up to rounding, so are the results. The results of
these functions do not depend on the number of threads: a sum that several threads add to is split into a fixed number of parts. What
NumPy and its linear algebra compute between two of them can differ in the last bits, and with it the map.
"""
import contextlib
import functools
import math
import os
import queue
import subprocess
import sys
import threading

import numpy as np
import numba as _numba
from numba import config, get_num_threads, njit, prange, types
from . import _arrays as xp

from . import _cpu

F = np.float32
_FAST = {"nnan", "nsz", "arcp", "contract", "afn", "reassoc"}          # infinity keeps its meaning
_NB_VER = tuple(int(p) for p in _numba.__version__.split(".")[:2] if p.isdigit())
if _NB_VER < (0, 61):
    # Numba < 0.61 omits registering parallel-runtime symbols (e.g. allocate_sched)
    # when every parallel kernel is loaded warm from disk cache in a fresh process.
    @njit(parallel=True, cache=False, nogil=True)
    def _init_parallel_runtime():
        acc = 0
        for i in prange(1):
            acc += i
        return acc
    _init_parallel_runtime()

_ON = dict(cache=True, parallel=True, fastmath=_FAST, error_model="numpy")
_PARTS = 64            # parts of a sum over rows, at most
_MIX = 7919            # a prime: block (j * _MIX) % n is the j-th to be done, so that every thread gets a mixture of light and heavy blocks; if it divides n, they are done in turn

# The types that the kernels declare for their arguments: x is a float, n an integer, the others are arrays with one or two dimensions. An
# argument that is missing comes as an empty array, so that every kernel is compiled once.
x, n = types.float32, types.int64
f1, f2, f3, d1, d2, d3, n1, n2 = x[::1], x[:, ::1], x[:, :, ::1], types.float64[::1], types.float64[:, ::1], types.float64[:, :, ::1], n[::1], n[:, ::1]
i1, i2, h1, h2, u1, b1, b2 = (types.int32[::1], types.int32[:, ::1], types.int16[::1], types.int16[:, ::1], types.uint8[::1],
                              types.boolean[::1], types.boolean[:, ::1])


@functools.lru_cache(None)
def _nothing(array: types.Array) -> np.ndarray:
    return np.empty((0,) * array.ndim, str(array.dtype))


def _declared(kernel) -> tuple:
    return tuple(getattr(kernel, "py_func", kernel).__annotations__.values())


def run(name: bytes, tensors, scalars) -> bool:
    """The kernel of this name on the CPU. False if it has no twin."""
    kernel = globals().get(name.decode())
    if kernel is None:
        return False
    arrays = (_nothing(kind) if t is None else t.numpy() for t, kind in zip(tensors, _declared(kernel)))
    plain = (getattr(s, "value", s) for s in scalars)
    _cpu._compute(kernel, *arrays, *(F(s) if isinstance(s, float) else int(s) for s in plain))
    return True


# ---------------------------------------------------------------------------
# Compiling before the first fit
# ---------------------------------------------------------------------------

_WORKERS = 8           # processes that compile, at most: the longest kernel takes a seventh of the time of all
_ROOM = 1 << 30        # free memory for each of them; it takes up to 0.7 GB
_PATIENCE = 300.0      # seconds after which one that hangs is stopped
_START = "import sys; sys.path[:] = sys.argv[1:]; from meridian._kernels_cpu import _compile_on_request as f; f()"
_ahead = threading.Lock()
_tried = False


def _needed() -> dict:
    """The kernels of a fit, those of `_cpu` that it calls included, and the types of their arguments."""
    others = {"_update_nearest": (f2, f2, f1), "_accept_centers": (f2, f1, n1, d1, types.float64)}
    found = {name: (kernel, _declared(kernel)) for name, kernel in globals().items() if name[0] != "_" and hasattr(kernel, "py_func")}
    return found | {name: (getattr(_cpu, name), kinds) for name, kinds in others.items()}


def _compile_on_request() -> None:
    """In a process of its own: compiles the kernels whose names arrive, and answers when each is on disk."""
    kernels = _needed()
    for line in sys.stdin:
        kernel, kinds = kernels[line.strip()]
        kernel.compile(kinds)
        print("done", flush=True)


def _compile_elsewhere(names: list[str], workers: int) -> None:
    """Compiles these kernels in other processes, which leave them in Numba's cache on disk."""
    waiting = queue.SimpleQueue()
    for name in names:
        waiting.put(name)
    home = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    command = [sys.executable, "-c", _START, *sys.path, home]                            # the same modules as here
    alone = {**os.environ, "NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}

    def serve():
        stop = None
        try:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=alone,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as worker:
                stop = threading.Timer(_PATIENCE, worker.kill)
                stop.daemon = True
                stop.start()
                while True:
                    print(waiting.get_nowait(), file=worker.stdin, flush=True)
                    if not worker.stdout.readline():
                        break
        except (OSError, queue.Empty):
            pass
        finally:
            if stop is not None:
                stop.cancel()
    threads = [threading.Thread(target=serve, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def compile_ahead(memory: float) -> None:
    """Numba compiles one kernel after the other, which takes about a minute. Before the first fit after an installation some processes share
    the work, as many as threads and free memory (in bytes) allow. This process then finds the kernels on disk; any that is missing it compiles
    when it calls it."""
    global _tried
    with _ahead:
        if _tried or config.DISABLE_JIT or getattr(sys, "frozen", False) or "python" not in os.path.basename(sys.executable or "").lower():
            return
        _tried = True
        kernels = _needed()
        names = sorted(kernels, key=lambda name: len(kernels[name][0].py_func.__code__.co_code))                    # long code takes long to compile
        kernel, kinds = kernels[names[0]]
        kernel.compile(kinds)
        workers = int(min(get_num_threads(), xp.get_num_threads(), _WORKERS, memory / _ROOM))
        if kernel.stats.cache_hits or memory < 2 * _ROOM or workers < 1 or not kernel.stats.cache_path:                 # it was on disk, or RAM is below two-process headroom
            return
        busy = os.path.join(kernel.stats.cache_path, "meridian.compiling")
        try:
            os.close(os.open(busy, os.O_CREAT | os.O_EXCL))
        except OSError:                                                                  # another process shares the work out at this moment
            return
        try:
            _compile_elsewhere(names[:0:-1], workers)
        finally:
            with contextlib.suppress(OSError):
                os.remove(busy)


@njit(inline="always")
def _decode(u):
    x = F(np.uint16(u)) * F(1.0 / 65535.0)
    return x * x


# ---------------------------------------------------------------------------
# Neighbour graph
# ---------------------------------------------------------------------------

@njit(inline="always")
def _later(a, i, b, j):
    # Stable ascending order, with NaNs after all numbers (including +inf).
    if a == b:
        return i > j
    if np.isnan(a):
        return not np.isnan(b) or i > j
    return a > b


@njit(inline="always")
def _restore(values, ids, i, size, val, col):
    while 2 * i + 1 < size:
        c = 2 * i + 1
        if c + 1 < size and _later(values[c + 1], ids[c + 1], values[c], ids[c]):
            c += 1
        if not _later(values[c], ids[c], val, col):
            break
        values[i], ids[i] = values[c], ids[c]
        i = c
    values[i], ids[i] = val, col


@njit(cache=True, parallel=True, nogil=True)
def ordered_prefix(a: f2, values: f2, ids: n2):
    """First k entries of a stable row sort. Only the output heap lives in memory."""
    k = ids.shape[1]
    for r in prange(len(a)):
        row, v, j = a[r], values[r], ids[r]
        for t in range(k):
            v[t], j[t] = row[t], t
        for t in range(k // 2 - 1, -1, -1):
            _restore(v, j, t, k, v[t], j[t])
        for t in range(k, len(row)):
            if k and _later(v[0], j[0], row[t], t):
                _restore(v, j, 0, k, row[t], t)
        for t in range(k - 1, 0, -1):
            val, col = v[t], j[t]
            v[t], j[t] = v[0], j[0]
            _restore(v, j, 0, t, val, col)


@njit(**_ON)
def merge_nearest(dots: f2, query: i1, query2: f1, cand2: f1, best_d: f2, best_i: i2, n_query: n, n_cand: n, k: n, first: n):
    for r in prange(n_query):
        i, own = query[r], query2[r]
        D, I = best_d[i], best_i[i]
        for a in range(0, n_cand, 64):
            dot, c2, low = dots[r, a:a + 64], cand2[a:a + 64], F(np.inf)
            for c in range(len(c2)):
                low = min(low, own + c2[c] - F(2.0) * dot[c])
            if not low < D[k - 1]:
                continue
            for c in range(len(c2)):
                d, j = max(own + c2[c] - F(2.0) * dot[c], F(0.0)), first + a + c
                if j == i or not d < D[k - 1]:
                    continue
                listed = False                                          # its inverted list was probed twice (tied centres)
                for t in range(k):
                    listed |= I[t] == j
                if listed:
                    continue
                t = k - 1
                while t > 0 and (D[t - 1] > d or (D[t - 1] == d and I[t - 1] > j)):
                    D[t], I[t] = D[t - 1], I[t - 1]
                    t -= 1
                D[t], I[t] = d, j


@njit(cache=True, parallel=True, error_model="numpy")
def nearest_in_lists(X: f2, Q: f2, row: n1, tab: h2, end: i1, ids: n2, m: n, w: n, k: n):
    """No twin in CUDA. For the queries row: the k nearest rows in their lists by distances in double precision, equal ones by id; -1 where there are fewer."""
    for r in prange(m):
        q, near, best = Q[row[r]], ids[row[r]], np.full(k, np.inf)
        near[:] = -1
        for t in range(w):
            c = tab[row[r], t]
            for i in range(end[c], end[c + 1]):
                p, d = X[i], 0.0
                for b in range(len(q)):
                    u = np.float64(q[b]) - np.float64(p[b])
                    d += u * u
                s = k - 1
                if d < best[s] or (d == best[s] and i < near[s]):
                    while s > 0 and (d < best[s - 1] or (d == best[s - 1] and i < near[s - 1])):
                        best[s], near[s] = best[s - 1], near[s - 1]
                        s -= 1
                    best[s], near[s] = d, i


@njit(**_ON)
def shared_neighbours(nb: i2, prof: h2, out: f2, row0: n, n: n, k: n):
    size = 8
    while size < 4 * k:
        size *= 2
    for block in prange((n + 31) // 32):
        key, val = np.empty(size, np.int32), np.empty(size, np.float32)           # hash table of the neighbours of one row
        for r in range(32 * block, min(32 * block + 32, n)):
            i = row0 + r
            key[:] = -1
            for a in range(k):
                v = nb[i, a]
                h = ((np.int64(v) * 2654435761) >> 12) & (size - 1)
                while key[h] >= 0:
                    h = (h + 1) & (size - 1)
                key[h], val[h] = v, _decode(prof[i, a])
            for t in range(k):
                j, s = nb[i, t], F(0.0)
                for a in range(k):
                    v = nb[j, a]
                    h = ((np.int64(v) * 2654435761) >> 12) & (size - 1)
                    while key[h] >= 0:
                        if key[h] == v:
                            s += val[h] * _decode(prof[j, a])
                            break
                        h = (h + 1) & (size - 1)
                out[r, t] = s


@njit(**_ON)
def symmetrise(nb: i2, p: h2, w: h2, one_way: b2, n_edges: n1, k: n):
    for i in prange(len(nb)):
        for s in range(k):
            j, x, solo = nb[i, s], _decode(p[i, s]), True
            for b in range(k):
                if nb[j, b] == i:
                    x += _decode(p[j, b])
                    solo = False
                    break
            w[i, s] = np.int16(np.uint16(np.sqrt(F(0.5) * x) * F(65535.0) + F(0.5)))
            one_way[i, s] = solo


@njit(inline="always")
def _edge(word, code, packed):
    # Mixed-layout calls still see the complete 16-bit weight, including
    # the low byte carried by the endpoint's otherwise unused high bits.
    if packed:
        return word & 0xFFFFFF, _decode((np.int64(code) << 8) | ((word >> 24) & 255))
    return word, _decode(code)


@njit(inline="always")
def _nibble(word, tag, p):
    upper = (np.int64(tag) >> ((p & 1) * 4)) & 15
    return word & 0xFFFFF, _decode((upper << 12) | ((word >> 20) & 4095))


@njit(inline="always")
def _paired(nb, w):
    return w.itemsize == 1 and w.shape[0] == 1 and w.size == (nb.size + 1) // 2


@njit(inline="always")
def _out_edge(nb, w, i, j):
    if _paired(nb, w):
        p = np.int64(i) * nb.shape[1] + j
        return _nibble(nb[i, j], w[0, p // 2], p)
    return _edge(nb[i, j], w[i, j], w.itemsize == 1)


@njit(inline="always")
def _in_edge(rev, tags, p, paired):
    if paired:
        return _nibble(rev[p], tags[p // 2], p)
    return _edge(rev[p], tags[p], tags.itemsize == 1)


@njit(inline="always")
def _address(to, tags, i, j):
    if to.itemsize == 2:
        return (np.int64(to[i, j]) & 65535) | (np.int64(tags[np.int64(i) * to.shape[1] + j]) << 16)
    return to[i, j]


@njit(inline="always")
def _incoming(to, rev, tags, p):
    if to.itemsize == 2:
        byte = np.int64(tags[to.size + p])
        return byte >> 4, (np.int64(rev[p]) & 65535) | ((byte & 15) << 16)
    return np.int64(tags[p]), np.int64(rev[p])


@njit(**_ON)
def attract(Y: f2, nb: i2, w: h2, ptr: n1, rev: i1, rev_w: h1, out: f2, N: n, k: n, scale: x):
    for i in prange(N):
        x, y, fx, fy = Y[i, 0], Y[i, 1], F(0.0), F(0.0)
        for s in range(k):
            j, strength = _out_edge(nb, w, i, s)
            dx, dy = x - Y[j, 0], y - Y[j, 1]
            c = strength / (F(1.0) + dx * dx + dy * dy)
            fx += c * dx
            fy += c * dy
        for p in range(ptr[i], ptr[i + 1]):
            j, strength = _in_edge(rev, rev_w, p, _paired(nb, w))
            dx, dy = x - Y[j, 0], y - Y[j, 1]
            c = strength / (F(1.0) + dx * dx + dy * dy)
            fx += c * dx
            fy += c * dy
        out[i, 0], out[i, 1] = fx * scale, fy * scale


# ---------------------------------------------------------------------------
# Far links
# ---------------------------------------------------------------------------

@njit(cache=True, parallel=True, error_model="numpy")
def team_mates(X: f2, lists: i1, start: i1, near: i2, member: i1, member_ticket: i1, ticket: i1, patch: i1, stretch2: f2, to: i2, N: n, D: n, n_near: n, first: n, enough: x, n_team: n, s: n, offset: n, m: n, n_patch: n):
    for block in prange((N + 255) // 256):
        best, ids = np.empty(s, np.float32), np.empty(s, np.int32)
        for r in range(256 * block, min(256 * block + 256, N)):
            i = member[r]
            best[:] = np.inf
            ids[:] = i
            team = ticket[i] * n_team // N
            lo, hi = (team * N + n_team - 1) // n_team, ((team + 1) * N + n_team - 1) // n_team
            seen, a = F(0.0), 0
            while a < n_near and (a < first or seen < enough):
                l = near[lists[i], a]
                a += 1
                end = start[l + 1]
                seen += F(end - start[l])
                p, q = start[l], end
                while p < q:
                    mid = p + (q - p) // 2
                    if member_ticket[mid] < lo:
                        p = mid + 1
                    else:
                        q = mid
                while p < end and member_ticket[p] < hi:
                    c = member[p]
                    p += 1
                    if c == i:
                        continue
                    d = _cpu._ticket_distance(X[i], X[c])
                    if len(stretch2) > 0:
                        d *= stretch2[patch[i], patch[c]]
                    if d >= best[s - 1]:
                        continue
                    t = s - 1
                    while t > 0 and best[t - 1] > d:
                        best[t], ids[t] = best[t - 1], ids[t - 1]
                        t -= 1
                    best[t], ids[t] = d, c
            for t in range(s):
                to[i, offset + t] = ids[t]


@njit(**_ON)
def attract_far(Y: f2, to: i2, ptr: n1, rev: i1, rev_level: u1, weight: f1, width2: f1, out: f2, mass: f1, N: n, m: n, s: n, scale: x):
    half = F(0.5) / F(s)
    for i in prange(N):
        x, y, fx, fy, total = Y[i, 0], Y[i, 1], F(0.0), F(0.0), F(0.0)
        for l in range(m // s):
            a = half * weight[l]
            if a == F(0.0):
                continue
            for e in range(l * s, l * s + s):
                j = _address(to, rev_level, i, e)
                dx, dy = x - Y[j, 0], y - Y[j, 1]
                c = a / (width2[l] + dx * dx + dy * dy)
                fx += c * dx
                fy += c * dy
                total += a
        for p in range(ptr[i], ptr[i + 1]):
            l, j = _incoming(to, rev, rev_level, p)
            a = half * weight[l]
            if a == F(0.0):
                continue
            dx, dy = x - Y[j, 0], y - Y[j, 1]
            c = a / (width2[l] + dx * dx + dy * dy)
            fx += c * dx
            fy += c * dy
            total += a
        out[i, 0], out[i, 1] = fx * scale, fy * scale
        if len(mass) > 0:
            mass[i] = total


# ---------------------------------------------------------------------------
# Push
# ---------------------------------------------------------------------------

@njit(inline="always")
def _spline(f):
    f2 = f * f
    f3 = f2 * f
    c = F(1.0 / 6.0)
    return (F(1.0) - F(3.0) * f + F(3.0) * f2 - f3) * c, (F(4.0) - F(6.0) * f2 + F(3.0) * f3) * c, (F(1.0) + F(3.0) * f + F(3.0) * f2 - F(3.0) * f3) * c, f3 * c


@njit(inline="always")
def _dspline(f):
    f2 = f * f
    return F(-0.5) * (F(1.0) - F(2.0) * f + f2), F(-2.0) * f + F(1.5) * f2, F(0.5) * (F(1.0) + F(2.0) * f - F(3.0) * f2), F(0.5) * f2


@njit(inline="always")
def _parts(N):
    """The parts of a sum over N rows. Each has its own array of results, so that few rows are not worth many of them; their number does not depend on the threads."""
    return min(_PARTS, 1 + N // 128)


@njit(**_ON)
def _strips(Y, is_far, x0, ih, G, N):
    """The rows inside the mesh by strips of at least four mesh lines with about equally many rows. A row reaches no further than
    the next strip, so that every other strip can be filled at the same time."""
    parts = _parts(N)
    line, count = np.empty(N, np.int16), np.zeros((parts, G), np.int64)
    for p in prange(parts):
        for i in range(N * p // parts, N * (p + 1) // parts):
            c = -1 if is_far[i] else int((Y[i, 0] - x0) * ih)
            line[i] = c
            if c >= 0:
                count[p, c] += 1
    total = count.sum()
    strip, n, wide, have = np.empty(G, np.int64), 0, 0, 0
    for c in range(G):
        strip[c] = n
        wide += 1
        for p in range(parts):
            have += count[p, c]
        if wide >= 4 and have * _PARTS >= total and c < G - 1:
            n, wide, have = n + 1, 0, 0
    n += 1
    at, begin, done = np.zeros((parts, n), np.int64), np.zeros(n + 1, np.int64), 0
    for p in range(parts):
        for c in range(G):
            at[p, strip[c]] += count[p, c]
    for t in range(n):
        begin[t] = done
        for p in range(parts):
            here = at[p, t]
            at[p, t] = done
            done += here
    begin[n] = done
    order = np.empty(done, np.int64)
    for p in prange(parts):
        for i in range(N * p // parts, N * (p + 1) // parts):
            c = line[i]
            if c >= 0:
                t = strip[c]
                order[at[p, t]] = i
                at[p, t] += 1
    return order, begin


@njit(**_ON)
def spread(Y: f2, is_far: b1, box: f1, charge: f1, rho: f2, N: n, stride: n, off_x: n, off_y: n):
    x0, y0, ih = box[0], box[1], F(1.0) / box[2]
    order, begin = _strips(Y, is_far, x0, ih, stride // 2, N)
    n = len(begin) - 1
    for parity in range(2):
        for half in prange((n + 1 - parity) // 2):
            t = 2 * half + parity
            for e in range(begin[t], begin[t + 1]):
                i = order[e]
                u, v = (Y[i, 0] - x0) * ih, (Y[i, 1] - y0) * ih
                ix, iy = int(u), int(v)
                wx = _spline(u - F(ix))
                wy = _spline(v - F(iy))
                c = F(1.0) if len(charge) == 0 else charge[i]
                for a in range(4):
                    cw = c * wx[a]
                    for b in range(4):
                        rho[ix - off_x - 1 + a, iy - off_y - 1 + b] += cw * wy[b]


@njit(cache=True, parallel=True, error_model="numpy")
def gather(Y: f2, is_far: b1, box: f1, phi: f2, grad: f2, pot: f1, N: n, stride: n, off_x: n, off_y: n):
    x0, y0, ih = box[0], box[1], F(1.0) / box[2]
    for i in prange(N):
        p, gx, gy = F(0.0), F(0.0), F(0.0)
        if not is_far[i]:
            u, v = (Y[i, 0] - x0) * ih, (Y[i, 1] - y0) * ih
            ix, iy = int(u), int(v)
            wx = _spline(u - F(ix))
            wy = _spline(v - F(iy))
            dx = _dspline(u - F(ix))
            dy = _dspline(v - F(iy))
            # Cubic weights sum to one and their derivatives to zero.
            # Subtract a common value before differencing a flat field.
            pivot = phi[ix - off_x, iy - off_y]
            for a in range(4):
                s, t = F(0.0), F(0.0)
                for b in range(4):
                    z = phi[ix - off_x - 1 + a, iy - off_y - 1 + b] - pivot
                    s += wy[b] * z
                    t += dy[b] * z
                p += wx[a] * s
                gx += dx[a] * s
                gy += wx[a] * t
            p += pivot
        pot[i], grad[i, 0], grad[i, 1] = p, gx * ih, gy * ih


@njit(**_ON)
def gather_value(Y: f2, is_far: b1, box: f1, phi: f2, out: f1, N: n, stride: n, own: x, off_x: n, off_y: n):
    x0, y0, ih = box[0], box[1], F(1.0) / box[2]
    for i in prange(N):
        if is_far[i]:
            out[i] = F(0.0)
            continue
        u, v, p = (Y[i, 0] - x0) * ih, (Y[i, 1] - y0) * ih, F(0.0)
        ix, iy = int(u), int(v)
        wx = _spline(u - F(ix))
        wy = _spline(v - F(iy))
        pivot = phi[ix - off_x, iy - off_y]
        for a in range(4):
            s = F(0.0)
            for b in range(4):
                s += wy[b] * (phi[ix - off_x - 1 + a, iy - off_y - 1 + b] - pivot)
            p += wx[a] * s
        out[i] = (p + pivot) - own


@njit(inline="always")
def _cell_of(y, origin, inv, nc):
    return min(max(int((y - origin) * inv), 0), nc - 1)


@njit(cache=True, fastmath=_FAST, error_model="numpy")
def count_cells(Y: f2, is_far: b1, box: f1, count: i1, slot: i1, cell: i1, N: n, nc: n, cut: x):
    inv = F(1.0) / (cut * box[2])
    for i in range(N):
        c = nc * nc if is_far[i] else _cell_of(Y[i, 0], box[0], inv, nc) * nc + _cell_of(Y[i, 1], box[1], inv, nc)
        cell[i], slot[i] = c, count[c]
        count[c] += 1


@njit(**_ON)
def sort_cells(Y: f2, cell: i1, slot: i1, end: i1, count: i1, S: f2, row: i1, N: n):
    for i in prange(N):
        c = cell[i]
        p = end[c] - count[c] + slot[i]
        S[p, 0], S[p, 1], row[p] = Y[i, 0], Y[i, 1], i


@njit(inline="always")
def _exp16(t):
    """exp(16 t) for t in [-0.33, 0], to about 1e-6 of its value; anything finite below."""
    e = F(1.0) + t * (F(1.0) + t * (F(1.0 / 2.0) + t * (F(1.0 / 6.0) + t * (F(1.0 / 24.0) + t * (F(1.0 / 120.0) + t * F(1.0 / 720.0))))))
    e *= e
    e *= e
    e *= e
    return e * e


@njit(inline="always")
def _columns(c, y0, y1, nc, end):
    """Where the sorted rows of the cells y0 to y1 of column c begin and end."""
    first = c * nc + y0
    return (int(end[first - 1]) if first else 0), int(end[c * nc + y1])


@njit(**_ON)
def near_pairs(S: f2, end: i1, row: i1, box: f1, grad: f2, pot: f1, held: f1, charge: f1, grad_c: f2, pot_c: f1, N: n, nc: n, cut: x, half_inv_s2: x, alone: n):
    n = int(end[nc * nc - 1])
    h = box[2]
    alpha, rc = half_inv_s2 / (h * h), cut * h
    rc2, inv, at_0, down = rc * rc, F(1.0) / rc, np.exp(-alpha), -alpha * F(1.0 / 16.0)
    X, Z = np.empty(n, np.float32), np.empty(n, np.float32)
    for p in prange(n):
        X[p], Z[p] = S[p, 0], S[p, 1]
    blocks = (n + 255) // 256
    for j in prange(blocks):
        block = j * (1 if blocks % _MIX == 0 else _MIX) % blocks
        for p in range(256 * block, min(256 * block + 256, n)):
            x, z = X[p], Z[p]
            cx, cy = _cell_of(x, box[0], inv, nc), _cell_of(z, box[1], inv, nc)
            fx, fy, ph, q2, gx, gy, pc = F(0.0), F(0.0), F(0.0), F(0.0), F(0.0), F(0.0), F(0.0)
            for c in range(max(cx - 1, 0), min(cx + 1, nc - 1) + 1):
                lo, hi = _columns(c, max(cy - 1, 0), min(cy + 1, nc - 1), nc, end)
                Xq, Zq = X[lo:hi], Z[lo:hi]                                               # indices that start at 0 let the loops run on vectors
                if len(charge) == 0:
                    for q in range(len(Xq)):
                        dx, dy = x - Xq[q], z - Zq[q]
                        r2 = dx * dx + dy * dy
                        iv = F(1.0) / (F(1.0) + r2)
                        e = _exp16(down * r2) * iv if r2 < rc2 else F(0.0)
                        g = e * (alpha + iv)
                        ph += e
                        q2 += g
                        fx += g * dx
                        fy += g * dy
                else:
                    Cq = charge[lo:hi]
                    for q in range(len(Xq)):
                        dx, dy = x - Xq[q], z - Zq[q]
                        r2 = dx * dx + dy * dy
                        iv = F(1.0) / (F(1.0) + r2)
                        e = _exp16(down * r2) * iv if r2 < rc2 else F(0.0)
                        g = e * (alpha + iv)
                        w = Cq[q]
                        ph += e
                        q2 += g
                        fx += g * dx
                        fy += g * dy
                        pc += w * e
                        gx += w * g * dx
                        gy += w * g * dy
            i = row[p]
            if alone:
                pot[i], grad[i, 0], grad[i, 1] = F(0.0), F(0.0), F(0.0)
                if len(held) > 0:
                    held[i] = F(0.0)
                if len(charge) > 0:
                    pot_c[i], grad_c[i, 0], grad_c[i, 1] = F(0.0), F(0.0), F(0.0)
            pot[i] += at_0 * (ph - F(1.0))                                                # less the row itself
            grad[i, 0] -= F(2.0) * at_0 * fx
            grad[i, 1] -= F(2.0) * at_0 * fy
            if len(held) > 0:
                held[i] += at_0 * (q2 - alpha - F(1.0))
            if len(charge) > 0:
                pot_c[i] += at_0 * (pc - charge[p])
                grad_c[i, 0] -= F(2.0) * at_0 * gx
                grad_c[i, 1] -= F(2.0) * at_0 * gy


@njit(**_ON)
def potential_at(Q: f2, S: f2, charge: f1, end: i1, box: f1, phi: f2, out: f1, n: n, G: n, stride: n, nc: n, cut: x, half_inv_s2: x, near: n):
    h = box[2]
    ih, alpha, rc = F(1.0) / h, half_inv_s2 / (h * h), cut * h
    rc2, inv, at_0, down = rc * rc, F(1.0) / rc, np.exp(-alpha), -alpha * F(1.0 / 16.0)
    blocks = (n + 255) // 256
    for j in prange(blocks):
        block = j * (1 if blocks % _MIX == 0 else _MIX) % blocks
        for i in range(256 * block, min(256 * block + 256, n)):
            u, v, p = (Q[i, 0] - box[0]) * ih, (Q[i, 1] - box[1]) * ih, F(0.0)
            if len(phi) > 0:
                if not (u >= F(1.0) and v >= F(1.0) and u < F(G - 2) and v < F(G - 2)):
                    out[i] = np.inf
                    continue
                ix, iy = int(u), int(v)
                wx = _spline(u - F(ix))
                wy = _spline(v - F(iy))
                pivot = phi[ix, iy]
                for a in range(4):
                    value = F(0.0)
                    for b in range(4):
                        value += wy[b] * (phi[ix - 1 + a, iy - 1 + b] - pivot)
                    p += wx[a] * value
                p += pivot
            if near and len(end) > 0:
                x, z = Q[i, 0], Q[i, 1]
                cx, cy, s = _cell_of(x, box[0], inv, nc), _cell_of(z, box[1], inv, nc), F(0.0)
                for c in range(max(cx - 1, 0), min(cx + 1, nc - 1) + 1):
                    lo, hi = _columns(c, max(cy - 1, 0), min(cy + 1, nc - 1), nc, end)
                    Sq = S[lo:hi]
                    if len(charge) == 0:
                        for q in range(len(Sq)):
                            dx, dy = x - Sq[q, 0], z - Sq[q, 1]
                            r2 = dx * dx + dy * dy
                            s += _exp16(down * r2) / (F(1.0) + r2) if r2 < rc2 else F(0.0)
                    else:
                        Cq = charge[lo:hi]
                        for q in range(len(Sq)):
                            dx, dy = x - Sq[q, 0], z - Sq[q, 1]
                            r2 = dx * dx + dy * dy
                            s += Cq[q] * _exp16(down * r2) / (F(1.0) + r2) if r2 < rc2 else F(0.0)
                p += at_0 * s
            out[i] = p


@njit(**_ON)
def add_fringe(Q: f2, F_xy: f2, F_c: f1, out: f1, n: n, nf: n):
    has_c = len(F_c) > 0
    for i in prange(n):
        if not np.isfinite(out[i]):
            continue
        x, y, s = Q[i, 0], Q[i, 1], F(0.0)
        if has_c:
            for j in range(nf):
                dx, dy = x - F_xy[j, 0], y - F_xy[j, 1]
                s += F_c[j] / (F(1.0) + dx * dx + dy * dy)
        else:
            for j in range(nf):
                dx, dy = x - F_xy[j, 0], y - F_xy[j, 1]
                s += F(1.0) / (F(1.0) + dx * dx + dy * dy)
        out[i] += s


@njit(**_ON)
def far_on_all(Y: f2, far: i1, grad: f2, pot: f1, held: f1, charge: f1, grad_c: f2, pot_c: f1, N: n, n_far: n):
    for i in prange(N):
        fx, fy, ph, q2, gx, gy, pc = F(0.0), F(0.0), F(0.0), F(0.0), F(0.0), F(0.0), F(0.0)
        for a in range(n_far):
            j = far[a]
            if j == i:
                continue
            dx, dy = Y[i, 0] - Y[j, 0], Y[i, 1] - Y[j, 1]
            q = F(1.0) / (F(1.0) + dx * dx + dy * dy)
            ph += q
            q2 += q * q
            fx += q * q * dx
            fy += q * q * dy
            if len(charge) > 0:
                w = charge[j]
                pc += w * q
                gx += w * q * q * dx
                gy += w * q * q * dy
        pot[i] += ph
        grad[i, 0] -= F(2.0) * fx
        grad[i, 1] -= F(2.0) * fy
        if len(held) > 0:
            held[i] += q2
        if len(charge) > 0:
            pot_c[i] += pc
            grad_c[i, 0] -= F(2.0) * gx
            grad_c[i, 1] -= F(2.0) * gy


@njit(**_ON)
def all_on_far(Y: f2, far: i1, is_far: b1, grad: f2, pot: f1, held: f1, charge: f1, grad_c: f2, pot_c: f1, N: n, n_far: n):
    for a in prange(n_far):
        i = far[a]
        fx, fy, ph, q2, gx, gy, pc = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for j in range(N):
            dx, dy = Y[i, 0] - Y[j, 0], Y[i, 1] - Y[j, 1]
            q = F(0.0) if is_far[j] else F(1.0) / (F(1.0) + dx * dx + dy * dy)
            ph += q
            q2 += q * q
            fx += q * q * dx
            fy += q * q * dy
            if len(charge) > 0:
                w = charge[j]
                pc += w * q
                gx += w * q * q * dx
                gy += w * q * q * dy
        pot[i] += F(ph)
        grad[i, 0] -= F(2.0 * fx)
        grad[i, 1] -= F(2.0 * fy)
        if len(held) > 0:
            held[i] += F(q2)
        if len(charge) > 0:
            pot_c[i] += F(pc)
            grad_c[i, 0] -= F(2.0 * gx)
            grad_c[i, 1] -= F(2.0 * gy)


@njit(**_ON)
def finish(is_far: b1, grad: f2, pot: f1, held: f1, charge: f1, grad_c: f2, pot_c: f1, renewed: d1, before: d1, total: d1, N: n, pot_0: x):
    part = np.zeros(_PARTS)
    scale = F(0.0) if len(charge) == 0 else F(renewed[0] / max(before[0], 1e-300) / N)
    for p in prange(_PARTS):
        s = 0.0
        for i in range(N * p // _PARTS, N * (p + 1) // _PARTS):
            own = F(0.0) if is_far[i] else pot_0
            pot[i] -= own
            s += float(pot[i])
            if len(held) > 0:
                held[i] = max(held[i], F(0.0))                                            # the mesh part is a difference of large numbers
            if len(charge) > 0:
                pot_c[i] -= charge[i] * own
                for d in range(2):
                    grad[i, d] = scale * (charge[i] * grad[i, d] + grad_c[i, d])
        part[p] = s
    total[0] += part.sum()


# ---------------------------------------------------------------------------
# One step of the map
# ---------------------------------------------------------------------------

@njit(**_ON)
def balance(Y: f2, push: f2, near: f2, far: f2, order: f2, sums: d1, N: n):
    part = np.zeros((_PARTS, 7))
    for p in prange(_PARTS):
        a, b, c, d, e, x, y = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for i in range(N * p // _PARTS, N * (p + 1) // _PARTS):
            u, v, rx, ry = float(Y[i, 0]), float(Y[i, 1]), float(push[i, 0]), float(push[i, 1])
            a += u * rx + v * ry
            b += u * float(near[i, 0]) + v * float(near[i, 1])
            if len(far) > 0:
                c += u * float(far[i, 0]) + v * float(far[i, 1])
            if len(order) > 0:
                d += rx * float(order[i, 0]) + ry * float(order[i, 1])
            e += rx * rx + ry * ry
            x += u
            y += v
        part[p, 0], part[p, 1], part[p, 2], part[p, 3], part[p, 4], part[p, 5], part[p, 6] = a, b, c, d, e, x, y
    for p in range(_PARTS):
        for t in range(7):
            sums[t] += part[p, t]


@njit(**_ON)
def step(Y: f2, vel: f2, gains: f2, push: f2, near: f2, near_mass: f1, far: f2, far_mass: f1, order: f2, slow: f2, N: n, w_near: x, w_far: x, w_order: x, w_slow: x, limit: x, lr: x, mom: x, grown: x, x0: x, y0: x):
    for i in prange(N):
        mass = w_near * near_mass[i]
        if len(far) > 0:
            mass += w_far * far_mass[i]
        calm = min(limit / mass, F(1.0))
        for d in range(2):
            g = push[i, d] + w_near * near[i, d]
            if len(far) > 0:
                g += w_far * far[i, d]
            if len(order) > 0:
                g += w_order * order[i, d]
            if len(slow) > 0:
                g += w_slow * slow[i, d]
            g *= calm
            v, gain = vel[i, d], gains[i, d]
            gain = gain + F(0.2) if g * v < F(0.0) else max(gain * F(0.8), F(0.01))
            v = mom * v - lr * gain * g
            gains[i, d], vel[i, d] = gain, grown * v
            Y[i, d] = grown * (Y[i, d] + v - (y0 if d else x0))


# ---------------------------------------------------------------------------
# Moves
# ---------------------------------------------------------------------------

@njit(inline="always")
def _root_of(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(inline="always")
def _unite(parent, i, j):
    a, b = _root_of(parent, i), _root_of(parent, j)
    if a < b:
        parent[b] = a
    elif b < a:
        parent[a] = b


@njit(**_ON)
def join(Y: f2, nb: i2, parent: i1, N: n, k: n, reach2: x):
    """First the links inside each part of the rows, all parts at once; then the links between two parts, one after the other."""
    # Endpoint and code can share one word at this size. Without that
    # packing the extra bits are already zero.
    mask = 0xFFFFF if N <= 1 << 20 else (0xFFFFFF if N <= 1 << 24 else 0x7FFFFFFF)
    between = np.zeros(_PARTS, np.int64)
    across = np.empty((N, k), np.bool_)
    for p in prange(_PARTS):
        lo, hi = N * p // _PARTS, N * (p + 1) // _PARTS
        n = 0
        for i in range(lo, hi):
            for s in range(k):
                j = nb[i, s] & mask
                dx, dy = Y[i, 0] - Y[j, 0], Y[i, 1] - Y[j, 1]
                short = dx * dx + dy * dy < reach2
                inside = lo <= j < hi
                across[i, s] = short and not inside
                n += short and not inside
                if short and inside:
                    _unite(parent, i, j)
        between[p] = n
    for p in range(_PARTS):
        if between[p]:
            for i in range(N * p // _PARTS, N * (p + 1) // _PARTS):
                for s in range(k):
                    if across[i, s]:
                        _unite(parent, i, nb[i, s] & mask)


@njit(**_ON)
def flatten(parent: i1, N: n):
    for i in prange(N):
        p = parent[i]
        while parent[p] != p:
            p = parent[p]
        parent[i] = p


@njit(inline="always")
def _longer(yx, yy, qx, qy, zx, zy, s2):
    ax, ay, bx, by = yx - zx, yy - zy, qx - zx, qy - zy
    return np.log((s2 + bx * bx + by * by) / (s2 + ax * ax + ay * ay))


@njit(**_ON)
def link_change(Y: f2, Q: f2, row: i1, piece: i1, nb: i2, w: h2, ptr: n1, rev: i1, rev_w: h1, to: i2, far_ptr: n1, far_rev: i1, far_level: u1, weight: f1, kept: f1, width2: f1, out: f1, n: n, k: n, m: n, s: n):
    for r in prange(n):
        i = row[r]
        own, yx, yy, qx, qy, e = piece[i], Y[i, 0], Y[i, 1], Q[r, 0], Q[r, 1], F(0.0)
        for t in range(k):
            j, strength = _out_edge(nb, w, i, t)
            if piece[j] != own:
                e += strength * _longer(yx, yy, qx, qy, Y[j, 0], Y[j, 1], F(1.0))
        for p in range(ptr[i], ptr[i + 1]):
            j, strength = _in_edge(rev, rev_w, p, _paired(nb, w))
            if piece[j] != own:
                e += strength * _longer(yx, yy, qx, qy, Y[j, 0], Y[j, 1], F(1.0))
        if len(to) > 0:
            half = F(0.5) / F(s)
            for t in range(m + far_ptr[i + 1] - far_ptr[i]):
                p = far_ptr[i] + t - m
                if t < m:
                    l, j = t // s, _address(to, far_level, i, t)
                else:
                    l, j = _incoming(to, far_rev, far_level, p)
                if piece[j] == own:
                    continue
                if weight[l] != F(0.0):
                    e += half * weight[l] * _longer(yx, yy, qx, qy, Y[j, 0], Y[j, 1], F(1.0))
                if kept[l] != F(0.0):
                    e += half * kept[l] * _longer(yx, yy, qx, qy, Y[j, 0], Y[j, 1], width2[l])
        out[r] = e


@njit(**_ON)
def own_part(A: f2, B: f2, first: i1, last: i1, out: f1, n: n, s2: x):
    blocks = (n + 63) // 64
    for j in prange(blocks):
        block = j * (1 if blocks % _MIX == 0 else _MIX) % blocks
        for r in range(64 * block, min(64 * block + 64, n)):
            ax, ay, bx, by, s = A[r, 0], A[r, 1], B[r, 0], B[r, 1], F(0.0)
            Aq = A[first[r]:last[r]]
            for q in range(len(Aq)):
                ux, uy, vx, vy = ax - Aq[q, 0], ay - Aq[q, 1], bx - Aq[q, 0], by - Aq[q, 1]
                s += s2 / (s2 + ux * ux + uy * uy) - s2 / (s2 + vx * vx + vy * vy)
            out[r] = s - F(1.0)


@njit(**_ON)
def own_part_charged(A: f2, B: f2, first: i1, last: i1, charge: f1, out: f1, out_c: f1, n: n, s2: x):
    blocks = (n + 63) // 64
    for j in prange(blocks):
        block = j * (1 if blocks % _MIX == 0 else _MIX) % blocks
        for r in range(64 * block, min(64 * block + 64, n)):
            ax, ay, bx, by, s, sc = A[r, 0], A[r, 1], B[r, 0], B[r, 1], F(0.0), F(0.0)
            lo, hi = first[r], last[r]
            Aq = A[lo:hi]
            Cq = charge[lo:hi]
            for q in range(len(Aq)):
                ux, uy, vx, vy = ax - Aq[q, 0], ay - Aq[q, 1], bx - Aq[q, 0], by - Aq[q, 1]
                diff = s2 / (s2 + ux * ux + uy * uy) - s2 / (s2 + vx * vx + vy * vy)
                s += diff
                sc += Cq[q] * diff
            out[r] = s - F(1.0)
            out_c[r] = sc - charge[r]


# ---------------------------------------------------------------------------
# Global order
# ---------------------------------------------------------------------------

@njit(inline="always")
def _members(member, Z, var, q):
    """Centre, variance and weight of the patches in the order of `member`."""
    n = len(member)
    x, y, v, w = np.empty(n, np.float32), np.empty(n, np.float32), np.empty(n, np.float32), np.empty(n, np.float32)
    for m in range(n):
        l = member[m]
        x[m], y[m], v[m], w[m] = Z[l, 0], Z[l, 1], var[l], q[l]
    return x, y, v, w


@njit(**_ON)
def patch_pull(Y: f2, Z: f2, var: f1, q: f1, code: u1, base: n1, comp_row: i1, first: i1, member: i1, decode: f2, fit: f2, weight: f1, out: f2, sums: f2, N: n, b2: x, root: x):
    r0 = np.sqrt(b2)
    a0 = np.sqrt(r0)
    zx, zy, zv, zq = _members(member, Z, var, q)
    for block in prange((N + 255) // 256):
        i0 = 256 * block
        n = min(256, N - i0)
        W = np.empty((8, 256), np.float32)                                                # one array, so that the compiler sees that its rows do not overlap
        t0 = 0
        while t0 < n:                                                                     # runs of rows of the same component
            c, address = comp_row[i0 + t0], base[i0 + t0]
            run_ = 1 + (address & 255)
            t1 = t0 + run_
            for t in range(run_):
                W[0, t], W[1, t] = Y[i0 + t0 + t, 0], Y[i0 + t0 + t, 1]
            for g in range(2, 8):
                for t in range(run_):
                    W[g, t] = F(0.0)
            if c >= 0:
                lo, step, mean_T, slope, mean_a = decode[c, 0], decode[c, 1], fit[c, 0], fit[c, 1] / root, (fit[c, 2] + a0) * root - a0
                for m in range(first[c + 1] - first[c]):
                    f = first[c] + m
                    ux, uy, v, w = zx[f], zy[f], zv[f], zq[f]
                    at = (address >> 8) + run_ * m
                    byte = code[at:at + run_]
                    for t in range(run_):
                        dx, dy = W[0, t] - ux, W[1, t] - uy
                        e = max(dx * dx + dy * dy + v, F(0.0))
                        r = np.sqrt(e + b2)
                        sr = np.sqrt(r)
                        a = e / ((r + r0) * (sr + a0))
                        T = lo + step * F(byte[t])
                        g = F(-0.5) * w * (T - mean_T - slope * (a - mean_a)) / (sr * r)
                        W[2, t] += g * dx
                        W[3, t] += g * dy
                        W[4, t] += w * a
                        W[5, t] += w * a * a
                        W[6, t] += w * T
                        W[7, t] += w * T * a
            for t in range(run_):
                i = i0 + t0 + t
                for g in range(4):
                    sums[i, g] = W[4 + g, t]
                if c >= 0:
                    m_i = weight[i] / F(N)
                    out[i, 0] += m_i * W[2, t]
                    out[i, 1] += m_i * W[3, t]
            t0 = t1


@njit(**_ON)
def component_sums(sums: f2, comp_row: i1, total: d2, N: n, nc: n):
    parts = _parts(N)
    part = np.zeros((parts, nc, 4))
    for p in prange(parts):
        s = part[p]
        for i in range(N * p // parts, N * (p + 1) // parts):
            c = comp_row[i]
            if c >= 0:
                for t in range(4):
                    s[c, t] += float(sums[i, t])
    for p in range(parts):
        total += part[p]


@njit(cache=True, error_model="numpy")
def regress(total: d2, n_row: d1, fit: f2, nc: n):
    for c in range(nc):
        a, aa, T, Ta = total[c, 0] / n_row[c], total[c, 1] / n_row[c], total[c, 2] / n_row[c], total[c, 3] / n_row[c]
        spread_ = aa - a * a
        slope = 0.0 if spread_ <= 1e-10 * max(aa, 1e-24) else (Ta - a * T) / max(spread_, 1e-30)
        fit[c, 0], fit[c, 1], fit[c, 2] = T, slope, a


@njit(**_ON)
def patch_change(A: f2, B: f2, row: i1, Z: f2, var: f1, q: f1, code: u1, base: n1, comp_row: i1, first: i1, member: i1, decode: f2, fit: f2, weight: f1, out: f1, n_row: n, b2: x, root: x):
    zx, zy, zv, zq = _members(member, Z, var, q)
    shift = np.sqrt(np.sqrt(b2))
    for r in prange(n_row):
        i = row[r]
        c = comp_row[i]
        if c < 0:
            continue
        at, stride = base[i] >> 8, 1 + (base[i] & 255)
        lo, hi = first[c], first[c + 1]
        x, y, v, w = zx[lo:hi], zy[lo:hi], zv[lo:hi], zq[lo:hi]
        low, step, slope, mean = decode[c, 0] - fit[c, 0], decode[c, 1], fit[c, 1] / root, (fit[c, 2] + shift) * root
        Ax, Ay, Bx, By, s = A[r, 0], A[r, 1], B[r, 0], B[r, 1], F(0.0)
        for m in range(len(x)):
            ax, ay, bx, by = Ax - x[m], Ay - y[m], Bx - x[m], By - y[m]
            a = np.sqrt(np.sqrt(max(ax * ax + ay * ay + v[m], F(0.0)) + b2))
            b = np.sqrt(np.sqrt(max(bx * bx + by * by + v[m], F(0.0)) + b2))
            T = low + step * F(code[at + stride * m])
            s -= w[m] * (b - a) * (T - F(0.5) * slope * (a + b - F(2.0) * mean))
        out[r] += weight[i] * s


@njit(**_ON)
def _patch_sums(Y, idx, B, N, M, K, D):
    """Per patch: sums of w y, of w |y|^2 and of w over its rows."""
    parts = _parts(N)
    part = np.zeros((parts, M, D + 2))
    for p in prange(parts):
        s = part[p]
        for i in range(N * p // parts, N * (p + 1) // parts):
            y2 = 0.0
            for d in range(D):
                y2 += float(Y[i, d]) * float(Y[i, d])
            for t in range(K):
                w, l = float(B[i, t]), idx[i, t]
                for d in range(D):
                    s[l, d] += w * float(Y[i, d])
                s[l, D] += w * y2
                s[l, D + 1] += w
    total = np.zeros((M, D + 2))
    for p in range(parts):
        total += part[p]
    return total


@njit(cache=True)
def bary_mom_smem(Y: f2, idx: n2, B: f2, mom: d2, N: n, M: n, K: n, D: n):
    mom += _patch_sums(Y, idx, B, N, M, K, D)


@njit(cache=True, fastmath=_FAST, error_model="numpy")
def bary_mom_fin(mom: d2, inv_mass: f1, Z: f2, v: f1, M: n, D: n, t_var: x, b2: x):
    for m in range(M):
        sw, z2 = mom[m, D + 1], 0.0
        im = 1.0 / sw if sw > 1e-12 else float(inv_mass[m])
        for d in range(D):
            z = mom[m, d] * im
            Z[m, d] = z
            z2 += z * z
        v[m] = max(mom[m, D] * im - z2, 0.0) * t_var + b2


@njit(cache=True)
def bary_reduce_smem(Y: f2, idx: n2, B: f2, Z: f2, N: n, M: n, K: n, D: n):
    total = _patch_sums(Y, idx, B, N, M, K, D)
    for m in range(M):
        for d in range(D):
            Z[m, d] += total[m, d]


@njit(cache=True)
def bary_reduce_nd(Y: f2, idx: n2, B: f2, Z: f2, N: n, K: n, D: n):
    total = _patch_sums(Y, idx, B, N, len(Z), K, D)
    for m in range(len(Z)):
        for d in range(D):
            Z[m, d] += total[m, d]


@njit(**_ON)
def bary_spread_nd(Z: f2, idx: n2, B: f2, out: f2, N: n, K: n, D: n, own: x, spread_: x):
    for i in prange(N):
        for d in range(D):
            s = F(0.0)
            for t in range(K):
                s += B[i, t] * Z[idx[i, t], d]
            out[i, d] = own * out[i, d] + spread_ * s


@njit(**_ON)
def patch_stats_2d(Z: f2, W: f2, B: f2, sums: d1, M: n):
    part = np.zeros((M, 3))
    for i in prange(M):
        s0, s1, s2 = 0.0, 0.0, 0.0
        for j in range(M):
            dx, dy = Z[i, 0] - Z[j, 0], Z[i, 1] - Z[j, 1]
            a = np.sqrt(np.sqrt(dx * dx + dy * dy + F(1e-6)) + F(1e-2))
            s0 += W[i, j] * a
            s1 += W[i, j] * a * a
            s2 += W[i, j] * a * B[i, j]
        part[i, 0], part[i, 1], part[i, 2] = s0, s1, s2
    for i in range(M):
        for t in range(3):
            sums[t] += part[i, t]


@njit(**_ON)
def patch_grad_2d(Z: f2, W: f2, B: f2, inv_m: f2, sums: d1, out: f2, M: n):
    mu = sums[0]
    sd = np.sqrt(max(sums[1] - mu * mu, 1e-12))
    slope, mean = F(sums[2] / sd / sd), F(mu)
    for i in prange(M):
        gx, gy = F(0.0), F(0.0)
        for j in range(M):
            dx, dy = Z[i, 0] - Z[j, 0], Z[i, 1] - Z[j, 1]
            r = np.sqrt(dx * dx + dy * dy + F(1e-6))
            a = np.sqrt(r + F(1e-2))
            w = -W[i, j] * (B[i, j] - slope * (a - mean)) / (a * (r + F(1e-2)))
            gx += w * dx
            gy += w * dy
        out[i, 0], out[i, 1] = gx * inv_m[i, 0], gy * inv_m[i, 0]


# ---------------------------------------------------------------------------
# Deterministic thread-independent CPU matrix multiply (A @ B.T)
# ---------------------------------------------------------------------------

@njit(cache=True, parallel=True, fastmath={"contract"}, error_model="numpy")
def det_mm_f32(A: f2, BT: f2, out: f2):
    """Exact thread-count-independent float32 A @ BT (BT contiguous D x M) with 4x32 SIMD FMA."""
    N, D = A.shape
    M = BT.shape[1]
    n_blocks = (N + 31) // 32
    for blk in prange(n_blocks):
        i0 = blk * 32
        i1 = min(i0 + 32, N)
        acc0 = np.empty(32, dtype=np.float32)
        acc1 = np.empty(32, dtype=np.float32)
        acc2 = np.empty(32, dtype=np.float32)
        acc3 = np.empty(32, dtype=np.float32)
        j0 = 0
        while j0 + 32 <= M:
            i = i0
            while i + 4 <= i1:
                for c in range(32):
                    acc0[c] = F(0.0); acc1[c] = F(0.0); acc2[c] = F(0.0); acc3[c] = F(0.0)
                for k in range(D):
                    a0, a1, a2, a3 = A[i, k], A[i + 1, k], A[i + 2, k], A[i + 3, k]
                    for c in range(32):
                        b = BT[k, j0 + c]
                        acc0[c] += a0 * b
                        acc1[c] += a1 * b
                        acc2[c] += a2 * b
                        acc3[c] += a3 * b
                for c in range(32):
                    out[i, j0 + c] = acc0[c]
                    out[i + 1, j0 + c] = acc1[c]
                    out[i + 2, j0 + c] = acc2[c]
                    out[i + 3, j0 + c] = acc3[c]
                i += 4
            while i < i1:
                for c in range(32):
                    acc0[c] = F(0.0)
                for k in range(D):
                    a0 = A[i, k]
                    for c in range(32):
                        acc0[c] += a0 * BT[k, j0 + c]
                for c in range(32):
                    out[i, j0 + c] = acc0[c]
                i += 1
            j0 += 32
        if j0 < M:
            for i in range(i0, i1):
                for j in range(j0, M):
                    s = F(0.0)
                    for k in range(D):
                        s += A[i, k] * BT[k, j]
                    out[i, j] = s


@njit(cache=True, parallel=True, fastmath={"contract"}, error_model="numpy")
def det_mm_f64(A: d2, BT: d2, out: d2):
    """Exact thread-count-independent float64 A @ BT (BT contiguous D x M) with 4x16 SIMD FMA."""
    N, D = A.shape
    M = BT.shape[1]
    n_blocks = (N + 31) // 32
    for blk in prange(n_blocks):
        i0 = blk * 32
        i1 = min(i0 + 32, N)
        acc0 = np.empty(16, dtype=np.float64)
        acc1 = np.empty(16, dtype=np.float64)
        acc2 = np.empty(16, dtype=np.float64)
        acc3 = np.empty(16, dtype=np.float64)
        j0 = 0
        while j0 + 16 <= M:
            i = i0
            while i + 4 <= i1:
                for c in range(16):
                    acc0[c] = 0.0; acc1[c] = 0.0; acc2[c] = 0.0; acc3[c] = 0.0
                for k in range(D):
                    a0, a1, a2, a3 = A[i, k], A[i + 1, k], A[i + 2, k], A[i + 3, k]
                    for c in range(16):
                        b = BT[k, j0 + c]
                        acc0[c] += a0 * b
                        acc1[c] += a1 * b
                        acc2[c] += a2 * b
                        acc3[c] += a3 * b
                for c in range(16):
                    out[i, j0 + c] = acc0[c]
                    out[i + 1, j0 + c] = acc1[c]
                    out[i + 2, j0 + c] = acc2[c]
                    out[i + 3, j0 + c] = acc3[c]
                i += 4
            while i < i1:
                for c in range(16):
                    acc0[c] = 0.0
                for k in range(D):
                    a0 = A[i, k]
                    for c in range(16):
                        acc0[c] += a0 * BT[k, j0 + c]
                for c in range(16):
                    out[i, j0 + c] = acc0[c]
                i += 1
            j0 += 16
        if j0 < M:
            for i in range(i0, i1):
                for j in range(j0, M):
                    s = 0.0
                    for k in range(D):
                        s += A[i, k] * BT[k, j]
                    out[i, j] = s


@njit(cache=True, fastmath=False, error_model="numpy")
def det_solve_f64(A_in: d2, B_in: d2):
    """Exact thread-count-independent float64 dense solve A @ X = B (Gaussian elimination, partial pivoting)."""
    n = A_in.shape[0]
    m = B_in.shape[1]
    A = A_in.copy()
    X = B_in.copy()
    for k in range(n):
        piv = k
        best = abs(A[k, k])
        for i in range(k + 1, n):
            v = abs(A[i, k])
            if v > best:
                best = v
                piv = i
        if piv != k:
            for j in range(k, n):
                tmp = A[k, j]; A[k, j] = A[piv, j]; A[piv, j] = tmp
            for j in range(m):
                tmp = X[k, j]; X[k, j] = X[piv, j]; X[piv, j] = tmp
        diag = A[k, k]
        if diag == 0.0:
            return np.zeros((n, m), dtype=np.float64), True
        inv_d = 1.0 / diag
        for i in range(k + 1, n):
            f = A[i, k] * inv_d
            A[i, k] = 0.0
            for j in range(k + 1, n):
                A[i, j] -= f * A[k, j]
            for j in range(m):
                X[i, j] -= f * X[k, j]
    for i in range(n - 1, -1, -1):
        diag = A[i, i]
        if diag == 0.0:
            return np.zeros((n, m), dtype=np.float64), True
        inv_d = 1.0 / diag
        for j in range(m):
            s = X[i, j]
            for k in range(i + 1, n):
                s -= A[i, k] * X[k, j]
            X[i, j] = s * inv_d
    return X, False


@njit(cache=True, fastmath=False, error_model="numpy")
def _tred2_tql2(A_in: d2, compute_vecs: types.boolean):
    """Exact thread-count-independent symmetric eigendecomposition (Householder tred2 + implicit QL tql2)."""
    n = A_in.shape[0]
    z = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            z[i, j] = 0.5 * (A_in[i, j] + A_in[j, i])
    d = np.zeros(n, dtype=np.float64)
    e = np.zeros(n, dtype=np.float64)
    if n == 0:
        return d, z
    if n == 1:
        d[0] = z[0, 0]
        z[0, 0] = 1.0
        return d, z

    # Householder reduction to tridiagonal form (EISPACK tred2)
    for i in range(n - 1, 0, -1):
        l = i - 1
        h = 0.0
        scale = 0.0
        if l > 0:
            for k in range(l + 1):
                scale += abs(z[i, k])
            if scale == 0.0:
                e[i] = z[i, l]
            else:
                inv_s = 1.0 / scale
                for k in range(l + 1):
                    z[i, k] *= inv_s
                    h += z[i, k] * z[i, k]
                f = z[i, l]
                g = -math.sqrt(h) if f >= 0.0 else math.sqrt(h)
                e[i] = scale * g
                h -= f * g
                z[i, l] = f - g
                f = 0.0
                for j in range(l + 1):
                    if compute_vecs:
                        z[j, i] = z[i, j] / h
                    g = 0.0
                    for k in range(j + 1):
                        g += z[j, k] * z[i, k]
                    for k in range(j + 1, l + 1):
                        g += z[k, j] * z[i, k]
                    e[j] = g / h
                    f += e[j] * z[i, j]
                hh = f / (h + h)
                for j in range(l + 1):
                    f = z[i, j]
                    g = e[j] - hh * f
                    e[j] = g
                    for k in range(j + 1):
                        z[j, k] -= (f * e[k] + g * z[i, k])
        else:
            e[i] = z[i, l]
        d[i] = h

    d[0] = 0.0
    e[0] = 0.0
    if compute_vecs:
        for i in range(n):
            l = i - 1
            if d[i] != 0.0:
                for j in range(l + 1):
                    g = 0.0
                    for k in range(l + 1):
                        g += z[i, k] * z[k, j]
                    for k in range(l + 1):
                        z[k, j] -= g * z[k, i]
            d[i] = z[i, i]
            z[i, i] = 1.0
            for j in range(l + 1):
                z[j, i] = 0.0
                z[i, j] = 0.0
    else:
        for i in range(n):
            d[i] = z[i, i]

    # Implicit QL algorithm with Wilkinson shift (EISPACK tql2)
    for i in range(1, n):
        e[i - 1] = e[i]
    e[n - 1] = 0.0

    for l in range(n):
        iters = 0
        while True:
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) <= 2.220446049250313e-16 * dd:
                    break
                m += 1
            if m == l or iters >= 60:
                break
            iters += 1
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = math.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + (r if g >= 0.0 else -r))
            s = 1.0
            c = 1.0
            p = 0.0
            for i in range(m - 1, l - 1, -1):
                f = s * e[i]
                b = c * e[i]
                r = math.hypot(f, g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    break
                s = f / r
                c = g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                if compute_vecs:
                    for k in range(n):
                        f = z[k, i + 1]
                        z[k, i + 1] = s * z[k, i] + c * f
                        z[k, i] = c * z[k, i] - s * f
            if r == 0.0 and i >= l:
                continue
            d[l] -= p
            e[l] = g
            e[m] = 0.0

    # Sort ascending by eigenvalue
    for i in range(n - 1):
        k = i
        p = d[i]
        for j in range(i + 1, n):
            if d[j] < p:
                k = j
                p = d[j]
        if k != i:
            d[k] = d[i]
            d[i] = p
            if compute_vecs:
                for j in range(n):
                    p = z[j, i]; z[j, i] = z[j, k]; z[j, k] = p
    return d, z


@njit(cache=True, fastmath=False, error_model="numpy")
def det_eigh_f64(A_in: d2):
    return _tred2_tql2(A_in, True)


@njit(cache=True, parallel=True, fastmath=False, error_model="numpy")
def det_eigvalsh_batch_f64(A_batch: d3, out: d2):
    """Parallel thread-count-independent symmetric eigenvalues over a batch (B, n, n)."""
    B = A_batch.shape[0]
    for b in prange(B):
        d, _ = _tred2_tql2(A_batch[b], False)
        for j in range(d.shape[0]):
            out[b, j] = d[j]


@njit(**_ON)
def nearest_in_tree(Q: f2, S: f2, code: n1, order: n1, low: f1, ranks: i1, after: n1, out: i2, M: n, N: n, dim: n, k: n, m: n, width: n, depth: n, leaf: n, span: x, slack: x):
    parts, blocks, own = 1 << dim, (M + 63) // 64, len(Q) == 0
    if own:
        Q = S
    for j in prange(blocks):
        block = j * _MIX % blocks if blocks % _MIX else j
        best, gap = np.empty(k, F), np.empty(150, F)
        ids, lo, hi, level, cell = np.empty(k, np.int64), np.empty(150, np.int64), np.empty(150, np.int64), np.empty(150, np.int64), np.empty((150, 3), np.int64)
        start, away, corner = np.empty(9, np.int64), np.empty(8, F), np.empty(3, np.int64)
        for i in range(64 * block, min(64 * block + 64, M)):
            best[:], ids[:] = np.inf, N
            lo[0], hi[0], level[0], gap[0], top = 0, N, 0, F(0.0), 1
            cell[0] = 0
            while top > 0:
                top -= 1
                if gap[top] > best[k - 1]:
                    continue
                a, b, l = lo[top], hi[top], level[top]
                if b - a <= leaf or l == depth:
                    for p in range(a, b):
                        if own and p == i:
                            continue
                        d = F(0.0)
                        for c in range(dim):
                            e = Q[i, c] - S[p, c]
                            d += e * e
                        if d > best[k - 1] or (d == best[k - 1] and p > ids[k - 1]):
                            continue
                        s = k - 1
                        while s > 0 and (best[s - 1] > d or (best[s - 1] == d and ids[s - 1] > p)):
                            best[s], ids[s] = best[s - 1], ids[s - 1]
                            s -= 1
                        best[s], ids[s] = d, p
                    continue
                shift = dim * (depth - l - 1)
                first = (code[a] >> (shift + dim)) << dim
                h = F(np.ldexp(span, -(l + 1)))
                for c in range(dim):
                    corner[c] = 2 * cell[top, c]
                start[0], start[parts] = a, b
                for z in range(1, parts):
                    u, v, key = start[z - 1], b, (first + z) << shift
                    while u < v:
                        mid = u + (v - u) // 2
                        if code[mid] < key:
                            u = mid + 1
                        else:
                            v = mid
                    start[z] = u
                for z in range(parts):
                    away[z] = F(0.0)
                    for c in range(dim):
                        y = low[c] + h * F(corner[c] + ((z >> c) & 1))
                        e = max(max(y - Q[i, c], Q[i, c] - y - h) - slack, F(0.0))
                        away[z] += e * e
                for _ in range(parts):
                    z = 0
                    for o in range(1, parts):
                        if away[o] > away[z]:
                            z = o
                    if start[z + 1] > start[z] and away[z] <= best[k - 1]:
                        lo[top], hi[top], level[top], gap[top] = start[z], start[z + 1], l + 1, away[z]
                        for c in range(dim):
                            cell[top, c] = corner[c] + ((z >> c) & 1)
                        top += 1
                    away[z] = F(-1.0)
            for s in range(m):
                out[order[i] if own else i, s] = order[ids[ranks[s]]]


@njit(**_ON)
def rank_forces(Y: f2, T: i2, W: i2, ladder: i2, share: f1, rank: i1, weight: f1, g: f2, radius: f1, lack: f1, N: n, first: n, m: n, w: n, near: n, sizes: n, middle: n, entropy: x):
    parts = min(16, _parts(N))                                                           # every part adds to a map of its own
    part = np.zeros((parts, N, 2), F)
    for a in prange(parts):
        add = part[a]
        s, back, d, dx, dy, pull, p, t, inverse, held, id_ = np.empty(w, F), np.empty(w, F), np.empty(m, F), np.empty(m, F), np.empty(m, F), np.empty(m, F), np.empty(m, F), np.empty(m, F), np.empty(sizes, F), np.empty(sizes, F), np.empty(w, np.int64)
        for i in range(N * a // parts, N * (a + 1) // parts):
            x0, y0 = Y[first + i, 0], Y[first + i, 1]                                    # the rows before `first` stay where they are
            for q in range(w):
                j = W[i, q]
                ex, ey = x0 - Y[j, 0], y0 - Y[j, 1]
                e2, c = max(ex * ex + ey * ey, F(1e-30)), q
                if q < near:
                    while c > 0 and s[c - 1] > e2:
                        s[c], id_[c] = s[c - 1], id_[c - 1]
                        c -= 1
                s[c], id_[c], back[q] = e2, j, F(0.0)
            for z in range(sizes):
                mean = F(0.0)
                for q in range(ladder[z, 1], ladder[z, 2]):
                    mean += np.log(s[q])
                mean /= F(ladder[z, 2] - ladder[z, 1])
                inverse[z], held[z] = np.exp(-mean), F(0.0)
                if z == middle:
                    radius[i] = np.exp(F(0.5) * mean)
            for q in range(m):
                j = T[i, q]
                dx[q], dy[q] = x0 - Y[j, 0], y0 - Y[j, 1]
                d[q], pull[q] = max(dx[q] * dx[q] + dy[q] * dy[q], F(1e-30)), F(0.0)
            for z in range(sizes):
                size, inv, c = ladder[z, 0], inverse[z], 0
                while c < m and rank[c] <= size:
                    c += 1
                for q in range(c):
                    u = d[q] * inv
                    p[q], t[q] = share[z] * weight[q], F(4.0) / (u + F(2.0) + F(1.0) / u)
                e = size
                while e > 0:
                    if e & 1:
                        for q in range(c):
                            p[q] *= t[q]
                    for q in range(c):
                        t[q] *= t[q]
                    e >>= 1
                total = F(0.0)
                for q in range(c):
                    pull[q] += p[q]
                    total += p[q]
                if z == middle and len(lack):                                            # the place has less room than it had: the edge of this disc is pushed out as well
                    mean = lack[first + i]
                    for q in range(size):
                        mean += lack[id_[q]]
                    total += max(mean, F(0.0)) / F(1 + size)
                if size == 1:
                    total += entropy
                b = total / F(ladder[z, 2] - ladder[z, 1])
                for q in range(ladder[z, 1], ladder[z, 2]):
                    back[q] += b
            fx, fy = F(0.0), F(0.0)
            for q in range(m):
                j, f = T[i, q], pull[q] / d[q]
                fx += f * dx[q]
                fy += f * dy[q]
                if j >= first:
                    add[j - first, 0] -= f * dx[q]
                    add[j - first, 1] -= f * dy[q]
            for q in range(w):
                j, f = id_[q], back[q] / s[q]
                ex, ey = f * (x0 - Y[j, 0]), f * (y0 - Y[j, 1])
                fx -= ex
                fy -= ey
                if j >= first:
                    add[j - first, 0] += ex
                    add[j - first, 1] += ey
            add[i, 0] += fx
            add[i, 1] += fy
    blocks = (N + 4095) // 4096
    for block in prange(blocks):
        for a in range(parts):
            for i in range(4096 * block, min(4096 * block + 4096, N)):
                g[i, 0] += part[a, i, 0]
                g[i, 1] += part[a, i, 1]


@njit(**_ON)
def rank_step(Y: f2, g: f2, radius: f1, N: n, typical: x, rate: x):
    for i in prange(N):
        unit = min(radius[i], typical)
        a, b = g[i, 0] * unit, g[i, 1] * unit
        step = rate * unit / (F(1.0) + np.sqrt(a * a + b * b))
        Y[i, 0] -= step * a
        Y[i, 1] -= step * b
        g[i, 0] = g[i, 1] = F(0.0)


@njit(inline="always")
def _gap2(A, i, B, j, dim):
    s = F(0.0)
    for c in range(dim):
        e = A[i, c] - B[j, c]
        s += e * e
    return s


@njit(inline="always")
def _apart(y, P, a, r2, dim):
    s = 0.0
    for c in range(dim):
        e = y[c] - P[a, c]
        s += e * e
    return max(s / r2[a], 1e-30)


@njit(inline="always")
def _kept(y, P, w, r2, half, m, dim):
    """Twice the number of the m neighbours P that a row at y can expect to keep."""
    s = 0.0
    for a in range(m):
        s += w[a] * math.erfc(half * math.log(_apart(y, P, a, r2, dim)))
    return s


@njit(cache=True, parallel=True, error_model="numpy")
def climb(Y: f2, radius2: f1, spacing: f1, listed: f1, idx: n2, d: f2, out: f2, origin: f2, copy: f1, near: f1, M: n, N: n, k: n, dim: n, steps: n, plain: n, width: x):
    blocks, half = (M + 63) // 64, 0.5 * math.sqrt(width)
    for turn in prange(blocks):
        block = turn * _MIX % blocks if blocks % _MIX else turn
        P, y, z = np.empty((k, dim), F), np.empty(dim), np.empty(dim)
        w, r2, apart, value = np.empty(k, F), np.empty(k, F), np.empty(k, F), np.empty(k)
        for i in range(64 * block, min(64 * block + 64, M)):
            m = 0
            for a in range(k):
                m += np.isfinite(d[i, a])
            blind = m == 0
            first, usual, m, fitted = 0, F(0.0), 0, False
            for a in range(k):
                j = idx[i, a]
                e = d[i, a]
                if not blind and not np.isfinite(e):
                    continue
                for c in range(dim):
                    P[m, c] = Y[j, c]
                r2[m], apart[m], w[m] = radius2[j], (F(k) / (F(k) + listed[j])) ** F(0.85), e
                old = j < N
                if m == 0 or e < w[first] or (e == w[first] and (old if old != fitted else P[m, 0] < P[first, 0])):
                    first, usual, fitted = m, spacing[j], old
                m += 1
            least = w[first]
            near[i] = least
            if blind:
                copy[i] = F(0.0)
            elif least > F(0.0):
                copy[i] = np.exp(-F(k) * (least / usual) * (least / usual)) if usual > F(0.0) else F(0.0)
            else:
                copy[i] = F(1.0)
            for c in range(dim):
                origin[i, c] = P[first, c]
            for a in range(m):
                q = F(1.0) if blind else least / w[a] if least > F(0.0) else F(w[a] == F(0.0))
                w[a] = apart[a] * q * q
            if m > 1:
                for a in range(m):
                    q = 0
                    for b in range(m):
                        if b != a:
                            apart[q] = _gap2(P, a, P, b, dim)
                            q += 1
                    median = np.sort(apart[:m - 1])[(m - 2) // 2]
                    if median > F(1.17549435e-38):
                        r2[a] = min(r2[a], median)
            best, part = -1.0, 1.0
            for a in range(m):
                for c in range(dim):
                    y[c] = P[a, c]
                value[a] = _kept(y, P, w, r2, half, m, dim)
                best = max(best, value[a])
            at = -1
            for a in range(m):
                if value[a] >= (1.0 - 1e-5) * best and (at < 0 or P[a, 0] < P[at, 0]):
                    at = a
            for c in range(dim):
                y[c] = P[at, c]
            now = value[at]
            for _ in range(steps):
                total, edge = 0.0, 0.0
                z[:] = 0.0
                for a in range(m):
                    u = _apart(y, P, a, r2, dim)
                    l = half * math.log(u)
                    e = w[a] * math.exp(-l * l)
                    g = e / (u * r2[a])
                    edge += e
                    total += g
                    for c in range(dim):
                        z[c] += g * (P[a, c] - y[c])
                if not edge > 1e-7 * now:
                    break
                for c in range(dim):
                    z[c] = y[c] + part * z[c] / total
                then = _kept(z, P, w, r2, half, m, dim)
                if then > now:
                    now = then
                    for c in range(dim):
                        y[c] = z[c]
                else:
                    part *= 0.5
            for _ in range(plain):
                total = 0.0
                z[:] = 0.0
                for a in range(m):
                    q = 1.0 / (1.0 + _apart(y, P, a, r2, dim))
                    g = w[a] * q * q / r2[a]
                    total += g
                    for c in range(dim):
                        z[c] += g * (P[a, c] - y[c])
                if total > 0.0 and np.isfinite(total):
                    for c in range(dim):
                        y[c] += z[c] / total
            for c in range(dim):
                out[i, c] = y[c] + copy[i] * (origin[i, c] - y[c]) if plain else y[c]


@njit(inline="always")
def _factor(A, ridge, k):
    """Cholesky factor of A + ridge in the lower triangle of A. No pivot is smaller than the ridge, but for rounding."""
    for a in range(k):
        for e in range(a + 1):
            s = A[a, e] + (ridge if a == e else F(0.0))
            for q in range(e):
                s -= A[a, q] * A[e, q]
            A[a, e] = np.sqrt(max(s, ridge)) if a == e else s / A[e, e]


@njit(inline="always")
def _solve(A, S, k, m):
    for a in range(k):
        for c in range(m):
            s = S[a, c]
            for q in range(a):
                s -= A[a, q] * S[q, c]
            S[a, c] = s / A[a, a]
    for a in range(k - 1, -1, -1):
        for c in range(m):
            s = S[a, c]
            for q in range(a + 1, k):
                s -= A[q, a] * S[q, c]
            S[a, c] = s / A[a, a]


@njit(cache=True, parallel=True, error_model="numpy")
def row_distances(x: f2, X: f2, ids: n2, out: d2, pairs: n, N: n, k: n, D: n, at: n, to: n, down: n, across: n):
    for i in prange(pairs // k):
        for a in range(k):
            j, total = ids[i, a], 0.0
            v = X[j] if j < N else x[j - N]
            for c in range(D):
                t = np.float64(x[i, c]) - np.float64(v[c])
                total += t * t
            out[i, a] = total


@njit(cache=True, parallel=True, error_model="numpy")
def row_products(x: f2, X: f2, ids: n2, weight: f2, reach: f1, scale_x: f1, out: f3, M: n, N: n, k: n, first: n, D: n, at: n, to: n, down: n, across: n):
    wide, blocks = 256, (M + 15) // 16
    for block in prange(blocks):
        u = np.empty((k + 1, wide), F)
        for i in range(16 * block, min(16 * block + 16, M)):
            if k == 0:
                continue
            twice_q = F(2.0) / reach[i]
            twice_x = F(2.0) / scale_x[i]
            best, bw = 0, weight[i, 0]
            for a in range(1, k):
                if weight[i, a] > bw:
                    bw, best = weight[i, a], a
            jb = ids[i, best]
            anc = X[jb] if jb < N else x[jb - N]
            out[i] = F(0.0)
            for b in range(0, D, wide):
                m = min(wide, D - b)
                for c in range(m):
                    u[k, c] = F(0.0)
                for a in range(k):
                    if a == best:
                        continue
                    j, w = ids[i, a], weight[i, a]
                    v = X[j] if j < N else x[j - N]
                    for c in range(m):
                        u[k, c] += w * (F(0.5) * v[b + c] - F(0.5) * anc[b + c])
                for a in range(k):
                    j, h = ids[i, a], np.sqrt(weight[i, a])
                    v = X[j] if j < N else x[j - N]
                    for c in range(m):
                        rel = F(0.0) if a == best else (F(0.5) * v[b + c] - F(0.5) * anc[b + c])
                        u[a, c] = h * ((rel - u[k, c]) * twice_x)
                for c in range(m):
                    u[k, c] = ((F(0.5) * x[first + i, b + c] - F(0.5) * anc[b + c]) - u[k, c]) * twice_q
                for a in range(k):
                    for e in range(a + 2):
                        q, s = k if e > a else e, F(0.0)
                        for c in range(m):
                            s += u[a, c] * u[q, c]
                        out[i, a, q] += s
            for a in range(k):
                for e in range(a):
                    out[i, e, a] = out[i, a, e]


# The Cholesky recurrences use each rounded update on the next row.
# Preserve that order both at first compilation and when loading the cache.
@njit(cache=True, parallel=True, error_model="numpy")
def chart(products: f3, weight: f2, reach: f1, scale_x: f1, near: f1, Y: f2, ids: n2, origin: f2, copy: f1, out: f2, gram: f3, M: n, k: n, dim: n):
    blocks = (M + 63) // 64
    for turn in prange(blocks):
        block = turn * _MIX % blocks if blocks % _MIX else turn
        G, H, V, S = np.empty((k, k), F), np.empty((k, k), F), np.empty((k, dim), F), np.empty((k, dim), F)
        h, w, mean = np.empty(k, F), np.empty((k, 1), F), np.empty(dim, F)
        for i in range(64 * block, min(64 * block + 64, M)):
            trace, squares, spread = F(0.0), F(0.0), F(0.0)
            for a in range(k):
                squares += weight[i, a] * weight[i, a]
                h[a] = np.sqrt(weight[i, a])
                trace += products[i, a, a]
                for e in range(a + 1):
                    G[a, e] = products[i, a, e]
            for c in range(dim):
                mean[c] = F(0.0)
                for a in range(k):
                    mean[c] += h[a] * h[a] * Y[ids[i, a], c]
                for a in range(k):
                    V[a, c] = h[a] * (Y[ids[i, a], c] - mean[c])
                    S[a, c] = V[a, c]
            for a in range(k):
                w[a, 0] = F(0.0)
                for c in range(dim):
                    w[a, 0] += (out[i, c] - mean[c]) * V[a, c]
                for e in range(a + 1):
                    s = F(0.0)
                    for c in range(dim):
                        s += V[a, c] * V[e, c]
                    H[a, e] = s
                spread += H[a, a]
            if F(1e-4) * spread > F(1.17549435e-38):
                _factor(H, F(1e-4) * spread, k)
                _solve(H, w, k, 1)
            else:
                w[:] = F(0.0)
            ridge, own, away = trace * squares, F(1.0) - copy[i], near[i] / reach[i]
            flat = not ridge > F(1.17549435e-38) or not np.isfinite(ridge)
            ratio = F(scale_x[i] / reach[i])
            share_step = F(0.0) if flat else F(1.0 / math.hypot(float(ratio), float(away) * math.sqrt(float(squares) / float(trace))))
            share = F(ratio * share_step)
            if flat:
                for c in range(dim):
                    out[i, c] = copy[i] * origin[i, c] + own * out[i, c]
                if len(gram) > 0:
                    for c in range(dim):
                        for e in range(dim):
                            gram[i, c, e] = F(0.0)
                continue
            _factor(G, ridge, k)
            _solve(G, S, k, dim)
            for c in range(dim):
                step_q, step_r = F(0.0), F(0.0)
                for a in range(k):
                    step_q += S[a, c] * products[i, a, k]
                    step_r += S[a, c] * (ridge * w[a, 0])
                out[i, c] = copy[i] * origin[i, c] + own * (out[i, c] + share_step * step_q + share * (mean[c] - out[i, c] + step_r))
            if len(gram) > 0:
                f = own * share_step / reach[i]
                for c in range(dim):
                    for e in range(dim):
                        s = F(0.0)
                        for a in range(k):
                            s += S[a, c] * (V[a, e] - ridge * S[a, e])
                        gram[i, c, e] = f * f * s
