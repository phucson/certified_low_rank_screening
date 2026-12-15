"""Compiled evaluators (Numba): the strong baseline and the batched cell bounds.

Nothing here changes a value: every kernel is checked against the NumPy
reference in :mod:`certproj.certificate` / :mod:`certproj.cells` by
``experiments/check_fast_kernels.py``.  Numba is optional; ``HAVE_NUMBA`` tells
callers whether the compiled path is available.

    exact_tvar_all      exact empirical TVaR of every candidate: one fused pass
                        over the scenarios with a sampled pivot, then selection
                        in a small buffer.  O(N K d) per candidate.
    exact_spectral_all  exact spectral risk for general weights: evaluate, sort,
                        dot.  O(N K d + N log N) per candidate.
    tvar_atoms_all      TVaR of a max-affine function on weighted atoms, by
                        weighted quickselect.  O(n K dim) per candidate.
    sorted_atoms_all    values on weighted atoms sorted in decreasing order with
                        cumulative masses, for a general distortion.
"""
from __future__ import annotations

import math

import numpy as np

try:
    import numba as nb
    from numba import njit, prange
    HAVE_NUMBA = True
except Exception:                                   # pragma: no cover
    HAVE_NUMBA = False

__all__ = ["HAVE_NUMBA", "stack", "set_threads", "exact_tvar_all",
           "exact_spectral_all", "tvar_atoms_all", "sorted_atoms_all"]

BLK = 1024


def stack(cands):
    """(A, B): intercepts (J, K) and slopes (J, K, d) of equal-K candidates."""
    K = {c.K for c in cands}
    if len(K) != 1:
        raise ValueError("compiled kernels need candidates with a common K; "
                         "pad with duplicated pieces")
    return (np.ascontiguousarray(np.array([c.a for c in cands], dtype=float)),
            np.ascontiguousarray(np.array([c.b for c in cands], dtype=float)))


def set_threads(n: int) -> None:
    if HAVE_NUMBA:
        nb.set_num_threads(int(n))


if HAVE_NUMBA:

    @njit(fastmath=False, cache=True)
    def _eval_block(Xt, lo, hi, a, b, best, acc):
        """max_t (a_t + b_t . x_i) for i in [lo, hi); Xt is (dim, n)."""
        n = hi - lo
        K, dim = b.shape
        for i in range(n):
            best[i] = -np.inf
        for t in range(K):
            at = a[t]
            for i in range(n):
                acc[i] = at
            for k in range(dim):
                c = b[t, k]
                if c != 0.0:
                    for i in range(n):
                        acc[i] += c * Xt[k, lo + i]
            for i in range(n):
                if acc[i] > best[i]:
                    best[i] = acc[i]

    @njit(cache=True)
    def _top_tail(buf, cnt, tail_mass):
        """TVaR from cnt values containing the whole tail (unit masses)."""
        m = int(math.ceil(tail_mass - 1e-9))
        part = np.partition(buf[:cnt], cnt - m)[cnt - m:]
        return (part.sum() - (m - tail_mass) * part.min()) / tail_mass

    @njit(cache=True)
    def _exact_tvar_one(Ft, Fst, a, b, tail_mass, best, acc, buf, sval):
        N = Ft.shape[1]
        S = Fst.shape[1]
        m = int(math.ceil(tail_mass - 1e-9))
        for lo in range(0, S, BLK):
            hi = min(S, lo + BLK)
            _eval_block(Fst, lo, hi, a, b, best, acc)
            for i in range(hi - lo):
                sval[lo + i] = best[i]
        # pivot below the tail quantile with a safety margin of twice the tail
        q = max(0.0, 1.0 - 2.0 * tail_mass / N - 0.01)
        pivot = np.partition(sval, int(q * S))[int(q * S)]
        cnt = 0
        cap = buf.shape[0]
        for lo in range(0, N, BLK):
            hi = min(N, lo + BLK)
            _eval_block(Ft, lo, hi, a, b, best, acc)
            for i in range(hi - lo):
                if best[i] >= pivot:
                    if cnt < cap:
                        buf[cnt] = best[i]
                    cnt += 1
        if cnt < m or cnt > cap:                 # rare: pivot missed; full pass
            full = np.empty(N)
            for lo in range(0, N, BLK):
                hi = min(N, lo + BLK)
                _eval_block(Ft, lo, hi, a, b, best, acc)
                for i in range(hi - lo):
                    full[lo + i] = best[i]
            return _top_tail(full, N, tail_mass)
        return _top_tail(buf, cnt, tail_mass)

    @njit(parallel=True, cache=True)
    def _exact_tvar_all(Ft, Fst, A, B, tail_mass, cap, out):
        for j in prange(A.shape[0]):
            best = np.empty(BLK)
            acc = np.empty(BLK)
            buf = np.empty(cap)
            sval = np.empty(Fst.shape[1])
            out[j] = _exact_tvar_one(Ft, Fst, A[j], B[j], tail_mass,
                                     best, acc, buf, sval)

    @njit(parallel=True, cache=True)
    def _exact_spectral_all(Ft, A, B, w, out):
        N = Ft.shape[1]
        for j in prange(A.shape[0]):
            best = np.empty(BLK)
            acc = np.empty(BLK)
            full = np.empty(N)
            for lo in range(0, N, BLK):
                hi = min(N, lo + BLK)
                _eval_block(Ft, lo, hi, A[j], B[j], best, acc)
                for i in range(hi - lo):
                    full[lo + i] = best[i]
            full.sort()
            s = 0.0
            for i in range(N):
                s += full[i] * w[i]
            out[j] = s

    @njit(cache=True)
    def _wtail(v, p, n, tail):
        """Tail average of a weighted discrete law; v, p are overwritten."""
        lo, hi = 0, n
        am = 0.0
        asum = 0.0
        while True:
            if hi - lo <= 12:
                for i in range(lo + 1, hi):          # insertion sort, descending
                    x = v[i]
                    y = p[i]
                    j = i - 1
                    while j >= lo and v[j] < x:
                        v[j + 1] = v[j]
                        p[j + 1] = p[j]
                        j -= 1
                    v[j + 1] = x
                    p[j + 1] = y
                for i in range(lo, hi):
                    take = min(p[i], tail - am)
                    if take <= 0.0:
                        break
                    asum += take * v[i]
                    am += take
                return asum / tail
            x0, x1, x2 = v[lo], v[(lo + hi) // 2], v[hi - 1]
            piv = max(min(x0, x1), min(max(x0, x1), x2))
            i = lo
            g = lo
            l = hi                    # [lo,g) > piv, [g,i) == piv, [l,hi) < piv
            while i < l:
                if v[i] > piv:
                    v[i], v[g] = v[g], v[i]
                    p[i], p[g] = p[g], p[i]
                    g += 1
                    i += 1
                elif v[i] < piv:
                    l -= 1
                    v[i], v[l] = v[l], v[i]
                    p[i], p[l] = p[l], p[i]
                else:
                    i += 1
            mg = 0.0
            sg = 0.0
            for q in range(lo, g):
                mg += p[q]
                sg += p[q] * v[q]
            me = 0.0
            for q in range(g, l):
                me += p[q]
            if am + mg >= tail:
                hi = g
            elif am + mg + me >= tail:
                return (asum + sg + (tail - am - mg) * piv) / tail
            else:
                am += mg + me
                asum += sg + me * piv
                lo = l

    @njit(parallel=True, cache=True)
    def _tvar_atoms_all(Xt, w, A, B, tail, out):
        n = Xt.shape[1]
        for j in prange(A.shape[0]):
            best = np.empty(BLK)
            acc = np.empty(BLK)
            v = np.empty(n)
            p = np.empty(n)
            for lo in range(0, n, BLK):
                hi = min(n, lo + BLK)
                _eval_block(Xt, lo, hi, A[j], B[j], best, acc)
                for i in range(hi - lo):
                    v[lo + i] = best[i]
            for i in range(n):
                p[i] = w[i]
            out[j] = _wtail(v, p, n, tail)

    @njit(parallel=True, cache=True)
    def _sorted_atoms_all(Xt, w, A, B, vs, cs):
        n = Xt.shape[1]
        for j in prange(A.shape[0]):
            best = np.empty(BLK)
            acc = np.empty(BLK)
            v = np.empty(n)
            for lo in range(0, n, BLK):
                hi = min(n, lo + BLK)
                _eval_block(Xt, lo, hi, A[j], B[j], best, acc)
                for i in range(hi - lo):
                    v[lo + i] = best[i]
            o = np.argsort(-v)
            c = 0.0
            for i in range(n):
                vs[j, i] = v[o[i]]
                c += w[o[i]]
                cs[j, i] = c


def _need():
    if not HAVE_NUMBA:
        raise RuntimeError("Numba is not installed; use the NumPy reference "
                           "functions, or `pip install numba`")


def exact_tvar_all(Ft, A, B, alpha: float, sample: int = 8192, seed: int = 0):
    """Exact empirical TVaR(alpha) of every candidate.  ``Ft`` is F.T,
    C-contiguous, shape (d, N).  Agrees with ``rho(c.evaluate(F), weights(N,
    tvar(alpha)))``."""
    _need()
    N = Ft.shape[1]
    tail_mass = (1.0 - alpha) * N
    S = min(sample, N)
    idx = np.random.default_rng(seed).choice(N, S, replace=False)
    Fst = np.ascontiguousarray(Ft[:, idx])
    cap = int(min(N, 4.0 * tail_mass + 0.03 * N + 64))
    out = np.empty(A.shape[0])
    _exact_tvar_all(Ft, Fst, A, B, tail_mass, cap, out)
    return out


def exact_spectral_all(Ft, A, B, w):
    """Exact spectral risk of every candidate for order-statistic weights ``w``
    (ascending, as returned by ``weights``)."""
    _need()
    out = np.empty(A.shape[0])
    _exact_spectral_all(Ft, A, B, np.ascontiguousarray(w, dtype=float), out)
    return out


def tvar_atoms_all(Xt, w, A, B, alpha: float):
    """TVaR(alpha) of max_t(a_t + b_t . x) on atoms Xt (dim, n) with masses w."""
    _need()
    out = np.empty(A.shape[0])
    _tvar_atoms_all(Xt, np.ascontiguousarray(w, dtype=float), A, B,
                    1.0 - alpha, out)
    return out


def sorted_atoms_all(Xt, w, A, B):
    """Values on the atoms in decreasing order, and cumulative masses."""
    _need()
    J, n = A.shape[0], Xt.shape[1]
    vs = np.empty((J, n))
    cs = np.empty((J, n))
    _sorted_atoms_all(Xt, np.ascontiguousarray(w, dtype=float), A, B, vs, cs)
    return vs, cs
