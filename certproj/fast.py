"""Compiled evaluators (Numba): the strong baseline and the batched cell bounds.

Nothing here changes a value: every kernel is checked against the NumPy
reference in :mod:`certproj.certificate` / :mod:`certproj.cells` by
``experiments/check_fast_kernels.py``.  Numba is optional; ``HAVE_NUMBA`` tells
callers whether the compiled path is available.

Every kernel evaluates max_t (a_t + b_t . x) through one routine,
``_eval_block``: matrix products (BLAS) on tiles of pieces by scenarios,
restricted to the coordinates a candidate uses.  The exact baseline and the
screening procedures therefore run on the same code, and neither is slowed
by an evaluation loop the other does not have.

    exact_tvar_all      exact empirical TVaR of every candidate: one fused pass
                        over the scenarios with a sampled pivot, then selection
                        in a small buffer.  O(N K d) per candidate.
    exact_spectral_all  exact spectral risk for general weights: evaluate, sort,
                        dot.  O(N K d + N log N) per candidate.
    tvar_atoms_all      TVaR of a max-affine function on weighted atoms, by
                        weighted quickselect.  O(n K dim) per candidate.
    sorted_atoms_all    values on weighted atoms sorted in decreasing order with
                        cumulative masses, for a general distortion.
    box_partition       the greedy box partition of :mod:`certproj.cells`,
                        in place on a permutation; same cells as the NumPy
                        reference.
    cell_sums, cell_weights   the two passes over the scenarios that build the
                        cell statistics (means, boxes, vertex weights).
    project_all         projected coefficients and discarded radii.
    active_on_boxes     removal of surrogate pieces that are inactive on every
                        cell box; certified, no scenario touched.
    active_on_rows      pieces active at some scenario (full pass; for the
                        comparison with a baseline that is given them).
"""
from __future__ import annotations

import contextlib
import math

import numpy as np

try:
    import numba as nb
    from numba import njit, prange
    HAVE_NUMBA = True
except Exception:                                   # pragma: no cover
    HAVE_NUMBA = False

# The matrix products inside the compiled kernels call BLAS from worker threads
# that Numba already runs in parallel, so BLAS itself must use one thread there.
# Without threadpoolctl that cannot be arranged; the kernels then use the plain
# loop, which is slower for many pieces and gives the same values.
try:
    import scipy.linalg                             # noqa: F401  loads the BLAS Numba calls
    from threadpoolctl import ThreadpoolController
    _BLAS = ThreadpoolController()
    HAVE_BLAS_CONTROL = True
except Exception:                                   # pragma: no cover
    _BLAS = None
    HAVE_BLAS_CONTROL = False


def _one_blas_thread():
    return _BLAS.limit(limits=1) if HAVE_BLAS_CONTROL else contextlib.nullcontext()

__all__ = ["HAVE_NUMBA", "stack", "set_threads", "exact_tvar_all",
           "exact_spectral_all", "tvar_atoms_all", "sorted_atoms_all",
           "box_partition", "cell_sums", "cell_weights", "band_fraction_all", "band_tvar_all",
           "project_all", "active_on_boxes", "active_on_rows"]

BLK = 1024          # scenarios handled at a time by every kernel
TN = 256            # scenarios per tile of the matrix product (divides BLK)
TK = 64             # pieces per tile
# Share of the scenarios from which a plain pass over all of them is used
# instead of listing the band and reading it out of order: the second value
# for candidates with many coefficients, whose evaluation is dearer than the
# reading (calibration: log 17.2).
WIDE = (0.2, 0.5)
WIDE_COEF = 100
# Pieces times used coordinates from which the matrix product is used.  It won
# on every shape tried, from K = 5, d = 1 up (log 17.2); the plain loop stays
# for installations in which the BLAS threads cannot be controlled.
GEMM_MIN = 1 if HAVE_BLAS_CONTROL else 1 << 62
# Candidates with few pieces are evaluated together, up to this many pieces in
# one matrix product; a product for a single small candidate wastes most of
# its time on overhead.  From about 20 pieces on, one at a time is as fast or
# faster (calibration: log 17.4).
GROUP_PIECES = 160 if HAVE_BLAS_CONTROL else 1
GROUP_MAX_K = 10
GROUPS_PER_THREAD = 1


def stack(cands):
    """(A, B): intercepts (J, K) and slopes (J, K, d) of equal-K candidates."""
    K = {c.K for c in cands}
    if len(K) != 1:
        raise ValueError("compiled kernels need candidates with a common K; "
                         "pad with duplicated pieces")
    return (np.ascontiguousarray(np.array([c.a for c in cands], dtype=float)),
            np.ascontiguousarray(np.array([c.b for c in cands], dtype=float)))


def set_threads(n: int) -> None:
    """Threads of the compiled kernels and of the BLAS behind NumPy, so that a
    run on one thread is on one thread in its NumPy steps too."""
    if HAVE_NUMBA:
        nb.set_num_threads(int(n))
    if HAVE_BLAS_CONTROL:
        _BLAS.limit(limits=int(n))


if HAVE_NUMBA:

    @njit(cache=True)
    def _aligned(rows, cols):
        """Uninitialised (rows, cols) array starting on a 64-byte boundary.
        Without it the heap decides, and the same call runs up to 17% slower
        when the buffers straddle cache lines."""
        buf = np.empty(rows * cols + 8)
        off = ((64 - buf.ctypes.data % 64) % 64) // 8
        return buf[off:off + rows * cols].reshape((rows, cols))

    @njit(cache=True)
    def _workspace(b):
        """What :func:`_eval_block` needs for one candidate: the coordinates
        its pieces use, the slopes on them stored densely, and buffers.  An
        empty support list selects the plain loop."""
        K, dim = b.shape
        sup = np.empty(dim, np.int64)
        ms = 0
        for k in range(dim):
            for t in range(K):
                if b[t, k] != 0.0:
                    sup[ms] = k
                    ms += 1
                    break
        acc = _aligned(1, BLK)[0]
        if K * ms < GEMM_MIN:
            return sup[:0], np.empty((0, 0)), np.empty((0, 0)), np.empty((0, 0)), acc
        bs = _aligned(K, ms)
        for t in range(K):
            for k in range(ms):
                bs[t, k] = b[t, sup[k]]
        return sup[:ms], bs, _aligned(ms, TN), _aligned(TK, TN), acc

    @njit(fastmath=False, cache=True)
    def _tile_max(a, bs, X, V, nt, out):
        """out[i] = max(out[i], max_t a_t + bs_t . X[:, i]) for i < nt."""
        K = bs.shape[0]
        for t0 in range(0, K, TK):
            kt = min(TK, K - t0)
            np.dot(bs[t0:t0 + kt], X, V[:kt])
            for t in range(kt):
                at = a[t0 + t]
                row = V[t]
                for i in range(nt):              # a select, not a branch: it vectorises
                    v = row[i] + at
                    out[i] = v if v > out[i] else out[i]

    @njit(fastmath=False, cache=True)
    def _eval_rows(Xt, idx, n, a, b, best, ws):
        """:func:`_eval_block` at the scenarios idx[:n] (increasing)."""
        sup, bs, X, V, acc = ws
        K, dim = b.shape
        for i in range(n):
            best[i] = -np.inf
        ms = sup.shape[0]
        if ms > 0:
            for i0 in range(0, n, TN):
                nt = min(TN, n - i0)
                for k in range(ms):
                    s = sup[k]
                    for i in range(nt):
                        X[k, i] = Xt[s, idx[i0 + i]]
                    for i in range(nt, TN):
                        X[k, i] = 0.0
                _tile_max(a, bs, X, V, nt, best[i0:i0 + nt])
            return
        for i0 in range(0, n, BLK):
            nt = min(BLK, n - i0)
            for t in range(K):
                for i in range(nt):
                    acc[i] = a[t]
                for k in range(dim):
                    c = b[t, k]
                    if c != 0.0:
                        for i in range(nt):
                            acc[i] += c * Xt[k, idx[i0 + i]]
                for i in range(nt):
                    best[i0 + i] = acc[i] if acc[i] > best[i0 + i] else best[i0 + i]

    @njit(fastmath=False, cache=True)
    def _eval_block(Xt, lo, hi, a, b, best, ws):
        """max_t (a_t + b_t . x_i) for i in [lo, hi), at most BLK of them; Xt
        is (dim, n).  The one evaluation routine of the package: exact risk,
        surrogate, band and atoms all go through it.  Tiles of
        TK pieces by TN scenarios, each a matrix product on the coordinates
        the candidate uses.  Without BLAS control: one loop per coefficient."""
        sup, bs, X, V, acc = ws
        n = hi - lo
        K, dim = b.shape
        for i in range(n):
            best[i] = -np.inf
        ms = sup.shape[0]
        if ms > 0:
            for i0 in range(0, n, TN):
                nt = min(TN, n - i0)
                out = best[i0:i0 + nt]
                for k in range(ms):
                    s = sup[k]
                    for i in range(nt):
                        X[k, i] = Xt[s, lo + i0 + i]
                    for i in range(nt, TN):
                        X[k, i] = 0.0
                _tile_max(a, bs, X, V, nt, out)
            return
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
                best[i] = acc[i] if acc[i] > best[i] else best[i]

    @njit(cache=True)
    def _top_tail(buf, cnt, tail_mass, m):
        """TVaR from cnt values containing the whole tail (unit masses): the
        m - 1 largest in full and the m-th with the remaining mass."""
        part = np.partition(buf[:cnt], cnt - m)[cnt - m:]
        mn = part.min()
        s = 0.0
        skipped = False
        for x in part:
            if (not skipped) and x == mn:
                skipped = True
            else:
                s += x
        return (s + (tail_mass - (m - 1)) * mn) / tail_mass

    @njit(cache=True)
    def _exact_tvar_one(Ft, Fst, a, b, tail_mass, m, best, ws, buf, sval):
        N = Ft.shape[1]
        S = Fst.shape[1]
        for lo in range(0, S, BLK):
            hi = min(S, lo + BLK)
            _eval_block(Fst, lo, hi, a, b, best, ws)
            for i in range(hi - lo):
                sval[lo + i] = best[i]
        # pivot below the tail quantile with a safety margin of twice the tail
        q = max(0.0, 1.0 - 2.0 * tail_mass / N - 0.01)
        pivot = np.partition(sval, int(q * S))[int(q * S)]
        cnt = 0
        cap = buf.shape[0]
        for lo in range(0, N, BLK):
            hi = min(N, lo + BLK)
            _eval_block(Ft, lo, hi, a, b, best, ws)
            for i in range(hi - lo):
                if best[i] >= pivot:
                    if cnt < cap:
                        buf[cnt] = best[i]
                    cnt += 1
        if cnt < m or cnt > cap:                 # rare: pivot missed; full pass
            full = np.empty(N)
            for lo in range(0, N, BLK):
                hi = min(N, lo + BLK)
                _eval_block(Ft, lo, hi, a, b, best, ws)
                for i in range(hi - lo):
                    full[lo + i] = best[i]
            return _top_tail(full, N, tail_mass, m)
        return _top_tail(buf, cnt, tail_mass, m)

    @njit(parallel=True, cache=True)
    def _exact_tvar_all(Ft, Fst, A, B, nk, tail_mass, m, cap, out):
        for j in prange(A.shape[0]):
            best = _aligned(1, BLK)[0]
            a, b = A[j, :nk[j]], B[j, :nk[j]]
            ws = _workspace(b)
            buf = np.empty(cap)
            sval = np.empty(Fst.shape[1])
            out[j] = _exact_tvar_one(Ft, Fst, a, b, tail_mass, m,
                                     best, ws, buf, sval)

    @njit(cache=True)
    def _band_tvar_one(Ft, Zt, Zst, enorm, est, a, b, at, bt, gam, tail_mass, m,
                       best, ws, wst, cap, sval, res):
        """Exact TVaR of one candidate from its certified band.  One pass over
        the retained coordinates.  tau is the m-th largest value of the lower
        envelope; a guess below it, taken from a sample, is enough to keep the
        few lower values that decide tau and the scenarios that can be in the
        band {upper envelope >= tau}.  If the guess fails the pass is repeated
        keeping everything.  Then the loss itself, only on the band; a list
        that grows past the share WIDE is abandoned and the loss evaluated at
        every scenario.  res[0] is the value, res[1] the number of scenarios
        at which the loss was evaluated."""
        N = Zt.shape[1]
        S = Zst.shape[1]
        for lo in range(0, S, BLK):
            hi = min(S, lo + BLK)
            _eval_block(Zst, lo, hi, at, bt, best, wst)
            for i in range(hi - lo):
                sval[lo + i] = best[i] - gam * est[lo + i]
        q = max(0.0, 1.0 - 2.0 * tail_mass / N - 0.01)
        guess = np.partition(sval, int(q * S))[int(q * S)]
        limit = int((WIDE[1] if ws[1].size >= WIDE_COEF else WIDE[0]) * N)
        idx = np.empty(limit + BLK, np.int64)
        up = np.empty(limit + BLK)
        tau = 0.0
        c = 0
        for attempt in range(2):
            buf = np.empty(cap)
            cnt = 0
            c = 0
            for lo in range(0, N, BLK):
                hi = min(N, lo + BLK)
                _eval_block(Zt, lo, hi, at, bt, best, wst)
                if c <= limit:
                    for i in range(hi - lo):
                        u = best[i] + gam * enorm[lo + i]
                        if u >= guess:
                            idx[c] = lo + i
                            up[c] = u
                            c += 1
                for i in range(hi - lo):
                    low = best[i] - gam * enorm[lo + i]
                    if low >= guess:
                        if cnt < cap:
                            buf[cnt] = low
                        cnt += 1
            if m <= cnt <= cap:                  # the m largest are all in buf
                tau = np.partition(buf[:cnt], cnt - m)[cnt - m]
                break
            guess = -np.inf                      # rare: guess missed
            cap = N
        if c > limit:
            # Wide band: skipping scenarios saves less than reading them out
            # of order costs.  One plain pass; tau is below the m-th largest
            # loss, so only values reaching it are kept.
            full = np.empty(N)
            cnt = 0
            for lo in range(0, N, BLK):
                hi = min(N, lo + BLK)
                _eval_block(Ft, lo, hi, a, b, best, ws)
                for i in range(hi - lo):
                    if best[i] >= tau:
                        full[cnt] = best[i]
                        cnt += 1
            if cnt < m:                          # tau above the tail by rounding
                for lo in range(0, N, BLK):
                    hi = min(N, lo + BLK)
                    _eval_block(Ft, lo, hi, a, b, best, ws)
                    for i in range(hi - lo):
                        full[lo + i] = best[i]
                cnt = N
            res[0] = _top_tail(full, cnt, tail_mass, m)
            res[1] = N
        else:
            nb = 0
            for i in range(c):
                if up[i] >= tau:
                    idx[nb] = idx[i]
                    nb += 1
            if nb >= m:
                vals = _aligned(1, nb)[0]
                _eval_rows(Ft, idx, nb, a, b, vals, ws)
                res[0] = _top_tail(vals, nb, tail_mass, m)
                res[1] = nb
            else:                                # band short by rounding
                full = np.empty(N)
                for lo in range(0, N, BLK):
                    hi = min(N, lo + BLK)
                    _eval_block(Ft, lo, hi, a, b, best, ws)
                    for i in range(hi - lo):
                        full[lo + i] = best[i]
                res[0] = _top_tail(full, N, tail_mass, m)
                res[1] = N

    @njit(parallel=True, cache=True)
    def _band_tvar_all(Ft, Zt, Zst, enorm, est, A, B, At, Bt, nk, gam, tail_mass, m,
                       cap, out, nband):
        N = Zt.shape[1]
        for j in prange(A.shape[0]):
            best = _aligned(1, BLK)[0]
            at, bt = At[j, :nk[j]], Bt[j, :nk[j]]
            ws, wst = _workspace(B[j]), _workspace(bt)
            sval = np.empty(Zst.shape[1])
            res = np.empty(2)
            _band_tvar_one(Ft, Zt, Zst, enorm, est, A[j], B[j], at, bt, gam[j],
                           tail_mass, m, best, ws, wst, cap, sval, res)
            out[j] = res[0]
            nband[j] = res[1]

    @njit(parallel=True, cache=True)
    def _exact_spectral_all(Ft, A, B, w, out):
        N = Ft.shape[1]
        for j in prange(A.shape[0]):
            best = _aligned(1, BLK)[0]
            ws = _workspace(B[j])
            full = np.empty(N)
            for lo in range(0, N, BLK):
                hi = min(N, lo + BLK)
                _eval_block(Ft, lo, hi, A[j], B[j], best, ws)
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
                    rem = tail - am
                    if rem <= 0.0:
                        break
                    take = min(p[i], rem)        # zero for a zero-mass atom,
                    asum += take * v[i]          # which is skipped, not a stop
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

    @njit(cache=True)
    def _group_workspace(A, B, nk, j0, j1):
        """Pieces of candidates j0..j1-1 stacked, on the coordinates any uses."""
        d = B.shape[2]
        g = j1 - j0
        off = np.zeros(g + 1, np.int64)
        for j in range(g):
            off[j + 1] = off[j] + nk[j0 + j]
        sup = np.empty(d, np.int64)
        ms = 0
        for k in range(d):
            used = False
            for j in range(j0, j1):
                for t in range(nk[j]):
                    if B[j, t, k] != 0.0:
                        used = True
                        break
                if used:
                    break
            if used:
                sup[ms] = k
                ms += 1
        if ms == 0:                              # constant candidates
            sup[0] = 0
            ms = 1
        P = off[g]
        aa = np.empty(P)
        bs = _aligned(P, ms)
        for j in range(g):
            for t in range(nk[j0 + j]):
                aa[off[j] + t] = A[j0 + j, t]
                for k in range(ms):
                    bs[off[j] + t, k] = B[j0 + j, t, sup[k]]
        return off, sup[:ms], aa, bs, _aligned(ms, TN), _aligned(P, TN)

    @njit(fastmath=False, cache=True)
    def _eval_group(Xt, lo, nt, gw, best):
        """best[j, i] = value of candidate j of the group at scenario lo + i,
        i < nt <= TN: one matrix product for all pieces of the group."""
        off, sup, aa, bs, X, V = gw
        for k in range(sup.shape[0]):
            s = sup[k]
            for i in range(nt):
                X[k, i] = Xt[s, lo + i]
            for i in range(nt, TN):
                X[k, i] = 0.0
        np.dot(bs, X, V)
        for j in range(off.shape[0] - 1):
            out = best[j]
            for i in range(nt):
                out[i] = -np.inf
            for t in range(off[j], off[j + 1]):
                at = aa[t]
                row = V[t]
                for i in range(nt):
                    v = row[i] + at
                    out[i] = v if v > out[i] else out[i]

    @njit(parallel=True, cache=True)
    def _exact_tvar_groups(Ft, Fst, A, B, nk, tail_mass, m, cap, G, out):
        """:func:`_exact_tvar_all`, G candidates at a time."""
        J = A.shape[0]
        N = Ft.shape[1]
        S = Fst.shape[1]
        for q in prange((J + G - 1) // G):
            j0 = q * G
            j1 = min(J, j0 + G)
            g = j1 - j0
            gw = _group_workspace(A, B, nk, j0, j1)
            best = _aligned(G, TN)
            sval = np.empty((g, S))
            for lo in range(0, S, TN):
                nt = min(TN, S - lo)
                _eval_group(Fst, lo, nt, gw, best)
                for j in range(g):
                    for i in range(nt):
                        sval[j, lo + i] = best[j, i]
            lev = int(max(0.0, 1.0 - 2.0 * tail_mass / N - 0.01) * S)
            pivot = np.empty(g)
            cnt = np.zeros(g, np.int64)
            for j in range(g):
                pivot[j] = np.partition(sval[j], lev)[lev]
            buf = np.empty((g, cap))
            for lo in range(0, N, TN):
                nt = min(TN, N - lo)
                _eval_group(Ft, lo, nt, gw, best)
                for j in range(g):
                    p = pivot[j]
                    c = cnt[j]
                    for i in range(nt):
                        if best[j, i] >= p:
                            if c < cap:
                                buf[j, c] = best[j, i]
                            c += 1
                    cnt[j] = c
            for j in range(g):
                if m <= cnt[j] <= cap:
                    out[j0 + j] = _top_tail(buf[j], cnt[j], tail_mass, m)
                else:                            # rare: pivot missed
                    a, b = A[j0 + j, :nk[j0 + j]], B[j0 + j, :nk[j0 + j]]
                    out[j0 + j] = _exact_tvar_one(Ft, Fst, a, b, tail_mass, m,
                                                  _aligned(1, BLK)[0], _workspace(b),
                                                  np.empty(cap), np.empty(S))

    @njit(parallel=True, cache=True)
    def _tvar_atoms_groups(Xt, w, A, B, nk, tail, G, out):
        """:func:`_tvar_atoms_all`, G candidates at a time."""
        J = A.shape[0]
        n = Xt.shape[1]
        for q in prange((J + G - 1) // G):
            j0 = q * G
            j1 = min(J, j0 + G)
            g = j1 - j0
            gw = _group_workspace(A, B, nk, j0, j1)
            best = _aligned(G, TN)
            v = np.empty((g, n))
            p = np.empty(n)
            for lo in range(0, n, TN):
                nt = min(TN, n - lo)
                _eval_group(Xt, lo, nt, gw, best)
                for j in range(g):
                    for i in range(nt):
                        v[j, lo + i] = best[j, i]
            for j in range(g):
                for i in range(n):
                    p[i] = w[i]
                out[j0 + j] = _wtail(v[j], p, n, tail)

    @njit(parallel=True, cache=True)
    def _tvar_atoms_all(Xt, w, A, B, tail, out):
        n = Xt.shape[1]
        for j in prange(A.shape[0]):
            best = _aligned(1, BLK)[0]
            ws = _workspace(B[j])
            v = np.empty(n)
            p = np.empty(n)
            for lo in range(0, n, BLK):
                hi = min(n, lo + BLK)
                _eval_block(Xt, lo, hi, A[j], B[j], best, ws)
                for i in range(hi - lo):
                    v[lo + i] = best[i]
            for i in range(n):
                p[i] = w[i]
            out[j] = _wtail(v, p, n, tail)

    @njit(parallel=True, cache=True)
    def _sorted_atoms_all(Xt, w, A, B, vs, cs):
        n = Xt.shape[1]
        for j in prange(A.shape[0]):
            best = _aligned(1, BLK)[0]
            ws = _workspace(B[j])
            v = np.empty(n)
            for lo in range(0, n, BLK):
                hi = min(n, lo + BLK)
                _eval_block(Xt, lo, hi, A[j], B[j], best, ws)
                for i in range(hi - lo):
                    v[lo + i] = best[i]
            o = np.argsort(-v)
            c = 0.0
            for i in range(n):
                vs[j, i] = v[o[i]]
                c += w[o[i]]
                cs[j, i] = c

    @njit(parallel=True, cache=True)
    def _band_fraction_all(Zt, enorm, At, Bt, gam, m, out):
        """Share of the scenarios in the certified band of every candidate:
        tau is the m-th largest of s - gamma ||e||, the band is
        {s + gamma ||e|| >= tau}."""
        n = Zt.shape[1]
        for j in prange(At.shape[0]):
            best = _aligned(1, BLK)[0]
            ws = _workspace(Bt[j])
            v = np.empty(n)
            lo = np.empty(n)
            gj = gam[j]
            for a0 in range(0, n, BLK):
                hi = min(n, a0 + BLK)
                _eval_block(Zt, a0, hi, At[j], Bt[j], best, ws)
                for i in range(hi - a0):
                    v[a0 + i] = best[i]
                    lo[a0 + i] = best[i] - gj * enorm[a0 + i]
            tau = np.partition(lo, n - m)[n - m]
            c = 0
            for i in range(n):
                if v[i] + gj * enorm[i] >= tau:
                    c += 1
            out[j] = c / n

    @njit(fastmath=False, cache=True)
    def _box_partition(z, M, a, label):
        """Greedy box partition; cells are segments of a permutation.  Splits
        the cell of largest priority (first created wins a tie) at the midpoint
        of its longest side; stops at M cells or when nothing can be split.
        Labels are numbered by first appearance in row order."""
        N, r = z.shape
        perm = np.arange(N)
        start = np.zeros(M, np.int64)
        end = np.zeros(M, np.int64)
        born = np.zeros(M, np.int64)
        prio = np.zeros(M)
        lo = np.empty((M, r))
        hi = np.empty((M, r))
        end[0] = N
        for k in range(r):
            lo[0, k] = np.inf
            hi[0, k] = -np.inf
        for i in range(N):
            for k in range(r):
                v = z[i, k]
                if v < lo[0, k]:
                    lo[0, k] = v
                if v > hi[0, k]:
                    hi[0, k] = v
        s2 = 0.0
        for k in range(r):
            s2 += (hi[0, k] - lo[0, k]) ** 2
        prio[0] = math.sqrt(s2) * N ** a if N > 1 else 0.0
        ncell, nborn = 1, 1
        while ncell < M:
            c = 0
            for q in range(1, ncell):
                if prio[q] > prio[c] or (prio[q] == prio[c] and born[q] < born[c]):
                    c = q
            if prio[c] <= 0.0:
                break
            k = 0
            for q in range(1, r):
                if hi[c, q] - lo[c, q] > hi[c, k] - lo[c, k]:
                    k = q
            mid = 0.5 * (lo[c, k] + hi[c, k])
            i, j = start[c], end[c] - 1
            while i <= j:                      # left part: z <= mid
                if z[perm[i], k] <= mid:
                    i += 1
                else:
                    t = perm[i]
                    perm[i] = perm[j]
                    perm[j] = t
                    j -= 1
            if i == end[c]:                    # midpoint rounded to the top
                prio[c] = 0.0
                continue
            d = ncell
            start[d], end[d] = i, end[c]
            end[c] = i
            born[c], born[d] = nborn, nborn + 1
            nborn += 2
            ncell += 1
            for q in (c, d):
                for kk in range(r):
                    lo[q, kk] = np.inf
                    hi[q, kk] = -np.inf
                for m in range(start[q], end[q]):
                    row = perm[m]
                    for kk in range(r):
                        v = z[row, kk]
                        if v < lo[q, kk]:
                            lo[q, kk] = v
                        if v > hi[q, kk]:
                            hi[q, kk] = v
                n = end[q] - start[q]
                s2 = 0.0
                for kk in range(r):
                    s2 += (hi[q, kk] - lo[q, kk]) ** 2
                prio[q] = math.sqrt(s2) * n ** a if n > 1 else 0.0
        for q in range(ncell):
            for m in range(start[q], end[q]):
                label[perm[m]] = q
        new = np.full(ncell, -1, np.int64)
        nxt = 0
        for i in range(N):
            q = label[i]
            if new[q] < 0:
                new[q] = nxt
                nxt += 1
            label[i] = new[q]
        return ncell

    @njit(fastmath=False, cache=True)
    def _cell_sums(F, z, label, cnt, Fsum, lo, hi):
        N, d = F.shape
        r = z.shape[1]
        for i in range(N):
            q = label[i]
            cnt[q] += 1.0
            for k in range(d):
                Fsum[q, k] += F[i, k]
            for k in range(r):
                v = z[i, k]
                if v < lo[q, k]:
                    lo[q, k] = v
                if v > hi[q, k]:
                    hi[q, k] = v

    @njit(fastmath=False, cache=True)
    def _cell_weights(z, label, lo, hi, zbar, Wsum, qnorm):
        N, r = z.shape
        nV = Wsum.shape[1]
        t = np.empty(r)
        for i in range(N):
            q = label[i]
            s2 = 0.0
            for k in range(r):
                span = hi[q, k] - lo[q, k]
                if not span > 0.0:
                    span = 1.0
                t[k] = (z[i, k] - lo[q, k]) / span
                s2 += (z[i, k] - zbar[q, k]) ** 2
            qnorm[i] = math.sqrt(s2)
            for code in range(nV):
                w = 1.0
                for k in range(r):
                    w *= t[k] if (code >> k) & 1 else 1.0 - t[k]
                Wsum[q, code] += w

    @njit(parallel=True, cache=True)
    def _project_all(A, B, U, mu, At, Bt, gam):
        K, d = B.shape[1], B.shape[2]
        r = U.shape[1]
        for j in prange(A.shape[0]):
            g2 = 0.0
            for t in range(K):
                s = A[j, t]
                for k in range(d):
                    s += B[j, t, k] * mu[k]
                At[j, t] = s
                for q in range(r):
                    Bt[j, t, q] = 0.0
                for k in range(d):
                    c = B[j, t, k]
                    if c != 0.0:
                        for q in range(r):
                            Bt[j, t, q] += c * U[k, q]
                e2 = 0.0
                for k in range(d):
                    p = 0.0
                    for q in range(r):
                        p += U[k, q] * Bt[j, t, q]
                    e2 += (B[j, t, k] - p) ** 2
                if e2 > g2:
                    g2 = e2
            gam[j] = math.sqrt(g2)

    @njit(parallel=True, cache=True)
    def _active_on_boxes(mid, half, At, Bt, A2, B2, nk):
        M, r = mid.shape
        K = At.shape[1]
        for j in prange(At.shape[0]):
            keep = np.zeros(K, np.bool_)
            v = np.empty(K)
            rad = np.empty(K)
            for c in range(M):
                for t in range(K):
                    v[t] = At[j, t]
                for q in range(r):
                    x = mid[c, q]
                    for t in range(K):
                        v[t] += Bt[j, t, q] * x
                s = 0
                for t in range(1, K):
                    if v[t] > v[s]:
                        s = t
                for t in range(K):
                    rad[t] = v[t]
                for q in range(r):
                    h = half[c, q]
                    bs = Bt[j, s, q]
                    for t in range(K):
                        rad[t] += abs(Bt[j, t, q] - bs) * h
                floor = v[s] - 1e-9 * (1.0 + abs(v[s]))
                for t in range(K):
                    if rad[t] >= floor:
                        keep[t] = True
            n = 0
            for t in range(K):
                if keep[t]:
                    A2[j, n] = At[j, t]
                    for q in range(r):
                        B2[j, n, q] = Bt[j, t, q]
                    n += 1
            nk[j] = n

    @njit(parallel=True, cache=True)
    def _active_on_rows(Ft, A, B, A2, B2, nk):
        d, N = Ft.shape
        K = A.shape[1]
        for j in prange(A.shape[0]):
            keep = np.zeros(K, np.bool_)
            best = np.empty(TN)
            arg = np.empty(TN, np.int64)
            X = np.empty((d, TN))
            V = np.empty((TK, TN))
            for lo in range(0, N, TN):
                nt = min(TN, N - lo)
                for k in range(d):
                    for i in range(nt):
                        X[k, i] = Ft[k, lo + i]
                    for i in range(nt, TN):
                        X[k, i] = 0.0
                for i in range(nt):
                    best[i] = -np.inf
                for t0 in range(0, K, TK):
                    kt = min(TK, K - t0)
                    np.dot(B[j, t0:t0 + kt], X, V[:kt])
                    for t in range(kt):
                        at = A[j, t0 + t]
                        for i in range(nt):
                            v = at + V[t, i]
                            if v > best[i]:
                                best[i] = v
                                arg[i] = t0 + t
                for i in range(nt):
                    keep[arg[i]] = True
            n = 0
            for t in range(K):
                if keep[t]:
                    A2[j, n] = A[j, t]
                    for k in range(d):
                        B2[j, n, k] = B[j, t, k]
                    n += 1
            nk[j] = n

    @njit(parallel=True, cache=True)
    def _residual_norm(Fc, z, U, out):
        N, d = Fc.shape
        r = U.shape[1]
        for i in prange(N):
            s = 0.0
            for k in range(d):
                p = 0.0
                for q in range(r):
                    p += z[i, q] * U[k, q]
                s += (Fc[i, k] - p) ** 2
            out[i] = math.sqrt(s)


def _need():
    if not HAVE_NUMBA:
        raise RuntimeError("Numba is not installed; use the NumPy reference "
                           "functions, or `pip install numba`")


def exact_tvar_all(Ft, A, B, alpha: float, sample: int = 8192, seed: int = 0, nk=None):
    """Exact empirical TVaR(alpha) of every candidate.  ``Ft`` is F.T,
    C-contiguous, shape (d, N).  Agrees with ``rho(c.evaluate(F), weights(N,
    tvar(alpha)))``.  The count of atoms and the boundary weight come from
    :func:`certproj.spectral.tail_split`.  ``nk`` (J,) restricts candidate j
    to its first ``nk[j]`` pieces."""
    _need()
    from .spectral import tail_split
    N = Ft.shape[1]
    nk = _counts(nk, A)
    m, tail_mass = tail_split(N, alpha)
    S = min(sample, N)
    idx = np.random.default_rng(seed).choice(N, S, replace=False)
    Fst = np.ascontiguousarray(Ft[:, idx])
    cap = int(min(N, max(m, 4.0 * tail_mass + 0.03 * N + 64)))
    out = np.empty(A.shape[0])
    if A.shape[0]:
        with _one_blas_thread():
            G = _group_size(A)
            if G > 1:
                _exact_tvar_groups(Ft, Fst, A, B, nk, tail_mass, m, cap, G, out)
            else:
                _exact_tvar_all(Ft, Fst, A, B, nk, tail_mass, m, cap, out)
    return out


def _group_size(A) -> int:
    """Candidates per matrix product: as many as GROUP_PIECES allows, but at
    least GROUPS_PER_THREAD groups per thread so that the threads stay busy."""
    J, K = A.shape
    if K > GROUP_MAX_K:
        return 1
    thr = nb.get_num_threads()
    return max(1, min(GROUP_PIECES // K, J if thr == 1 else J // (GROUPS_PER_THREAD * thr)))


def _counts(nk, A):
    if nk is None:
        return np.full(A.shape[0], A.shape[1], dtype=np.int64)
    nk = np.ascontiguousarray(nk, dtype=np.int64)
    if nk.shape != (A.shape[0],) or (len(nk) and (nk.min() < 1 or nk.max() > A.shape[1])):
        raise ValueError("nk must hold one piece count in 1..K per candidate")
    return nk


def project_all(A, B, U, mu):
    """Projected intercepts (J, K) and slopes (J, K, r) and the discarded
    radius of every candidate.  O(K d r) each; no scenario is touched."""
    _need()
    J, K, _ = B.shape
    At, Bt, gam = np.empty((J, K)), np.empty((J, K, U.shape[1])), np.empty(J)
    _project_all(A, B, np.ascontiguousarray(U), np.ascontiguousarray(mu), At, Bt, gam)
    return At, Bt, gam


def residual_norm(Fc, z, U):
    """||Fc_i - U z_i|| for every scenario, without forming the residuals."""
    _need()
    out = np.empty(len(Fc))
    _residual_norm(np.ascontiguousarray(Fc, dtype=float), np.ascontiguousarray(z, dtype=float),
                   np.ascontiguousarray(U, dtype=float), out)
    return out


def active_on_rows(Ft, A, B):
    """Pieces that attain the maximum at some scenario, found by a full pass.
    Returns (nk, A, B) with those pieces first.  For experiments: it costs as
    much as the exact evaluation it would shorten."""
    _need()
    A2, B2 = np.zeros_like(A), np.zeros_like(B)
    nk = np.empty(A.shape[0], dtype=np.int64)
    with _one_blas_thread():
        _active_on_rows(Ft, A, B, A2, B2, nk)
    return nk, A2, B2


def active_on_boxes(lo, hi, At, Bt):
    """Pieces that can attain the maximum somewhere in a union of boxes.

    In each box the piece s largest at the centre is a lower bound of the
    maximum; piece t is dropped there if t - s, an affine function, is
    negative on the whole box, that is if its value at the centre plus
    sum_q |slope difference|_q * half-side_q is.  A piece dropped in every
    box attains the maximum at no point of any of them, so the maximum over
    the pieces kept is the maximum over all.  Pieces within a margin of 1e-9
    of the test are kept.  Returns (A, B, nk): kept pieces first, nk of them.
    O(M K r) per candidate."""
    _need()
    A2, B2 = np.zeros_like(At), np.zeros_like(Bt)
    nk = np.empty(At.shape[0], dtype=np.int64)
    if At.shape[0]:
        _active_on_boxes(np.ascontiguousarray(0.5 * (lo + hi)), np.ascontiguousarray(0.5 * (hi - lo)),
                         At, Bt, A2, B2, nk)
    return A2, B2, nk


def band_tvar_all(F, Zt, enorm, A, B, At, Bt, gam, alpha: float,
                  sample: int = 8192, seed: int = 0, Ft=None, nk=None):
    """Exact empirical TVaR(alpha) of every candidate through its certified
    band: the surrogate at every scenario, the loss only on the band.  ``F``
    is (N, d) C-contiguous, ``Zt`` (r, N) C-contiguous, ``enorm`` (N,),
    ``A, B`` the stacked candidates and ``At, Bt, gam`` their projected
    intercepts, slopes and discarded radii.  Returns (values, numbers
    of scenarios at which the loss was evaluated).
    The values equal those of :func:`exact_tvar_all` up to the order of
    summation; the band holds every scenario of the tail by the band
    proposition, whatever the threshold guess.  The loss is evaluated
    by the routine of the exact baseline on ``Ft`` (F.T, C-contiguous; made
    here if not given): at the scenarios of the band, or at all of them if the
    band is wide (WIDE), in which case the number returned is N.  ``nk`` (J,): only the first
    ``nk[j]`` pieces of ``At, Bt`` are used, for a surrogate whose inactive
    pieces were removed (:func:`active_on_boxes`)."""
    _need()
    Ft = np.ascontiguousarray(F.T) if Ft is None else Ft
    from .spectral import tail_split
    N = Zt.shape[1]
    m, tail_mass = tail_split(N, alpha)
    S = min(sample, N)
    idx = np.random.default_rng(seed).choice(N, S, replace=False)
    Zst = np.ascontiguousarray(Zt[:, idx])
    enorm = np.ascontiguousarray(enorm, dtype=float)
    cap = int(min(N, max(m, 8.0 * tail_mass + 0.05 * N + 64)))
    out = np.empty(A.shape[0])
    nband = np.empty(A.shape[0])
    if A.shape[0]:
        with _one_blas_thread():
            _band_tvar_all(Ft, Zt, Zst, enorm,
                           np.ascontiguousarray(enorm[idx]), A, B, At, Bt, _counts(nk, At),
                           np.ascontiguousarray(gam, dtype=float), tail_mass, m,
                           cap, out, nband)
    return out, nband.astype(np.int64)


def exact_spectral_all(Ft, A, B, w):
    """Exact spectral risk of every candidate for order-statistic weights ``w``
    (ascending, as returned by ``weights``)."""
    _need()
    out = np.empty(A.shape[0])
    with _one_blas_thread():
        _exact_spectral_all(Ft, A, B, np.ascontiguousarray(w, dtype=float), out)
    return out


def tvar_atoms_all(Xt, w, A, B, alpha: float):
    """TVaR(alpha) of max_t(a_t + b_t . x) on atoms Xt (dim, n) with masses w
    (nonnegative, summing to one; atoms of zero mass are allowed)."""
    _need()
    out = np.empty(A.shape[0])
    from .spectral import tail_fraction
    if A.shape[0]:
        with _one_blas_thread():
            # on a few thousand atoms grouping pays only when the product is long
            G, w = _group_size(A) if Xt.shape[0] >= 50 else 1, np.ascontiguousarray(w, dtype=float)
            if G > 1:
                _tvar_atoms_groups(Xt, w, A, B, _counts(None, A), tail_fraction(alpha), G, out)
            else:
                _tvar_atoms_all(Xt, w, A, B, tail_fraction(alpha), out)
    return out


def sorted_atoms_all(Xt, w, A, B):
    """Values on the atoms in decreasing order, and cumulative masses."""
    _need()
    J, n = A.shape[0], Xt.shape[1]
    vs = np.empty((J, n))
    cs = np.empty((J, n))
    with _one_blas_thread():
        _sorted_atoms_all(Xt, np.ascontiguousarray(w, dtype=float), A, B, vs, cs)
    return vs, cs


def band_fraction_all(Zt, enorm, At, Bt, gam, m: int):
    """Band fraction of every candidate: the mean of
    `certificate.certified_band(surrogate, gam_j * enorm, m)`, without forming
    the masks.  `Zt` is the retained coordinates (r, N), C-contiguous; `At`,
    `Bt` the projected intercepts and slopes; `gam` the slope radii.  Holds
    three arrays of length N per thread."""
    _need()
    out = np.empty(At.shape[0])
    with _one_blas_thread():
        _band_fraction_all(Zt, np.ascontiguousarray(enorm, dtype=float), At, Bt,
                           np.ascontiguousarray(gam, dtype=float), int(m), out)
    return out


def box_partition(z, M: int, a: float = 0.5):
    """Compiled greedy box partition of the rows of ``z``; returns labels
    numbered by first appearance.  Same cells as ``cells.box_partition`` with
    ``compiled=False``."""
    _need()
    z = np.ascontiguousarray(z, dtype=float)
    label = np.empty(len(z), dtype=np.int64)
    _box_partition(z, int(M), float(a), label)
    return label


def cell_sums(F, z, label, M: int):
    """(count, sum of F, box lower corner, box upper corner) of every cell."""
    _need()
    cnt = np.zeros(M)
    Fsum = np.zeros((M, F.shape[1]))
    lo = np.full((M, z.shape[1]), np.inf)
    hi = np.full((M, z.shape[1]), -np.inf)
    _cell_sums(np.ascontiguousarray(F, dtype=float),
               np.ascontiguousarray(z, dtype=float), label, cnt, Fsum, lo, hi)
    return cnt, Fsum, lo, hi


def cell_weights(z, label, lo, hi, zbar):
    """(sum over the scenarios of each cell of the multilinear weight of each
    box corner, shape (M, 2^r); distance of every scenario to its centroid)."""
    _need()
    Wsum = np.zeros((len(lo), 2 ** z.shape[1]))
    qnorm = np.empty(len(z))
    _cell_weights(np.ascontiguousarray(z, dtype=float), label, lo, hi,
                  np.ascontiguousarray(zbar, dtype=float), Wsum, qnorm)
    return Wsum, qnorm
