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
    box_partition       the greedy box partition of :mod:`certproj.cells`,
                        in place on a permutation; same cells as the NumPy
                        reference.
    cell_sums, cell_weights   the two passes over the scenarios that build the
                        cell statistics (means, boxes, vertex weights).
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
           "exact_spectral_all", "tvar_atoms_all", "sorted_atoms_all",
           "box_partition", "cell_sums", "cell_weights", "band_fraction_all", "band_tvar_all"]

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
    def _exact_tvar_one(Ft, Fst, a, b, tail_mass, m, best, acc, buf, sval):
        N = Ft.shape[1]
        S = Fst.shape[1]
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
            return _top_tail(full, N, tail_mass, m)
        return _top_tail(buf, cnt, tail_mass, m)

    @njit(parallel=True, cache=True)
    def _exact_tvar_all(Ft, Fst, A, B, tail_mass, m, cap, out):
        for j in prange(A.shape[0]):
            best = np.empty(BLK)
            acc = np.empty(BLK)
            buf = np.empty(cap)
            sval = np.empty(Fst.shape[1])
            out[j] = _exact_tvar_one(Ft, Fst, A[j], B[j], tail_mass, m,
                                     best, acc, buf, sval)

    @njit(cache=True)
    def _band_tvar_one(F, Ft, Zt, Zst, enorm, est, a, b, at, bt, gam, tail_mass, m,
                       best, acc, sv, buf, sval, res):
        """Exact TVaR of one candidate from its certified band.  Pass over
        the retained coordinates for the surrogate; tau, the m-th largest
        value of the lower envelope (found among the values above a guess
        taken from a sample, or by a full partition if the guess fails); the
        loss itself only at scenarios whose upper envelope reaches tau.
        res[0] is the value, res[1] the number of scenarios evaluated."""
        N = Zt.shape[1]
        S = Zst.shape[1]
        K = a.shape[0]
        d = F.shape[1]
        for lo in range(0, N, BLK):
            hi = min(N, lo + BLK)
            _eval_block(Zt, lo, hi, at, bt, best, acc)
            for i in range(hi - lo):
                sv[lo + i] = best[i]
        for lo in range(0, S, BLK):
            hi = min(S, lo + BLK)
            _eval_block(Zst, lo, hi, at, bt, best, acc)
            for i in range(hi - lo):
                sval[lo + i] = best[i]
        for i in range(S):
            sval[i] -= gam * est[i]              # lower envelope on the sample
        q = max(0.0, 1.0 - 2.0 * tail_mass / N - 0.01)
        guess = np.partition(sval, int(q * S))[int(q * S)]
        cap = buf.shape[0]
        cnt = 0
        for i in range(N):
            low_i = sv[i] - gam * enorm[i]
            if low_i >= guess:
                if cnt < cap:
                    buf[cnt] = low_i
                cnt += 1
        if cnt < m or cnt > cap:                 # rare: guess missed
            low = np.empty(N)
            for i in range(N):
                low[i] = sv[i] - gam * enorm[i]
            tau = np.partition(low, N - m)[N - m]
        else:                                    # the m largest are all in buf
            tau = np.partition(buf[:cnt], cnt - m)[cnt - m]
        nb = 0
        for i in range(N):
            if sv[i] + gam * enorm[i] >= tau:
                nb += 1
        if 2 * nb > N:
            # Wide band: skipping scenarios saves less than reading them out
            # of order costs.  One plain pass; tau is below the m-th largest
            # loss, so only values reaching it are kept.
            full = np.empty(N)
            cnt = 0
            for lo in range(0, N, BLK):
                hi = min(N, lo + BLK)
                _eval_block(Ft, lo, hi, a, b, best, acc)
                for i in range(hi - lo):
                    if best[i] >= tau:
                        full[cnt] = best[i]
                        cnt += 1
            if cnt < m:                          # tau above the tail by rounding
                for lo in range(0, N, BLK):
                    hi = min(N, lo + BLK)
                    _eval_block(Ft, lo, hi, a, b, best, acc)
                    for i in range(hi - lo):
                        full[lo + i] = best[i]
                cnt = N
            res[0] = _top_tail(full, cnt, tail_mass, m)
        else:
            # Narrow band: gather its scenarios block by block and evaluate
            # them with the routine of the exact baseline.
            vals = buf if nb <= cap else np.empty(nb)
            X = np.empty((d, BLK))
            fill = 0
            done = 0
            for i in range(N):
                if sv[i] + gam * enorm[i] >= tau:
                    for k in range(d):
                        X[k, fill] = F[i, k]
                    fill += 1
                    if fill == BLK:
                        _eval_block(X, 0, BLK, a, b, best, acc)
                        for l in range(BLK):
                            vals[done + l] = best[l]
                        done += BLK
                        fill = 0
            if fill > 0:
                _eval_block(X, 0, fill, a, b, best, acc)
                for l in range(fill):
                    vals[done + l] = best[l]
            res[0] = _top_tail(vals, nb, tail_mass, m)
        res[1] = nb

    @njit(parallel=True, cache=True)
    def _band_tvar_all(F, Ft, Zt, Zst, enorm, est, A, B, At, Bt, gam, tail_mass, m,
                       cap, out, nband):
        N = Zt.shape[1]
        for j in prange(A.shape[0]):
            best = np.empty(BLK)
            acc = np.empty(BLK)
            sv = np.empty(N)
            buf = np.empty(cap)
            sval = np.empty(Zst.shape[1])
            res = np.empty(2)
            _band_tvar_one(F, Ft, Zt, Zst, enorm, est, A[j], B[j], At[j], Bt[j], gam[j],
                           tail_mass, m, best, acc, sv, buf, sval, res)
            out[j] = res[0]
            nband[j] = res[1]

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

    @njit(parallel=True, cache=True)
    def _band_fraction_all(Zt, enorm, At, Bt, gam, m, out):
        """Share of the scenarios in the certified band of every candidate:
        tau is the m-th largest of s - gamma ||e||, the band is
        {s + gamma ||e|| >= tau}."""
        n = Zt.shape[1]
        for j in prange(At.shape[0]):
            best = np.empty(BLK)
            acc = np.empty(BLK)
            v = np.empty(n)
            lo = np.empty(n)
            gj = gam[j]
            for a0 in range(0, n, BLK):
                hi = min(n, a0 + BLK)
                _eval_block(Zt, a0, hi, At[j], Bt[j], best, acc)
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


def _need():
    if not HAVE_NUMBA:
        raise RuntimeError("Numba is not installed; use the NumPy reference "
                           "functions, or `pip install numba`")


def exact_tvar_all(Ft, A, B, alpha: float, sample: int = 8192, seed: int = 0):
    """Exact empirical TVaR(alpha) of every candidate.  ``Ft`` is F.T,
    C-contiguous, shape (d, N).  Agrees with ``rho(c.evaluate(F), weights(N,
    tvar(alpha)))``.  The count of atoms and the boundary weight come from
    :func:`certproj.spectral.tail_split`."""
    _need()
    from .spectral import tail_split
    N = Ft.shape[1]
    m, tail_mass = tail_split(N, alpha)
    S = min(sample, N)
    idx = np.random.default_rng(seed).choice(N, S, replace=False)
    Fst = np.ascontiguousarray(Ft[:, idx])
    cap = int(min(N, max(m, 4.0 * tail_mass + 0.03 * N + 64)))
    out = np.empty(A.shape[0])
    if A.shape[0]:
        _exact_tvar_all(Ft, Fst, A, B, tail_mass, m, cap, out)
    return out


def band_tvar_all(F, Zt, enorm, A, B, At, Bt, gam, alpha: float,
                  sample: int = 8192, seed: int = 0, Ft=None):
    """Exact empirical TVaR(alpha) of every candidate through its certified
    band: the surrogate at every scenario, the loss only on the band.  ``F``
    is (N, d) C-contiguous, ``Zt`` (r, N) C-contiguous, ``enorm`` (N,),
    ``A, B`` the stacked candidates and ``At, Bt, gam`` their projected
    intercepts, slopes and discarded radii.  Returns (values, band sizes).
    The values equal those of :func:`exact_tvar_all` up to the order of
    summation; the band holds every scenario of the tail by the band
    proposition, whatever the threshold guess.  Band scenarios are gathered
    into blocks and evaluated by the routine of the exact baseline; a band of
    more than half the catalogue is evaluated by one plain pass over ``Ft``
    (F.T, C-contiguous; made here if not given)."""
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
        _band_tvar_all(np.ascontiguousarray(F), Ft, Zt, Zst, enorm,
                       np.ascontiguousarray(enorm[idx]), A, B, At, Bt,
                       np.ascontiguousarray(gam, dtype=float), tail_mass, m,
                       cap, out, nband)
    return out, nband.astype(np.int64)


def exact_spectral_all(Ft, A, B, w):
    """Exact spectral risk of every candidate for order-statistic weights ``w``
    (ascending, as returned by ``weights``)."""
    _need()
    out = np.empty(A.shape[0])
    _exact_spectral_all(Ft, A, B, np.ascontiguousarray(w, dtype=float), out)
    return out


def tvar_atoms_all(Xt, w, A, B, alpha: float):
    """TVaR(alpha) of max_t(a_t + b_t . x) on atoms Xt (dim, n) with masses w
    (nonnegative, summing to one; atoms of zero mass are allowed)."""
    _need()
    out = np.empty(A.shape[0])
    from .spectral import tail_fraction
    if A.shape[0]:
        _tvar_atoms_all(Xt, np.ascontiguousarray(w, dtype=float), A, B,
                        tail_fraction(alpha), out)
    return out


def sorted_atoms_all(Xt, w, A, B):
    """Values on the atoms in decreasing order, and cumulative masses."""
    _need()
    J, n = A.shape[0], Xt.shape[1]
    vs = np.empty((J, n))
    cs = np.empty((J, n))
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
