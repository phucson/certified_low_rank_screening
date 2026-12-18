"""Column generation for a TVaR portfolio problem over a finite library.

    minimise  TVaR_alpha( sum_j x_j C_j ),   0 <= x_j <= u,  sum_j x_j = 1,
    C_j = (P_j(F) - premium_j) / margin_j,   margin_j = premium_j - E P_j(F),

over J library columns and N equally likely scenarios: the least tail risk at
which one unit of expected margin can be earned when no column may supply more
than the share u of it.  The restricted master holds a few columns.  Its dual
gives weights q on the scenarios (0 <= q_i <= 1 / ((1 - alpha) N), sum one)
and the price eta of the budget row; a column not held has reduced cost
q'C_j - eta, whatever u.  Pricing looks for the column of
least q'C_j among those not held; none below eta ends the loop with an optimum
over the whole library.  q is zero on most scenarios, and both pricing methods
read only its support.

  exact   q'C_j for every column at every iteration
  cells   the support of q is partitioned in the retained coordinates; for
          every cell c with mass w_c and q-weighted mean m_c,
              sum_c w_c C_j(m_c)  <=  q'C_j     (Jensen; C_j is max-affine in F),
          then best-first exact pricing of the columns the bound leaves open
  full    the same with the cells formed in all d coordinates

All use the same master, starting columns (the first 1/u), pricing rule (most negative, ties to
the smallest index), tolerance and evaluation kernel, so they add the same
columns.  Checks, outside the timing: the bound never exceeds the exact price;
the same columns and objective; a duality gap over the whole library from a
repaired feasible q; at small size, the LP with all columns.
"""
import argparse, sys, time
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from numba import njit, prange
sys.path.insert(0, "..")
from certproj import fast, assert_version, dump
from certproj.certificate import Projection
from certproj.data import treasury_catalogue, catastrophe_catalogue
from certproj.populations import bond_books, treaties
from certproj.spectral import tail_split
from _timing import timed, summary, ratio, peak_rss_gb

BLK = fast.BLK


@njit(parallel=True, cache=True)
def _mean_all(Xt, w, A, B, out):
    n = Xt.shape[1]
    for j in prange(A.shape[0]):
        best = fast._aligned(1, BLK)[0]
        ws = fast._workspace(B[j])
        s = 0.0
        for lo in range(0, n, BLK):
            hi = min(n, lo + BLK)
            fast._eval_block(Xt, lo, hi, A[j], B[j], best, ws)
            for i in range(hi - lo):
                s += w[lo + i] * best[i]
        out[j] = s


@njit(parallel=True, cache=True)
def _moments(Xt, A, B, out):
    n = Xt.shape[1]
    for j in prange(A.shape[0]):
        best = fast._aligned(1, BLK)[0]
        ws = fast._workspace(B[j])
        s = 0.0; s2 = 0.0
        for lo in range(0, n, BLK):
            hi = min(n, lo + BLK)
            fast._eval_block(Xt, lo, hi, A[j], B[j], best, ws)
            for i in range(hi - lo):
                s += best[i]; s2 += best[i] * best[i]
        out[j, 0] = s / n; out[j, 1] = np.sqrt(max(s2 / n - (s / n) ** 2, 0.0))


def moments(Xt, A, B):
    """Mean and standard deviation of every candidate's loss: what a quote needs."""
    out = np.empty((len(A), 2))
    with fast._one_blas_thread():
        _moments(Xt, A, B, out)
    return out


def quotes(name, F, cands, a, rows):
    """Time of forming the quotes (data of the problem, outside the loop times)
    with the compiled kernel, on the sample the quotes are taken from."""
    F = np.ascontiguousarray(F); N = len(F); A, B = fast.stack([c for c in cands if c.b.any()])
    sub = F[np.random.default_rng(a.seed).choice(N, min(N, 40_000), replace=False)]; Xt = np.ascontiguousarray(sub.T)
    for th in a.threads:
        fast.set_threads(th); moments(Xt, A[:50], B[:50])
        ts, mo = timed(lambda: moments(Xt, A, B), a.repeat); s = summary(ts)
        for j in range(0, len(A), max(1, len(A) // 25)):
            v = (sub @ B[j].T + A[j]).max(axis=1); assert abs(mo[j, 0] - v.mean()) <= 1e-9 * (1 + abs(v.mean())) and abs(mo[j, 1] - v.std()) <= 1e-7 * (1 + v.std())
        rows.append(dict(dataset=name, N=N, sample=len(sub), J=len(A), threads=th, time=s))
        print(f"{name}: quotes for {len(A):,} candidates from {len(sub):,} scenarios, {th} thread(s): {s['median']:.3f} s", flush=True)


def mean_all(Xt, w, A, B):
    """sum_i w_i max_t(a_t + b_t . x_i) for every candidate."""
    out = np.empty(len(A))
    with fast._one_blas_thread():
        _mean_all(Xt, w, A, B, out)
    return out


class Master:
    """Restricted master by cutting planes on the TVaR of the portfolio
    (Kuenzi-Bay and Mayer 2006): minimise theta over the simplex subject to
    theta >= g_s'(C x), g_s the weights of the worst scenarios at an earlier x.
    Every g_s is dual feasible, hence so is q = sum_s lambda_s g_s with the
    multipliers lambda of the small linear program.  Solved until the TVaR of
    the portfolio is within DELTA (relative) of theta; cuts are kept."""
    DELTA = 1e-8

    def __init__(self, N, alpha, u=1.0, cap_cols=64):
        self.N = N; self.u = u; self.m, self.tail = tail_split(N, alpha)
        self.C = np.empty((cap_cols, N)); self.n = 0; self.cuts = []; self.G = []; self.solves = 0

    def add(self, col):
        if self.n == len(self.C):
            self.C = np.concatenate([self.C, np.empty_like(self.C)])
        self.C[self.n] = col; self.n += 1
        self.G = [np.append(g, w @ col[i]) for g, (i, w) in zip(self.G, self.cuts)]

    def _cut(self, x):
        L = x @ self.C[:self.n]; i = np.argpartition(L, self.N - self.m)[self.N - self.m:]
        w = np.full(self.m, 1.0 / self.tail); k = int(np.argmin(L[i])); w[k] = (self.tail - (self.m - 1)) / self.tail
        i = i[w > 0]; w = w[w > 0]
        self.cuts.append((i, w)); self.G.append(self.C[:self.n, i] @ w)
        return float(w @ L[i])

    def solve(self):
        n = self.n
        if not self.cuts: self._cut(np.full(n, 1.0 / n))
        while True:
            G = np.array(self.G); self.solves += 1
            res = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.c_[G, -np.ones(len(G))], b_ub=np.zeros(len(G)), A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0],
                          bounds=[(0, self.u)] * n + [(None, None)], method="highs-ds",
                          options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
            assert res.status == 0, res.message
            x = np.clip(res.x[:n], 0, None); x /= x.sum(); theta = float(res.x[n])
            up = self._cut(x)
            if up - theta <= self.DELTA * (1 + abs(up)):
                break
        lam = np.clip(-res.ineqlin.marginals, 0, None); lam /= lam.sum(); q = np.zeros(self.N)
        for l, (i, w) in zip(lam, self.cuts):
            if l > 0: q[i] += l * w
        return q, float(res.eqlin.marginals[0]), x


def unit_margin(F, A, B, rng):
    """Columns C_j: quoted premium = mean + loading * sd, loading uniform on
    [0.1, 0.3]; the margin is the loading times the sd."""
    A2, B2 = A.copy(), B.copy()
    for j in range(len(A)):
        v = (F @ B[j].T + A[j]).max(axis=1); g = rng.uniform(0.1, 0.3) * v.std()
        A2[j] = (A[j] - v.mean() - g) / g; B2[j] = B[j] / g
    return np.ascontiguousarray(A2), np.ascontiguousarray(B2)


def column(Ft, a, b):
    return (Ft.T @ b.T + a).max(axis=1)


def lower_bounds(Xt, w, zz, A, B, cells):
    lab = fast.box_partition(zz, cells); M = int(lab.max()) + 1
    wc = np.bincount(lab, weights=w, minlength=M)
    Xc = np.empty((Xt.shape[0], M))
    for k in range(len(Xt)):
        Xc[k] = np.bincount(lab, weights=w * Xt[k], minlength=M) / wc
    return mean_all(Xc, wc, A, B)


def loop(F, A, B, alpha, method, r=None, cells=512, u=1.0, eps=1e-7, trace=None):
    N, d = F.shape; J = len(A); t = dict(setup=0.0, master=0.0, pricing=0.0, column=0.0)
    c0 = time.perf_counter()
    Ft = np.ascontiguousarray(F.T)
    z = Projection(F, r).z if method == "cells" else None
    M = Master(N, alpha, u); held = list(range(round(1 / u)))
    for j in held: M.add(column(Ft, A[j], B[j]))
    t["setup"] = time.perf_counter() - c0
    evaluated, support = [], []
    while True:
        c0 = time.perf_counter(); q, eta, x = M.solve(); c1 = time.perf_counter(); t["master"] += c1 - c0
        S = np.flatnonzero(q > 0); w = q[S]; Xt = np.ascontiguousarray(Ft[:, S]); stop = eta - eps * (1 + abs(eta))
        if method == "exact":
            v = mean_all(Xt, w, A, B); v[held] = np.inf; j = int(np.argmin(v)); best = v[j]; n = J
        else:
            low = lower_bounds(Xt, w, z[S] if method == "cells" else Xt.T, A, B, cells)
            if trace is not None:
                trace.append((mean_all(Xt, w, A, B), low.copy()))
            low[held] = np.inf
            order = np.argsort(low, kind="stable"); best, j, n, batch = np.inf, J, 0, 64
            while n < J and low[order[n]] - 1e-9 * (1 + abs(low[order[n]])) <= min(best, stop):
                ix = order[n:n + batch]; v = mean_all(Xt, w, A[ix], B[ix]); m = float(v.min()); k = int(ix[v == m].min())
                if m < best or (m == best and k < j):
                    best, j = m, k
                n += len(ix); batch = min(2 * batch, 4096)
        c2 = time.perf_counter(); t["pricing"] += c2 - c1
        evaluated.append(n); support.append(len(S))
        if best >= stop:
            break
        held.append(j); M.add(column(Ft, A[j], B[j])); t["column"] += time.perf_counter() - c2
    return dict(held=held, x=x, eta=eta, q=q, C=M.C[:M.n], solves=M.solves, t=t, evaluated=evaluated, support=support)


def gap(F, A, B, alpha, o, u=1.0):
    """Risk of the portfolio minus the least value of q'Cx over the whole
    library under the limits, a lower bound on the optimum because q is dual
    feasible: the mean of the 1/u smallest prices."""
    N = len(F); m, tail = tail_split(N, alpha); q = o["q"]
    assert q.min() >= 0 and q.max() <= (1 + 1e-9) / tail and abs(q.sum() - 1) < 1e-9
    L = np.sort(o["x"] @ o["C"])[::-1]; up = (L[:m - 1].sum() + (tail - (m - 1)) * L[m - 1]) / tail
    return float(up), float(up - np.sort(mean_all(np.ascontiguousarray(F.T), q, A, B))[:round(1 / u)].mean())


def full_lp(F, A, B, alpha, u=1.0):
    """Independent check: the extensive linear program with every column."""
    N, J = len(F), len(A); tail = tail_split(N, alpha)[1]; Ft = np.ascontiguousarray(F.T)
    C = np.array([column(Ft, a, b) for a, b in zip(A, B)]).T
    res = linprog(np.r_[np.zeros(J), 1.0, np.full(N, 1 / tail)], A_ub=sparse.hstack([sparse.csr_matrix(C), -np.ones((N, 1)), -sparse.eye(N)]).tocsr(), b_ub=np.zeros(N),
                  A_eq=np.r_[np.ones(J), np.zeros(N + 1)][None], b_eq=[1.0], bounds=[(0, u)] * J + [(None, None)] + [(0, None)] * N, method="highs")
    assert res.status == 0; return float(res.fun)


def run(name, F, cands, a, alpha, rows):
    F = np.ascontiguousarray(F); N, d = F.shape
    A, B = fast.stack([c for c in cands if c.b.any()])
    sub = F[np.random.default_rng(a.seed).choice(N, min(N, 40_000), replace=False)]
    A, B = unit_margin(sub, A, B, np.random.default_rng(a.seed + 1000))      # quotes: data, outside the timing
    for th in a.threads:
        fast.set_threads(th); loop(F[:2000], A[:50], B[:50], alpha, "cells", 1, 16); loop(F[:2000], A[:50], B[:50], alpha, "exact")
        te, e = timed(lambda: loop(F, A, B, alpha, "exact", u=a.limit), a.repeat); E = summary(te)
        up, gp = gap(F, A, B, alpha, e, a.limit); it = len(e["evaluated"])
        assert gp <= 1e-5 * (1 + abs(up)), gp
        ref = full_lp(F, A, B, alpha, a.limit) if N * len(A) <= a.full_lp else None
        if ref is not None: assert abs(ref - up) <= 1e-5 * (1 + abs(up)), (ref, up)
        print(f"\n=== {name}: N={N:,} d={d} J={len(A):,} alpha={alpha} {th} thread(s): {it} iterations, {e['solves']} small LPs, {int((e['x'] > 1e-9).sum())} columns used, "
              f"risk {up:.6g}, gap {gp:.1e}{'' if ref is None else f', LP with all columns {ref:.6g}'}, support {int(np.median(e['support'])):,}\n"
              f"    exact      {E['median']:8.3f} s (master {e['t']['master']:.3f} pricing {e['t']['pricing']:.3f})", flush=True)
        for meth, r in [("cells", r) for r in a.ranks if r < d] + [("full", None)]:
            for M in a.cells:
                tc, c = timed(lambda: loop(F, A, B, alpha, meth, r, M, a.limit), a.repeat); C = summary(tc)
                uc, gc = gap(F, A, B, alpha, c, a.limit)
                assert gc <= 1e-5 * (1 + abs(uc)) and abs(uc - up) <= 1e-5 * (1 + abs(up)), (uc, up)
                tr = []; loop(F, A, B, alpha, meth, r, M, a.limit, trace=tr)
                assert all(np.all(lo <= v + 1e-9 * (1 + np.abs(v))) for v, lo in tr), "bound above exact price"
                n = sum(c["evaluated"]); tot = len(A) * len(c["evaluated"])
                rows.append(dict(dataset=name, N=N, d=d, J=len(A), alpha=alpha, threads=th, method=meth, rank=r, cells=M, iterations=len(c["evaluated"]),
                                 same_columns=c["held"] == e["held"], risk=uc, gap=gc, exact=E, exact_parts=e["t"], time=C, parts=c["t"], support=c["support"],
                                 priced=c["evaluated"], priced_share=n / tot, speedup=ratio(E["median"], C["median"]),
                                 pricing_speedup=ratio(e["t"]["pricing"], c["t"]["pricing"]), full_lp=ref))
                print(f"    {meth} r={r} M={M}: {C['median']:8.3f} s  x {E['median'] / C['median']:5.2f}  (pricing {c['t']['pricing']:.3f}, x {e['t']['pricing'] / c['t']['pricing']:.1f})  "
                      f"priced exactly {n:,} of {tot:,} ({n / tot:.4f})  same columns {c['held'] == e['held']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--casdatasets", required=True)
    ap.add_argument("-N", type=int, default=100_000); ap.add_argument("-J", type=int, default=10_000)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.99, 0.95, 0.90])
    ap.add_argument("--limit", type=float, default=0.05, help="largest share of one column; 1/limit an integer")
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--cells", type=int, nargs="+", default=[128])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--repeat", type=int, default=3); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--full-lp", type=int, default=0, help="solve the LP with all columns when N * J is at most this")
    ap.add_argument("--synthetic", type=float, nargs=3, metavar=("d", "decay", "K"), help="only a synthetic catalogue with eigenvalues k^-decay (exp20)")
    ap.add_argument("--quotes", action="store_true", help="only time the formation of the quotes")
    ap.add_argument("--out", default="../results/column_generation.json")
    a = ap.parse_args(); assert_version(); rows = []
    if a.synthetic:
        from exp20_spectral_decay import catalogue, population
        d, dec, K = int(a.synthetic[0]), a.synthetic[1], int(a.synthetic[2]); F = catalogue(a.N, d, dec, a.seed)[0]
        for al in a.alphas:
            run(f"synthetic k^-{dec:g}, d={d}, K={K}", F, population(a.J, d, d // 2, K, seed=a.seed + 10), a, al, rows)
        dump(a.out, rows, dict(vars(a), premium="mean + U(0.1, 0.3) * standard deviation, from 40,000 scenarios; columns per unit of margin", tolerance="reduced cost 1e-7 relative",
                               timing="one call of the whole loop: preprocessing, every master solve, pricing, columns", peak_rss_gb=peak_rss_gb())); sys.exit(0)
    Ftr = treasury_catalogue(a.casdatasets, a.N, a.seed); Fc = catastrophe_catalogue(a.casdatasets, a.N, a.seed)[0]
    if a.quotes:
        quotes("Treasury, m=4", Ftr, bond_books(a.J, 4, K=5, seed=103 + a.seed), a, rows)
        quotes("Treasury, m=8", Ftr, bond_books(a.J, 8, K=5, seed=107 + a.seed), a, rows)
        quotes("Catastrophe", Fc, treaties(a.J, K=4, seed=a.seed - 1), a, rows)
        dump(a.out, rows, dict(vars(a), what="mean and standard deviation of every candidate's loss on the quoting sample, compiled kernel", peak_rss_gb=peak_rss_gb())); sys.exit(0)
    for al in a.alphas:
        run("Treasury, m=4", Ftr, bond_books(a.J, 4, K=5, seed=103 + a.seed), a, al, rows)
        run("Treasury, m=8", Ftr, bond_books(a.J, 8, K=5, seed=107 + a.seed), a, al, rows)
        run("Catastrophe", Fc, treaties(a.J, K=4, seed=a.seed - 1), a, al, rows)
    dump(a.out, rows, dict(vars(a), premium="mean + U(0.1, 0.3) * standard deviation, from 40,000 scenarios; columns per unit of margin", tolerance="reduced cost 1e-7 relative",
                           timing="one call of the whole loop: preprocessing, every master solve, pricing, columns", peak_rss_gb=peak_rss_gb()))
