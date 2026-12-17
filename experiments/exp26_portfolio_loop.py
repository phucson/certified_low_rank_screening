"""Building a book step by step: repeated selection with a changing objective.

At every step the candidate j minimising  TVaR(L + P_j(F)) - premium_j  is
added to the book, whose loss L starts at zero, until --steps candidates have
been taken.  The risk of every remaining candidate changes at every step, so
no exact value can be carried over.

  exact   every remaining candidate is evaluated at every step
  cells   best-first search on a lower bound.  For a partition G and any
          integrable L,  E[L + P_j(F) | G] >= E[L | G] + P_j(E[F | G]),  and
          conditioning lowers TVaR, so the TVaR of the right-hand side on the
          cell means bounds the risk from below.  L need not be convex.

Both use the kernels of the package: L is passed as one more factor, on which
every piece has slope one.  --partition fixed: one partition, on the retained
coordinates, for all steps.  --partition book: at every step a new partition
on the retained coordinates and L, whose cost is in the time.

Checks: both procedures choose the same candidates in the same order, with the
same values; the bound is never above the exact value.  Times are wall-clock
times of the whole loop, preprocessing included.
"""
import argparse, sys, time
import numpy as np
sys.path.insert(0, "..")
from certproj import fast, assert_version, dump
from certproj.certificate import Projection
from certproj.data import treasury_catalogue, catastrophe_catalogue
from certproj.populations import bond_books, treaties
from certproj.screening import _best_first
from _timing import timed, summary, ratio, peak_rss_gb

ALPHA = 0.99


def premiums(F, A, B, rng):
    out = np.empty(len(A))
    for j in range(len(A)):
        v = (F @ B[j].T + A[j]).max(axis=1)
        out[j] = v.mean() + rng.uniform(0.1, 0.3) * v.std()
    return out


def add_to_book(Ft, L, a, b):
    L += (Ft.T @ b.T + a).max(axis=1)


def loop_exact(F, A, B1, steps, trace=None):
    N, d = F.shape
    Ft = np.empty((d + 1, N)); Ft[:d] = F.T; Ft[d] = 0.0
    left = np.arange(len(A)); picks, vals = [], []
    for _ in range(steps):
        v = fast.exact_tvar_all(Ft, np.ascontiguousarray(A[left]), np.ascontiguousarray(B1[left]), ALPHA)
        if trace is not None:
            trace.append((left.copy(), v.copy()))
        k = int(np.argmin(v)); j = int(left[k])
        picks.append(j); vals.append(float(v[k]))
        add_to_book(Ft[:d], Ft[d], A[j], B1[j, :, :d])
        left = np.delete(left, k)
    return picks, vals, len(A) * steps - steps * (steps - 1) // 2


def loop_cells(F, A, B1, steps, r, cells, partition, trace=None):
    N, d = F.shape
    Ft = np.empty((d + 1, N)); Ft[:d] = F.T; Ft[d] = 0.0
    z = Projection(np.ascontiguousarray(F), r).z
    left = np.arange(len(A)); picks, vals, counts = [], [], []
    lab = None
    for s in range(steps):
        if lab is None or partition == "book":
            zz = z if (s == 0 or partition == "fixed") else np.ascontiguousarray(np.column_stack([z, Ft[d]]))
            lab = fast.box_partition(zz, cells)
            M = int(lab.max()) + 1
            cnt = np.bincount(lab, minlength=M).astype(float)
            Xt = np.empty((d + 1, M))
            for k in range(d):
                Xt[k] = np.bincount(lab, weights=Ft[k], minlength=M) / cnt
        Xt[d] = np.bincount(lab, weights=Ft[d], minlength=M) / cnt
        A1, B2 = np.ascontiguousarray(A[left]), np.ascontiguousarray(B1[left])
        low = fast.tvar_atoms_all(Xt, cnt / N, A1, B2, ALPHA)
        if trace is not None:
            trace.append((left.copy(), low.copy()))
        ev = lambda idx: fast.exact_tvar_all(Ft, np.ascontiguousarray(A1[idx]), np.ascontiguousarray(B2[idx]), ALPHA)
        k, v, n = _best_first(low, ev, 64)
        j = int(left[k]); picks.append(j); vals.append(v); counts.append(n)
        add_to_book(Ft[:d], Ft[d], A[j], B1[j, :, :d])
        left = np.delete(left, k)
    return picks, vals, counts


def run(name, F, cands, a, rows):
    F = np.ascontiguousarray(F); N, d = F.shape
    cands = [c for c in cands if c.b.any()]      # a constant loss is no candidate
    A, B = fast.stack(cands); J, K = A.shape
    sub = F[np.random.default_rng(a.seed).choice(N, min(N, 40_000), replace=False)]
    prem = premiums(sub, A, B, np.random.default_rng(a.seed + 1000))      # quoted premiums: data, outside the timing
    A = np.ascontiguousarray(A - prem[:, None])
    B1 = np.ascontiguousarray(np.concatenate([B, np.ones((J, K, 1))], axis=2))
    for threads in a.threads:
        fast.set_threads(threads)
        loop_exact(F[:5000], A[:100], B1[:100], 2); loop_cells(F[:5000], A[:100], B1[:100], 2, 1, 64, "book")
        te, (pe, ve, ne) = timed(lambda: loop_exact(F, A, B1, a.steps), a.repeat)
        e = summary(te)["median"]
        ex_trace = []; loop_exact(F, A, B1, a.steps, ex_trace)
        print(f"\n=== {name}: N={N:,}, d={d}, K={K}, J={J:,}, {a.steps} steps, {threads} thread(s); exact {e:.2f} s; "
              f"objective {ve[0]:.4g} -> {ve[-1]:.4g}", flush=True)
        for part in a.partition:
            for r in a.ranks:
                if r >= d: continue
                tc, (pc, vc, nc) = timed(lambda: loop_cells(F, A, B1, a.steps, r, a.cells, part), a.repeat)
                assert pc == pe and np.allclose(vc, ve, rtol=1e-9, atol=1e-9), "different choices"
                lt = []; loop_cells(F, A, B1, a.steps, r, a.cells, part, lt)
                for (l1, v), (l2, lo) in zip(ex_trace, lt):
                    assert np.array_equal(l1, l2) and np.all(lo <= v + 1e-9 * (1 + np.abs(v))), "bound above exact"
                c = summary(tc)["median"]
                rows.append(dict(dataset=name, N=N, d=d, K=K, J=J, steps=a.steps, threads=threads, partition=part, rank=r,
                                 cells=a.cells, exact=summary(te), cells_time=summary(tc), evaluated=nc,
                                 evaluated_share=sum(nc) / ne, speedup=ratio(e, c), picks=pe, values=ve))
                print(f"  {part:>6} r={r}: {c:7.3f} s  x {e / c:6.2f}  evaluated {sum(nc):,} of {ne:,} ({sum(nc) / ne:.4f}); "
                      f"per step {nc}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--casdatasets", required=True)
    ap.add_argument("-N", type=int, default=1_000_000)
    ap.add_argument("-J", type=int, default=10_000)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--cells", type=int, default=512)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--partition", nargs="+", default=["book"], choices=["fixed", "book"])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="../results/portfolio_loop.json")
    a = ap.parse_args()
    assert_version(); rows = []
    Ftr = treasury_catalogue(a.casdatasets, a.N, a.seed)
    run("Treasury, m=4", Ftr, bond_books(a.J, 4, K=5, seed=103 + a.seed), a, rows)
    run("Treasury, m=8", Ftr, bond_books(a.J, 8, K=5, seed=107 + a.seed), a, rows)
    run("Catastrophe", catastrophe_catalogue(a.casdatasets, a.N, a.seed)[0], treaties(a.J, K=4, seed=a.seed - 1), a, rows)
    dump(a.out, rows, dict(vars(a), alpha=ALPHA, premium="mean + U(0.1, 0.3) * standard deviation, from 40,000 scenarios",
                           timing="one call of the whole loop, preprocessing and book updates included", peak_rss_gb=peak_rss_gb()))
