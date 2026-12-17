"""What the projection contributes: cell bounds on a partition of the retained
coordinates against the same bounds on a partition of all d coordinates.

Same scenarios, candidates, number of cells, splitting rule, threshold and
exact fallback for every method:

  lower   cell-mean bound (Jensen) only, cells in all coordinates / in r
          retained ones; the cell means are taken in R^d in both cases
  both    lower as above; upper, all coordinates: largest value of every piece
          over the cell's box (no 2^d vertices needed); upper, r retained:
          vertex bound plus residual, as in the paper
  bracket the projection bracket alone (a pass per candidate), no cells

Reported: shares decided (threshold: median exact risk), by side; number of
exact evaluations in a best-first search for the minimiser with the lower
bound; time of classification with the exact fallback and of the search,
preprocessing included.  Labels and minimisers are compared with exact
evaluation, and every bound with the exact value.
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import fast, assert_version, dump
from certproj.certificate import Projection, guard
from certproj.cells import CellMeanTier, CellTier
from certproj.data import treasury_catalogue, catastrophe_catalogue
from certproj.populations import bond_books, treaties
from certproj.screening import _best_first, _label
from certproj.spectral import tvar
from exp20_spectral_decay import catalogue, population
from exp27_real_highdim import load_yields, load_industries, books
from _timing import timed, summary, ratio, peak_rss_gb

ALPHA = 0.99; G = tvar(ALPHA)


class Full:
    """Cells from all coordinates: means and boxes."""
    def __init__(self, F, M, upper):
        lab = fast.box_partition(F, M); M = int(lab.max()) + 1
        cnt, S, lo, hi = fast.cell_sums(F, F, lab, M)
        self.w = cnt / len(F); self.X = np.ascontiguousarray((S / cnt[:, None]).T)
        self.Y = np.ascontiguousarray(np.concatenate([(lo + hi) / 2, (hi - lo) / 2], axis=1).T) if upper else None

    def lower(self, A, B):
        return fast.tvar_atoms_all(self.X, self.w, A, B, ALPHA)

    def bounds(self, A, B):
        return self.lower(A, B), fast.tvar_atoms_all(self.Y, self.w, A, np.ascontiguousarray(np.concatenate([B, np.abs(B)], axis=2)), ALPHA)


def build(F, M, r, upper):
    if r is None: return Full(F, M, upper)
    p = Projection(F, r); return CellTier(p, M) if upper else CellMeanTier(p, M)


def low_of(T, A, B):
    return T.lower(A, B) if isinstance(T, Full) else T.lower_stacked(A, B, G, ALPHA)


def both_of(T, A, B):
    return T.bounds(A, B) if isinstance(T, Full) else T.bounds_stacked(A, B, G, ALPHA, "vertex")


def exact(Ft, A, B):
    return fast.exact_tvar_all(Ft, np.ascontiguousarray(A), np.ascontiguousarray(B), ALPHA)


def classify(F, Ft, A, B, tau, M, r, upper):
    T = build(F, M, r, upper)
    if upper: lo, up = both_of(T, A, B)
    else: lo, up = low_of(T, A, B), np.full(len(A), np.inf)
    eps = guard(lo, np.where(np.isfinite(up), up, 0.0), tau)
    above, below = lo > tau + eps, up < tau - eps
    assert not (above & below).any()
    lab = np.zeros(len(A), np.int8); lab[above] = 1; lab[below] = -1
    t = np.flatnonzero(~(above | below))
    if len(t): lab[t] = _label(exact(Ft, A[t], B[t]), tau)
    return lab, float(above.mean()), float(below.mean())


def search(F, Ft, A, B, M, r):
    return _best_first(low_of(build(F, M, r, False), A, B), lambda i: exact(Ft, A[i], B[i]), 1)


def run(name, F, cands, a, rows):
    F = np.ascontiguousarray(F - F.mean(axis=0)); N, d = F.shape; Ft = np.ascontiguousarray(F.T)
    A, B = fast.stack([c for c in cands if c.b.any()]); J, K = A.shape
    v = exact(Ft, A, B); tau = float(np.median(v)); ref = _label(v, tau); jmin = int(np.argmin(v)); tol = 1e-9 * (1 + np.abs(v))
    for th in a.threads:
        fast.set_threads(th); exact(Ft, A[:64], B[:64])
        e = summary(timed(lambda: exact(Ft, A, B), a.repeat)[0])
        print(f"\n=== {name}: N={N:,} d={d} K={K} J={J:,} {th} thread(s), exact {e['median']:.3f} s", flush=True)
        for M in a.cells:
            for r in [None] + [r for r in a.ranks if r < d]:
                T = build(F, M, r, True); lo, up = both_of(T, A, B); assert np.all(lo <= v + tol) and np.all(v <= up + tol)
                rec = dict(dataset=name, N=N, d=d, K=K, J=J, threads=th, cells=M, rank=r, exact=e,
                           gap_low=float(np.median(v - lo)), gap_up=float(np.median(up - v)), spread=float(np.subtract(*np.percentile(v, [75, 25]))))
                for kind, u in (("lower", False), ("both", True)):
                    classify(F[:5000], np.ascontiguousarray(F[:5000].T), A[:64], B[:64], tau, 64, r, u)
                    ts, (lab, ab, be) = timed(lambda: classify(F, Ft, A, B, tau, M, r, u), a.repeat)
                    assert np.array_equal(lab, ref); s = summary(ts)
                    rec[kind] = dict(above=ab, below=be, share=ab + be, time=s, speedup=ratio(e["median"], s["median"]))
                ts, (j, b, n) = timed(lambda: search(F, Ft, A, B, M, r), a.repeat); assert j == jmin; s = summary(ts)
                rec["search"] = dict(evaluated=n, time=s, speedup=ratio(e["median"], s["median"]))
                if r is not None:
                    p = Projection(F, r); At, Bt, g = fast.project_all(A, B, p.U, p.mu)
                    rec["bracket"] = float(np.mean(np.abs(fast.exact_tvar_all(np.ascontiguousarray(p.z.T), At, Bt, ALPHA) - tau) > g * p.constant(G)))
                rows.append(rec)
                print(f"  M={M:4d} {'all d ' if r is None else 'r = %d ' % r} lower {rec['lower']['share']:.3f} x{rec['lower']['speedup']:5.2f} | both {rec['both']['share']:.3f} "
                      f"(above {rec['both']['above']:.3f} below {rec['both']['below']:.3f}) x{rec['both']['speedup']:5.2f} | search {n:5d} x{rec['search']['speedup']:6.2f} | "
                      f"median gap low {rec['gap_low'] / rec['spread']:.4f} up {rec['gap_up'] / rec['spread']:.3f} of the IQR" + ("" if r is None else f" | bracket {rec['bracket']:.3f}"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--casdatasets", required=True); ap.add_argument("--yields"); ap.add_argument("--industries")
    ap.add_argument("-N", type=int, default=1_000_000); ap.add_argument("--N-synthetic", type=int, default=100_000)
    ap.add_argument("-J", type=int, default=8192); ap.add_argument("--J-synthetic", type=int, default=2048)
    ap.add_argument("--cells", type=int, nargs="+", default=[128, 512]); ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--threads", type=int, nargs="+", default=[1]); ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", default="../results/projection_ablation.json")
    a = ap.parse_args(); assert_version(); rows = []
    Ftr = treasury_catalogue(a.casdatasets, a.N, a.seed)
    run("Treasury, m=4", Ftr, bond_books(a.J, 4, K=5, seed=103 + a.seed), a, rows)
    run("Treasury, m=8", Ftr, bond_books(a.J, 8, K=5, seed=107 + a.seed), a, rows)
    run("Catastrophe", catastrophe_catalogue(a.casdatasets, a.N, a.seed)[0], treaties(a.J, K=4, seed=a.seed - 1), a, rows)
    for dec in (4.0, 2.0, 1.0):
        for d in (20, 50):
            F = catalogue(a.N_synthetic, d, dec, a.seed)[0]
            for K in (5, 125):
                run(f"synthetic k^-{dec:g}, d={d}, K={K}", F, population(a.J_synthetic, d, d // 2, K, seed=a.seed + 10), a, rows)
    for nm, f, load in (("yields", a.yields, load_yields), ("industries", a.industries, load_industries)):
        if f:
            F = load(f)[0]; d = F.shape[1]
            run(f"{nm}, observed days", F, books(a.J_synthetic, d // 2, 5, a.seed + 20, F.std(axis=0)), a, rows)
    dump(a.out, rows, dict(vars(a), alpha=ALPHA, threshold="median exact risk of the population", timing="preprocessing included", peak_rss_gb=peak_rss_gb()))
