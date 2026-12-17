"""Certified share and band fraction measured at every catalogue size
(revision; experiment E2: nothing is extrapolated in N).

For N in {4e4, 1e5, 1e6, 1e7}, independent catalogues are drawn (the seed of
the generator changes; the candidate populations are those of the main table
and stay fixed), and for TVaR(0.99) with the threshold at the population
median of the exact values at that N, per rank:

  f        share certified by the bracket
  f cell   share certified by the scenario-free cell bounds
  beta     band fraction, median over the candidates
  beta_U   band fraction, mean over the candidates the bracket leaves unresolved

Reported as mean and standard deviation over the catalogues.  Every bracket
and every cell bound is asserted against the exact value on every catalogue.
"""
import argparse, sys, time
import numpy as np
sys.path.insert(0, "..")
from certproj import (Projection, FAMILIES, CellTier, fast, tail_count,
                      assert_version, dump)
from certproj.data import treasury_catalogue, catastrophe_catalogue
from certproj.populations import bond_books, treaties

ALPHA = 0.99
RANKS = [1, 2, 3, 4]
KEYS = ["f", "f_cells", "band_median", "band_unres"]


def one(F, cands, A, B, g, cells):
    N = len(F); Ft = np.ascontiguousarray(F.T)
    true = fast.exact_tvar_all(Ft, A, B, ALPHA)
    tau = float(np.median(true)); sc = 1e-9 * (1 + np.abs(true)); m = tail_count(N, ALPHA)
    out = {}
    for r in RANKS:
        proj = Projection(F, r); Ce = proj.constant(g)
        Zt = np.ascontiguousarray(proj.z.T)
        Bt = np.ascontiguousarray(B @ proj.U); At = np.ascontiguousarray(A + B @ proj.mu)
        gam = np.linalg.norm(B - Bt @ proj.U.T, axis=2).max(axis=1); half = gam * Ce
        surr = fast.exact_tvar_all(Zt, At, Bt, ALPHA)
        assert np.all(np.abs(true - surr) <= half + sc), "bracket violated"
        und = ~((surr + half < tau) | (surr - half > tau))
        tier = CellTier(proj, cells)
        lb, ub = tier.bounds(cands, g, alpha=ALPHA, upper="best")
        assert np.all(lb <= true + sc) and np.all(ub >= true - sc), "cell bound violated"
        band = fast.band_fraction_all(Zt, proj.enorm, At, Bt, gam, m)
        out[r] = dict(f=float(1 - und.mean()), f_cells=float(np.mean((ub < tau) | (lb > tau))),
                      band_median=float(np.median(band)),
                      band_unres=float(band[und].mean()) if und.any() else 0.0)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--casdatasets", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[40_000, 100_000, 1_000_000, 10_000_000])
    ap.add_argument("--seeds", type=int, default=20, help="catalogues per size")
    ap.add_argument("--seeds-large", type=int, default=5, help="catalogues per size above --large")
    ap.add_argument("--large", type=int, default=1_000_000)
    ap.add_argument("--cells", type=int, default=512)
    ap.add_argument("--threads", type=int, default=16,
                    help="the band kernel holds three arrays of length N per thread")
    ap.add_argument("--seed", type=int, default=1, help="first catalogue seed")
    ap.add_argument("--out", default="../results/stability_in_N.json")
    a = ap.parse_args()
    assert_version()
    if not fast.HAVE_NUMBA:
        sys.exit("this experiment needs Numba")
    fast.set_threads(a.threads)
    g = FAMILIES["TVaR(0.99)"]
    POPS = [("Treasury, m=4", "treasury", bond_books(400, 4, K=5, seed=104)),
            ("Treasury, m=8", "treasury", bond_books(400, 8, K=5, seed=108)),
            ("Catastrophe", "catastrophe", treaties(300, K=4, seed=0))]
    stacked = {name: fast.stack(c) for name, _, c in POPS}
    rows = []
    for N in a.sizes:
        n_seeds = a.seeds if N <= a.large else a.seeds_large
        acc = {name: {r: {k: [] for k in KEYS} for r in RANKS} for name, _, _ in POPS}
        t0 = time.perf_counter()
        for s in range(a.seed, a.seed + n_seeds):
            cat = {"treasury": treasury_catalogue(a.casdatasets, N, s),
                   "catastrophe": catastrophe_catalogue(a.casdatasets, N, s)[0]}
            for name, kind, cands in POPS:
                o = one(cat[kind], cands, *stacked[name], g, a.cells)
                for r in RANKS:
                    for k in KEYS:
                        acc[name][r][k].append(o[r][k])
        print(f"\n=== N={N:,}: {n_seeds} catalogues (seeds {a.seed}..{a.seed + n_seeds - 1}), {a.cells} cells; "
              f"mean (s.d.) over the catalogues   [{time.perf_counter() - t0:.0f} s]")
        for name, _, cands in POPS:
            print(f"--- {name}, J={len(cands)}")
            print(f"{'r':>3}{'f':>16}{'f cell':>16}{'beta':>18}{'beta_U':>18}")
            for r in RANKS:
                v = {k: np.array(acc[name][r][k]) for k in KEYS}
                rows.append(dict(dataset=name, N=N, r=r, catalogues=n_seeds, J=len(cands),
                                 **{k: float(v[k].mean()) for k in KEYS},
                                 **{k + "_sd": float(v[k].std(ddof=1)) for k in KEYS},
                                 **{k + "_min": float(v[k].min()) for k in KEYS},
                                 **{k + "_max": float(v[k].max()) for k in KEYS}))
                print(f"{r:>3}" + "".join(f"{v[k].mean():>9.3f} ({v[k].std(ddof=1):.3f})" for k in KEYS[:2])
                      + "".join(f"{v[k].mean():>10.4f} ({v[k].std(ddof=1):.4f})" for k in KEYS[2:]))
    dump(a.out, rows, dict(sizes=a.sizes, seeds=a.seeds, seeds_large=a.seeds_large, large=a.large, cells=a.cells,
                           threads=a.threads, first_seed=a.seed, sigma="TVaR(0.99)",
                           threshold="population median of the exact values, per catalogue",
                           population_seeds={"Treasury, m=4": 104, "Treasury, m=8": 108, "Catastrophe": 0}))
