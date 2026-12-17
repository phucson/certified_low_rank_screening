"""Regime table: where screening pays and where it does not, over the number
of pieces K, the dimension d and the decay of the factor spectrum.

The task and the four procedures are those of exp24 (labels against a
threshold fixed in advance from an independent pilot population; exact,
pass, tiered, cells; every time is one call on the whole population).  The grid is
a fixed-size slice: the same number of candidates J in every cell, so that
a ratio does not change from cell to cell because the population did.

Catalogue: Student-t factors whose covariance has eigenvalues k^(-a)
(`exp20_spectral_decay.catalogue`), a in --decays; a = 1 is a nearly flat
spectrum, on which a low-rank projection discards most of the variance.

Population (`population`).  A candidate has a support of m = max(2, d // 2)
coordinates and K pieces; every piece has its own slope, drawn independently
on the support, so the K slopes of a candidate are distinct.  (The generator
of exp20 gave every piece a subset of one weight vector; at d = 8 that is at
most 16 distinct slopes, so that K = 5,000 pieces were duplicates and exact
evaluation was charged for work no implementation would do.)  Two variants:
`long` (nonnegative slopes: exposures of one sign, aligned with the leading
factor) and `signed` (slopes of both signs).  The number of pieces that are
active at some scenario is reported (`active`, mean over the candidates): it
is the effective K, and it is far below K when K is large, because most of
many random pieces are dominated.  A baseline that knew the active pieces
would be faster; the time of exact evaluation on them, with the set given
free of charge, is reported in every cell (`free set`), with the cost of one
way to find the set (`find`).  See exp24, option --oracle.

One-thread times are measured only in cells where one exact call is
expected to stay under --one-thread-budget seconds; the others are marked
as not measured.  Cells in which one exact call would take more than 400 s on
one thread are timed once instead of --repeat times (the header of the cell
says so).  Nothing is scaled.

Run from experiments/:
    python3 exp22_regime_grid.py
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import Candidate, fast, assert_version, dump
from exp20_spectral_decay import catalogue
from exp24_endtoend_classification import measure
from _timing import peak_rss_gb

RATE = 8e10           # multiply-adds per second of one thread in the exact kernel, for the budget only


def population(J, d, K, seed, signed):
    rng = np.random.default_rng(seed)
    m = max(2, d // 2)
    out = []
    for _ in range(J):
        S = rng.choice(d, size=m, replace=False)
        w = rng.exponential(size=(K, m))
        w /= w.sum(axis=1, keepdims=True)
        if signed:
            w *= rng.choice([-1.0, 1.0], size=(K, m))
        b = np.zeros((K, d))
        b[:, S] = w * np.sqrt(d)
        out.append(Candidate(rng.normal(scale=0.05, size=K), b))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-N", type=int, default=100_000)
    ap.add_argument("-J", type=int, default=256)
    ap.add_argument("--Jgrid", type=int, nargs="*", default=[64], help="smaller population sizes also timed in full")
    ap.add_argument("--K", type=int, nargs="+", default=[5, 125, 625, 5000])
    ap.add_argument("--d", type=int, nargs="+", default=[8, 50, 200])
    ap.add_argument("--decays", type=float, nargs="+", default=[4.0, 2.0, 1.0])
    ap.add_argument("--variants", nargs="+", default=["long", "signed"], choices=["long", "signed"])
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--cells", type=int, nargs="+", default=[512])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--one-thread-budget", type=float, default=20.0)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--pilot", type=int, default=64)
    ap.add_argument("--check", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="../results/regime_grid.json")
    a = ap.parse_args()
    a.oracle = True
    assert_version()
    if not fast.HAVE_NUMBA:
        sys.exit("this experiment needs Numba")
    rows, all_threads, all_repeat = [], list(a.threads), a.repeat
    for decay in a.decays:
        for d in a.d:
            F = catalogue(a.N, d, decay, a.seed)[0]
            lam = np.sort(np.linalg.eigvalsh(np.cov(F, rowvar=False)))[::-1]
            shares = np.cumsum(lam)[:3] / lam.sum()
            for K in a.K:
                for variant in a.variants:
                    cands = population(a.J, d, K, a.seed + 2, variant == "signed")
                    pilot = population(a.pilot, d, K, a.seed + 9002, variant == "signed")
                    one = a.N * K * d * a.J / RATE <= a.one_thread_budget
                    a.threads = [t for t in all_threads if t > 1 or one]
                    a.repeat = all_repeat if a.N * K * d * a.J / RATE <= 400 else 1
                    measure(f"decay k^(-{decay:g}), d={d}, K={K}, {variant}; variance in ranks 1-3: "
                            f"{shares[0]:.3f} {shares[1]:.3f} {shares[2]:.3f}"
                            + ("" if one else "; one thread not measured (over budget)"),
                            F, cands, pilot, a, rows,
                            extra=dict(decay=decay, variant=variant,
                                       variance_share=[float(x) for x in shares], one_thread_measured=bool(one)))
    a.threads, a.repeat = all_threads, all_repeat

    print(f"\n=== summary at J = {a.J}: best rank of each procedure in each cell, chosen after the fact (an oracle over the ranks "
          "tried, not a rank-selection rule); x = exact time / procedure time, call only; cold = with preprocessing; "
          "free set = exact evaluation on the active pieces only, the set given free of charge; find = time of a full pass "
          "that finds the set / exact time")
    print(f"{'decay':>6}{'d':>5}{'K':>6}{'variant':>8}{'thr':>5} |{'exact s':>9} | tiered:{'r':>3}{'f cell':>8}{'pieces':>8}{'x':>7}{'cold':>7}"
          f" | cells+exact:{'r':>3}{'x':>7}{'cold':>7} | pass:{'r':>3}{'x':>7}{'cold':>7} |{'active':>8}{'free set':>9}{'find':>6}")
    rows_J = [r for r in rows if r["J"] == a.J]
    keys = sorted({(r["decay"], r["d"], r["K"], r["variant"], r["threads"]) for r in rows_J},
                  key=lambda k: (-k[0], k[1], k[2], k[3], k[4]))
    for k in keys:
        sub = [r for r in rows_J if (r["decay"], r["d"], r["K"], r["variant"], r["threads"]) == k]
        bt, bc, bp = (max(sub, key=lambda r: r[f"speedup_{q}_cold"]) for q in ("tiered", "cells", "pass"))
        sp = bt["surrogate_pieces"]
        print(f"{k[0]:>6g}{k[1]:>5}{k[2]:>6}{k[3]:>8}{k[4]:>5} |{bt['exact']['median']:>9.3f} |"
              f"{bt['rank']:>10}{bt['tiered_cells']:>8.3f}{(float('nan') if sp is None else sp):>8.1f}{bt['speedup_tiered']:>7.2f}{bt['speedup_tiered_cold']:>7.2f}"
              f" |{bc['rank']:>15}{bc['speedup_cells']:>7.2f}{bc['speedup_cells_cold']:>7.2f}"
              f" |{bp['rank']:>8}{bp['speedup_pass']:>7.2f}{bp['speedup_pass_cold']:>7.2f}"
              f" |{bt['active']:>8.1f}{bt['speedup_oracle']:>9.2f}{bt['find_active']['median'] / bt['exact']['median']:>6.2f}")
    print(f"\npeak resident memory {peak_rss_gb():.1f} GB")
    dump(a.out, rows,
         dict(N=a.N, J=a.J, Jgrid=a.Jgrid, K=a.K, d=a.d, decays=a.decays, variants=a.variants, ranks=a.ranks, cells=a.cells,
              threads=all_threads, one_thread_budget_s=a.one_thread_budget, repeat=a.repeat, pilot=a.pilot, seed=a.seed,
              seeds=dict(catalogue=a.seed, population=a.seed + 2, pilot_population=a.seed + 9002),
              catalogue="Student-t factors, covariance eigenvalues k^(-a)",
              population="support of max(2, d // 2) coordinates; K pieces with independent slopes on it; long or signed",
              timing="one call of a procedure of certproj.screening on the whole population; nothing is scaled",
              summary="best rank per cell is chosen after the fact", peak_rss_gb=peak_rss_gb()))
