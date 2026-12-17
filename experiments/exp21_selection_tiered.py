"""Selection of a risk minimiser, timed end to end against exact evaluation.

Task.  Return a candidate of smallest TVaR(0.99) and its value: the search
of a selection or pricing step.  Three procedures of `certproj.screening`,
each timed by one call on the whole population (nothing is simulated, timed
on a subsample or added up from stages):

  exact    select_exact     exact evaluation of every candidate
  bracket  select_bracket   lower bound = surrogate risk minus the half-width
                            (one pass per candidate), then exact evaluation in
                            increasing order of the bound until the next bound
                            exceeds the incumbent
  cells    select_cells     lower bound = the cell-mean bound, computed from
                            the cell means only (`CellMeanTier`: no boxes, no
                            vertices, no pass over the scenarios), then the
                            same search

Preprocessing is timed by one call of `screening.prepare` each: the
transposed catalogue for `exact`; projection, retained coordinates and
catalogue constant for `bracket`; projection, partition and cell means for
`cells`.  Ratios are given for the call alone (catalogue reused) and for
preprocessing plus call (cold start).  The first round of the search is
varied (--batch; it doubles up to 1,024 while the search goes on): on many
threads a round evaluates candidates the bound would
have pruned, and that cost is in the time.

Near-ties (--spread).  The bounds prune well when the minimiser stands apart
from the rest.  To see what is lost when it does not, the population is also
run with its risks drawn together: a constant is added to every candidate so
that its exact risk becomes min + s (risk - min), for each s in --spread.
Adding a constant moves the risk and both lower bounds by that constant, so
the slopes, the bound gaps and the order of the risks stay as they were and
only the distances to the minimum change; s = 1 is the population itself and
s = 0 makes every candidate a minimiser up to rounding.  The constants are
computed from the exact values by the generator, outside every timing, and
the procedures are not told.  `near` is the share of candidates whose exact
risk is above the minimum by no more than 1% of the median absolute risk of
the population before the change, the minimiser included.

Checks: every procedure returns the exact minimum (value compared with the
minimum of the exact values, computed separately and never passed to the
procedures) and an index attaining it.  `evaluated` is the number of exact
evaluations made; `pruned` is 1 - evaluated / J, with the count printed.
For comparison with the order experiment of the first submission, the share
a random or a reversed evaluation order would prune is computed from the
exact values afterwards; it is a diagnostic and is not timed.

Run from experiments/:
    python3 exp21_selection_tiered.py --casdatasets ../CASdatasets
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import fast, screening, assert_version, dump
from certproj.data import treasury_catalogue, catastrophe_catalogue
from certproj.populations import bond_books, treaties
from _timing import timed, summary, ratio, peak_rss_gb

ALPHA = 0.99


def pruned_in_order(order, low, true):
    """Share never evaluated when candidates are visited in ``order`` and one
    is skipped when its lower bound exceeds the incumbent (diagnostic)."""
    best, n = np.inf, 0
    for j in order:
        if low[j] > best:
            continue
        n += 1
        best = min(best, true[j])
    return 1.0 - n / len(order)


def run(name, F, cands, a, rows):
    A_all, B_all = fast.stack(cands)
    N, d = F.shape
    K = A_all.shape[1]
    rng = np.random.default_rng(a.seed)
    for threads in a.threads:
        J = len(cands) if (threads > 1 or a.J1 is None) else min(a.J1, len(cands))
        A, B = np.ascontiguousarray(A_all[:J]), np.ascontiguousarray(B_all[:J])
        fast.set_threads(max(a.threads))
        base = fast.exact_tvar_all(np.ascontiguousarray(F.T), A, B, ALPHA)     # for the population and the checks only
        for spread in a.spread:
            shift = (spread - 1.0) * (base - base.min())
            _run_one(name, F, np.ascontiguousarray(A + shift[:, None]), B, spread,
                     0.01 * float(np.median(np.abs(base))), threads, rng, a, rows)
    fast.set_threads(max(a.threads))


def _run_one(name, F, A, B, spread, near_tol, threads, rng, a, rows):
    N, d = F.shape
    J, K = A.shape
    fast.set_threads(max(a.threads))
    true = fast.exact_tvar_all(np.ascontiguousarray(F.T), A, B, ALPHA)     # for the checks only
    vmin = float(true.min())
    near = float(np.mean(true <= vmin + near_tol))
    tol = 1e-9 * (1 + abs(vmin))
    fast.set_threads(threads)
    t_p0, P0 = timed(lambda: screening.prepare(F, ALPHA), a.repeat)
    screening.select_exact(P0, A[:2], B[:2])
    ts, (j0, v0, _) = timed(lambda: screening.select_exact(P0, A, B), a.repeat)
    assert abs(v0 - vmin) <= tol
    e, t0 = summary(ts), summary(t_p0)["median"]
    print(f"\n=== {name}: N={N:,}, d={d}, K={K}, J={J:,}, {a.cells} cells, {threads} thread(s); seconds, median of {a.repeat}")
    print(f"    exact: {e['median']:.3f} s ({1e6 * e['median'] / J:.0f} us per candidate), preprocessing {t0:.3f} s; "
          f"minimum {vmin:.6g}, {int(np.sum(true <= vmin + tol))} candidate(s) attain it; "
          f"spread {spread:g}, {near:.4f} of the candidates near the minimum (within {near_tol:.3g})")
    print(f"{'r':>2}{'batch':>6} | bracket:{'prep':>7}{'time':>9}{'evaluated':>11}{'pruned':>8}{'x':>7}{'x cold':>7}"
          f" | cells:{'prep':>7}{'time':>9}{'evaluated':>11}{'pruned':>8}{'x':>8}{'x cold':>8} |{'random':>8}{'reverse':>8}")
    for r in a.ranks:
        if r >= d:
            continue
        t_pb, Pb = timed(lambda: screening.prepare(F, ALPHA, r), a.repeat)
        t_pc, Pc = timed(lambda: screening.prepare(F, ALPHA, r, cells=a.cells, upper=False), a.repeat)
        screening.select_bracket(Pb, A[:2], B[:2]); screening.select_cells(Pc, A[:2], B[:2])
        tb, tc = summary(t_pb)["median"], summary(t_pc)["median"]
        low_c = Pc.mean_tier.lower_stacked(A, B, Pc.g, ALPHA)              # diagnostics, untimed
        assert np.all(low_c <= true + 1e-9 * (1 + np.abs(true))), "cell-mean bound above the exact value"
        rand = [pruned_in_order(rng.permutation(J), low_c, true) for _ in range(a.perms)] if a.perms else []
        rev = pruned_in_order(np.argsort(-low_c, kind="stable"), low_c, true) if a.perms else None
        for batch in a.batch:
            out = {}
            for key, fn, P in (("bracket", screening.select_bracket, Pb), ("cells", screening.select_cells, Pc)):
                ts, (j, v, n) = timed(lambda: fn(P, A, B, batch=batch), a.repeat)
                assert abs(v - vmin) <= tol and abs(true[j] - vmin) <= tol, f"{key}: not the exact minimum"
                out[key] = (summary(ts), n)
            (sb, nb), (sc, nc) = out["bracket"], out["cells"]
            row = dict(dataset=name, N=N, d=d, K=K, J=J, threads=threads, rank=r, cells=a.cells, batch=batch,
                       spread=spread, near_share=near, near_tol=near_tol, median_bound_gap=float(np.median(true - low_c)),
                       minimum=vmin, prep_exact=summary(t_p0), prep_bracket=summary(t_pb), prep_cells=summary(t_pc),
                       exact=e, bracket=sb, cells_time=sc, bracket_evaluated=nb, cells_evaluated=nc,
                       bracket_pruned=1 - nb / J, cells_pruned=1 - nc / J,
                       speedup_bracket=ratio(e["median"], sb["median"]), speedup_cells=ratio(e["median"], sc["median"]),
                       speedup_bracket_cold=ratio(t0 + e["median"], tb + sb["median"]),
                       speedup_cells_cold=ratio(t0 + e["median"], tc + sc["median"]),
                       cells_pruned_random=(float(np.mean(rand)) if rand else None),
                       cells_pruned_reverse=rev)
            rows.append(row)
            print(f"{r:>2}{batch:>6} | {tb:>15.3f}{sb['median']:>9.3f}{nb:>11,}{row['bracket_pruned']:>8.4f}"
                  f"{row['speedup_bracket']:>7.2f}{row['speedup_bracket_cold']:>7.2f}"
                  f" | {tc:>13.3f}{sc['median']:>9.3f}{nc:>11,}{row['cells_pruned']:>8.4f}"
                  f"{row['speedup_cells']:>8.2f}{row['speedup_cells_cold']:>8.2f} |"
                  + (f"{np.mean(rand):>8.3f}{rev:>8.3f}" if rand else f"{'-':>8}{'-':>8}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--casdatasets", required=True)
    ap.add_argument("-N", type=int, default=40_000)
    ap.add_argument("-J", type=int, default=None, help="population size (default: 400 books, 300 treaties, as in Table 2)")
    ap.add_argument("--J1", type=int, default=None, help="population size on one thread, if smaller (timed in full)")
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--cells", type=int, default=512)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 16, 64])
    ap.add_argument("--spread", type=float, nargs="+", default=[1.0], help="near-ties: factor on the distances to the minimum")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--perms", type=int, default=20, help="random orders for the diagnostic (0: skip)")
    ap.add_argument("--datasets", nargs="+", default=["treasury4", "treasury8", "catastrophe"],
                    choices=["treasury4", "treasury8", "catastrophe"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="../results/selection_tiered.json")
    a = ap.parse_args()
    assert_version()
    if not fast.HAVE_NUMBA:
        sys.exit("this experiment needs Numba")
    rows = []
    Jb, Jt = (a.J or 400), (a.J or 300)
    if "treasury4" in a.datasets or "treasury8" in a.datasets:
        Ftr = treasury_catalogue(a.casdatasets, a.N, a.seed)
    if "treasury4" in a.datasets:
        run("Treasury, m=4", Ftr, bond_books(Jb, 4, K=5, seed=104), a, rows)
    if "treasury8" in a.datasets:
        run("Treasury, m=8", Ftr, bond_books(Jb, 8, K=5, seed=108), a, rows)
    if "catastrophe" in a.datasets:
        run("Catastrophe", catastrophe_catalogue(a.casdatasets, a.N, a.seed)[0], treaties(Jt, K=4, seed=0), a, rows)
    print(f"\npeak resident memory {peak_rss_gb():.1f} GB")
    dump(a.out, rows,
         dict(task="a minimiser of TVaR(0.99) over the population, and its value", N=a.N, J=a.J, J_one_thread=a.J1,
              ranks=a.ranks, cells=a.cells, threads=a.threads, batch=a.batch, spread=a.spread, repeat=a.repeat, perms=a.perms,
              datasets=a.datasets, seed=a.seed,
              seeds=dict(catalogue=a.seed, bond_books_m4=104, bond_books_m8=108, treaties=0, random_orders=a.seed),
              timing="every figure is the wall-clock time of one call of a procedure of certproj.screening on the "
                     "whole population of that row; preprocessing by one call of screening.prepare; nothing is scaled",
              numerics="IEEE double precision with the margin certproj.guard; no rigorous floating-point enclosure",
              peak_rss_gb=peak_rss_gb()))
