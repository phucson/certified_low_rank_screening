"""Threshold classification, timed end to end against a compiled exact baseline.

Task.  Label every candidate of a population as below or above a threshold
tau fixed in advance, for TVaR(0.99), with the same labels as exact
evaluation.  tau is the median exact risk of an independent pilot population
(same generator, another seed), computed before anything is timed; the
procedures never see the exact risks of the population they label.

Four procedures, each a single function of `certproj.screening` whose one
call is timed (no stage is timed apart and added, nothing is measured on a
subsample and scaled):

  exact    classify_exact   exact evaluation of every candidate
  pass     classify_pass    projection of the coefficients, surrogate pass and
                            bracket for every candidate, banded exact
                            evaluation of those the bracket leaves open
  tiered   classify_tiered  scenario-free cell bounds for every candidate,
                            then the same on those they leave open
  cells    classify_cells   the same cell bounds, then plain exact evaluation
                            of those they leave open (no surrogate pass)

With --oracle (used by exp22) a fifth time is reported, for a baseline that
does not exist as a procedure: exact evaluation of every candidate on the
pieces that attain the maximum at some scenario of this catalogue, with that
set given free of charge.  Any exact method that first removes inactive
pieces takes at least this long, whatever its removal costs.  The time of one
way to find the set, a full pass that records the maximising piece, is
reported beside it.

`band` is the mean share of the scenarios at which the loss is evaluated for a
candidate sent to the banded fallback; a wide band is not listed, the loss is
then evaluated everywhere and the share counts as 1.

Preprocessing (once per catalogue) is timed separately by calling
`screening.prepare`: for `exact` the transposed copy of the catalogue; for
`pass` also the projection, retained coordinates and catalogue constant; for
`tiered` and `cells` also the partition and the cell statistics.  Two ratios are
reported for each procedure: call time against the exact call (amortised:
the catalogue is reused), and preprocessing plus call against preprocessing
plus call of `exact` (cold start).  The population is also cut to the sizes
of --Jgrid, each timed in full, so the size at which the preprocessing is
recovered is observed, not extrapolated.

Checks: the labels of the four procedures agree on every candidate; they
are compared after the timing with labels derived from the NumPy reference
on a subsample.  Raw times of every repetition are stored.

Run from experiments/:
    python3 exp24_endtoend_classification.py --casdatasets ../CASdatasets
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import (Candidate, fast, screening, weights, rho, tvar, guard,
                      assert_version, dump)
from certproj.data import (treasury_catalogue, catastrophe_catalogue,
                           synthetic_catalogue, count_distinct_rows)
from certproj.populations import bond_books, treaties
from _timing import timed, summary, ratio, peak_rss_gb

ALPHA = 0.99


def pilot_threshold(F, pilot):
    """Median exact risk of the pilot population; outside every timing."""
    A, B = fast.stack(pilot)
    return float(np.median(fast.exact_tvar_all(np.ascontiguousarray(F.T), A, B, ALPHA)))


def active_sets(P, A, B):
    """Pieces attaining the maximum at some scenario, moved to the front.
    Returns (A, B, nk).  Costs a full pass with the piece recorded."""
    nk, loA, loB = fast.active_on_rows(P.Ft, A, B)
    return loA, loB, nk


def measure(name, F, cands, pilot, a, rows, extra=None):
    A, B = fast.stack(cands)
    J, K, d = B.shape
    N = len(F)
    tau = pilot_threshold(F, pilot)
    Jgrid = sorted({j for j in a.Jgrid if j < J} | {J})
    print(f"\n=== {name}: N={N:,} (distinct rows {count_distinct_rows(F):,}), d={d}, K={K}, J={J}; "
          f"TVaR({ALPHA}); threshold {tau:.6g} from a pilot of {len(pilot)}; seconds, median of {a.repeat}")
    # reference labels on a subsample, for the check after the timing
    sub = np.linspace(0, J - 1, min(J, a.check)).astype(int)
    wN = weights(N, tvar(ALPHA))
    ref = np.array([rho(cands[j].evaluate(F), wN) for j in sub])

    for threads in a.threads:
        fast.set_threads(threads)
        t_p0, P0 = timed(lambda: screening.prepare(F, ALPHA), a.repeat)
        screening.classify_exact(P0, A[:2], B[:2], tau)                      # compile, untimed
        ex = {}
        for Jc in Jgrid:
            ts, (lab, _) = timed(lambda: screening.classify_exact(P0, A[:Jc], B[:Jc], tau), a.repeat)
            ex[Jc] = (summary(ts), lab)
        lab_exact = ex[J][1]
        share_below = float(np.mean(lab_exact < 0))
        t0 = summary(t_p0)["median"]
        print(f"--- {threads} thread(s): exact {ex[J][0]['median']:.3f} s for {J} candidates "
              f"({1e6 * ex[J][0]['median'] / J:.0f} us each), preprocessing {t0:.3f} s; "
              f"{share_below:.3f} of the population below the threshold")
        # the reference check of the baseline itself
        truth = np.where(np.abs(ref - tau) <= guard(ref, tau), 0, np.sign(ref - tau)).astype(int)
        assert np.array_equal(lab_exact[sub], truth), "exact labels differ from the NumPy reference"
        orc = None
        if getattr(a, "oracle", False):
            active_sets(P0, A[:2], B[:2])                                        # compile, untimed
            ts_f, (Ao, Bo, nko) = timed(lambda: active_sets(P0, A, B), 1)
            fast.exact_tvar_all(P0.Ft, Ao[:2], Bo[:2], ALPHA, nk=nko[:2])
            ts_o, vo = timed(lambda: fast.exact_tvar_all(P0.Ft, Ao, Bo, ALPHA, nk=nko), a.repeat)
            assert np.array_equal(np.sign(vo - tau), np.sign(np.where(lab_exact == 0, vo - tau, lab_exact))), "oracle labels differ"
            orc = dict(active=float(nko.mean()), oracle=summary(ts_o), find_active=summary(ts_f),
                       speedup_oracle=ratio(ex[J][0]["median"], summary(ts_o)["median"]))
            print(f"    exact on the active pieces only, set given free: {orc['oracle']['median']:.3f} s "
                  f"({orc['speedup_oracle']:.2f} x); finding the set by a full pass: {orc['find_active']['median']:.3f} s; "
                  f"{orc['active']:.1f} of {K} pieces active on average")
        print(f"{'r':>2}{'cells':>6}{'J':>7} | {'prep pass':>9}{'prep tier':>10} | pass:{'time':>8}{'f':>7}{'band':>7}{'x':>6}{'x cold':>7}"
              f" | tiered:{'time':>8}{'f cell':>7}{'f brk':>7}{'band':>7}{'x':>6}{'x cold':>7} | cells+exact:{'time':>8}{'x':>6}{'x cold':>7}")
        for r in a.ranks:
            if r >= d:
                continue
            t_pp, Pp = timed(lambda: screening.prepare(F, ALPHA, r), a.repeat)
            screening.classify_pass(Pp, A[:2], B[:2], tau)
            for M in a.cells:
                t_pt, Pt = timed(lambda: screening.prepare(F, ALPHA, r, cells=M), a.repeat)
                screening.classify_tiered(Pt, A[:2], B[:2], tau)
                screening.classify_cells(Pt, A[:2], B[:2], tau)
                tp, tt = summary(t_pp)["median"], summary(t_pt)["median"]
                for Jc in Jgrid:
                    ts_p, (lab_p, info_p) = timed(lambda: screening.classify_pass(Pp, A[:Jc], B[:Jc], tau), a.repeat)
                    ts_t, (lab_t, info_t) = timed(lambda: screening.classify_tiered(Pt, A[:Jc], B[:Jc], tau), a.repeat)
                    ts_c, (lab_c, info_c) = timed(lambda: screening.classify_cells(Pt, A[:Jc], B[:Jc], tau), a.repeat)
                    assert np.array_equal(lab_c, ex[Jc][1]), "cells labels differ from exact labels"
                    assert np.array_equal(lab_p, ex[Jc][1]), "pass labels differ from exact labels"
                    assert np.array_equal(lab_t, ex[Jc][1]), "tiered labels differ from exact labels"
                    e, sp, st, sc = ex[Jc][0]["median"], summary(ts_p), summary(ts_t), summary(ts_c)
                    f_pass = 1 - info_p["band"] / Jc
                    f_cell = info_t["cells"] / Jc
                    f_brk = (info_t["passed"] - info_t["band"]) / Jc
                    row = dict(dataset=name, N=N, d=d, K=K, J=Jc, threads=threads, rank=r, cells=M,
                               threshold=tau, share_below=share_below,
                               prep_exact=summary(t_p0), prep_pass=summary(t_pp), prep_tiered=summary(t_pt),
                               exact=ex[Jc][0], pass_=sp, tiered=st,
                               pass_certified=f_pass, pass_band_mean=info_p["band_mean"],
                               tiered_cells=f_cell, tiered_bracket=f_brk, tiered_exact=info_t["band"] / Jc,
                               tiered_band_mean=info_t["band_mean"],
                               cells_exact=sc, speedup_cells=ratio(e, sc["median"]),
                               speedup_cells_cold=ratio(t0 + e, tt + sc["median"]),
                               speedup_pass=ratio(e, sp["median"]), speedup_tiered=ratio(e, st["median"]),
                               speedup_pass_cold=ratio(t0 + e, tp + sp["median"]),
                               speedup_tiered_cold=ratio(t0 + e, tt + st["median"]))
                    row["surrogate_pieces"] = info_t.get("surrogate_pieces")
                    if orc:
                        row.update(orc)
                    if extra:
                        row.update(extra)
                    rows.append(row)
                    nan = float("nan")
                    print(f"{r:>2}{M:>6}{Jc:>7} | {tp:>9.3f}{tt:>10.3f} | {sp['median']:>13.3f}{f_pass:>7.3f}"
                          f"{(info_p['band_mean'] if info_p['band'] else nan):>7.3f}{row['speedup_pass']:>6.2f}{row['speedup_pass_cold']:>7.2f}"
                          f" | {st['median']:>15.3f}{f_cell:>7.3f}{f_brk:>7.3f}"
                          f"{(info_t['band_mean'] if info_t['band'] else nan):>7.3f}{row['speedup_tiered']:>6.2f}{row['speedup_tiered_cold']:>7.2f}"
                          f" | {sc['median']:>20.3f}{row['speedup_cells']:>6.2f}{row['speedup_cells_cold']:>7.2f}")
    fast.set_threads(max(a.threads))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--casdatasets", required=True)
    ap.add_argument("-N", type=int, default=1_000_000)
    ap.add_argument("-J", type=int, default=2048)
    ap.add_argument("--Jgrid", type=int, nargs="+", default=[64, 512],
                    help="smaller population sizes also timed in full")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--cells", type=int, nargs="+", default=[512])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--pilot", type=int, default=256)
    ap.add_argument("--check", type=int, default=64, help="candidates checked against the NumPy reference")
    ap.add_argument("--datasets", nargs="+", default=["treasury", "catastrophe", "synthetic"],
                    choices=["treasury", "catastrophe", "synthetic"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="../results/endtoend_classification.json")
    a = ap.parse_args()
    assert_version()
    if not fast.HAVE_NUMBA:
        sys.exit("this experiment needs Numba")
    rows = []
    if "treasury" in a.datasets:
        measure("Treasury (smoothed bootstrap)", treasury_catalogue(a.casdatasets, a.N, a.seed),
                bond_books(a.J, 4, K=5, seed=104), bond_books(a.pilot, 4, K=5, seed=9104), a, rows)
    if "catastrophe" in a.datasets:
        measure("Catastrophe", catastrophe_catalogue(a.casdatasets, a.N, a.seed)[0],
                treaties(a.J, K=4, seed=0), treaties(a.pilot, K=4, seed=9000), a, rows)
    if "synthetic" in a.datasets:
        measure("Synthetic Student-t, d=8", synthetic_catalogue(a.N, 0, d=8),
                bond_books(a.J, 8, K=5, seed=108), bond_books(a.pilot, 8, K=5, seed=9108), a, rows)
    print(f"\npeak resident memory {peak_rss_gb():.1f} GB")
    dump(a.out, rows,
         dict(task="labels against a threshold fixed in advance (median exact risk of an independent pilot population)",
              sigma=f"TVaR({ALPHA})", N=a.N, J=a.J, Jgrid=a.Jgrid, repeat=a.repeat, ranks=a.ranks, cells=a.cells,
              threads=a.threads, pilot=a.pilot, datasets=a.datasets, seed=a.seed,
              seeds=dict(catalogue_real=a.seed, catalogue_synthetic=0, bond_books_treasury=104, treaties=0,
                         bond_books_synthetic=108, pilot_populations=[9104, 9000, 9108]),
              timing="every figure is the wall-clock time of one call of a procedure of certproj.screening on the "
                     "whole population of that row; preprocessing by one call of screening.prepare; nothing is scaled",
              numerics="IEEE double precision with the margin certproj.guard; no rigorous floating-point enclosure",
              peak_rss_gb=peak_rss_gb()))
