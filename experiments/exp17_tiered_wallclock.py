"""Stage-wise time model of threshold screening, with fixed costs, against a
compiled exact baseline.

STATUS (16 December 2026).  This script times the stages of each procedure
separately and adds them; on one thread it times a stage on a subsample of
the candidates and scales; the threshold is the median of the exact values
of the population being labelled; and the unresolved candidates are
evaluated in full, not on their band.  Its figures are therefore modelled
estimates, not measured end-to-end times.  For TVaR it is superseded by
exp24_endtoend_classification.py, which times one call of each deployable
procedure.  It is kept because it covers the full-support measures (Wang,
proportional hazard, dual power), for which no end-to-end procedure exists
in the package yet; quote its figures as stage-wise estimates only.

Task: label every candidate as above or below a threshold tau (the population
median of the exact values), exactly.  Four ways of doing it, all timed by
actually running them:

  exact      compiled exact evaluation of every candidate
  pass       the pass-based certificate: surrogate value +- gamma C^e for every
             candidate (one O(N K r) pass each), exact evaluation of the
             unresolved ones
  cells      scenario-free cell bounds for every candidate (no pass over the
             scenarios), exact evaluation of the unresolved ones
  3-tier     cell bounds, then the pass-based certificate on the survivors,
             then exact evaluation of what is still unresolved

Reported per configuration: preprocessing time (once per catalogue: projection
and constant, measured once; partition and cell statistics, median), time of
every stage, certified shares, speed-up over `exact` without and with the
preprocessing, and the population size at which preprocessing is recovered.
Every certified label is checked against the exact value.

Run from experiments/:
    python3 exp17_tiered_wallclock.py --casdatasets ../CASdatasets
"""
import argparse, sys, time
import numpy as np
sys.path.insert(0, "..")
from certproj import (Projection, FAMILIES, weights, CellTier, fast,
                      assert_version, dump)
from certproj.data import (treasury_catalogue, catastrophe_catalogue,
                           synthetic_catalogue, count_distinct_rows)
from certproj.populations import bond_books, treaties



def alpha_of(name):
    """TVaR level if the measure is a TVaR (compiled selection path), else None."""
    return float(name[5:-1]) if name.startswith("TVaR(") else None


def med(fn, repeat):
    """(median seconds, last result) after one warm-up call."""
    out = fn()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


def exact_values(Xt, A, B, g, alpha, w):
    """Exact risk of max_t(a_t + b_t . x) over the columns of Xt."""
    if len(A) == 0:
        return np.empty(0)
    if alpha is not None:
        return fast.exact_tvar_all(Xt, A, B, alpha)
    return fast.exact_spectral_all(Xt, A, B, w)


def run(name, F, cands, a, rows):
    N, d = F.shape
    Ft = np.ascontiguousarray(F.T)
    A, B = fast.stack(cands)
    J, K = A.shape
    distinct = count_distinct_rows(F)
    print(f"\n=== {name}: N={N:,} (distinct rows {distinct:,}), d={d}, K={K}, "
          f"J={J}; seconds, median of {a.repeat}")
    for mname in a.measures:
        alpha = alpha_of(mname)
        g = FAMILIES[mname]; w = weights(N, g)
        for threads in a.threads:
            fast.set_threads(threads)
            sub = slice(0, J if threads > 1 else min(J, a.single_thread_sample))
            scale = J / (sub.stop - sub.start)
            t_exact, _ = med(lambda: exact_values(Ft, A[sub], B[sub], g, alpha, w), a.repeat)
            t_exact *= scale
            fast.set_threads(max(a.threads))
            true = exact_values(Ft, A, B, g, alpha, w)
            fast.set_threads(threads)
            tau = float(np.median(true)); sc = 1e-9 * (1 + np.abs(true))
            print(f"--- {mname}, {threads} thread(s): exact pass {t_exact:.3f} s "
                  f"({1e6 * t_exact / J:.1f} us per candidate"
                  f"{'' if scale == 1 else f', scaled from {sub.stop} candidates'})")
            print(f"{'r':>2}{'M':>6} |{'prep':>7} |{'pass: time':>11}{'share':>7}{'x':>6}{'x+prep':>8} |"
                  f"{'cells: time':>12}{'share':>7}{'x':>6}{'x+prep':>8}{'break-even J':>14} |"
                  f"{'3-tier: time':>13}{'share':>7}{'x':>6}{'x+prep':>8}")
            for r in a.ranks:
                t0 = time.perf_counter(); proj = Projection(F, r); Ce = proj.constant(g)
                t_proj = time.perf_counter() - t0
                Zt = np.ascontiguousarray(proj.z.T)
                Bt = np.ascontiguousarray(B @ proj.U); At = np.ascontiguousarray(A + B @ proj.mu)
                half = np.linalg.norm(B - Bt @ proj.U.T, axis=2).max(axis=1) * Ce

                # pass-based certificate on everybody
                def pass_all():
                    s = exact_values(Zt, At, Bt, g, alpha, w)
                    und = ~((s + half < tau) | (s - half > tau))
                    return s, und, exact_values(Ft, A[und], B[und], g, alpha, w)
                if threads > 1:
                    t_pass, (surr, und_p, fb) = med(pass_all, a.repeat)
                else:                              # one thread: time the two stages on subsamples
                    surr = exact_values(Zt, At, Bt, g, alpha, w)
                    und_p = ~((surr + half < tau) | (surr - half > tau))
                    ts, _ = med(lambda: exact_values(Zt, At[sub], Bt[sub], g, alpha, w), a.repeat)
                    t_pass = ts * scale + t_exact * und_p.mean()
                    fb = true[und_p]
                assert np.all(np.abs(true - surr) <= half + sc), "bracket violated"
                assert np.allclose(fb, true[und_p], rtol=1e-12, atol=1e-12)
                f_pass = 1.0 - und_p.mean()

                for M in a.cells:
                    def build():
                        tr = CellTier(proj, M); tr.constants(g)
                        return tr
                    t_tier, tier = med(build, a.repeat)
                    t_prep = t_proj + t_tier

                    def cells_all():
                        lb, ub = tier.bounds(cands, g, alpha=alpha, upper="best")
                        und = ~((ub < tau) | (lb > tau))
                        return lb, ub, und
                    t_b, (lb, ub, und_c) = med(cells_all, a.repeat)
                    assert np.all(lb <= true + sc) and np.all(ub >= true - sc), "cell bound violated"
                    f_cells = 1.0 - und_c.mean()
                    und3 = und_c & ~((surr + half < tau) | (surr - half > tau))
                    f3 = 1.0 - und3.mean()
                    if threads > 1:
                        t_fc, fb = med(lambda: exact_values(Ft, A[und_c], B[und_c], g, alpha, w), a.repeat)
                        assert np.allclose(fb, true[und_c], rtol=1e-12, atol=1e-12)
                        t_s3, _ = med(lambda: exact_values(Zt, At[und_c], Bt[und_c], g, alpha, w), a.repeat)
                        t_f3, _ = med(lambda: exact_values(Ft, A[und3], B[und3], g, alpha, w), a.repeat)
                    else:
                        t_fc = t_exact * und_c.mean(); t_s3 = ts * scale * und_c.mean(); t_f3 = t_exact * und3.mean()
                    t_cells = t_b + t_fc; t_3 = t_b + t_s3 + t_f3
                    save = (t_exact - t_cells) / J
                    be = t_prep / save if save > 0 else float("inf")
                    row = dict(dataset=name, measure=mname, N=N, d=d, K=K, J=J, threads=threads,
                               r=r, M=tier.M, vertices=len(tier.W), distinct_rows=distinct,
                               t_exact=t_exact, t_proj=t_proj, t_prep=t_prep,
                               t_pass=t_pass, share_pass=f_pass,
                               t_bounds=t_b, t_cells=t_cells, share_cells=f_cells,
                               t_three=t_3, share_three=f3,
                               speedup_pass=t_exact / t_pass, speedup_pass_prep=t_exact / (t_pass + t_proj),
                               speedup_cells=t_exact / t_cells, speedup_cells_prep=t_exact / (t_cells + t_prep),
                               speedup_three=t_exact / t_3, speedup_three_prep=t_exact / (t_3 + t_prep),
                               break_even_J=be, single_thread_scaled=bool(threads == 1 and scale != 1))
                    rows.append(row)
                    print(f"{r:>2}{tier.M:>6} |{t_prep:>7.2f} |{t_pass:>11.3f}{f_pass:>7.3f}{row['speedup_pass']:>6.2f}{row['speedup_pass_prep']:>8.2f} |"
                          f"{t_cells:>12.3f}{f_cells:>7.3f}{row['speedup_cells']:>6.2f}{row['speedup_cells_prep']:>8.2f}{be:>14,.0f} |"
                          f"{t_3:>13.3f}{f3:>7.3f}{row['speedup_three']:>6.2f}{row['speedup_three_prep']:>8.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--casdatasets", required=True)
    ap.add_argument("-N", type=int, default=1_000_000)
    ap.add_argument("-J", type=int, default=2048)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--cells", type=int, nargs="+", default=[512, 4096])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--single-thread-sample", type=int, default=64,
                    help="with one thread, stages are timed on this many "
                         "candidates and scaled to J")
    ap.add_argument("--measures", nargs="+", default=["TVaR(0.99)", "dual-power 2"],
                    help="names in certproj.FAMILIES; an underscore stands for a space")
    ap.add_argument("--datasets", nargs="+", default=["treasury", "catastrophe", "synthetic"],
                    choices=["treasury", "catastrophe", "synthetic"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="../results/tiered_wallclock.json")
    a = ap.parse_args()
    a.measures = [m.replace("_", " ") for m in a.measures]
    assert_version()
    if not fast.HAVE_NUMBA:
        sys.exit("this experiment needs Numba")
    rows = []
    if "treasury" in a.datasets:
        run("Treasury (smoothed bootstrap)", treasury_catalogue(a.casdatasets, a.N, a.seed),
            bond_books(a.J, 4, K=5, seed=104), a, rows)
    if "catastrophe" in a.datasets:
        run("Catastrophe", catastrophe_catalogue(a.casdatasets, a.N, a.seed)[0],
            treaties(a.J, K=4, seed=0), a, rows)
    if "synthetic" in a.datasets:
        run("Synthetic Student-t, d=8", synthetic_catalogue(a.N, 0, d=8),
            bond_books(a.J, 8, K=5, seed=108), a, rows)
    dump(a.out, rows,
         dict(task="exact threshold labels at the population median", N=a.N, J=a.J,
              repeat=a.repeat, ranks=a.ranks, cells=a.cells, threads=a.threads,
              measures=a.measures, datasets=a.datasets,
              single_thread_sample=a.single_thread_sample, seed=a.seed,
              seeds=dict(catalogue_real=a.seed, catalogue_synthetic=0,
                         bond_books_treasury=104, treaties=0, bond_books_synthetic=108),
              baseline="compiled (Numba) exact evaluation; see certproj.fast",
              note="single-thread stage times are measured on a candidate "
                   "subsample and scaled; multi-thread times are measured on "
                   "the full population"))
