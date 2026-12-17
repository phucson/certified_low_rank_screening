"""Two real factor sets of higher dimension: shares and running times.

  yields      daily changes (basis points / 100) of the 30 zero-coupon yields
              of the Gurkaynak-Sack-Wright curve, Federal Reserve Board,
              feds200628.csv, columns SVENY01..SVENY30.  The curve is fitted
              (Svensson), so its daily changes are close to low rank by
              construction.
  industries  daily returns (percent, value weighted) of the 49 US industry
              portfolios of the Kenneth R. French data library.

Shares: the catalogue is the observed days, each used once; nothing is
resampled or smoothed.  Threshold: median of the exact values.
Times: N scenarios from the smoothed block bootstrap used for the Treasury
data of the paper, whole calls of certproj.screening, threshold as above.

Candidates hold m factors with exponential weights; each of the K pieces
keeps a held factor with probability 0.75, as in populations.bond_books.  On
yields the slope is minus weight times maturity times 100; on industries
minus weight (a long position loses when returns are negative).
"""
import argparse, hashlib, io, sys, zipfile
import numpy as np
sys.path.insert(0, "..")
from certproj import fast, screening, assert_version, dump
from certproj.certificate import Candidate
from certproj.data import smoothed_block_bootstrap, count_distinct_rows
from _timing import timed, summary, ratio, peak_rss_gb

ALPHA = 0.99


def load_yields(path):
    lines = open(path).read().splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("Date,"))
    col = [lines[h].split(",").index(f"SVENY{k:02d}") for k in range(1, 31)]
    dates, Y = [], []
    for l in lines[h + 1:]:
        c = l.split(",")
        try:
            row = [float(c[i]) for i in col]
        except (ValueError, IndexError):
            continue
        dates.append(c[0]); Y.append(row)
    Y = np.array(Y); ok = ~np.isnan(Y).any(axis=1)
    Y, dates = Y[ok], [x for x, o in zip(dates, ok) if o]
    return np.diff(Y, axis=0), dates[1], dates[-1]


def load_industries(path):
    z = zipfile.ZipFile(path)
    lines = io.TextIOWrapper(z.open(z.namelist()[0]), encoding="latin-1").read().splitlines()
    h = next(i for i, l in enumerate(lines) if "Average Value Weighted Returns -- Daily" in l) + 1
    dates, R = [], []
    for l in lines[h + 1:]:
        c = [x.strip() for x in l.split(",")]
        if len(c) != 50 or not c[0].isdigit():
            break
        dates.append(c[0]); R.append([float(x) for x in c[1:]])
    R = np.array(R); bad = (R <= -99).any(axis=1)
    first = int(np.flatnonzero(bad)[-1]) + 1 if bad.any() else 0
    return R[first:], dates[first], dates[-1]


def books(J, m, K, seed, scale):
    rng, d, out = np.random.default_rng(seed), len(scale), []
    for _ in range(J):
        S = rng.choice(d, size=m, replace=False)
        w = rng.exponential(size=m); w /= w.sum()
        b = np.zeros((K, d)); b[:, S] = -(w * scale[S]) * (rng.random((K, m)) < 0.75)
        out.append(Candidate(rng.normal(scale=0.5, size=K) * scale.mean() / 385.0, b))
    return out


def shares(name, F, cands, a, rows, m):
    A, B = fast.stack(cands); F = np.ascontiguousarray(F)
    P0 = screening.prepare(F, ALPHA)
    val = fast.exact_tvar_all(P0.Ft, A, B, ALPHA); tau = float(np.median(val))
    ev = np.sort(np.linalg.eigvalsh(np.cov(F.T)))[::-1]; pc = np.cumsum(ev) / ev.sum()
    lab0 = np.sign(val - tau)
    for r in a.ranks:
        P = screening.prepare(F, ALPHA, r, cells=a.cells)
        At, Bt, gam = screening.project_candidates(P, A, B)
        sur, half = fast.exact_tvar_all(P.Zt, At, Bt, ALPHA), gam * P.Ce
        assert np.all(np.abs(sur - val) <= half + 1e-9 * (1 + np.abs(val))), "bracket violated"
        lb, ub = P.tier.bounds_stacked(A, B, P.g, ALPHA, "vertex")
        tol = 1e-9 * (1 + np.abs(val)); assert np.all(lb <= val + tol) and np.all(ub >= val - tol), "cell bound violated"
        f = float(np.mean((sur + half < tau) | (sur - half > tau))); fc = float(np.mean((ub < tau) | (lb > tau)))
        l1, info = screening.classify_tiered(P, A, B, tau); l2, _ = screening.classify_exact(P0, A, B, tau)
        assert np.array_equal(l1, l2), "labels differ"
        rows.append(dict(kind="shares", dataset=name, N=len(F), d=F.shape[1], held=m, K=A.shape[1], J=len(A), rank=r, cells=a.cells,
                         variance=float(pc[r - 1]), bracket=f, cell=fc, median_half_width=float(np.median(half / np.abs(val))),
                         band_mean=info.get("band_mean")))
        print(f"  {name:<11} m={m:<3} r={r}: variance {pc[r-1]:.3f}  bracket {f:.3f}  cells {fc:.3f}  band {info.get('band_mean', float('nan')):.3f}", flush=True)


def times(name, F, cands, a, rows, m):
    A, B = fast.stack(cands); J, K = A.shape
    for th in a.threads:
        fast.set_threads(max(a.threads))
        tau = float(np.median(fast.exact_tvar_all(np.ascontiguousarray(F.T), A[:1000], B[:1000], ALPHA)))
        fast.set_threads(th)
        tp, P0 = timed(lambda: screening.prepare(F, ALPHA), a.repeat)
        screening.classify_exact(P0, A[:2], B[:2], tau)
        te, (lab, _) = timed(lambda: screening.classify_exact(P0, A, B, tau), a.repeat)
        e, e0 = summary(te)["median"], summary(tp)["median"]
        print(f"  {name} m={m} N={len(F):,} d={F.shape[1]} K={K} J={J:,} {th} thread(s): exact {e:.2f} s", flush=True)
        for r in a.ranks_time:
            tq, P = timed(lambda: screening.prepare(F, ALPHA, r, cells=a.cells), a.repeat)
            for key, fn in (("cells then exact", screening.classify_cells), ("full screen", screening.classify_tiered)):
                fn(P, A[:2], B[:2], tau)
                ts, (l2, info) = timed(lambda: fn(P, A, B, tau), a.repeat)
                assert np.array_equal(lab, l2), "labels differ"
                t, q = summary(ts)["median"], summary(tq)["median"]
                rows.append(dict(kind="times", dataset=name, N=len(F), d=F.shape[1], held=m, K=K, J=J, rank=r, threads=th, procedure=key,
                                 exact=summary(te), prep_exact=summary(tp), prep=summary(tq), time=summary(ts),
                                 speedup=ratio(e, t), speedup_cold=ratio(e + e0, t + q), cells_share=info["cells"] / J))
                print(f"     r={r} {key:<17} {t:7.2f} s  x {e / t:5.2f}  with preprocessing {(e + e0) / (t + q):5.2f}  cells resolve {info['cells'] / J:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yields", required=True); ap.add_argument("--industries", required=True)
    ap.add_argument("-J", type=int, default=400); ap.add_argument("--Jtime", type=int, default=8192)
    ap.add_argument("-N", type=int, default=1_000_000)
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3, 4]); ap.add_argument("--ranks_time", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("-K", type=int, nargs="+", default=[5, 125])
    ap.add_argument("--cells", type=int, default=512); ap.add_argument("--threads", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--repeat", type=int, default=3); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--skip_times", action="store_true")
    ap.add_argument("--out", default="../results/real_highdim.json")
    a = ap.parse_args(); assert_version(); rows, meta = [], {}
    for name, (X, d0, d1), path in (("yields", load_yields(a.yields), a.yields), ("industries", load_industries(a.industries), a.industries)):
        F = X - X.mean(axis=0); n, d = F.shape
        scale = np.arange(1, 31) * 100.0 if name == "yields" else np.ones(d)
        meta[name] = dict(first=d0, last=d1, days=n, distinct=int(count_distinct_rows(F)), sha256=hashlib.sha256(open(path, "rb").read()).hexdigest())
        print(f"\n=== {name}: {meta[name]}")
        for m in (5, d // 2):
            shares(name, F, books(a.J, m, 5, 100 + m, scale), a, rows, m)
        if not a.skip_times:
            G = np.ascontiguousarray(smoothed_block_bootstrap(X, a.N, a.seed))
            for K in a.K:
                times(name, G, books(a.Jtime, d // 2, K, 200 + K, scale), a, rows, d // 2)
            del G
    dump(a.out, rows, dict(vars(a), alpha=ALPHA, data=meta, peak_rss_gb=peak_rss_gb()))
