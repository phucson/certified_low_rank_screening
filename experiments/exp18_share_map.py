"""Certified share on the real-data populations: by risk measure, by threshold
location and by rank, for the pass-based bracket and for the scenario-free cell
bounds (revision; experiments E5, E8, E11 and the corrected band column).

Populations and sizes are those of Table 2 (N = 40,000; 400 bond books with 4
and with 8 holdings on the Treasury catalogue; 300 treaties on the catastrophe
catalogue), so the pass-based share for TVaR(0.99) at the median reproduces the
column `f` of Table 2.  Reported:

  A  by measure and rank, threshold at the population median: share certified
     by the bracket, share certified by the cell bounds, tightness of the
     bracket (median |true - surrogate| / half-width);
  B  for TVaR(0.99), by threshold quantile (0.1 ... 0.9) and rank;
  C  for TVaR(0.99) at the median: band fraction (median over candidates, mean
     over candidates, mean over the unresolved candidates, which is what the
     cost of the banded fallback depends on) and the gamma-diagnostic with
     pilots of 10, 30 and 100 surrogate values (mean and s.d. over 200 pilots).

Every bracket and every cell bound is asserted against the exact value.
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import (Projection, FAMILIES, weights, CellTier, fast,
                      certified_band, tail_count, assert_version, dump)
from certproj.data import treasury_catalogue, catastrophe_catalogue
from certproj.populations import bond_books, treaties

MEASURES = ["TVaR(0.99)", "TVaR(0.95)", "dual-power 2", "dual-power 6", "PH 1.5", "Wang 0.5"]
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
RANKS = [1, 2, 3, 4]
PILOTS = [10, 30, 100]


def alpha_of(name):
    return float(name[5:-1]) if name.startswith("TVaR(") else None


def exact(Xt, A, B, g, alpha, w):
    return fast.exact_tvar_all(Xt, A, B, alpha) if alpha is not None else fast.exact_spectral_all(Xt, A, B, w)


def run(name, F, cands, a, rows):
    N, d = F.shape
    Ft = np.ascontiguousarray(F.T)
    A, B = fast.stack(cands)
    J = len(cands)
    rng = np.random.default_rng(a.seed)
    true = {m: exact(Ft, A, B, FAMILIES[m], alpha_of(m), weights(N, FAMILIES[m])) for m in MEASURES}
    out = {}
    for r in RANKS:
        proj = Projection(F, r)
        tier = CellTier(proj, a.cells)
        Zt = np.ascontiguousarray(proj.z.T)
        Bt = np.ascontiguousarray(B @ proj.U); At = np.ascontiguousarray(A + B @ proj.mu)
        gam = np.linalg.norm(B - Bt @ proj.U.T, axis=2).max(axis=1)
        for m in MEASURES:
            g = FAMILIES[m]; al = alpha_of(m); w = weights(N, g)
            t = true[m]; sc = 1e-9 * (1 + np.abs(t))
            Ce = proj.constant(g); half = gam * Ce
            surr = exact(Zt, At, Bt, g, al, w)
            lb, ub = tier.bounds(cands, g, alpha=al, upper="best")
            assert np.all(np.abs(t - surr) <= half + sc), "bracket violated"
            assert np.all(lb <= t + sc) and np.all(ub >= t - sc), "cell bound violated"
            for q in QUANTILES:
                tau = float(np.quantile(t, q))
                und_p = ~((surr + half < tau) | (surr - half > tau))
                und_c = ~((ub < tau) | (lb > tau))
                row = dict(dataset=name, measure=m, r=r, quantile=q, J=J, N=N, cells=tier.M,
                           share_pass=float(1 - und_p.mean()), share_cells=float(1 - und_c.mean()),
                           tightness=float(np.median(np.abs(t - surr) / np.maximum(half, 1e-300))),
                           width_ratio=float(np.median((ub - lb) / np.maximum(2 * half, 1e-300))))
                if m == "TVaR(0.99)" and q == 0.5:
                    mtail = tail_count(N, al)
                    band = np.array([certified_band(proj.surrogate(c), gj * proj.enorm, mtail).mean()
                                     for c, gj in zip(cands, gam)])
                    row.update(band_median=float(np.median(band)), band_mean=float(band.mean()),
                               band_mean_unresolved=float(band[und_p].mean()) if und_p.any() else 0.0)
                    for n_p in PILOTS:
                        pred = [np.mean([(gam < abs(surr[i] - tau) / Ce).mean()
                                         for i in rng.choice(J, size=n_p, replace=False)])
                                for _ in range(200)]
                        row[f"predicted_{n_p}"] = float(np.mean(pred)); row[f"predicted_sd_{n_p}"] = float(np.std(pred))
                rows.append(row); out[(m, r, q)] = row

    print(f"\n=== {name}: N={N:,}, d={d}, J={J}, {a.cells} cells")
    print("A  threshold at the median: certified share, bracket / cell bounds  (tightness of the bracket)")
    print(f"{'measure':>14}" + "".join(f"{'r=' + str(r):>26}" for r in RANKS))
    for m in MEASURES:
        print(f"{m:>14}" + "".join(
            f"{out[(m, r, 0.5)]['share_pass']:>10.3f} /{out[(m, r, 0.5)]['share_cells']:>6.3f} ({out[(m, r, 0.5)]['tightness']:.3f})"
            for r in RANKS))
    print("B  TVaR(0.99) by threshold quantile: certified share, bracket / cell bounds")
    print(f"{'quantile':>14}" + "".join(f"{'r=' + str(r):>18}" for r in RANKS))
    for q in QUANTILES:
        print(f"{q:>14.1f}" + "".join(
            f"{out[('TVaR(0.99)', r, q)]['share_pass']:>10.3f} /{out[('TVaR(0.99)', r, q)]['share_cells']:>6.3f}"
            for r in RANKS))
    print("C  TVaR(0.99) at the median: band fraction and gamma-diagnostic")
    print(f"{'r':>3}{'share':>8}{'band med':>10}{'band mean':>11}{'unresolved':>12} |"
          + "".join(f"{'pilot ' + str(n_p):>18}" for n_p in PILOTS))
    for r in RANKS:
        o = out[("TVaR(0.99)", r, 0.5)]
        print(f"{r:>3}{o['share_pass']:>8.3f}{o['band_median']:>10.4f}{o['band_mean']:>11.4f}{o['band_mean_unresolved']:>12.4f} |"
              + "".join(f"{o[f'predicted_{n_p}']:>10.3f} +-{o[f'predicted_sd_{n_p}']:>5.3f}" for n_p in PILOTS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--casdatasets", required=True)
    ap.add_argument("-N", type=int, default=40_000)
    ap.add_argument("--cells", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="../results/share_map.json")
    a = ap.parse_args()
    assert_version()
    if not fast.HAVE_NUMBA:
        sys.exit("this experiment needs Numba")
    rows = []
    Ftr = treasury_catalogue(a.casdatasets, a.N, a.seed)
    run("Treasury, m=4", Ftr, bond_books(400, 4, K=5, seed=104), a, rows)
    run("Treasury, m=8", Ftr, bond_books(400, 8, K=5, seed=108), a, rows)
    run("Catastrophe", catastrophe_catalogue(a.casdatasets, a.N, a.seed)[0], treaties(300, K=4, seed=0), a, rows)
    dump(a.out, rows, dict(N=a.N, cells=a.cells, seed=a.seed, measures=MEASURES, quantiles=QUANTILES,
                           ranks=RANKS, pilots=PILOTS, pilot_draws=200,
                           thresholds="quantiles of the exact values of the population",
                           populations="as in Table 2",
                           population_seeds={"Treasury, m=4": 104, "Treasury, m=8": 108, "Catastrophe": 0}))
