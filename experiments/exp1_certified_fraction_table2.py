"""Rank ladder: certified share, band fraction and operation count by rank
(main-text table).

TVaR(0.99); threshold at the population median (the adverse case, since
candidates then cluster on it).  Asserts the bracket and the cell bounds
against the exact value of every candidate and verifies that the certified
band contains the true tail set on every candidate.

Columns: `f` is the share certified by the bracket (it needs the surrogate on
every scenario), `f cell` the share certified by the scenario-free cell
bounds, `beta` the median band fraction over all candidates and `beta_U` its
mean over the candidates the bracket leaves unresolved, which is what the
cost of the fallback depends on.  `count` is the operation-count ratio of the
pass-based screen against exact evaluation, K d / (K r + (1 - f) beta_U K d),
with the surrogate pass charged to every candidate (`certproj.cost`); it is at
most d / r.  It is a count, not a timing: the measured ratios are in the
tiered wall-clock experiment.
"""
import argparse, json, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import (Projection, FAMILIES, weights, rho, certified_band,
                      screen, robust_bracket, speedup_pass, iota, tail_count,
                      CellTier,
                      assert_version, dump)
from certproj.data import (yield_changes, treasury_catalogue,
                           count_distinct_rows, silverman_bandwidth)
from certproj.populations import bond_books

ALPHA = 0.99
RADII = (0.01, 0.1)          # radii at which the robust bracket is asserted


def run(F, cands, r, g, iota_val, alpha=ALPHA, cells=512):
    proj = Projection(F, r)
    w = weights(len(F), g)
    m = tail_count(len(F), alpha)
    Ce = proj.constant(g)
    true, surr, half, band, ok = [], [], [], [], True
    rob_ok = True
    for c in cands:
        P, Pt = c.evaluate(F), proj.surrogate(c)
        gam = proj.gamma(c)
        true.append(rho(P, w)); surr.append(rho(Pt, w)); half.append(gam * Ce)
        B = certified_band(Pt, gam * proj.enorm, m)
        band.append(B.mean())
        top = np.argpartition(P, len(F) - m)[len(F) - m:]
        ok &= bool(B[top].all())
        # Robust bracket, consistency only.  Under the closed form each robust
        # value is its nominal value plus radius * lip * iota, and
        # |lip(P) - lip(Ptil)| <= gamma always, so this inequality follows from
        # the nominal bracket asserted below.  It guards the implementation of
        # `robust_bracket`; it is not an independent test of the theorem, and
        # no worst case over a ball is computed here.
        for rad in RADII:
            hrob = robust_bracket(proj, c, g, rad, iota_val)
            dev = abs((true[-1] + rad * c.lipschitz() * iota_val)
                      - (surr[-1] + rad * proj.surrogate_lipschitz(c) * iota_val))
            rob_ok &= bool(dev <= hrob + 1e-9)
    true, surr, half = map(np.array, (true, surr, half))
    assert np.all(np.abs(true - surr) <= half + 1e-9), "BRACKET VIOLATED"
    assert rob_ok, "ROBUST BRACKET VIOLATED"
    Q = np.median(true)
    und = np.array([screen(s, h, Q) == "undecided" for s, h in zip(surr, half)])
    f = float(1.0 - und.mean())
    band = np.array(band)
    beta_unres = float(band[und].mean()) if und.any() else 0.0
    # Scenario-free cell bounds on the same projection: asserted against the
    # exact values, then screened at the same threshold.
    tier = CellTier(proj, cells)
    lb, ub = tier.bounds(cands, g, alpha=alpha, upper="best")
    sc = 1e-9 * (1 + np.abs(true))
    assert np.all(lb <= true + sc) and np.all(ub >= true - sc), "CELL BOUND VIOLATED"
    f_cells = float(np.mean((ub < Q) | (lb > Q)))
    Sig = np.cov(F, rowvar=False)
    ev = np.linalg.eigvalsh(Sig)[::-1]
    beta_med = float(np.median(band))
    K, d = cands[0].K, F.shape[1]
    return dict(r=r, certified=f, certified_cells=f_cells, cells=tier.M,
                band=beta_med, band_mean=float(np.mean(band)),
                band_mean_unresolved=beta_unres, band_correct=ok,
                var_captured=float(ev[:r].sum() / ev.sum()),
                tightness=float(np.median(np.abs(true - surr)
                                          / np.maximum(half, 1e-12))),
                count_pass=speedup_pass(K, d, r, f, beta_unres), K=K, d=d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--casdatasets", required=True)
    ap.add_argument("-N", type=int, default=40_000)
    ap.add_argument("-B", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cells", type=int, default=512,
                    help="cells of the scenario-free tier")
    ap.add_argument("--treasury-generator", choices=("smoothed", "block"),
                    default="smoothed",
                    help="smoothed: kernel-smoothed block bootstrap (distinct "
                         "rows); block: generator of the first submission "
                         "(371 distinct rows at every N)")
    ap.add_argument("--treasury-h", type=float, default=None,
                    help="kernel bandwidth in units of the sample covariance "
                         "(default: Silverman's rule)")
    a = ap.parse_args()

    assert_version()
    F_src = yield_changes(a.casdatasets)     # 371 monthly changes, 8 key rates
    F = treasury_catalogue(a.casdatasets, a.N, a.seed,
                           generator=a.treasury_generator, h=a.treasury_h)
    g = FAMILIES["TVaR(0.99)"]
    iota_val = iota(g)                       # finite for TVaR: (1-alpha)^-1
    rows = []
    ap_cells = a.cells
    print(f"{'books':>7}{'r':>3}{'var':>9}{'f':>8}{'f cell':>8}{'beta':>9}{'beta_U':>9}"
          f"{'tight':>8}{'count':>8}{'band ok':>9}")
    for m_hold in (4, 8):
        cands = bond_books(a.B, m_hold, K=5, seed=100 + m_hold)
        for r in (1, 2, 3, 4):
            o = run(F, cands, r, g, iota_val, cells=ap_cells)
            o["books"] = f"m={m_hold}"; rows.append(o)
            print(f"{o['books']:>7}{r:>3}{o['var_captured']:>9.4f}"
                  f"{o['certified']:>8.3f}{o['certified_cells']:>8.3f}"
                  f"{o['band']:>9.4f}{o['band_mean_unresolved']:>9.4f}"
                  f"{o['tightness']:>8.3f}{o['count_pass']:>7.2f}x"
                  f"{str(o['band_correct']):>9}")
    dump("../results/table2_treasury.json", rows,
         dict(dataset="US Treasury key rates (FedYieldCurve)",
              sigma="TVaR(0.99)", threshold="median of true values",
              N=a.N, B=a.B, seed=a.seed, population_seeds={"m=4": 104, "m=8": 108},
              cells=a.cells, block_length=6,
              generator=a.treasury_generator,
              bandwidth=(None if a.treasury_generator == "block" else
                         (a.treasury_h if a.treasury_h is not None else
                          silverman_bandwidth(*F_src.shape))),
              distinct_rows=count_distinct_rows(F),
              n_changes=len(F_src), d=F.shape[1], K=5,
              holdings=[4, 8], ranks=[1, 2, 3, 4],
              robust_radii=list(RADII),
              beta_reported="band: median across candidates; "
                            "band_mean_unresolved: mean over the candidates the bracket leaves unresolved",
              count_note="count_pass = K d / (K r + (1 - f) beta_U K d): operation count of the "
                         "pass-based screen with the surrogate pass charged to every candidate; "
                         "not a timing, see the tiered wall-clock experiment"))
