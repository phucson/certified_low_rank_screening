"""Catastrophe block of the main certified-fraction table.

Same protocol and columns as the Treasury block (TVaR(0.99), threshold at the
population median, ranks 1-4, bracket and cell bounds asserted against the
exact values, band containment checked on every candidate; see the docstring
of `exp1_certified_fraction_table2.py`), on the five-peril catalogue at the design of the
main numerical study: N = 40,000 simulated events against excess-of-loss
treaties over peril subsets.

This is the adverse dataset for projection: log-scale peril correlations are
weak, so principal components capture far less variance at low rank than the
Treasury key rates do.
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import (Projection, FAMILIES, weights, rho, certified_band,
                      screen, robust_bracket, speedup_pass, iota, tail_count,
                      CellTier,
                      assert_version, dump)
from certproj.data import catastrophe_catalogue, PERILS
from certproj.populations import treaties

ALPHA, K = 0.99, 4
RADII = (0.01, 0.1)


def run(F, cands, r, g, iota_val, alpha=ALPHA, cells=512):
    proj = Projection(F, r)
    w = weights(len(F), g)
    m = tail_count(len(F), alpha)
    Ce = proj.constant(g)
    true, surr, half, band, ok, rob_ok = [], [], [], [], True, True
    for c in cands:
        P, Pt = c.evaluate(F), proj.surrogate(c)
        gam = proj.gamma(c)
        true.append(rho(P, w)); surr.append(rho(Pt, w)); half.append(gam * Ce)
        B = certified_band(Pt, gam * proj.enorm, m)
        band.append(B.mean())
        top = np.argpartition(P, len(F) - m)[len(F) - m:]
        ok &= bool(B[top].all())
        # Robust bracket, consistency only: it follows from the nominal bracket
        # and |lip(P) - lip(Ptil)| <= gamma (see exp1); not an independent test.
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
    ev = np.linalg.eigvalsh(np.cov(F, rowvar=False))[::-1]
    beta_med = float(np.median(band))
    d = F.shape[1]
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
    ap.add_argument("-B", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cells", type=int, default=512,
                    help="cells of the scenario-free tier")
    a = ap.parse_args()
    assert_version()

    F, C = catastrophe_catalogue(a.casdatasets, a.N, a.seed)
    iu = np.triu_indices(len(PERILS), 1)
    print(f"catastrophe catalogue: N={a.N}, d={F.shape[1]} perils, B={a.B}")
    print(f"log-correlation range: [{C[iu].min():+.3f}, {C[iu].max():+.3f}]")
    cands = treaties(a.B, K=K, seed=0)
    g = FAMILIES["TVaR(0.99)"]
    iota_val = iota(g)

    rows = [run(F, cands, r, g, iota_val, cells=a.cells) for r in (1, 2, 3, 4)]
    print(f"\n{'r':>3}{'var':>9}{'f':>8}{'f cell':>8}{'beta':>9}{'beta_U':>9}"
          f"{'tight':>8}{'count':>8}{'band ok':>9}")
    for o in rows:
        print(f"{o['r']:>3}{o['var_captured']:>9.4f}{o['certified']:>8.3f}"
              f"{o['certified_cells']:>8.3f}{o['band']:>9.4f}"
              f"{o['band_mean_unresolved']:>9.4f}{o['tightness']:>8.3f}"
              f"{o['count_pass']:>7.2f}x{str(o['band_correct']):>9}")
    dump("../results/table2_catastrophe.json", rows,
         dict(dataset="Australian multi-peril catalogue (auscathist)",
              sigma="TVaR(0.99)", threshold="median of true values",
              N=a.N, B=a.B, seed=a.seed, population_seed=0, cells=a.cells,
              d=F.shape[1], K=K,
              ranks=[1, 2, 3, 4], robust_radii=list(RADII),
              beta_reported="band: median across candidates; "
                            "band_mean_unresolved: mean over the candidates the bracket leaves unresolved",
              count_note="count_pass = K d / (K r + (1 - f) beta_U K d): operation count of the "
                         "pass-based screen with the surrogate pass charged to every candidate; "
                         "not a timing, see the tiered wall-clock experiment"))
