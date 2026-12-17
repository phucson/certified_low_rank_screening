"""Limitations and rejected refinements, and the pilot-tightened certificate.

Three attempts to close the gap between worst-case sharpness and typical
conservatism, all reported because their failure localises the residual slack:

  (1) remove the coherence step by evaluating rho(Ptil +- gamma||e||) directly;
  (2) a second-moment envelope calibrated on Gaussian factors (rejected: it is
      probabilistic, and its realised coverage on real factors is erratic);
  (3) the tight envelope rho(D_j), deployed only on candidates the nominal
      bracket leaves unresolved.

Also evaluates the pilot-tightened Clopper-Pearson certificate of the
supplementary proposition, in a form that is valid as computed.  For an
unresolved candidate, a pilot of n0 scenarios drawn with replacement gives
Delta_i = P_j(F_i) - Ptil_j(z_i); q is the k-th largest |Delta_i| and pbar the
Clopper-Pearson upper limit for k - 1 exceedances in n0, so that with
probability at least 1 - delta at most nbar = floor(pbar N) scenarios of the
catalogue have |Delta| > q.  On that event, because |Delta| <= D_j pointwise
and no scenario carries more than 1 / ((1 - alpha) N) of the TVaR weight,

    TVaR(|Delta|) <= B_k = q + sum_{l <= nbar} (D_(l) - q)_+ / ((1 - alpha) N),

with D_(1) >= D_(2) >= ... the tight-envelope variable in decreasing order;
the certificate is min(B_k, rho(D_j)).  Three departures from the proposition
as printed, each needed for validity (theory audit of 16 December 2026):
the count entering Clopper-Pearson is the rank k - 1, not the number of pilot
values strictly above q (with ties, which sampling with replacement produces,
the latter exceeds the stated error level); nbar is rounded down and the sum
of the nbar largest D replaces pbar times the mean of the ceil(pbar N)
largest, which understates it; and the confidence is split over the values of
k tried as well as over candidates.  The exceedance counts k are fixed in
advance from n0 alone (`k_grid`).  The bound cannot fall below the tight
envelope unless pbar < 1 - alpha, which needs n0 > log(delta) / log(alpha):
with 1% simultaneous error over about 300 candidates and five values of k
that is n0 > 1,187, so a pilot of 200 returns the tight envelope unchanged.
The pilot sizes are therefore swept (--pilots).
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import (Projection, FAMILIES, weights, rho, screen,
                      tight_envelope, assert_version, dump)
from certproj.data import synthetic_catalogue
from certproj.populations import bond_books

ALPHA = 0.99
K_FRACTIONS = (0.1, 0.25, 0.5, 0.75)    # exceedance counts as shares of (1 - alpha) n0


def k_grid(n0):
    """Exceedance counts for a pilot of n0: 1, and the stated shares of the
    expected number of pilot points in the tail.  Fixed by n0 alone, before
    the pilot is drawn; always five slots, so the confidence split is the same
    for every pilot size."""
    return sorted({1} | {max(1, int(round(c * (1 - ALPHA) * n0))) for c in K_FRACTIONS})


def clopper_pearson_upper(k, n, delta):
    """Upper Clopper-Pearson limit for a binomial proportion."""
    from scipy.stats import beta as beta_dist
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1 - delta, k + 1, n - k))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-N", type=int, default=40_000)
    ap.add_argument("-B", type=int, default=1000)
    ap.add_argument("-r", type=int, default=2)
    ap.add_argument("--pilots", type=int, nargs="+",
                    default=[200, 1000, 2000, 5000, 10_000, 20_000])
    ap.add_argument("--conf", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert_version()

    F = synthetic_catalogue(a.N, seed=a.seed)
    cands = bond_books(a.B, m=4, K=5, seed=a.seed)
    g = FAMILIES["TVaR(0.99)"]
    proj = Projection(F, a.r)
    w = weights(a.N, g)
    Ce = proj.constant(g)
    rng = np.random.default_rng(a.seed)

    true = np.array([rho(c.evaluate(F), w) for c in cands])
    surr = np.array([rho(proj.surrogate(c), w) for c in cands])
    gam = np.array([proj.gamma(c) for c in cands])
    half = gam * Ce
    assert np.all(np.abs(true - surr) <= half + 1e-9), "BRACKET VIOLATED"

    Q = float(np.median(true))
    labels = [screen(s, h, Q) for s, h in zip(surr, half)]
    f_nom = float(np.mean([l != "undecided" for l in labels]))
    unresolved = [j for j, l in enumerate(labels) if l == "undecided"]
    print(f"synthetic population, r={a.r}, B={a.B}, N={a.N}")
    print(f"nominal certified fraction f = {f_nom:.3f}, "
          f"{len(unresolved)} unresolved\n")

    # (1) Coherence-free variant: bracket the surrogate shifted by the envelope,
    # which avoids the subadditivity step but keeps Cauchy-Schwarz.
    ratios = []
    for j in unresolved:
        d = gam[j] * proj.enorm
        hi = rho(proj.surrogate(cands[j]) + d, w)
        lo = rho(proj.surrogate(cands[j]) - d, w)
        ratios.append(half[j] / max((hi - lo) / 2, 1e-12))
    print(f"(1) coherence-free: recovers a factor "
          f"{np.min(ratios):.2f}-{np.max(ratios):.2f} "
          f"(median {np.median(ratios):.2f})")

    # (3) Tight envelope on unresolved candidates only.
    tight_h, tight_D, recert = {}, {}, 0
    for j in unresolved:
        h, D = tight_envelope(proj, cands[j], g)
        tight_h[j] = h; tight_D[j] = np.sort(D)[::-1]          # decreasing
        if screen(surr[j], h, Q) != "undecided":
            recert += 1
    gain = float(np.mean([half[j] / max(tight_h[j], 1e-12)
                          for j in unresolved]))
    f_tight = f_nom + recert / a.B
    print(f"(3) tight envelope: re-certifies {recert} of {len(unresolved)} "
          f"({recert / max(len(unresolved), 1):.1%}), lifting f from "
          f"{f_nom:.3f} to {f_tight:.3f}; mean tightening {gain:.2f}x")

    # Pilot-tightened Clopper-Pearson certificate on unresolved candidates,
    # as stated in the supplementary proposition.
    nU = max(len(unresolved), 1)
    slots = len(K_FRACTIONS) + 1
    delta = (1 - a.conf) / (nU * slots)                 # Bonferroni over candidates and over k
    n_min = int(np.floor(np.log(delta) / np.log(ALPHA))) + 1    # smallest integer n0 with ALPHA**n0 < delta
    print(f"    pilot certificate (TVaR({ALPHA}), {a.conf:.0%} simultaneous confidence over "
          f"{len(unresolved)} candidates and {slots} exceedance counts; delta = {delta:.2e}):")
    print(f"    the bound can differ from the tight envelope only if n0 >= {n_min:,}")
    print(f"    {'n0':>7}{'n0/N':>7}{'k':>20}{'active':>8}{'valid':>9}{'ratio: min':>12}{'median':>8}{'max':>7}"
          f"{'re-certified':>14}{'f':>7}")
    mtail = (1 - ALPHA) * a.N
    pilots = []
    for n0 in a.pilots:
        valid = active = recert_p = 0; ratio = []
        for j in unresolved:
            idx = rng.integers(0, a.N, size=n0)             # with replacement
            dev = np.abs(cands[j].evaluate(F[idx]) - proj.surrogate(cands[j])[idx])
            ds = np.sort(dev)[::-1]
            Dj = tight_D[j]; B = tight_h[j]
            for k in k_grid(n0):
                q = float(ds[k - 1])
                pbar = clopper_pearson_upper(k - 1, n0, delta)      # the rank, whatever the ties
                if pbar < 1 - ALPHA:
                    nbar = int(np.floor(pbar * a.N))                # at most nbar scenarios exceed q
                    Bk = q + float(np.clip(Dj[:nbar] - q, 0.0, None).sum()) / mtail
                    B = min(B, Bk)
            active += int(B < tight_h[j])
            # the certificate bounds TVaR(|Delta|), hence the deviation of the two risks
            dfull = np.abs(cands[j].evaluate(F) - proj.surrogate(cands[j]))
            valid += bool(abs(true[j] - surr[j]) <= B + 1e-9 and rho(dfull, w) <= B + 1e-9)
            ratio.append(B / max(tight_h[j], 1e-12))
            recert_p += int(screen(surr[j], B, Q) != "undecided")
        o = dict(pilot=n0, cost_fraction=n0 / a.N, k_grid=k_grid(n0), active=active, valid=valid, unresolved=len(unresolved),
                 ratio_min=float(np.min(ratio)), ratio_median=float(np.median(ratio)), ratio_max=float(np.max(ratio)),
                 recertified=recert_p, f_after=f_nom + recert_p / a.B)
        pilots.append(o)
        print(f"    {n0:>7,}{n0 / a.N:>7.3f}{','.join(map(str, k_grid(n0))):>20}{active:>8}{valid:>5}/{len(unresolved):<4}"
              f"{o['ratio_min']:>11.3f}{o['ratio_median']:>8.3f}{o['ratio_max']:>7.3f}"
              f"{recert_p:>14}{o['f_after']:>7.3f}")
    print(f"    (ratio: pilot bound over the deterministic tight envelope; active: candidates where the "
          f"pilot bound is the smaller; the tight envelope alone re-certifies {recert}, f = {f_tight:.3f})")

    rows = dict(f_nominal=f_nom, unresolved=len(unresolved),
                coherence_free_factor=[float(np.min(ratios)),
                                       float(np.max(ratios))],
                tight_recertified=recert, f_after_tight=f_tight,
                tight_mean_gain=gain, pilot=pilots, pilot_delta=delta,
                pilot_minimum_size=n_min)
    dump("../results/rejected_refinements.json", rows,
         dict(population="synthetic (S.4)", N=a.N, B=a.B, r=a.r,
              seed=a.seed, pilots=a.pilots, k_fractions=list(K_FRACTIONS), confidence=a.conf,
              sigma="TVaR(0.99)", threshold="population median"))
