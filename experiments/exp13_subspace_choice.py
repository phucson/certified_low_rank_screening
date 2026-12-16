"""Choice of subspace at fixed rank, and the population features that favour it.

Three rank-r subspaces are natural, all computable before any candidate is
evaluated: U_M (leading eigenvectors of M = sum_jt b_jt b_jt'), U_F (leading
eigenvectors of Sigma_F), and U_G (leading generalised eigenvectors of the
pencil (M, Sigma_F)).  None dominates, because each trades the numerator of the
signal-to-noise ratio against its denominator differently.

Also reports what bounds any exact solution: the ratio of gamma_j(U) to the
median orthogonal slope norm, and how two population features -- sparsity and
heterogeneity of alignment -- move the certified fraction at fixed rank.

Population features.  Each feature is a paired comparison over `--reps`
independently drawn populations on one catalogue; the mean difference, its
standard error and the number of populations in which it is positive are
reported, with the first population (the one of the first submission) shown
separately.  Alignment of a candidate with the retained subspace is measured
by gamma_j(U) / L_j, the share of its steepest slope that the projection
discards.  The heterogeneous population multiplies the discarded part of
every slope of candidate j, Pi_U^perp b_jt, by one factor tau_j drawn
uniformly on [1 - spread, 1 + spread] and leaves the retained part alone, so
the alignment is dispersed across candidates while its median stays put (the
script prints both, as the control that the construction does what its name
says).  A common rescaling of all slopes of a candidate, which is what the
first submission applied, changes its scale and not its alignment.
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import (Projection, FAMILIES, weights, rho, screen,
                      assert_version, dump)
from certproj.data import synthetic_catalogue
from certproj.populations import bond_books
from certproj.certificate import Candidate

ALPHA = 0.99


def subspaces(F, cands, r):
    Sig = np.cov(F - F.mean(axis=0), rowvar=False)
    M = sum(c.b.T @ c.b for c in cands)
    UF = np.linalg.eigh(Sig)[1][:, ::-1][:, :r]
    UM = np.linalg.eigh(M)[1][:, ::-1][:, :r]
    from scipy.linalg import eigh as geigh
    UG = geigh(M, Sig)[1][:, ::-1][:, :r]
    UG, _ = np.linalg.qr(UG)                    # orthonormalise the pencil basis
    return {"U_M": UM, "U_F": UF, "U_G": UG}


def alignment(cands, U):
    """gamma_j(U) / L_j for every candidate."""
    return np.array([np.linalg.norm(c.b - (c.b @ U) @ U.T, axis=1).max()
                     / np.linalg.norm(c.b, axis=1).max() for c in cands])


def certified(F, cands, U, g):
    proj = Projection(F, U.shape[1], U=U)
    w = weights(len(F), g)
    Ce = proj.constant(g)
    true = np.array([rho(c.evaluate(F), w) for c in cands])
    surr = np.array([rho(proj.surrogate(c), w) for c in cands])
    gam = np.array([proj.gamma(c) for c in cands])
    half = gam * Ce
    assert np.all(np.abs(true - surr) <= half + 1e-9), "BRACKET VIOLATED"
    Q = float(np.median(true))
    f = float(np.mean([screen(s, h, Q) != "undecided"
                       for s, h in zip(surr, half)]))
    med = np.median([np.median(np.linalg.norm(
        c.b - (c.b @ proj.U) @ proj.U.T, axis=1)) for c in cands])
    return f, float(np.median(gam) / max(med, 1e-12))


def variant(B, d, loaded, spread, seed, U=None):
    """Bond-book-like population with controlled sparsity and, when `spread`
    is positive, alignment with the subspace `U` dispersed across candidates
    (see the module docstring).  With `spread` = 0 the population does not
    depend on `U`."""
    rng = np.random.default_rng(seed)
    dur = np.geomspace(0.25, 10.0, d)
    out = []
    for _ in range(B):
        S = rng.choice(d, size=loaded, replace=False)
        w = rng.exponential(size=loaded); w /= w.sum()
        base = np.zeros(d); base[S] = -w * dur[S] * 100.0
        tau = rng.uniform(1 - spread, 1 + spread)       # drawn also at spread 0, so the stream is the same
        b = np.zeros((5, d))
        for t in range(5):
            keep = rng.random(loaded) < 0.75
            v = np.zeros(d); v[S[keep]] = base[S[keep]]
            b[t] = v
        if spread > 0:                                  # rescale the part of each slope that U discards
            par = (b @ U) @ U.T
            b = par + tau * (b - par)
        out.append(Candidate(rng.normal(scale=0.5, size=5), b))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-N", type=int, default=40_000)
    ap.add_argument("-B", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=20,
                    help="populations per feature comparison")
    a = ap.parse_args()
    assert_version()

    F = synthetic_catalogue(a.N, seed=a.seed)
    cands = bond_books(a.B, m=4, K=5, seed=a.seed)
    g = FAMILIES["TVaR(0.99)"]

    print("subspace choice at fixed rank (synthetic population)")
    print(f"{'r':>3}{'U_M':>10}{'U_F':>10}{'U_G':>10}   best")
    rows, ratios = [], []
    for r in (1, 2, 3, 4):
        U = subspaces(F, cands, r)
        fs = {}
        for name, Ur in U.items():
            f, ratio = certified(F, cands, Ur, g)
            fs[name] = f; ratios.append(ratio)
        best = max(fs, key=fs.get)
        rows.append(dict(r=r, **fs, best=best))
        print(f"{r:>3}{fs['U_M']:>10.3f}{fs['U_F']:>10.3f}{fs['U_G']:>10.3f}"
              f"   {best}")
    print(f"\ngamma_j(U) over the median orthogonal slope norm: "
          f"[{min(ratios):.2f}, {max(ratios):.2f}]")

    # Sparsity and heterogeneity, at rank 2, d = 10: paired over populations.
    VARIANTS = [("dense (8 of 10 loaded)", 8, 0.0), ("sparse (2 of 10 loaded)", 2, 0.0),
                ("homogeneous alignment", 4, 0.0), ("heterogeneous alignment", 4, 0.6)]
    PAIRS = [("sparse - dense", "sparse (2 of 10 loaded)", "dense (8 of 10 loaded)"),
             ("heterogeneous - homogeneous", "heterogeneous alignment", "homogeneous alignment")]
    Fv = synthetic_catalogue(a.N, seed=a.seed, d=10)
    UF = np.linalg.eigh(np.cov(Fv, rowvar=False))[1][:, ::-1][:, :2]
    vals = {label: [] for label, _, _ in VARIANTS}; align = {}
    for s in range(a.reps):
        for label, loaded, spread in VARIANTS:
            cv = variant(a.B, 10, loaded, spread, seed=a.seed + s, U=UF)
            vals[label].append(certified(Fv, cv, UF, g)[0])
            if s == 0:
                al = alignment(cv, UF)
                align[label] = [float(x) for x in np.quantile(al, [0.25, 0.5, 0.75])]
    print(f"\npopulation features at r=2, d=10: {a.reps} populations of {a.B} candidates on one catalogue")
    print(f"  {'':<28}{'first':>8}{'mean':>8}{'s.d.':>8}   alignment gamma_j/L_j of the first: quartiles")
    feats = {}
    for label, _, _ in VARIANTS:
        v = np.array(vals[label]); q = align[label]
        feats[label] = dict(first=float(v[0]), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                            values=[float(x) for x in v], alignment_quartiles_first=q)
        print(f"  {label:<28}{v[0]:>8.3f}{v.mean():>8.3f}{feats[label]['sd']:>8.3f}   {q[0]:.3f}  {q[1]:.3f}  {q[2]:.3f}")
    print("  paired differences in f over the populations: mean, standard error, populations with a positive difference")
    diffs = {}
    for name, hi, lo in PAIRS:
        dv = np.array(vals[hi]) - np.array(vals[lo])
        se = float(dv.std(ddof=1) / np.sqrt(len(dv))) if len(dv) > 1 else float("nan")
        diffs[name] = dict(mean=float(dv.mean()), se=se, positive=int((dv > 0).sum()), n=len(dv),
                           first=float(dv[0]))
        print(f"  {name:<28}{dv.mean():>+8.3f}  +-{se:.3f}   {int((dv > 0).sum())} of {len(dv)}   (first: {dv[0]:+.3f})")

    dump("../results/subspace_and_population.json",
         dict(subspace_by_rank=rows,
              gamma_ratio_range=[min(ratios), max(ratios)],
              population_features=feats, population_differences=diffs),
         dict(population="synthetic (S.4)", N=a.N, B=a.B, seed=a.seed,
              population_seeds=f"{a.seed} .. {a.seed + a.reps - 1}", reps=a.reps,
              heterogeneity="discarded part of every slope times tau_j ~ U(0.4, 1.6); retained part unchanged",
              sigma="TVaR(0.99)", threshold="population median"))
