"""Certified share against spectral decay, dimension and rank (revision;
experiment E6a): where low-rank screening works and where it does not.

Synthetic catalogues in dimension d with eigenvalues lambda_k proportional to
k^(-a): a = 4 is a sharply concentrated spectrum, a = 0.5 a nearly flat one.
Eigenvectors are the cosine modes over the coordinate index (a level mode, a
slope mode, a curvature mode, ...), innovations are Student-t with 6 degrees
of freedom.  Two populations of max-affine exposures with K = 5 pieces:

  sparse        each candidate loads on 4 of the d coordinates;
  diversified   each candidate loads on half of the coordinates.

For TVaR(0.99) and the threshold at the population median, per rank: share of
variance retained, share certified by the bracket, and (ranks up to 4) share
certified by the scenario-free cell bounds.  Every bracket and bound is
asserted against the exact value.
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import (Projection, FAMILIES, weights, CellTier, Candidate, fast,
                      assert_version, dump)

ALPHA = 0.99
DECAYS = [4.0, 2.0, 1.0, 0.5]
DIMS = [20, 50, 200]
RANKS = [1, 2, 3, 4, 8, 16]


def catalogue(N, d, a, seed, df=6):
    rng = np.random.default_rng(seed)
    lam = np.arange(1, d + 1, dtype=float) ** (-a)
    lam /= lam.sum()
    i = np.arange(d)[:, None]; k = np.arange(d)[None, :]
    Q = np.cos(np.pi * (i + 0.5) * k / d)
    Q /= np.linalg.norm(Q, axis=0)
    t = rng.standard_t(df, size=(N, d)) / np.sqrt(df / (df - 2.0))
    F = (t * np.sqrt(lam)) @ Q.T
    return F - F.mean(axis=0), lam


def population(J, d, m, K, seed, live_prob=0.75):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(J):
        S = rng.choice(d, size=m, replace=False)
        w = rng.exponential(size=m); w /= w.sum()
        b = np.zeros((K, d))
        for t in range(K):
            keep = rng.random(m) < live_prob
            b[t, S[keep]] = w[keep] * np.sqrt(d)
        out.append(Candidate(rng.normal(scale=0.05, size=K), b))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-N", type=int, default=100_000)
    ap.add_argument("-J", type=int, default=400)
    ap.add_argument("--cells", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="../results/spectral_decay.json")
    a = ap.parse_args()
    assert_version()
    if not fast.HAVE_NUMBA:
        sys.exit("this experiment needs Numba")
    g = FAMILIES["TVaR(0.99)"]
    rows = []
    for d in DIMS:
        pops = {"sparse": population(a.J, d, 4, 5, a.seed + 1), "diversified": population(a.J, d, d // 2, 5, a.seed + 2)}
        for decay in DECAYS:
            F, lam = catalogue(a.N, d, decay, a.seed)
            Ft = np.ascontiguousarray(F.T)
            print(f"\n=== d={d}, eigenvalues ~ k^(-{decay:g}); N={a.N:,}, J={a.J}; certified share, bracket / cell bounds")
            print(f"{'r':>3}{'var. share':>12}{'sparse':>18}{'diversified':>18}")
            true = {}
            for pname, cands in pops.items():
                A, B = fast.stack(cands)
                true[pname] = (A, B, fast.exact_tvar_all(Ft, A, B, ALPHA))
            for r in RANKS:
                if r >= d:
                    continue
                proj = Projection(F, r)
                Zt = np.ascontiguousarray(proj.z.T); Ce = proj.constant(g)
                tier = CellTier(proj, a.cells) if r <= 4 else None
                cell = {}
                for pname, cands in pops.items():
                    A, B, t = true[pname]; sc = 1e-9 * (1 + np.abs(t)); tau = float(np.median(t))
                    Bt = np.ascontiguousarray(B @ proj.U); At = np.ascontiguousarray(A + B @ proj.mu)
                    half = np.linalg.norm(B - Bt @ proj.U.T, axis=2).max(axis=1) * Ce
                    surr = fast.exact_tvar_all(Zt, At, Bt, ALPHA)
                    assert np.all(np.abs(t - surr) <= half + sc), "bracket violated"
                    row = dict(d=d, decay=decay, population=pname, r=r, N=a.N, J=a.J,
                               var_share=float(np.sort(lam)[::-1][:r].sum()),
                               share_pass=float(np.mean((surr + half < tau) | (surr - half > tau))),
                               share_cells=None)
                    if tier is not None:
                        lb, ub = tier.bounds(cands, g, alpha=ALPHA, upper="best")
                        assert np.all(lb <= t + sc) and np.all(ub >= t - sc), "cell bound violated"
                        row["share_cells"] = float(np.mean((ub < tau) | (lb > tau)))
                    rows.append(row); cell[pname] = row
                fmt = lambda o: f"{o['share_pass']:>10.3f} /" + (f"{o['share_cells']:>6.3f}" if o["share_cells"] is not None else f"{'-':>6}")
                print(f"{r:>3}{cell['sparse']['var_share']:>12.4f}{fmt(cell['sparse'])}{fmt(cell['diversified'])}")
    dump(a.out, rows, dict(N=a.N, J=a.J, cells=a.cells, seed=a.seed, sigma="TVaR(0.99)", decays=DECAYS,
                           dims=DIMS, ranks=RANKS, threshold="population median of the exact values",
                           eigenvectors="cosine modes", innovations="Student-t, 6 d.f.", K=5))
