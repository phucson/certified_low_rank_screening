"""Robust screening over Wasserstein balls: certified shares of the first-order
rule (Corollary robustscreen) and of the two-sided W_2 rule (Proposition
wkdirect), and the width of the undecided strip.  TVaR(0.99), N = 40,000.

The radius is set so that the first-order (second-order) regularisation term of
the median candidate is --inflation times its nominal risk.  Thresholds: median
of the exact robust values at order one; at order two, where the exact value is
not known, the median of the interval midpoints over the population.
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import dump, Projection
from certproj.data import treasury_catalogue, catastrophe_catalogue
from certproj.populations import bond_books, treaties
ap = argparse.ArgumentParser(); ap.add_argument("--casdatasets", required=True); ap.add_argument("-N", type=int, default=40_000)
ap.add_argument("--inflation", type=float, nargs="+", default=[0.05, 0.10, 0.25]); ap.add_argument("--out", default="../results/wasserstein_rules.json"); a = ap.parse_args()
AL = 0.99; N = a.N; m = round((1 - AL) * N); assert abs(m - (1 - AL) * N) < 1e-6
top = lambda v: np.partition(v, N - m)[N - m:].mean()
iota, n2 = 1 / (1 - AL), (1 - AL) ** -0.5
cat = catastrophe_catalogue(a.casdatasets, N, 1)[0]; tr = treasury_catalogue(a.casdatasets, N, 1)
rows = []
for nm, F, C in (("Treasury m=4", tr, bond_books(400, 4, K=5, seed=104)), ("Treasury m=8", tr, bond_books(400, 8, K=5, seed=108)), ("Catastrophe", cat, treaties(300, K=4, seed=0))):
    val = np.array([top(c.evaluate(F)) for c in C]); Lam = np.array([np.linalg.norm(c.b, axis=1).max() for c in C])
    for r in (1, 2, 3, 4):
        P = Projection(F, r); Ce = top(P.enorm); Sj, h, root = [], [], []
        for c in C:
            bt = c.b @ P.U; V = P.z @ bt.T + (c.a + c.b @ P.mu); s = V.max(1); nb = np.linalg.norm(c.b, axis=1)
            act = np.where(V >= s[:, None] - 1e-11 * (1 + np.abs(s[:, None])), nb, -1.0).max(1)
            o = np.lexsort((act, s))[N - m:]                       # ties by increasing slope norm
            Sj.append(s[o].mean()); h.append(np.linalg.norm(c.b - bt @ P.U.T, axis=1).max() * Ce)
            root.append(np.sqrt((act[o] ** 2).sum() / (N * (1 - AL) ** 2)))   # A_j at k = 2
        Sj, h, A = map(np.array, (Sj, h, root)); assert np.all(np.abs(val - Sj) <= h * (1 + 1e-9)) and np.all(A <= Lam * n2 * (1 + 1e-9))
        Q0 = np.median(val); f0 = np.mean(np.abs(Sj - Q0) > h)
        for inf in a.inflation:
            r1 = inf * np.median(np.abs(val)) / (np.median(Lam) * iota); r2 = inf * np.median(np.abs(val)) / (np.median(Lam) * n2)
            R1 = val + r1 * Lam * iota; f1 = np.mean(np.abs(Sj + r1 * Lam * iota - np.median(R1)) > h)
            lo, hi = Sj - h + r2 * A, Sj + h + r2 * Lam * n2; Q2 = np.median((lo + hi) / 2); f2 = np.mean((lo > Q2) | (hi < Q2))
            ratio = (hi - lo) / (2 * h); exact = np.mean(A >= Lam * n2 * (1 - 1e-9))
            rows.append(dict(dataset=nm, rank=r, inflation=inf, rho1=r1, rho2=r2, f_nominal=f0, f_w1=f1, f_w2=f2, strip_over_nominal_median=np.median(ratio), strip_over_nominal_q90=np.quantile(ratio, .9), collapsed_share=exact))
            print(f"{nm:<13} r={r} infl {inf:.2f} | f nominal {f0:.3f} W1 {f1:.3f} W2 {f2:.3f} | W2 strip/nominal width: median {np.median(ratio):.3f} q90 {np.quantile(ratio,.9):.3f} | no widening {exact:.3f}", flush=True)
dump(a.out, [{k: v if isinstance(v, (str, int)) else float(v) for k, v in r.items()} for r in rows],
     dict(N=N, alpha=AL, inflation=a.inflation, thresholds="median of the exact robust values (order one); median of the interval midpoints (order two)"))
