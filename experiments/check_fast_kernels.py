"""Checks of the compiled kernels (certproj.fast) and the cell bounds (certproj.cells).

K1  compiled exact TVaR and exact spectral risk against the NumPy reference
    rho(c.evaluate(F), weights(N, g)).
K2  compiled cell bounds against the per-candidate NumPy reference.
K3  validity: lower <= exact <= upper for every candidate, measure, rank and
    partition size, with both upper bounds; and two controls that must fail
    (quantised bound without its C^q term; vertex bound with product weights
    evaluated at the cell centroid, on a built instance).
Prints only; writes nothing.  Run from experiments/:
    python3 check_fast_kernels.py --casdatasets ../CASdatasets
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import Projection, FAMILIES, weights, rho, CellTier, rho_atoms, fast
from certproj.data import catastrophe_catalogue, treasury_catalogue, synthetic_catalogue
from certproj.populations import bond_books, treaties

ap = argparse.ArgumentParser()
ap.add_argument("--casdatasets", required=True)
ap.add_argument("-N", type=int, default=60_000)
ap.add_argument("-B", type=int, default=120)
a = ap.parse_args()
assert fast.HAVE_NUMBA, "Numba not available"

SETS = [("Treasury (smoothed)", treasury_catalogue(a.casdatasets, a.N, 1), bond_books(a.B, 4, K=5, seed=104)),
        ("Catastrophe", catastrophe_catalogue(a.casdatasets, a.N, 1)[0], treaties(a.B, K=4, seed=0)),
        ("Synthetic d=8", synthetic_catalogue(a.N, 0, d=8), bond_books(a.B, 8, K=5, seed=108))]
MEAS = [("TVaR(0.99)", 0.99), ("TVaR(0.95)", 0.95), ("dual-power 2", None), ("PH 1.5", None), ("Wang 0.5", None)]
worst = dict(k1=0.0, k2=0.0); viol = 0; checks = 0; c1 = c2 = n1 = n2 = 0; k4 = n4 = 0

for name, F, cands in SETS:
    N = len(F); Ft = np.ascontiguousarray(F.T); A, B = fast.stack(cands)
    exact = {}
    for mname, alpha in MEAS:
        g = FAMILIES[mname]; w = weights(N, g)
        ref = np.array([rho(c.evaluate(F), w) for c in cands])
        got = fast.exact_spectral_all(Ft, A, B, w)
        worst["k1"] = max(worst["k1"], np.max(np.abs(got - ref) / (1 + np.abs(ref))))
        if alpha is not None:
            got = fast.exact_tvar_all(Ft, A, B, alpha)
            worst["k1"] = max(worst["k1"], np.max(np.abs(got - ref) / (1 + np.abs(ref))))
        exact[mname] = ref
    for r in (1, 2, 3):
        proj = Projection(F, r)
        for M in (64, 1024):
            tier = CellTier(proj, M)
            assert abs(tier.mass.sum() - 1) < 1e-12 and abs(tier.W.sum() - 1) < 1e-9
            # K4: compiled partition and cell statistics against the NumPy reference
            ref = CellTier(proj, M, compiled=False); n4 += 1
            k4 += int(not (np.array_equal(ref.label, tier.label) and np.array_equal(ref.mass, tier.mass)
                           and np.array_equal(ref.Fbar, tier.Fbar) and np.array_equal(ref.V, tier.V)
                           and np.array_equal(ref.W, tier.W) and np.array_equal(ref._qnorm, tier._qnorm)))
            for mname, alpha in MEAS:
                g = FAMILIES[mname]; ex = exact[mname]; sc = 1e-9 * (1 + np.abs(ex))
                lb, uv = tier.bounds(cands, g, alpha=alpha, upper="vertex")
                _, uq = tier.bounds(cands, g, alpha=alpha, upper="quantised")
                for j in range(0, len(cands), 17):                    # K2 on a subsample
                    c = cands[j]
                    for x, y in ((lb[j], tier.lower(c, g)), (uv[j], tier.upper_vertex(c, g)), (uq[j], tier.upper_quantised(c, g))):
                        worst["k2"] = max(worst["k2"], abs(x - y) / (1 + abs(y)))
                viol += int(np.sum(lb > ex + sc) + np.sum(uv < ex - sc) + np.sum(uq < ex - sc)); checks += 3 * len(cands)
                # controls
                Ce, Cq = tier.constants(g)
                Lt = np.array([np.linalg.norm(c.b @ proj.U, axis=1).max() for c in cands])
                c1 += int(np.sum(uq - Lt * Cq < ex - sc)); n1 += len(cands)
                if r >= 2:
                    for j in range(0, len(cands), 5):
                        c = cands[j]; at, bt, gam, _ = tier._surrogate_data(c)
                        # product-form weights at the cell centroid instead of scenario-averaged weights
                        lab = tier.label; z = proj.z; order = np.argsort(lab, kind="stable")
                        st = np.concatenate([[0], np.cumsum(np.bincount(lab))[:-1]])
                        lo = np.minimum.reduceat(z[order], st, axis=0); hi = np.maximum.reduceat(z[order], st, axis=0)
                        tt = (tier.zbar - lo) / np.where(hi > lo, hi - lo, 1.0); V = []; W = []
                        for code in range(2 ** r):
                            eta = np.array([(code >> k) & 1 for k in range(r)])
                            V.append(lo + eta * (hi - lo)); W.append(tier.mass * np.prod(np.where(eta[None, :] == 1, tt, 1 - tt), axis=1))
                        V = np.concatenate(V); W = np.concatenate(W)
                        bad = rho_atoms((at + V @ bt.T).max(1), W, g)[0] + gam * Ce
                        c2 += int(bad < ex[j] - sc[j]); n2 += 1
    print(f"{name:<22} N={N:,} d={F.shape[1]} B={len(cands)}: done")

print(f"K1  compiled exact against NumPy reference: largest relative difference {worst['k1']:.1e}")
print(f"K2  compiled cell bounds against NumPy reference: largest relative difference {worst['k2']:.1e}")
print(f"K4  compiled partition and cell statistics against NumPy reference: {k4} of {n4} partitions differ (labels, masses, means, corners, weights compared bit for bit)")
print(f"K3  bound violations: {viol} in {checks:,} checks")
print(f"    control, quantised bound without the C^q term: {c1} violations in {n1:,} (must be > 0)")
print(f"    control, vertex bound with product weights at the centroid, on the catalogues: {c2} violations in {n2:,} (informative)")
# The same control on an instance built to break it: F = (t, t, 0) with t = +1 for 2% of the rows and -1 otherwise,
# one cell, loss max(F1 + F2, -2), no residual.
q = 0.02; t = np.where(np.arange(1000) < 20, 1.0, -1.0); Fd = np.column_stack([t, t, np.zeros_like(t)])
pd = Projection(Fd, 2, U=np.eye(3)[:, :2]); td = CellTier(pd, 1, label=np.zeros(len(t), dtype=np.int64))
from certproj import Candidate
cd = Candidate(np.array([0.0, -2.0]), np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])); c3 = 0
for mname, _ in MEAS:
    g = FAMILIES[mname]; ex = rho(cd.evaluate(Fd), weights(len(t), g)); good = td.upper_vertex(cd, g)
    prod = rho_atoms(np.array([2.0, 0.0, 0.0, -2.0]), np.array([q * q, q * (1 - q), q * (1 - q), (1 - q) ** 2]), g)[0]   # corners (hi,hi), mixed, mixed, (lo,lo) with product weights at the centroid
    assert good >= ex - 1e-12 and td.lower(cd, g) <= ex + 1e-12
    c3 += int(prod < ex - 1e-9)
print(f"    same control on a built instance (comonotone coordinates in one cell): {c3} violations in {len(MEAS)} measures (must be > 0); "
      f"scenario-averaged weights stay valid")
assert worst["k1"] < 1e-10 and worst["k2"] < 1e-10 and viol == 0 and c1 > 0 and c3 > 0 and k4 == 0
print("all checks passed")
