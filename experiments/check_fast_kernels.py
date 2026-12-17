"""Checks of the compiled kernels (certproj.fast) and the cell bounds (certproj.cells).

K1  compiled exact TVaR and exact spectral risk against the NumPy reference
    rho(c.evaluate(F), weights(N, g)).
K2  compiled cell bounds against the per-candidate NumPy reference.
K3  validity: lower <= exact <= upper for every candidate, measure, rank and
    partition size, with both upper bounds; and two controls that must fail
    (quantised bound without its C^q term; vertex bound with product weights
    evaluated at the cell centroid, on a built instance).
K4  compiled partition and cell statistics against the NumPy reference.
K5  regressions for the defects of the code audit of 15 December 2026: atoms of
    zero mass in the weighted TVaR kernel; cell constants requested with
    temporary distortion objects; the tail count at integer tail masses;
    lp_norm by quadrature against the closed forms; the allocation guard.
K6  compiled band fraction against certificate.certified_band.
K7  findings of the independent audit, and the end-to-end procedures.
K8  many pieces: the matrix-product route and the removal of surrogate pieces.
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
# K5: regressions
from certproj import tail_count, lp_norm, tvar, dual_power, proportional_hazard, wang
rng = np.random.default_rng(5); k5 = n5 = 0
for n in (3, 12, 13, 200):                                            # atoms of zero mass
    for _ in range(25):
        X = rng.normal(size=(n, 2)); p = rng.random(n); p[rng.random(n) < 0.3] = 0.0; p[-1] += 1e-3; p /= p.sum()
        cs = [Candidate(rng.normal(size=3), rng.normal(size=(3, 2))) for _ in range(4)]; Aa, Ba = fast.stack(cs)
        V = np.stack([c.evaluate(X) for c in cs])
        for al in (0.5, 0.9, 0.99):
            n5 += 1; k5 += int(not np.allclose(fast.tvar_atoms_all(np.ascontiguousarray(X.T), p, Aa, Ba, al), rho_atoms(V, p, tvar(al)), rtol=1e-11, atol=1e-11))
for _ in range(20):                                                   # constants of temporary distortions (last tier of the loop above)
    tier.constants(tvar(0.5)); n5 += 1
    k5 += int(abs(tier.constants(tvar(0.99))[0] - rho(proj.enorm, weights(proj.N, tvar(0.99)))) > 1e-12)
n5 += 1; k5 += int([tail_count(n, 0.99) for n in (20_000, 40_000, 100_000, 1_000_000)] != [200, 400, 1000, 10_000])
from fractions import Fraction; import math                            # tail count against exact arithmetic, up to n = 10^9
for al in ("0.3", "0.5", "0.85", "0.9", "0.95", "0.97", "0.975", "0.99", "0.995", "0.999"):
    for n in (1, 7, 48, 260, 12_345, 400_001, 10 ** 7, 5 * 10 ** 7, 10 ** 8, 10 ** 9):
        n5 += 1; k5 += int(tail_count(n, float(al)) != max(math.ceil((1 - Fraction(al)) * n), 1))
class _Unhashable:                                                    # a distortion that cannot be a dictionary key
    __hash__ = None
    def __call__(self, s): return np.minimum(s / 0.01, 1.0)
n5 += 1; k5 += int(abs(tier.constants(_Unhashable())[0] - rho(proj.enorm, weights(proj.N, tvar(0.99)))) > 1e-12)
for g, k in ((tvar(0.99), 2.0), (tvar(0.999), 2.0), (dual_power(6), 2.0), (proportional_hazard(3), 4.0), (proportional_hazard(3), 3.1), (wang(0.5), 2.0)):
    n5 += 1; k5 += int(not abs(lp_norm(g, k / (k - 1), closed=False) / lp_norm(g, k / (k - 1)) - 1) < 1e-6)
n5 += 1; k5 += int(np.isfinite(lp_norm(proportional_hazard(3), 1.5, closed=False)))      # k = gamma: divergent
n5 += 1
try:
    CellTier(Projection(rng.normal(size=(500, 24)), 20), 4096); k5 += 1
except ValueError:
    pass
small = CellTier(proj, 1024, max_gb=0.002)                            # sorted route in chunks of a few candidates: same values
for mname, alpha in MEAS:
    if alpha is None:
        n5 += 1; k5 += int(not all(np.array_equal(x, y) for x, y in zip(small.bounds(cands, FAMILIES[mname], upper="best"),
                                                                        tier.bounds(cands, FAMILIES[mname], upper="best"))))
# K6: compiled band fraction against certificate.certified_band (last catalogue of the loop above)
from certproj import certified_band
k6 = n6 = 0; worst6 = 0.0
for r6 in (1, 3):
    p6 = Projection(F, r6); Z6 = np.ascontiguousarray(p6.z.T); B6 = np.ascontiguousarray(B @ p6.U); A6 = np.ascontiguousarray(A + B @ p6.mu)
    g6 = np.linalg.norm(B - B6 @ p6.U.T, axis=2).max(axis=1)
    for al in (0.9, 0.99, 0.999):
        m6 = tail_count(N, al); got = fast.band_fraction_all(Z6, p6.enorm, A6, B6, g6, m6)
        ref = np.array([certified_band(p6.surrogate(c), gj * p6.enorm, m6).mean() for c, gj in zip(cands, g6)])
        n6 += len(cands); worst6 = max(worst6, float(np.abs(got - ref).max()) * N); k6 += int(np.sum(np.abs(got - ref) * N > 2.5))
print(f"K6  compiled band fraction against the NumPy reference: {k6} of {n6} candidates differ by more than 2 scenarios "
      f"(largest difference {worst6:.0f} of {N:,} scenarios; the two evaluate the surrogate in a different order of summation)")
print(f"K5  regressions (zero-mass atoms, constants of temporary distortions, tail count up to n = 10^9, unhashable distortion, lp_norm by quadrature, allocation guard, chunked sorted route): {k5} failures in {n5} checks")

# K7: findings of the independent audit of 16 December 2026, and the end-to-end procedures built on them
from fractions import Fraction as _Fr
from certproj import tail_split, screening, CellMeanTier, bracket, rho as _rho, weights as _weights, Candidate as _Cand
from certproj import tvar as _tvar, wang as _wang, dual_power as _dp, proportional_hazard as _ph
k7 = n7 = 0; rng7 = np.random.default_rng(7)
F2 = np.array([[-1., 0.], [1., 0.]])
n7 += 1                                                               # a basis that is not orthonormal must be refused
try:
    Projection(F2, 1, U=np.array([[np.sqrt(.5)], [0.]])); k7 += 1
except ValueError:
    pass
n7 += 3
k7 += int(tail_split(10, .899999999999)[0] != 2) + int(tail_split(40_000, .99) != (400, 400.0))
k7 += int(fast.exact_tvar_all(np.array([[1., 2.]]), np.array([[0.]]), np.array([[[1.]]]), .99999999999)[0] != 2.0)
gw = _wang(.5); n7 += 2; k7 += int(float(gw(0.0)) != 0.0 or float(gw(1.0)) != 1.0) + int(abs(float(_weights(100, gw).sum()) - 1) > 1e-15)
for fam, par in ((_tvar, 1.0), (_tvar, -0.1), (_dp, 0.5), (_ph, 0.5), (_wang, -1.0)):   # non-coherent parameters refused
    n7 += 1
    try:
        fam(par); k7 += 1
    except ValueError:
        pass
for n in (1, 2, 7, 10, 97, 1000, 40_000):                             # counts, weights and kernel against exact rationals
    for al in ("0", "0.5", "0.9", "0.99", "0.999", "0.899999999999", "0.900000000001", "0.99999999999", "0.857142857142857"):
        m, t = tail_split(n, float(al)); T = (1 - _Fr(al)) * n
        x = rng7.normal(size=n) * 10; xs = np.sort(x)[::-1]
        ref = float((sum(_Fr(float(v)) for v in xs[:m - 1]) + (T - (m - 1)) * _Fr(float(xs[m - 1]))) / T)
        v1 = _rho(x, _weights(n, _tvar(float(al))))
        v2 = fast.exact_tvar_all(np.ascontiguousarray(x[None, :]), np.array([[0.]]), np.array([[[1.]]]), float(al))[0]
        n7 += 3; k7 += int(m != math.ceil(T)) + int(abs(v1 - ref) > 1e-12 * (1 + abs(ref))) + int(abs(v2 - ref) > 1e-12 * (1 + abs(ref)))
c7 = 0
for trial in range(24):                                               # band evaluator and procedures against the reference
    N7 = int(rng7.choice([500, 3000, 20_000])); d7 = int(rng7.integers(2, 9)); r7 = int(rng7.integers(1, d7)); K7 = int(rng7.integers(1, 6)); J7 = 40
    al = float(rng7.choice([0.9, 0.95, 0.99, 0.999]))
    F7 = rng7.normal(size=(N7, d7)) * np.linspace(3, 0.2, d7)
    if trial % 5 == 0:
        F7 = np.round(F7)                                             # ties
    A7 = rng7.normal(size=(J7, K7)) * 0.3; B7 = rng7.normal(size=(J7, K7, d7)) * (rng7.random((J7, K7, d7)) < 0.6)
    P7 = screening.prepare(F7, al, r7, cells=32); Pm7 = screening.prepare(F7, al, r7, cells=32, upper=False)
    ref = np.array([_rho(_Cand(A7[j], B7[j]).evaluate(F7), _weights(N7, _tvar(al))) for j in range(J7)])
    At7, Bt7, g7 = screening.project_candidates(P7, A7, B7)
    val, _ = fast.band_tvar_all(P7.F, P7.Zt, P7.proj.enorm, A7, B7, At7, Bt7, g7, al)
    n7 += J7; k7 += int(np.sum(np.abs(val - ref) > 1e-10 * (1 + np.abs(ref))))
    for mult in (3.0, 1e3):                                           # inflated radii: wide bands, both evaluation routes
        vw, nw = fast.band_tvar_all(P7.F, P7.Zt, P7.proj.enorm, A7, B7, At7, Bt7, mult * g7, al)
        n7 += J7; k7 += int(np.sum(np.abs(vw - ref) > 1e-10 * (1 + np.abs(ref))))
        wide7 = globals().get("wide7", 0) + int(np.sum(2 * nw > N7)); gath7 = globals().get("gath7", 0) + int(np.sum(2 * nw <= N7))
    valc, _ = fast.band_tvar_all(P7.F, P7.Zt, P7.proj.enorm, A7, B7, At7, Bt7, 0.02 * g7, al)   # control: band from 2% of the radius
    c7 += int(np.sum(np.abs(valc - ref) > 1e-10 * (1 + np.abs(ref))))
    for tau in (float(np.median(ref)), float(np.quantile(ref, 0.1)), float(ref[0])):
        for fn in (screening.classify_exact, screening.classify_pass, screening.classify_tiered, screening.classify_cells):
            lab, _ = fn(P7, A7, B7, tau); n7 += J7
            k7 += int(np.sum((lab != 0) & (lab != np.sign(ref - tau))) + np.sum((lab == 0) & (np.abs(ref - tau) > 1e-6 * (1 + abs(tau)))))
    for fn, PP in ((screening.select_exact, P7), (screening.select_bracket, P7), (screening.select_cells, P7), (screening.select_cells, Pm7)):
        j, v, _ = fn(PP, A7, B7) if fn is screening.select_exact else fn(PP, A7, B7, batch=int(rng7.choice([1, 4, 64])))
        n7 += 1; k7 += int(abs(v - ref.min()) > 1e-10 * (1 + abs(ref.min())) or abs(ref[j] - ref.min()) > 1e-10 * (1 + abs(ref.min())))
    lm = Pm7.mean_tier.lower_stacked(A7, B7, Pm7.g, al); lf = P7.tier.bounds_stacked(A7, B7, P7.g, al, None)[0]
    n7 += 2; k7 += int(np.max(np.abs(lm - lf)) > 1e-12 * (1 + np.abs(lf).max())) + int(np.any(lm > ref + 1e-9 * (1 + np.abs(ref))))
p7 = Projection(rng7.normal(size=(200, 3)), 2); lab7 = rng7.integers(0, 5, 200) * 3 - 4               # labels with gaps and negatives
n7 += 2; k7 += int(CellTier(p7, 0, label=lab7).M != 5) + int(CellTier(p7, 0, label=lab7.astype(float)).M != 5)
for badlab in (lab7[:-1], lab7 + 0.5):
    n7 += 1
    try:
        CellTier(p7, 0, label=badlab); k7 += 1
    except ValueError:
        pass
n7 += 1
try:
    P7.tier.bounds_stacked(A7, B7, _tvar(0.5), al, None); k7 += 1                                      # level not matching the distortion
except ValueError:
    pass
print(f"K7  independent audit (projection input, exact tail arithmetic, distortion end points and parameters, cell labels, band-based exact "
      f"evaluation, end-to-end classification and selection against the NumPy reference): {k7} failures in {n7:,} checks; "
      f"wide-band route used {wide7} times, gathered route {gath7} times; control (band built from 2% of the radius): {c7} wrong values")
# K8: the matrix-product route of the evaluation routine (many pieces) and the removal of surrogate pieces on the cell boxes
k8 = n8 = c8 = 0; rng8 = np.random.default_rng(8); kept8 = []
for trial in range(40):
    N8 = int(rng8.choice([300, 1024, 1025, 5000, 20_011])); d8 = int(rng8.choice([1, 3, 8, 30])); K8 = int(rng8.choice([13, 64, 65, 200, 701])); J8 = 6
    r8 = int(rng8.integers(1, min(d8, 4) + 1)); al = float(rng8.choice([0.9, 0.99]))
    F8 = rng8.standard_t(4, size=(N8, d8)) * np.arange(1, d8 + 1) ** -1.5
    if trial % 5 == 0:
        F8 = np.round(F8)
    sup8 = rng8.random((J8, 1, d8)) < 0.6                             # coordinates a candidate does not use at all
    A8 = rng8.normal(size=(J8, K8)) * 0.1; B8 = rng8.normal(size=(J8, K8, d8)) * sup8
    if trial % 7 == 0:
        B8[0] = 0.0                                                   # constant candidate: empty support
    w8 = _weights(N8, _tvar(al)); val8 = np.stack([_Cand(A8[j], B8[j]).evaluate(F8) for j in range(J8)]); ref = np.array([_rho(v, w8) for v in val8])
    close = lambda x: np.abs(x - ref) <= 1e-10 * (1 + np.abs(ref))
    F8t = np.ascontiguousarray(F8.T)
    n8 += 2 * J8; k8 += int(np.sum(~close(fast.exact_tvar_all(F8t, A8, B8, al)))) + int(np.sum(~close(fast.exact_spectral_all(F8t, A8, B8, w8))))
    nk8 = rng8.integers(1, K8 + 1, J8); part = np.array([_rho(_Cand(A8[j, :nk8[j]], B8[j, :nk8[j]]).evaluate(F8), w8) for j in range(J8)])
    n8 += J8; k8 += int(np.sum(np.abs(fast.exact_tvar_all(F8t, A8, B8, al, nk=nk8) - part) > 1e-10 * (1 + np.abs(part))))
    P8 = screening.prepare(F8, al, r8, cells=48); At8, Bt8, g8 = screening.project_candidates(P8, A8, B8); U8, mu8 = P8.proj.U, P8.proj.mu
    n8 += 1; k8 += int(not (np.allclose(Bt8, B8 @ U8, rtol=0, atol=1e-11) and np.allclose(At8, A8 + B8 @ mu8, rtol=0, atol=1e-11)
                            and np.allclose(g8, np.linalg.norm(B8 - (B8 @ U8) @ U8.T, axis=2).max(axis=1), rtol=0, atol=1e-11)))
    A2, B2, nk2 = fast.active_on_boxes(P8.tier.lo, P8.tier.hi, At8, Bt8)
    A3, B3, nk3 = fast.active_on_boxes(0.5 * (P8.tier.lo + P8.tier.hi), 0.5 * (P8.tier.lo + P8.tier.hi), At8, Bt8)     # control: centres only
    kept8.append(float(nk2.mean() / K8))
    for j in range(J8):
        full = (At8[j][None, :] + P8.proj.z @ Bt8[j].T).max(axis=1)
        cut = (A2[j, :nk2[j]][None, :] + P8.proj.z @ B2[j, :nk2[j]].T).max(axis=1)
        ctl = (A3[j, :nk3[j]][None, :] + P8.proj.z @ B3[j, :nk3[j]].T).max(axis=1)
        tol8 = 1e-11 * (1 + np.abs(full).max())
        n8 += 1; k8 += int(np.abs(full - cut).max() > tol8); c8 += int(np.abs(full - ctl).max() > tol8)
    for mult in (1.0, 50.0):
        v8, _ = fast.band_tvar_all(P8.F, P8.Zt, P8.proj.enorm, A8, B8, A2, B2, mult * g8, al, nk=nk2); n8 += J8; k8 += int(np.sum(~close(v8)))
    lb8, ub8 = P8.tier.bounds_stacked(A8, B8, P8.g, al, "best"); sc8 = 1e-9 * (1 + np.abs(ref))
    n8 += 2 * J8; k8 += int(np.sum(lb8 > ref + sc8)) + int(np.sum(ub8 < ref - sc8))
    tau = float(np.median(ref)) + 1e-3
    for fn in (screening.classify_exact, screening.classify_pass, screening.classify_tiered, screening.classify_cells):
        n8 += J8; k8 += int(np.sum(fn(P8, A8, B8, tau)[0] != np.sign(ref - tau)))
grp8 = 0                                                              # several small candidates in one matrix product
for trial in range(60):
    N8 = int(rng8.choice([50, 1023, 5000, 20_011])); d8 = int(rng8.choice([1, 3, 8, 60])); K8 = int(rng8.integers(1, 11)); J8 = int(rng8.choice([3, 33, 100])); al = float(rng8.choice([0.0, 0.9, 0.99]))
    fast.set_threads(int(rng8.choice([1, 4])))
    F8 = rng8.standard_t(4, size=(N8, d8)); F8 = np.round(F8) if trial % 5 == 0 else F8
    A8 = rng8.normal(size=(J8, K8)); B8 = rng8.normal(size=(J8, K8, d8)) * (rng8.random((J8, 1, d8)) < 0.5); nk8 = rng8.integers(1, K8 + 1, J8); p8 = rng8.random(N8); p8 /= p8.sum()
    F8t = np.ascontiguousarray(F8.T); grp8 += int(fast._group_size(A8) > 1); w8 = _weights(N8, _tvar(al))
    V8 = np.stack([_Cand(A8[j], B8[j]).evaluate(F8) for j in range(J8)]); P8 = np.stack([_Cand(A8[j, :nk8[j]], B8[j, :nk8[j]]).evaluate(F8) for j in range(J8)])
    for got, ref in ((fast.exact_tvar_all(F8t, A8, B8, al), [_rho(v, w8) for v in V8]), (fast.exact_tvar_all(F8t, A8, B8, al, nk=nk8), [_rho(v, w8) for v in P8]),
                     (fast.tvar_atoms_all(F8t, p8, A8, B8, al), rho_atoms(V8, p8, _tvar(al)))):
        n8 += J8; k8 += int(np.sum(np.abs(got - np.array(ref)) > 1e-10 * (1 + np.abs(ref))))
assert grp8 > 0
print(f"K8  grouped evaluation used in {grp8} of 60 trials; many pieces (K = 13 to 701, d = 1 to 30): matrix-product route, piece counts, projection, removal of surrogate pieces on the cell boxes, "
      f"band, bounds and classification against the NumPy reference: {k8} failures in {n8:,} checks; mean share of pieces kept {np.mean(kept8):.2f}; "
      f"control (removal tested at box centres only): {c8} surrogates changed (must be > 0)")
assert k8 == 0 and c8 > 0
assert worst["k1"] < 1e-10 and worst["k2"] < 1e-10 and viol == 0 and c1 > 0 and c3 > 0 and k4 == 0 and k5 == 0 and k6 == 0 and k7 == 0 and c7 > 0 and wide7 > 0 and gath7 > 0
print("all checks passed")
