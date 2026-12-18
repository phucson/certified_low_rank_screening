"""Second-order robust rule against an independent reference value.

For TVaR_alpha, a max-affine loss P(x) = max_l (a_l + b_l'x), the catalogue
law with equal masses and the W_2 ball of radius rho > 0 (Euclidean cost, no
restriction on the support), duality gives

    R = inf_{t, lam > 0}  t + ( lam rho^2
          + (1/N) sum_i max(0, max_l (a_l + b_l'F_i - t + |b_l|^2 / (4 lam))) ) / (1 - alpha).

The reference solves this convex problem with a conic solver (cvxpy, Clarabel),
not with any kernel of the package.  Accuracy of the reference: the objective
evaluated in NumPy at the returned point, an upper bound on R, against the
value the solver reports ("solver gap" below is this residual, not a duality
gap: cvxpy does not pass Clarabel's dual objective on, so `dual` is NaN);
SCS is run on a sample as a second solver.

The interval of Proposition wkdirect is computed here in plain NumPy from its
statement (projection on principal axes of the catalogue):

    L = S - gamma C^e + rho A   <=   R   <=   S + gamma C^e + rho Lambda |phi|_2 = U.

Checked: L <= R <= U beyond the tolerance  1e-7 (1 + |R|) + solver gap;  closed
forms (single affine loss; the example P(x) = (x_1 - 2)_+ at the law delta_0,
rho = 1, alpha = 0, value 1/8; constant loss).  A reference from a numerical
solver is evidence, not an enclosure.
"""
import argparse, sys, warnings
import numpy as np
import cvxpy as cp
sys.path.insert(0, "..")
from certproj import assert_version, dump


def tvar_w(N, alpha):
    """Weights on the order statistics, largest first; and Phi_n for p = 2."""
    tail = (1 - alpha) * N; w = np.clip(tail - np.arange(N), 0, 1) / tail     # largest first
    return w, w / (1 - alpha)                                                   # Phi_n = (overlap of rank n with the tail) / (N (1 - alpha)^2)


def reference(F, a, B, alpha, rho, solver="CLARABEL"):
    N = len(F); nb2 = (B ** 2).sum(1); V = F @ B.T + a
    t, lam, s = cp.Variable(), cp.Variable(pos=True), cp.Variable(N, nonneg=True)
    cons = [s >= V[:, l] - t + nb2[l] / 4 * cp.inv_pos(lam) for l in range(len(a))]
    prob = cp.Problem(cp.Minimize(t + (lam * rho ** 2 + cp.sum(s) / N) / (1 - alpha)), cons)
    kw = dict(tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11, max_iter=500) if solver == "CLARABEL" else dict(eps=1e-9, max_iters=200000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); prob.solve(solver=solver, **kw)
    tv, lv = float(t.value), max(float(lam.value), 1e-300)
    up = tv + (lv * rho ** 2 + np.maximum(0, (V - tv + nb2 / (4 * lv)).max(1)).mean()) / (1 - alpha)      # NumPy, feasible point: R <= up
    st = prob.solver_stats.extra_stats; dual = getattr(st, "obj_val_dual", np.nan) if solver == "CLARABEL" else np.nan
    return float(prob.value), float(up), float(dual), prob.status


def interval(F, a, B, alpha, rho, r):
    N, d = F.shape; mu = F.mean(0); X = F - mu
    U = np.linalg.eigh(X.T @ X)[1][:, ::-1][:, :r]; z = X @ U
    Bt = B @ U; V = z @ Bt.T + (a + B @ mu); s = V.max(1); nb = np.linalg.norm(B, axis=1)
    astar = np.where(V == s[:, None], nb, -1.0).max(1)             # exactly active for the surrogate, largest full norm
    o = np.lexsort((astar, s))[::-1]                               # largest first; ties by increasing a*: larger a* ranks higher
    w, Phi = tvar_w(N, alpha)
    S = float(w @ s[o]); A = float(np.sqrt((astar[o] ** 2) @ Phi))
    gam = float(np.linalg.norm(B - Bt @ U.T, axis=1).max()) if r < d else 0.0
    Ce = float(w @ np.sort(np.linalg.norm(X - z @ U.T, axis=1))[::-1]) if r < d else 0.0
    Lam = float(nb.max()); n2 = (1 - alpha) ** -0.5
    return S - gam * Ce + rho * A, S + gam * Ce + rho * Lam * n2, S, gam * Ce, A, Lam * n2


def instance(kind, N, d, K, rng):
    F = rng.standard_normal((N, d)) * (np.arange(1, d + 1) ** -1.0) + rng.standard_normal(d) * 0.2
    B = rng.standard_normal((K, d)); a = rng.standard_normal(K) * 0.5
    if kind == "repeated": F = F[rng.integers(0, max(2, N // 4), N)]
    if kind == "tied":                                             # same loss on the first axis, different discarded slopes
        B = np.repeat(B[:1], K, 0); a = np.repeat(a[:1], K); B[:, 1:] = rng.standard_normal((K, d - 1)) * np.linspace(0.1, 3, K)[:, None]
    if kind == "near-active": B = B[:1] + 1e-7 * rng.standard_normal((K, d)) * np.linspace(1, 50, K)[:, None]; a = a[:1] + 1e-8 * rng.standard_normal(K)
    if kind == "no retained slope": B[:, 0] = 0.0; F[:, 0] *= 5     # slopes orthogonal to the leading axis
    if kind == "affine": B, a = B[:1], a[:1]
    if kind == "constant": B = np.zeros((K, d))
    return np.ascontiguousarray(F), a, B


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 60, 200]); ap.add_argument("--dims", type=int, nargs="+", default=[2, 3, 5])
    ap.add_argument("--pieces", type=int, nargs="+", default=[2, 5, 10]); ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.95, 0.99])
    ap.add_argument("--radii", type=float, nargs="+", default=[0.05, 0.25, 1.0], help="rho as a multiple of the largest factor standard deviation")
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", default="../results/robust_oracle.json")
    a_ = ap.parse_args(); assert_version(); rng = np.random.default_rng(a_.seed); rows = []
    # closed forms
    R, up, dual, st = reference(np.zeros((1, 1)), np.array([-2.0, 0.0]), np.array([[1.0], [0.0]]), 0.0, 1.0)
    print(f"example (x-2)_+ at delta_0, rho 1, alpha 0: reference {R:.10f}, closed form 0.125", flush=True); assert abs(R - 0.125) < 1e-7
    closed = dict(example=R)
    kinds = ["generic", "repeated", "tied", "near-active", "no retained slope", "affine", "constant"]
    for kind in kinds:
        for N in a_.sizes:
            for d in a_.dims:
                for K in (a_.pieces if kind not in ("affine",) else [1]):
                    F, a, B = instance(kind, N, d, K, rng); sd = F.std(0).max()
                    for al in a_.alphas:
                        for c in a_.radii:
                            rho = c * sd; R, up, dual, st = reference(F, a, B, al, rho); assert st in ("optimal", "optimal_inaccurate"), st
                            gap = max(abs(up - R), abs(R - dual) if np.isfinite(dual) else 0.0); tol = 1e-7 * (1 + abs(R)) + gap
                            if kind == "affine":
                                w = tvar_w(N, al)[0]; cf = float(w @ np.sort(F @ B[0] + a[0])[::-1]) + rho * np.linalg.norm(B[0]) / np.sqrt(1 - al)
                                assert abs(R - cf) <= 1e-6 * (1 + abs(cf)), (R, cf)
                            if kind == "constant":                         # infimum at lam -> 0, not attained: the solver stops short;
                                R = float(a.max()); gap = 0.0; tol = 1e-7 * (1 + abs(R))
                            scs = None
                            if len(rows) % 40 == 0:
                                scs = reference(F, a, B, al, rho, "SCS")[0]
                            for r in sorted({1, min(2, d), d}):
                                L, U, S, h, A, top = interval(F, a, B, al, rho, r)
                                rows.append(dict(kind=kind, N=N, d=d, K=len(a), alpha=al, radius=c, rho=rho, rank=r, full_rank=r == d, L=L, R=R, U=U, S=S, half_width=h, A=A, top=top,
                                                 solver_gap=gap, scs=scs, viol_low=max(0.0, L - R - tol), viol_up=max(0.0, R - U - tol), scale=float(np.std(F @ B.T + a) + rho * top)))
    V = [r for r in rows if r["viol_low"] > 0 or r["viol_up"] > 0]
    print(f"\n{len(rows):,} intervals on {len({(r['kind'], r['N'], r['d'], r['K'], r['alpha'], r['radius']) for r in rows}):,} reference values; "
          f"violations {len(V)}; largest solver gap {max(r['solver_gap'] for r in rows):.1e}; "
          f"largest difference between the two solvers {max(abs(r['scs'] - r['R']) / (1 + abs(r['R'])) for r in rows if r['scs'] is not None):.1e} (relative)")
    print(f"\n{'family':<18} {'rank':<6} {'n':>5} {'viol':>5} {'(R-L)/scale: median, max':>26} {'(U-R)/scale: median, max':>26} {'R-L = 0':>8} {'U-R = 0':>8}")
    summ = []
    for kind in kinds:
        for nm, sel in (("< d", False), ("d", True)):
            g = [r for r in rows if r["kind"] == kind and r["full_rank"] == sel]
            lo = np.array([(r["R"] - r["L"]) / r["scale"] if r["scale"] > 0 else 0.0 for r in g]); hi = np.array([(r["U"] - r["R"]) / r["scale"] if r["scale"] > 0 else 0.0 for r in g])
            v = int(sum(r["viol_low"] > 0 or r["viol_up"] > 0 for r in g)); tl, tu = float(np.mean(np.abs(lo) < 1e-6)), float(np.mean(np.abs(hi) < 1e-6))
            summ.append(dict(kind=kind, rank=nm, n=len(g), violations=v, low_median=float(np.median(lo)), low_max=float(lo.max()), up_median=float(np.median(hi)), up_max=float(hi.max()), low_tight=tl, up_tight=tu))
            print(f"{kind:<18} {nm:<6} {len(g):>5} {v:>5} {np.median(lo):>13.4f} {lo.max():>12.4f} {np.median(hi):>13.4f} {hi.max():>12.4f} {tl:>8.2f} {tu:>8.2f}")
    # control that must fail: a lower bound that takes every piece as active (L = U - 2 gamma C^e) is not valid
    g = [r for r in rows if r["kind"] == "generic" and r["full_rank"]]; bad = int(sum(r["U"] - r["R"] > 1e-6 * (1 + abs(r["R"])) + r["solver_gap"] for r in g))
    print(f"\ncontrol (every piece taken as active, full rank, generic): above the reference in {bad} of {len(g)}"); assert bad > 0
    assert not V, V[:3]
    dump(a_.out, rows, dict(vars(a_), summary=summ, control_fails=bad, control_n=len(g), closed=closed, tolerance="1e-7 (1 + |R|) + solver gap", scale="standard deviation of the piece values plus rho Lambda |phi|_2",
                            reference="cvxpy " + cp.__version__ + ", Clarabel; SCS on one instance in 40"))
