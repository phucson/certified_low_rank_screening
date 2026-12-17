"""Certified rank-r projection of max-affine losses.

Implements the objects of Sections 2-5 of the paper:

    P_j(F)      = max_t (a_jt + b_jt' F)                       max-affine loss
    F           = mu + U z + e,   z = U'(F-mu),  e = Pi_U^perp (F-mu)
    Ptil_j(z)   = max_t (atil_jt + btil_jt' z)                 surrogate loss
    gamma_j(U)  = max_t ||Pi_U^perp b_jt||                     orthogonal slope radius

    |rho(P_j) - rho(Ptil_j)| <= gamma_j(U) * rho(||e||)        certified bracket
    |R^rho(P_j) - R^rho(Ptil_j)| <= gamma_j(U)(rho(||e||) + rad*iota)
                                                               robust bracket

    band B_j = {i : Ptil_ji + delta_ji >= tau_j}               certified band
    with tau_j the m-th largest of Ptil_ji - delta_ji;
    B_j provably contains the true tail set                    band correctness
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import fast
from .spectral import rho, weights

__all__ = ["Candidate", "Projection", "bracket", "robust_bracket",
           "tight_envelope", "certified_band", "screen", "guard"]

GUARD_REL = 1e-9


def guard(*values, rel: float = GUARD_REL):
    """Numerical margin of the package: rel * (1 + largest magnitude).

    The inequalities of the paper hold in real arithmetic.  The package
    computes in IEEE double precision and does not enclose its rounding
    errors, so it makes no rigorous floating-point claim.  Its convention is
    this margin: a label is issued, a candidate pruned or a bound asserted
    only when the inequality holds with the margin to spare, and a case that
    falls inside the margin is left undecided and goes to exact evaluation.
    The margin is many orders above the rounding error of the sums involved
    on the data of the paper and far below any half-width reported there.
    Works elementwise on arrays."""
    m = 0.0
    for v in values:
        m = np.maximum(m, np.abs(v))
    return rel * (1.0 + m)


@dataclass(frozen=True)
class Candidate:
    """A max-affine exposure: intercepts `a` (K,) and slopes `b` (K, d)."""
    a: np.ndarray
    b: np.ndarray

    def __post_init__(self):
        a, b = np.asarray(self.a), np.asarray(self.b)
        if a.ndim != 1 or b.ndim != 2 or len(a) != len(b) or len(a) == 0:
            raise ValueError("a candidate needs intercepts (K,) and slopes "
                             f"(K, d) with K >= 1; got {a.shape} and {b.shape}")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError("candidate coefficients must be finite")

    @property
    def K(self) -> int:
        return len(self.a)

    def evaluate(self, F: np.ndarray) -> np.ndarray:
        """P_j at every scenario.  Cost O(N K d) -- the baseline being avoided."""
        return (self.a[None, :] + F @ self.b.T).max(axis=1)

    def lipschitz(self) -> float:
        return float(np.linalg.norm(self.b, axis=1).max())


class Projection:
    """Rank-r projection data shared across the whole candidate population.

    Everything here is computed once per catalogue and subspace; per-candidate
    work is O(K d) and touches no scenario data (the cost proposition).
    """

    def __init__(self, F: np.ndarray, r: int, U: np.ndarray | None = None):
        F = np.asarray(F)
        if F.ndim != 2 or F.shape[0] < 1 or F.shape[1] < 1:
            raise ValueError(f"the catalogue must be (N, d) with N, d >= 1; got {F.shape}")
        if not np.all(np.isfinite(F)):
            raise ValueError("the catalogue contains non-finite values")
        N, d = F.shape
        if int(r) != r or not 1 <= r <= d:
            raise ValueError(f"the rank must be an integer with 1 <= r <= d = {d}; got {r!r}")
        r = int(r)
        self.F = F
        self.mu = F.mean(axis=0)
        Fc = F - self.mu
        if U is None:                      # default rule: PCA of Sigma_F (U_F)
            if N < 2:
                raise ValueError("a principal subspace needs at least two scenarios; supply U")
            Sig = np.atleast_2d(np.cov(Fc, rowvar=False))
            evec = np.linalg.eigh(Sig)[1][:, ::-1]
            U = evec[:, :r]
        else:
            # The bracket is proved for an orthogonal projection.  A basis
            # whose columns are not orthonormal gives a surrogate and a radius
            # for which it is false, so it is refused, not repaired silently.
            U = np.asarray(U, dtype=float)
            if U.shape != (d, r):
                raise ValueError(f"U must have shape (d, r) = ({d}, {r}); got {U.shape}")
            if not np.all(np.isfinite(U)):
                raise ValueError("U contains non-finite values")
            err = float(np.abs(U.T @ U - np.eye(r)).max())
            if err > 1e-10:
                raise ValueError(
                    f"the columns of U are not orthonormal (largest deviation of "
                    f"U'U from the identity {err:.2e}); orthonormalise first, "
                    f"for example U = numpy.linalg.qr(U)[0]")
        self.U = U
        self.r = r
        self.z = Fc @ U                    # retained coordinates (N, r)
        self._E = None
        self.enorm = (fast.residual_norm(Fc, self.z, U) if fast.HAVE_NUMBA
                      else np.linalg.norm(self.E, axis=1))
        self.N = len(F)

    @property
    def E(self) -> np.ndarray:
        """Residuals (N, d), formed when first needed: only the tight
        envelope uses them, the bracket and the cell bounds use the norms."""
        if self._E is None:
            self._E = (self.F - self.mu) - self.z @ self.U.T
        return self._E

    def constant(self, g) -> float:
        """C^e_sigma(U) = rho_sigma(||e||): candidate-independent, computed once."""
        return rho(self.enorm, weights(self.N, g))

    def gamma(self, c: Candidate) -> float:
        """Orthogonal slope radius gamma_j(U).  Cost O(K d), no catalogue access."""
        bt = c.b @ self.U
        return float(np.linalg.norm(c.b - bt @ self.U.T, axis=1).max())

    def surrogate(self, c: Candidate) -> np.ndarray:
        """Ptil_j at every scenario.  Cost O(N K r) by direct evaluation."""
        bt = c.b @ self.U
        at = c.a + c.b @ self.mu
        return (at[None, :] + self.z @ bt.T).max(axis=1)

    def surrogate_lipschitz(self, c: Candidate) -> float:
        return float(np.linalg.norm(c.b @ self.U, axis=1).max())


# --------------------------------------------------------------------------
# certificates
# --------------------------------------------------------------------------

def bracket(proj: Projection, c: Candidate, g) -> float:
    """Nominal half-width gamma_j(U) * C^e_sigma(U): the certified bracket."""
    return proj.gamma(c) * proj.constant(g)


def robust_bracket(proj: Projection, c: Candidate, g, radius: float,
                   iota_val: float) -> float:
    """Wasserstein-robust half-width gamma_j (C^e + radius * iota).

    For a W_k ball with k > 1, pass `lp_norm(g, k/(k-1))` as `iota_val`; see the
    W_k robust-inflation theorem and its corollary on finite robust capital.
    """
    return proj.gamma(c) * (proj.constant(g) + radius * iota_val)


def tight_envelope(proj: Projection, c: Candidate, g) -> tuple[float, np.ndarray]:
    """Tight-envelope certificate.

    D_j(F_i) = max_t |(Pi_U^perp b_jt)' e_i| is the first bound of the pointwise
    sandwich, before Cauchy-Schwarz.  Returns (rho_sigma(D_j), D_j).

    Cost O(N K (d-r)): comparable to exact evaluation, so this tier pays only
    when the true loss is expensive relative to its affine description, i.e.
    when K_j (d-r) < (beta_CS - beta_tight) * c_P with c_P the per-scenario cost
    of evaluating the true loss.
    """
    bt = c.b @ proj.U
    Bp = c.b - bt @ proj.U.T
    D = np.abs(proj.E @ Bp.T).max(axis=1)
    return rho(D, weights(proj.N, g)), D


def certified_band(surrogate: np.ndarray, delta: np.ndarray, m: int
                   ) -> np.ndarray:
    """Boolean mask of the certified band B_j.

    `m` is the number of order statistics the risk measure touches, i.e.
    ceil((1-alpha)N) for TVaR(alpha).  The threshold is taken from the LOWER
    envelope and membership tested against the UPPER one; both are forced
    """
    n = len(surrogate)
    if not 1 <= m <= n:
        raise ValueError(f"the tail count must satisfy 1 <= m <= {n}; got {m}")
    lo = surrogate - delta
    tau = np.partition(lo, n - m)[n - m]
    return (surrogate + delta) >= tau


def screen(surrogate_value: float, half_width: float, threshold: float,
           rel: float = GUARD_REL) -> str:
    """Certified accept/reject label, or 'undecided': the screening rule.

    The label is exact in real arithmetic even though the value is
    approximate.  In floating point it is issued only when the inequality
    holds with the margin :func:`guard` to spare; a threshold equal to an
    end of the bracket, or within the margin of it, is 'undecided'.
    """
    eps = float(guard(surrogate_value, half_width, threshold, rel=rel))
    if surrogate_value + half_width < threshold - eps:
        return "below"
    if surrogate_value - half_width > threshold + eps:
        return "above"
    return "undecided"
