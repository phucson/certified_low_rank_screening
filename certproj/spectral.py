"""Spectral risk measures on empirical laws.

A spectral (distortion) risk measure is represented by its concave distortion
`g` of the survival function.  On a law with `N` equally weighted atoms,

    rho_sigma(X) = sum_i w_i X_(i),      X_(1) <= ... <= X_(N),
    w_i = g((N-i+1)/N) - g((N-i)/N),

which is what `weights` returns.  All results in the paper are stated for a
general spectral measure; the module therefore treats `g` as the primitive and
derives everything else from it.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from scipy.stats import norm

__all__ = [
    "weights", "rho", "spectrum", "iota", "lp_norm", "effective_tail_support",
    "tail_count", "tail_split", "tail_fraction", "tvar", "dual_power",
    "proportional_hazard", "wang", "FAMILIES",
]


# --------------------------------------------------------------------------
# the level of a tail value-at-risk, read exactly
#
# A level such as 0.99 is a decimal number; the binary float nearest to it is
# not, and (1 - 0.99) * 40000 evaluates to 400.00000000000034.  Every count
# and boundary weight below is therefore derived in rational arithmetic from
# the decimal that the float prints as (its shortest round-trip form), with
# no tolerance: 0.99 is 99/100, and 0.899999999999 is that twelve-digit
# decimal, whose tail on ten atoms is 1.00000000001 atoms and touches two.
# --------------------------------------------------------------------------

def _level(alpha) -> Fraction:
    a = Fraction(repr(float(alpha)))
    if not 0 <= a < 1:
        raise ValueError(f"TVaR level must satisfy 0 <= alpha < 1, got {alpha!r}")
    return a


def tail_fraction(alpha) -> float:
    """1 - alpha, correctly rounded from the decimal value of ``alpha``."""
    return float(1 - _level(alpha))


def tail_split(n: int, alpha) -> tuple[int, float]:
    """(m, t) for TVaR(alpha) on ``n`` equal atoms: t = (1 - alpha) n is the
    tail mass in atoms and m = ceil(t) the number of order statistics it
    touches.  The m - 1 largest carry weight 1 / t each and the m-th carries
    (t - (m - 1)) / t; for t <= 1 the value is the maximum."""
    n = int(n)
    if n < 1:
        raise ValueError("at least one atom is needed")
    t = (1 - _level(alpha)) * n
    return int(math.ceil(t)), float(t)


# --------------------------------------------------------------------------
# distortion functions g : [0,1] -> [0,1], concave, g(0)=0, g(1)=1
#
# Each constructor attaches `lp_closed(p)`, the closed form of ||phi_sigma||_p
# for finite p >= 1, which `lp_norm` uses in preference to quadrature.
# --------------------------------------------------------------------------

def tvar(alpha: float):
    """Tail value-at-risk at level `alpha`, 0 <= alpha < 1.  Spectrum vanishes
    on [0, alpha).  The level is kept on the distortion as ``g.alpha``."""
    tail = tail_fraction(alpha)
    g = lambda s: np.minimum(np.asarray(s, dtype=float) / tail, 1.0)
    g.lp_closed = lambda p: float(tail ** (1.0 / p - 1.0))
    g.alpha = float(alpha)
    g.family = ("tvar", float(alpha))
    return g


def dual_power(nu: float):
    """Dual-power transform, g(s) = 1 - (1-s)^nu, nu >= 1 (concave).
    Spectrum nu u^(nu-1)."""
    if not nu >= 1:
        raise ValueError(f"dual power needs nu >= 1 for a concave distortion, got {nu!r}")
    g = lambda s: 1.0 - (1.0 - s) ** nu
    g.family = ("dual_power", float(nu))

    def lp_closed(p):
        c = p * (nu - 1.0) + 1.0
        return float(nu * c ** (-1.0 / p)) if c > 0 else float("inf")
    g.lp_closed = lp_closed
    return g


def proportional_hazard(gamma: float):
    """Proportional-hazard transform, g(s) = s^(1/gamma), gamma >= 1
    (concave).  iota = infinity for gamma > 1."""
    if not gamma >= 1:
        raise ValueError(f"proportional hazard needs gamma >= 1 for a concave distortion, got {gamma!r}")
    g = lambda s: s ** (1.0 / gamma)
    g.family = ("proportional_hazard", float(gamma))

    def lp_closed(p):
        c = 1.0 + p * (1.0 / gamma - 1.0)       # > 0 iff k = p/(p-1) > gamma
        return float(c ** (-1.0 / p) / gamma) if c > 0 else float("inf")
    g.lp_closed = lp_closed
    return g


def wang(lam: float):
    """Wang transform, g(s) = Phi(Phi^{-1}(s) + lambda), lambda >= 0
    (concave).  iota = infinity for lambda > 0.  g(0) = 0 and g(1) = 1
    exactly: the normal quantile is -inf and +inf there."""
    if not lam >= 0:
        raise ValueError(f"Wang transform needs lambda >= 0 for a concave distortion, got {lam!r}")
    g = lambda s: norm.cdf(norm.ppf(np.clip(s, 0.0, 1.0)) + lam)
    g.lp_closed = lambda p: float(np.exp(0.5 * lam * lam * (p - 1.0)))
    g.family = ("wang", float(lam))
    return g


FAMILIES = {
    "TVaR(0.95)": tvar(0.95),
    "TVaR(0.99)": tvar(0.99),
    "dual-power 2": dual_power(2.0),
    "dual-power 6": dual_power(6.0),
    "PH 1.5": proportional_hazard(1.5),
    "PH 3": proportional_hazard(3.0),
    "Wang 0.5": wang(0.5),
}


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

def weights(n: int, g) -> np.ndarray:
    """Order-statistic weights w_1..w_n (ascending order).  Sum to one.

    For a tail value-at-risk built by :func:`tvar` the weights come from
    :func:`tail_split`, so the count of atoms touched and the boundary weight
    are those of the decimal level and agree with the compiled kernels."""
    alpha = getattr(g, "alpha", None)
    if alpha is not None:
        m, t = tail_split(n, alpha)
        w = np.zeros(n)
        w[n - m + 1:] = 1.0 / t
        w[n - m] = (t - (m - 1)) / t
        return w
    k = np.arange(1, n + 1)
    return g((n - k + 1) / n) - g((n - k) / n)


def tail_count(n: int, alpha: float) -> int:
    """Number of order statistics TVaR(alpha) touches on `n` equal atoms:
    ceil((1 - alpha) n) for the decimal value of ``alpha``, in exact
    arithmetic (see :func:`tail_split`); between 1 and n."""
    return tail_split(n, alpha)[0]


def rho(x: np.ndarray, w: np.ndarray) -> float:
    """Spectral risk measure of a sample, given precomputed weights.

    Valid for signed x: the order-statistic form handles the negative part.
    """
    return float(np.dot(np.sort(x), w))


def spectrum(g, n: int) -> np.ndarray:
    """Risk spectrum phi_sigma on an equal-mass grid of `n` cells."""
    return weights(n, g) * n


def iota(g, n: int = 200_000) -> float:
    """Tail-weight functional iota(sigma) = ||phi||_inf = g'(0+).

    Returned as a finite grid estimate; infinite for PH (gamma>1) and Wang,
    where the value diverges as n grows.
    """
    return float(spectrum(g, n).max())


def lp_norm(g, p: float, n: int = 200_000, exact: bool = True,
            closed: bool = True) -> float:
    """||phi_sigma||_p, the W_k inflation constant with p = k/(k-1).

    Closed forms for the standard families:
        TVaR(alpha)  : (1-alpha)^(-1/k)
        dual-power nu: nu * ((k-1)/(k*nu-1))^((k-1)/k)
        PH gamma     : gamma^-1 * (gamma(k-1)/(k-gamma))^((k-1)/k),  k > gamma
        Wang lambda  : exp(lambda^2 / (2(k-1)))

    A distortion built by `tvar`, `dual_power`, `proportional_hazard` or
    `wang` carries its closed form, and that is what is returned (exact to
    rounding).  Pass `closed=False` to force the numerical route, as the
    closed-form check does.

    Numerical route, for any other concave distortion.  Substituting s = 1-u
    gives ||phi||_p^p = int_0^1 g'(s)^p ds, and g' is nonincreasing, so the
    integrand is largest at s = 0 and may be singular there (PH with gamma > 1,
    Wang).  An equal-mass grid converges far too slowly on such spectra: at
    PH(3) with k = 4 a grid of 2*10^7 cells still returns 1.63 against a true
    1.7321.  With `exact=True` (the default) the integral is therefore taken
    decade by decade on [1e-15, 1] by adaptive quadrature, with g' from a
    central difference whose step is proportional to s, and the piece on
    (0, 1e-15) is added by geometric extrapolation of the last decade with
    the local exponent of g (exact for a power-law singularity).  Splitting by
    decades is what keeps a spectrum supported on a short interval, such as
    TVaR(0.999), from being missed.  Against the closed forms of the four
    families, over k from 1.05 to 30, the relative error is below 2e-7.  The
    value is an approximation, not a certified bound, and it assumes that g
    is a concave distortion.  Pass `exact=False` for the grid.

    Returns +inf when the integral diverges, i.e. when phi_sigma is not in L^p;
    for PH this happens exactly when k <= gamma.
    """
    if closed and np.isfinite(p) and hasattr(g, "lp_closed"):
        return float(g.lp_closed(p))

    if not exact:
        phi = spectrum(g, n)
        return float((np.mean(phi ** p)) ** (1.0 / p))

    import warnings

    from scipy.integrate import quad

    def gprime(s):
        # Below 0.1 the step is proportional to s, so the singularity at
        # s -> 0 is resolved rather than clipped by a fixed step (a step of
        # s/4 would put a 1% error on the derivative of a power function).
        # Above 0.1 it is absolute, because the arguments are then resolved
        # to 1e-16 in absolute, not relative, terms.
        h = 1e-6 * s if s < 0.1 else min(1e-7, 0.5 * (1.0 - s))
        d = (g(s + h) - g(s - h)) / (2.0 * h)
        # Concavity with g(0) = 0, g(1) = 1 gives
        #     (1 - g(s)) / (1 - s)  <=  g'(s)  <=  g(s) / s.
        # The clamp is inactive when g is evaluated accurately; it bounds the
        # spikes of the difference quotient where g itself is rounded, e.g.
        # 1 - (1-s)^nu at s below 1e-10, which the power p would amplify.
        gs = g(s)
        return min(max(d, (1.0 - gs) / (1.0 - s), 0.0), gs / s)

    # Decades [10^-(j+1), 10^-j], j = 0..14; the upper end of the first stops
    # short of 1 so that the difference stays inside [0, 1].
    edges = [1.0 - 1e-12] + [10.0 ** -j for j in range(1, 16)]
    pieces = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for hi, lo in zip(edges[:-1], edges[1:]):
                v, _ = quad(lambda s: gprime(s) ** p, lo, hi, limit=200)
                pieces.append(v)
            g14, g15 = float(g(1e-14)), float(g(1e-15))
    except Exception:
        return float("inf")
    if not all(np.isfinite(v) and v >= 0.0 for v in pieces):
        return float("inf")

    # Remainder on (0, 1e-15), by geometric extrapolation of the last decade.
    # Near 0 write g(s) ~ c s^a with 0 <= a <= 1 (a = 1: bounded spectrum);
    # then g'(s)^p ~ s^(p(a-1)), successive decades of the integral shrink by
    # rho = 10^-(p(a-1)+1), and the integral converges iff rho < 1.  The
    # exponent is read from g itself, not from its numerical derivative.  The
    # logarithmically divergent boundary (PH at k = gamma) gives rho = 1.
    a = np.log10(g14 / g15) if g15 > 0.0 and g14 > 0.0 else 1.0
    a = min(max(a, 0.0), 1.0)
    rho_dec = 10.0 ** -(p * (a - 1.0) + 1.0)
    if rho_dec >= 1.0 - 1e-6:
        return float("inf")                # not shrinking: not in L^p
    total = sum(pieces) + pieces[-1] * rho_dec / (1.0 - rho_dec)
    if not total > 0.0:
        return float("inf")
    return float(total ** (1.0 / p))


def effective_tail_support(g, n: int = 200_000, eta: float = 0.99) -> float:
    """s_eta(sigma): smallest upper-tail fraction carrying weight >= eta.

    Localisation, and hence the banded fallback, is inexpensive only when this
    is small; it degenerates for full-support distortions.
    """
    w = weights(n, g)[::-1]          # descending from the largest
    return float((np.searchsorted(np.cumsum(w) / w.sum(), eta) + 1) / n)
