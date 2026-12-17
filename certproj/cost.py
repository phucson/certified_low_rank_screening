"""Operation-count cost model of the screening (cost-model proposition).

All counts are arithmetic operations per candidate.  Exact evaluation of a
max-affine loss with K pieces in dimension d on N scenarios costs N K d.

Banded fallback, one undecided candidate (fallback-cost proposition).  The
surrogate is evaluated on every scenario at c_sur operations each, the band
is formed, and the loss is evaluated exactly on the band, a fraction beta of
the scenarios:

    N (c_sur + beta K d)      against      N K d,

a saving factor of K d / (c_sur + beta K d).

Pass-based screen, whole population.  The certified label of a candidate is
read off rho(Ptil_j), and that value needs the surrogate on every scenario.
So *every* candidate pays the pass N c_sur, certified or not, and only the
unresolved share 1 - f pays the exact evaluation on the band:

    N (c_sur + (1 - f) beta_U K d),

with beta_U the mean band fraction over the unresolved candidates (the
median over all candidates is not the quantity the cost depends on).  The
count ratio against exact evaluation is therefore

    K d / (c_sur + (1 - f) beta_U K d)   <=   K d / c_sur,

which for the direct pass (c_sur = K r) is at most d / r.  The cap d / r
falls with the rank; the count itself need not, because f and beta_U
change with the rank too (d = 8: 8/9 at r = 1 with f = 0 and beta_U = 1,
against 4 at r = 2 with f = 1).  On the populations measured it fell with
the rank; that is an observation, not a property.  Dividing the single-candidate saving factor by 1 - f, as the
first submission did, charges the pass only to the unresolved candidates and
overstates the count.

Tiered screen.  The scenario-free cell bounds resolve a share of the
candidates without touching the scenarios, at a cost independent of N; only
the rest are evaluated.  No count is given for it here: its saving is
measured (tiered wall-clock experiment), not modelled.

Surrogate cost.  "direct" takes the maximum over the K affine pieces in the r
retained coordinates, c_sur = K r.  "envelope" is point location in the upper
envelope of the K lines, c_sur = log2 K; it is implemented, and counted,
only at rank 1.

These are operation counts, not timings.  They ignore selection, memory
traffic and the fixed costs, and the measured ratios are smaller: against a
compiled exact pass the pass-based screen is slower in most configurations,
and the time gain comes from the scenario-free tier (see the tiered
wall-clock experiment).  Report the measured ratios; use the counts to
explain them.
"""
from __future__ import annotations

import math

__all__ = ["surrogate_cost", "saving_factor", "speedup_pass"]


def surrogate_cost(K: int, r: int, regime: str = "direct") -> float:
    """Per-scenario cost c_sur of evaluating the surrogate."""
    if regime == "direct":
        return float(K * r)
    if regime == "envelope":
        if r != 1:
            raise ValueError("the envelope evaluation exists only at rank 1")
        return math.log2(K)
    raise ValueError(f"unknown regime {regime!r}; use 'direct' or 'envelope'")


def saving_factor(K: int, d: int, r: int, beta: float,
                  regime: str = "direct") -> float:
    """Saving of the banded fallback for ONE undecided candidate with band
    fraction `beta`: K d / (c_sur + beta K d)."""
    return K * d / (surrogate_cost(K, r, regime) + beta * K * d)


def _share(f: float) -> float:
    if not 0.0 <= f <= 1.0:
        raise ValueError("a certified share must lie in [0, 1]")
    return float(f)


def speedup_pass(K: int, d: int, r: int, f: float, beta_unres: float,
                 regime: str = "direct") -> float:
    """Count ratio of the pass-based screen against exact evaluation of the
    whole population: K d / (c_sur + (1 - f) beta_U K d).

    `f` is the share certified by the bracket and `beta_unres` the mean band
    fraction over the unresolved candidates.  Every candidate is charged the
    surrogate pass.
    """
    return K * d / (surrogate_cost(K, r, regime)
                    + (1.0 - _share(f)) * beta_unres * K * d)
