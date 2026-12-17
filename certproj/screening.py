"""Deployable screening and selection procedures for TVaR, end to end.

Each function takes the candidates and what was prepared once per catalogue
(:class:`Prepared`), does all per-candidate work itself (projection of the
coefficients, radii, bounds, passes over the scenarios, exact evaluation,
assembly of the answer) and returns the answer.  None of them is given, or
computes for its own use, the exact risk of a candidate it does not have to
evaluate: these are the procedures the timing experiments time, and what is
timed is one call.

Three tasks are kept apart.

  classification   label every candidate against a fixed threshold tau:
                   -1 below, +1 above, 0 equal up to the numerical margin.
                   ``classify_exact`` evaluates every candidate;
                   ``classify_pass`` is the bracket followed by the banded
                   exact fallback; ``classify_tiered`` puts the scenario-free
                   cell bounds first.
  evaluation       the exact risk of every candidate through its certified
                   band (``fast.band_tvar_all``); used by the two above.
  selection        return a minimiser of the risk (``select_exact``,
                   ``select_bracket``, ``select_cells``).

All decisions use the margin of :func:`certproj.certificate.guard`: a case
inside the margin is not decided by a bound and goes to exact evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import fast
from .certificate import Projection, guard
from .cells import CellTier, CellMeanTier
from .spectral import tvar, weights, rho

__all__ = ["Prepared", "prepare", "project_candidates", "classify_exact",
           "classify_pass", "classify_tiered", "select_exact",
           "select_bracket", "select_cells"]


BATCH_MAX = 1024            # largest round of the best-first search


@dataclass
class Prepared:
    """Everything computed once per catalogue, subspace and level."""
    alpha: float
    F: np.ndarray                  # (N, d) C-contiguous
    Ft: np.ndarray                 # (d, N) C-contiguous
    proj: Projection | None = None
    Zt: np.ndarray | None = None   # (r, N) C-contiguous
    Ce: float | None = None
    tier: CellTier | None = None
    mean_tier: CellMeanTier | None = None
    g: object = None


def prepare(F, alpha: float, r: int | None = None, cells: int | None = None,
            upper: bool = True) -> Prepared:
    """Preprocessing.  ``r=None``: only what exact evaluation needs (the
    transposed catalogue).  With ``r``: the projection, the retained
    coordinates and the catalogue constant.  With ``cells``: the cell
    statistics, the full tier (``upper=True``) or the cell means only."""
    F = np.ascontiguousarray(F, dtype=float)
    P = Prepared(alpha=float(alpha), F=F, Ft=np.ascontiguousarray(F.T), g=tvar(alpha))
    if r is None:
        return P
    P.proj = Projection(F, r)
    P.Zt = np.ascontiguousarray(P.proj.z.T)
    P.Ce = float(rho(P.proj.enorm, weights(P.proj.N, P.g)))
    if cells is not None:
        if upper:
            P.tier = CellTier(P.proj, cells)
        else:
            P.mean_tier = CellMeanTier(P.proj, cells)
    return P


def project_candidates(P: Prepared, A, B):
    """Projected intercepts and slopes and the discarded radius: O(K d r)
    per candidate, no scenario touched."""
    return fast.project_all(A, B, P.proj.U, P.proj.mu)


def _label(value, tau):
    eps = guard(value, tau)
    return np.where(value < tau - eps, -1, np.where(value > tau + eps, 1, 0)).astype(np.int8)


def classify_exact(P: Prepared, A, B, tau: float):
    """Baseline: the exact risk of every candidate, then the comparison."""
    val = fast.exact_tvar_all(P.Ft, A, B, P.alpha)
    return _label(val, tau), dict(exact=len(A))


def _bracket_then_band(P, A, B, tau, lab, todo, info):
    """Surrogate pass and bracket on the candidates ``todo``; those the
    bracket leaves open are evaluated exactly on their band."""
    if len(todo) == 0:
        info.update(passed=0, band=0, band_mean=float("nan"))
        return
    A1 = np.ascontiguousarray(A[todo]); B1 = np.ascontiguousarray(B[todo])
    At, Bt, gam = project_candidates(P, A1, B1)
    nk = None
    if P.tier is not None:            # boxes at hand: drop inactive surrogate pieces
        At, Bt, nk = fast.active_on_boxes(P.tier.lo, P.tier.hi, At, Bt)
        info["surrogate_pieces"] = float(nk.mean())
    surr = fast.exact_tvar_all(P.Zt, At, Bt, P.alpha, nk=nk)
    half = gam * P.Ce
    eps = guard(surr, half, tau)
    below = surr + half < tau - eps
    above = surr - half > tau + eps
    lab[todo[below]] = -1
    lab[todo[above]] = 1
    open_ = ~(below | above)
    info.update(passed=len(todo), band=int(open_.sum()), band_mean=float("nan"))
    if open_.any():
        idx = todo[open_]
        val, nband = fast.band_tvar_all(
            P.F, P.Zt, P.proj.enorm, np.ascontiguousarray(A1[open_]),
            np.ascontiguousarray(B1[open_]), np.ascontiguousarray(At[open_]),
            np.ascontiguousarray(Bt[open_]), gam[open_], P.alpha, Ft=P.Ft,
            nk=None if nk is None else nk[open_])
        lab[idx] = _label(val, tau)
        info["band_mean"] = float(nband.mean() / P.proj.N)


def classify_pass(P: Prepared, A, B, tau: float):
    """Bracket for every candidate (one pass over the retained coordinates
    each), banded exact evaluation of the rest."""
    lab = np.zeros(len(A), dtype=np.int8)
    info = {}
    _bracket_then_band(P, A, B, tau, lab, np.arange(len(A)), info)
    return lab, info


def _drop_contradictions(below, above, lb, ub):
    """A lower bound above the upper bound by more than the margin can only be
    rounding (large terms that cancel).  Such a pair decides nothing: the
    candidate is left open."""
    bad = ~(lb <= ub + guard(lb, ub))            # also catches nan
    below &= ~bad
    above &= ~bad


def classify_tiered(P: Prepared, A, B, tau: float, upper: str = "vertex"):
    """Cell bounds first, without touching the scenarios; then the bracket
    and the banded fallback on what they leave open."""
    lb, ub = P.tier.bounds_stacked(A, B, P.g, P.alpha, upper)
    eps = guard(lb, ub, tau)
    below = ub < tau - eps
    above = lb > tau + eps
    _drop_contradictions(below, above, lb, ub)
    lab = np.zeros(len(A), dtype=np.int8)
    lab[below] = -1
    lab[above] = 1
    info = dict(cells=int((below | above).sum()))
    _bracket_then_band(P, A, B, tau, lab, np.flatnonzero(~(below | above)), info)
    return lab, info


def classify_cells(P: Prepared, A, B, tau: float, upper: str = "vertex"):
    """Cell bounds first, without touching the scenarios; then plain exact
    evaluation of what they leave open.  The better second step whenever a
    surrogate pass costs about as much as an exact evaluation (small d)."""
    lb, ub = P.tier.bounds_stacked(A, B, P.g, P.alpha, upper)
    eps = guard(lb, ub, tau)
    below = ub < tau - eps
    above = lb > tau + eps
    _drop_contradictions(below, above, lb, ub)
    lab = np.zeros(len(A), dtype=np.int8)
    lab[below] = -1
    lab[above] = 1
    todo = np.flatnonzero(~(below | above))
    if len(todo):
        val = fast.exact_tvar_all(P.Ft, np.ascontiguousarray(A[todo]),
                                  np.ascontiguousarray(B[todo]), P.alpha)
        lab[todo] = _label(val, tau)
    return lab, dict(cells=int((below | above).sum()), exact=len(todo))


def _best_first(low, evaluate, batch: int):
    """Evaluate candidates in increasing order of a valid lower bound, in
    batches, until the next lower bound exceeds the incumbent by more than
    the margin.  Every candidate not evaluated then has risk at least its
    lower bound, hence at least the incumbent, so the incumbent is a
    minimiser.  Ties are broken by the smallest index among those evaluated.

    ``batch`` is the size of the first round; it doubles after every round
    that does not end the search, up to BATCH_MAX.  Where the bound prunes
    well the first round is the only one; where it does not (near-ties), small
    rounds would leave threads waiting at the end of each."""
    order = np.argsort(low, kind="stable")
    best, jbest, n = np.inf, -1, 0
    while n < len(order):
        if n and low[order[n]] > best + guard(low[order[n]], best):
            break
        idx = order[n:n + batch]
        val = evaluate(idx)
        v = float(val.min())
        k = int(idx[val == v].min())
        if v < best or (v == best and k < jbest):
            best, jbest = v, k
        n += len(idx)
        batch = max(batch, min(2 * batch, BATCH_MAX))
    return jbest, best, n


def select_exact(P: Prepared, A, B):
    val = fast.exact_tvar_all(P.Ft, A, B, P.alpha)
    j = int(np.argmin(val))
    return j, float(val[j]), len(A)


def _exact_subset(P, A, B):
    return lambda idx: fast.exact_tvar_all(P.Ft, np.ascontiguousarray(A[idx]),
                                           np.ascontiguousarray(B[idx]), P.alpha)


def select_bracket(P: Prepared, A, B, batch: int = 64):
    """Lower bound: surrogate risk minus the half-width (a pass per
    candidate), then best-first exact evaluation."""
    At, Bt, gam = project_candidates(P, A, B)
    low = fast.exact_tvar_all(P.Zt, At, Bt, P.alpha) - gam * P.Ce
    return _best_first(low, _exact_subset(P, A, B), batch)


def select_cells(P: Prepared, A, B, batch: int = 64):
    """Lower bound: the cell-mean bound, from the cell means only; then
    best-first exact evaluation."""
    t = P.mean_tier if P.mean_tier is not None else P.tier
    low = (t.lower_stacked(A, B, P.g, P.alpha) if isinstance(t, CellMeanTier)
           else t.bounds_stacked(A, B, P.g, P.alpha, None)[0])
    return _best_first(low, _exact_subset(P, A, B), batch)
