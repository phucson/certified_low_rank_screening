"""Scenario-free cell bounds: a screening tier that touches no scenario.

The catalogue is partitioned once into M box cells in the retained coordinates
z = U'(F - mu).  Per candidate, with no pass over the N scenarios:

    lower bound   rho( P_j at the M cell means in R^d )
                  conditioning on the cell lowers a spectral risk measure
                  (Jensen plus convex-order consistency); no residual term.

    upper bounds  rho( Ptil_j at the M cell centroids in R^r )
                      + gamma_j C^e + Ltil_j C^q            quantised certificate
                  rho( Ptil_j on the box vertices, vertex weights averaged over
                       the scenarios of each cell ) + gamma_j C^e
                                                            vertex (Edmundson-
                                                            Madansky) bound

with C^e = rho(||e||), C^q = rho(||z - cell centroid||), Ltil_j = max_t
||U'b_jt||.  Both sides hold for every spectral risk measure; the statements
and proofs are in the revision's proof document (cell-mean lower bound,
quantised certificate, vertex upper bound with labelled corners).

Cost per candidate: O(M K d) for the lower bound, O(M K r) and O(2^r M K r)
for the two upper bounds, plus the weighted evaluation of the measure on the
atoms.  Preprocessing is O(N d r + N 2^r) once per catalogue and partition.
"""
from __future__ import annotations

import heapq

import numpy as np

from .spectral import rho, weights
from .certificate import Candidate, Projection
from . import fast

__all__ = ["rho_atoms", "box_partition", "CellTier"]


def rho_atoms(v: np.ndarray, p: np.ndarray, g) -> np.ndarray:
    """Spectral risk of discrete laws with atoms ``v`` ((n,) or (J, n)) and
    common masses ``p`` (n,) summing to one, for the distortion ``g``."""
    v2 = np.atleast_2d(np.asarray(v, dtype=float))
    o = np.argsort(-v2, axis=1)
    vs = np.take_along_axis(v2, o, axis=1)
    return _rho_sorted(vs, np.cumsum(np.asarray(p, dtype=float)[o], axis=1), g)


def _rho_sorted(vs: np.ndarray, cs: np.ndarray, g) -> np.ndarray:
    """Same, from values in decreasing order and their cumulative masses."""
    c = np.clip(cs, 0.0, 1.0)
    c[:, -1] = 1.0
    gc = g(c)
    w = np.diff(np.concatenate([np.zeros((len(c), 1)), gc], axis=1), axis=1)
    return (vs * w).sum(axis=1)


def box_partition(z: np.ndarray, M: int, a: float = 0.5) -> np.ndarray:
    """Greedy box partition of the rows of ``z`` into at most ``M`` cells.

    Repeatedly splits, at the midpoint of its longest side, the cell with the
    largest (diameter of bounding box) x (count)^a.  With a < 1 this refines
    sparse tail cells faster than an equal-mass partition would.  Returns the
    cell label of every row.
    """
    def prio(idx):
        if len(idx) < 2:
            return 0.0
        ext = z[idx].max(axis=0) - z[idx].min(axis=0)
        return float(np.linalg.norm(ext) * len(idx) ** a)

    heap = [(-prio(np.arange(len(z))), 0, np.arange(len(z)))]
    cnt, done = 1, []
    while heap and len(heap) + len(done) < M:
        pr, _, idx = heapq.heappop(heap)
        if pr == 0.0:
            done.append(idx)
            continue
        zz = z[idx]
        lo, hi = zz.min(axis=0), zz.max(axis=0)
        k = int(np.argmax(hi - lo))
        left = zz[:, k] <= 0.5 * (lo[k] + hi[k])
        for sub in (idx[left], idx[~left]):
            heapq.heappush(heap, (-prio(sub), cnt, sub))
            cnt += 1
    label = np.empty(len(z), dtype=np.int64)
    for q, idx in enumerate(done + [h[2] for h in heap]):
        label[idx] = q
    return label


class CellTier:
    """Cell statistics for one projection and one partition.

    Attributes: ``label`` (N,), ``mass`` (M,), ``Fbar`` (M, d) cell means,
    ``zbar`` (M, r) cell centroids, ``V`` (nV, r) box vertices with weights
    ``W`` (nV,).
    """

    def __init__(self, proj: Projection, M: int, a: float = 0.5,
                 label: np.ndarray | None = None):
        z, N, r = proj.z, proj.N, proj.r
        self.proj = proj
        self.label = box_partition(z, M, a) if label is None else label
        lab = self.label
        self.M = int(lab.max()) + 1
        cnt = np.bincount(lab, minlength=self.M).astype(float)
        self.mass = cnt / N
        self.Fbar = np.column_stack(
            [np.bincount(lab, weights=proj.F[:, k], minlength=self.M)
             for k in range(proj.F.shape[1])]) / cnt[:, None]
        self.zbar = (self.Fbar - proj.mu) @ proj.U

        # bounding box of every cell, then scenario-averaged multilinear weights
        order = np.argsort(lab, kind="stable")
        starts = np.concatenate([[0], np.cumsum(cnt[:-1]).astype(np.int64)])
        lo = np.minimum.reduceat(z[order], starts, axis=0)
        hi = np.maximum.reduceat(z[order], starts, axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        t = (z - lo[lab]) / span[lab]                       # in [0, 1]
        V, W = [], []
        for code in range(2 ** r):
            eta = np.array([(code >> k) & 1 for k in range(r)])
            wi = np.prod(np.where(eta[None, :] == 1, t, 1.0 - t), axis=1)
            wc = np.bincount(lab, weights=wi, minlength=self.M) / N
            keep = wc > 0
            V.append((lo + eta * (hi - lo))[keep])
            W.append(wc[keep])
        self.V = np.concatenate(V)
        self.W = np.concatenate(W)
        self._qnorm = np.linalg.norm(z - self.zbar[lab], axis=1)
        self._const = {}
        self._T = dict(Fbar=np.ascontiguousarray(self.Fbar.T),
                       zbar=np.ascontiguousarray(self.zbar.T),
                       V=np.ascontiguousarray(self.V.T))

    # ----- constants ------------------------------------------------------
    def constants(self, g) -> tuple[float, float]:
        """(C^e, C^q) for the distortion ``g``; cached per distortion object."""
        key = id(g)
        if key not in self._const:
            w = weights(self.proj.N, g)
            self._const[key] = (rho(self.proj.enorm, w), rho(self._qnorm, w))
        return self._const[key]

    # ----- one candidate, NumPy reference -----------------------------------
    def _surrogate_data(self, c: Candidate):
        U, mu = self.proj.U, self.proj.mu
        bt = c.b @ U
        at = c.a + c.b @ mu
        gam = float(np.linalg.norm(c.b - bt @ U.T, axis=1).max())
        return at, bt, gam, float(np.linalg.norm(bt, axis=1).max())

    def lower(self, c: Candidate, g) -> float:
        return float(rho_atoms(c.evaluate(self.Fbar), self.mass, g)[0])

    def upper_quantised(self, c: Candidate, g) -> float:
        at, bt, gam, Lt = self._surrogate_data(c)
        Ce, Cq = self.constants(g)
        v = (at[None, :] + self.zbar @ bt.T).max(axis=1)
        return float(rho_atoms(v, self.mass, g)[0]) + gam * Ce + Lt * Cq

    def upper_vertex(self, c: Candidate, g) -> float:
        at, bt, gam, _ = self._surrogate_data(c)
        Ce, _ = self.constants(g)
        v = (at[None, :] + self.V @ bt.T).max(axis=1)
        return float(rho_atoms(v, self.W, g)[0]) + gam * Ce

    # ----- whole population -------------------------------------------------
    def bounds(self, cands, g, alpha: float | None = None,
               upper: str = "vertex", chunk: int = 256):
        """(lower, upper) for every candidate.

        ``upper`` is "vertex", "quantised" or "best" (the smaller of the two).
        If ``alpha`` is given the measure is TVaR(alpha) and the compiled
        weighted-selection path is used; ``g`` must then be ``tvar(alpha)``.
        Without Numba, or for candidates with unequal K, falls back to the
        per-candidate NumPy reference.
        """
        if upper not in ("vertex", "quantised", "best"):
            raise ValueError(upper)
        same_K = len({c.K for c in cands}) == 1
        if not (fast.HAVE_NUMBA and same_K):
            lb = np.array([self.lower(c, g) for c in cands])
            uv = (np.array([self.upper_vertex(c, g) for c in cands])
                  if upper != "quantised" else None)
            uq = (np.array([self.upper_quantised(c, g) for c in cands])
                  if upper != "vertex" else None)
            return lb, _pick(uv, uq, upper)

        if alpha is not None:
            s = np.array([0.0, 0.5 * (1 - alpha), 1 - alpha, 0.5, 1.0])
            if not np.allclose(g(s), np.minimum(s / (1 - alpha), 1.0)):
                raise ValueError("alpha does not match the distortion g")
        A, B = fast.stack(cands)
        U, mu = self.proj.U, self.proj.mu
        Bt = np.ascontiguousarray(B @ U)                           # (J, K, r)
        At = np.ascontiguousarray(A + B @ mu)
        gam = np.linalg.norm(B - Bt @ U.T, axis=2).max(axis=1)
        Lt = np.linalg.norm(Bt, axis=2).max(axis=1)
        Ce, Cq = self.constants(g)

        def risk(Xt, w, a_, b_):
            if alpha is not None:
                return fast.tvar_atoms_all(Xt, w, a_, b_, alpha)
            out = np.empty(len(a_))
            for i in range(0, len(a_), chunk):
                vs, cs = fast.sorted_atoms_all(Xt, w, a_[i:i + chunk],
                                               b_[i:i + chunk])
                out[i:i + chunk] = _rho_sorted(vs, cs, g)
            return out

        lb = risk(self._T["Fbar"], self.mass, A, B)
        uv = (risk(self._T["V"], self.W, At, Bt) + gam * Ce
              if upper != "quantised" else None)
        uq = (risk(self._T["zbar"], self.mass, At, Bt) + gam * Ce + Lt * Cq
              if upper != "vertex" else None)
        return lb, _pick(uv, uq, upper)


def _pick(uv, uq, upper):
    if upper == "vertex":
        return uv
    if upper == "quantised":
        return uq
    return np.minimum(uv, uq)
