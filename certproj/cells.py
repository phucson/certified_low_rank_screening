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

__all__ = ["rho_atoms", "box_partition", "CellTier", "CellMeanTier",
           "vertex_memory_gb"]


def vertex_memory_gb(cells: int, r: int) -> float:
    """Approximate peak memory, in GB, of the vertex arrays of a
    :class:`CellTier` with ``cells`` cells at rank ``r``: the (cells, 2^r)
    weight sums, and the vertex coordinates held as a list, as (nV, r) and
    as its transpose."""
    return 8.0 * cells * 2.0 ** r * (2 + 4 * r) / 1e9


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


def box_partition(z: np.ndarray, M: int, a: float = 0.5,
                  compiled: bool | None = None) -> np.ndarray:
    """Greedy box partition of the rows of ``z`` into at most ``M`` cells.

    Repeatedly splits, at the midpoint of its longest side, the cell with the
    largest (diameter of bounding box) x (count)^a.  With a < 1 this refines
    sparse tail cells faster than an equal-mass partition would.  Returns the
    cell label of every row; cells are numbered by first appearance in row
    order.  ``compiled`` selects the Numba kernel (default: when available);
    ``compiled=False`` is the NumPy reference, which gives the same cells.
    """
    if compiled is None:
        compiled = fast.HAVE_NUMBA
    if compiled:
        return fast.box_partition(z, M, a)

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
    for q, idx in enumerate(c for c in done + [h[2] for h in heap] if len(c)):
        label[idx] = q
    _, first, inv = np.unique(label, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[inv]


def _check_labels(label, N: int) -> np.ndarray:
    """A user partition as contiguous labels 0..M-1 with every cell occupied.
    Any integer labels are accepted and renumbered; anything else is refused."""
    lab = np.asarray(label)
    if lab.shape != (N,):
        raise ValueError(f"label must have one entry per scenario, shape ({N},); got {lab.shape}")
    if not np.issubdtype(lab.dtype, np.integer):
        if not (np.issubdtype(lab.dtype, np.floating) and np.all(np.isfinite(lab))
                and np.all(lab == np.round(lab))):
            raise ValueError("cell labels must be integers")
        lab = lab.astype(np.int64)
    return np.ascontiguousarray(np.unique(lab, return_inverse=True)[1].reshape(N),
                                dtype=np.int64)


def _check_alpha(g, alpha):
    """The compiled TVaR path may be used only for the distortion built by
    ``tvar(alpha)``; a distortion that does not carry its level is compared
    on a grid, which can refuse but cannot prove equality."""
    if alpha is None:
        return
    ga = getattr(g, "alpha", None)
    if ga is not None:
        if float(ga) != float(alpha):
            raise ValueError(f"alpha = {alpha!r} does not match the distortion, "
                             f"which is TVaR({ga!r})")
        return
    from .spectral import tail_fraction
    t = tail_fraction(alpha)
    sgrid = np.linspace(0.0, 1.0, 2001)
    if not np.allclose(g(sgrid), np.minimum(sgrid / t, 1.0), rtol=0, atol=1e-12):
        raise ValueError("alpha does not match the distortion g")


def _risk(Xt, w, a_, b_, g, alpha, chunk, max_gb):
    """Risk of every candidate on the atoms Xt (dim, n) with masses w."""
    if alpha is not None:
        return fast.tvar_atoms_all(Xt, w, a_, b_, alpha)
    # The sorted route holds about seven (candidates, atoms) arrays at its
    # peak, far more than the vertex arrays themselves when there are many
    # cells: shrink the chunk so that it stays inside max_gb.  The values do
    # not depend on the chunk.
    step = max(1, min(int(chunk), int(max_gb * 1e9 / (56.0 * Xt.shape[1]))))
    out = np.empty(len(a_))
    for i in range(0, len(a_), step):
        vs, cs = fast.sorted_atoms_all(Xt, w, a_[i:i + step], b_[i:i + step])
        out[i:i + step] = _rho_sorted(vs, cs, g)
    return out


class CellMeanTier:
    """The cell-mean lower bound alone: cell masses and full-space cell
    means, nothing else.  No boxes, vertices, centroids or constants are
    built, so the cost does not grow with 2^r; this is all a search for a
    minimiser needs.  ``lower_stacked`` gives rho(P(Fbar)) <= rho(P(F)) for
    every candidate, from the M cell means only.
    """

    def __init__(self, proj: Projection, M: int, a: float = 0.5,
                 label: np.ndarray | None = None,
                 compiled: bool | None = None, max_gb: float = 4.0):
        if label is None and int(M) < 1:
            raise ValueError("at least one cell is needed")
        if compiled is None:
            compiled = fast.HAVE_NUMBA
        self.proj, self.max_gb = proj, float(max_gb)
        lab = (box_partition(proj.z, int(M), a, compiled) if label is None
               else _check_labels(label, proj.N))
        self.label, self.M = lab, int(lab.max()) + 1
        cnt = np.bincount(lab, minlength=self.M).astype(float)
        self.Fbar = np.column_stack(
            [np.bincount(lab, weights=proj.F[:, k], minlength=self.M)
             for k in range(proj.F.shape[1])]) / cnt[:, None]
        self.mass = cnt / proj.N
        self._FbarT = np.ascontiguousarray(self.Fbar.T)

    def lower(self, c: Candidate, g) -> float:
        return float(rho_atoms(c.evaluate(self.Fbar), self.mass, g)[0])

    def lower_stacked(self, A, B, g, alpha: float | None = None,
                      chunk: int = 256) -> np.ndarray:
        _check_alpha(g, alpha)
        if not fast.HAVE_NUMBA:
            return np.array([self.lower(Candidate(a_, b_), g) for a_, b_ in zip(A, B)])
        return _risk(self._FbarT, self.mass, A, B, g, alpha, chunk, self.max_gb)


class CellTier:
    """Cell statistics for one projection and one partition.

    Attributes: ``label`` (N,), ``mass`` (M,), ``Fbar`` (M, d) cell means,
    ``zbar`` (M, r) cell centroids, ``V`` (nV, r) box vertices with weights
    ``W`` (nV,).
    """

    def __init__(self, proj: Projection, M: int, a: float = 0.5,
                 label: np.ndarray | None = None,
                 compiled: bool | None = None, max_gb: float = 4.0):
        z, N, r = proj.z, proj.N, proj.r
        if compiled is None:
            compiled = fast.HAVE_NUMBA
        self.proj = proj
        self.max_gb = float(max_gb)
        if label is None and int(M) < 1:
            raise ValueError("at least one cell is needed")
        if label is not None:
            label = _check_labels(label, N)
        # Every cell carries 2^r box vertices, so the vertex arrays grow as
        # M 2^r (r + 1): refuse a size that cannot be meant before allocating.
        cells = int(M) if label is None else int(np.max(label)) + 1
        need_gb = vertex_memory_gb(cells, r)
        if need_gb > max_gb:
            raise ValueError(
                f"CellTier with {cells} cells at rank {r} has {cells} x 2^{r} "
                f"box vertices and needs about {need_gb:.1f} GB; the limit is "
                f"max_gb={max_gb:g}.  Use a lower rank or fewer cells, or "
                f"raise max_gb if this is intended")
        self.label = (box_partition(z, M, a, compiled) if label is None
                      else np.ascontiguousarray(label, dtype=np.int64))
        lab = self.label
        self.M = int(lab.max()) + 1

        # two passes over the scenarios: cell means and boxes, then the
        # scenario-averaged multilinear weights of the box corners
        if compiled:
            cnt, Fsum, lo, hi = fast.cell_sums(proj.F, z, lab, self.M)
            self.Fbar = Fsum / cnt[:, None]
            self.zbar = (self.Fbar - proj.mu) @ proj.U
            Wsum, self._qnorm = fast.cell_weights(z, lab, lo, hi, self.zbar)
        else:
            cnt = np.bincount(lab, minlength=self.M).astype(float)
            self.Fbar = np.column_stack(
                [np.bincount(lab, weights=proj.F[:, k], minlength=self.M)
                 for k in range(proj.F.shape[1])]) / cnt[:, None]
            self.zbar = (self.Fbar - proj.mu) @ proj.U
            order = np.argsort(lab, kind="stable")
            starts = np.concatenate([[0], np.cumsum(cnt[:-1]).astype(np.int64)])
            lo = np.minimum.reduceat(z[order], starts, axis=0)
            hi = np.maximum.reduceat(z[order], starts, axis=0)
            span = np.where(hi > lo, hi - lo, 1.0)
            t = (z - lo[lab]) / span[lab]                   # in [0, 1]
            Wsum = np.empty((self.M, 2 ** r))
            for code in range(2 ** r):
                eta = np.array([(code >> k) & 1 for k in range(r)])
                wi = np.prod(np.where(eta[None, :] == 1, t, 1.0 - t), axis=1)
                Wsum[:, code] = np.bincount(lab, weights=wi, minlength=self.M)
            self._qnorm = np.linalg.norm(z - self.zbar[lab], axis=1)
        self.mass = cnt / N
        V, W = [], []
        for code in range(2 ** r):
            eta = np.array([(code >> k) & 1 for k in range(r)])
            wc = Wsum[:, code] / N
            keep = wc > 0
            V.append((lo + eta * (hi - lo))[keep])
            W.append(wc[keep])
        self.V = np.concatenate(V)
        self.W = np.concatenate(W)
        self._const = {}
        self._T = dict(Fbar=np.ascontiguousarray(self.Fbar.T),
                       zbar=np.ascontiguousarray(self.zbar.T),
                       V=np.ascontiguousarray(self.V.T))

    # ----- constants ------------------------------------------------------
    def constants(self, g) -> tuple[float, float]:
        """(C^e, C^q) for the distortion ``g``; cached per distortion object.

        The cache is keyed by the object itself, which it therefore keeps
        alive.  Keying by ``id(g)`` would hand the constants of a distortion
        that has been freed to the next one allocated at the same address.
        """
        try:
            if g in self._const:
                return self._const[g]
        except TypeError:                  # unhashable distortion: no caching
            w = weights(self.proj.N, g)
            return rho(self.proj.enorm, w), rho(self._qnorm, w)
        w = weights(self.proj.N, g)
        self._const[g] = (rho(self.proj.enorm, w), rho(self._qnorm, w))
        return self._const[g]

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

        ``upper`` is "vertex", "quantised" or "best" (the smaller of the two),
        or None to compute the lower bound only (the upper is then None).
        If ``alpha`` is given the measure is TVaR(alpha) and the compiled
        weighted-selection path is used; ``g`` must then be ``tvar(alpha)``.
        Without Numba, or for candidates with unequal K, falls back to the
        per-candidate NumPy reference.  ``chunk`` is the largest number of
        candidates sorted at once; it is reduced when the working arrays
        would otherwise exceed the ``max_gb`` given to the constructor.
        """
        if upper not in ("vertex", "quantised", "best", None):
            raise ValueError(upper)
        want_v, want_q = upper in ("vertex", "best"), upper in ("quantised", "best")
        same_K = len({c.K for c in cands}) == 1
        if not (fast.HAVE_NUMBA and same_K):
            lb = np.array([self.lower(c, g) for c in cands])
            uv = (np.array([self.upper_vertex(c, g) for c in cands])
                  if want_v else None)
            uq = (np.array([self.upper_quantised(c, g) for c in cands])
                  if want_q else None)
            return lb, _pick(uv, uq, upper)

        A, B = fast.stack(cands)
        return self.bounds_stacked(A, B, g, alpha, upper, chunk)

    def bounds_stacked(self, A, B, g, alpha: float | None = None,
                       upper: str | None = "vertex", chunk: int = 256):
        """The same from stacked coefficients A (J, K), B (J, K, d); needs
        Numba.  With ``upper=None`` only the lower bound is computed: no
        slope is projected and no constant evaluated."""
        if upper not in ("vertex", "quantised", "best", None):
            raise ValueError(upper)
        _check_alpha(g, alpha)
        lb = _risk(self._T["Fbar"], self.mass, A, B, g, alpha, chunk, self.max_gb)
        if upper is None:
            return lb, None
        want_v, want_q = upper in ("vertex", "best"), upper in ("quantised", "best")
        U, mu = self.proj.U, self.proj.mu
        Bt = np.ascontiguousarray(B @ U)                           # (J, K, r)
        At = np.ascontiguousarray(A + B @ mu)
        gam = np.linalg.norm(B - Bt @ U.T, axis=2).max(axis=1)
        Ce, Cq = self.constants(g)
        uv = (_risk(self._T["V"], self.W, At, Bt, g, alpha, chunk, self.max_gb)
              + gam * Ce if want_v else None)
        uq = None
        if want_q:
            Lt = np.linalg.norm(Bt, axis=2).max(axis=1)
            uq = (_risk(self._T["zbar"], self.mass, At, Bt, g, alpha, chunk,
                        self.max_gb) + gam * Ce + Lt * Cq)
        return lb, _pick(uv, uq, upper)


def _pick(uv, uq, upper):
    if upper is None:
        return None
    if upper == "vertex":
        return uv
    if upper == "quantised":
        return uq
    return np.minimum(uv, uq)
