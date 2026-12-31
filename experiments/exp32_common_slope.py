"""How many candidates of the main table lie in the common-shift subclass
(revision; Proposition "geometry-aware half-width", part (b)).

A candidate belongs to it when all its pieces have the same slope once the
retained directions are projected out.  Counted on the populations, the
catalogues (N = 40,000, seed 1) and the ranks of the main table.  `identical`
counts the candidates whose full slopes already coincide, for which the loss
is affine whatever the projection.

Run from experiments/:
    python3 exp32_common_slope.py --casdatasets ../CASdatasets
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import Projection, assert_version, dump
from certproj.data import treasury_catalogue, catastrophe_catalogue
from certproj.populations import bond_books, treaties

TOL = 1e-9          # relative to the largest slope norm of the candidate


def spread(b):
    """Largest distance between two rows."""
    return max(np.linalg.norm(x - y) for x in b for y in b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--casdatasets", required=True)
    ap.add_argument("-N", type=int, default=40_000); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="../results/common_slope.json")
    a = ap.parse_args()
    assert_version()
    T = treasury_catalogue(a.casdatasets, a.N, a.seed)
    C = catastrophe_catalogue(a.casdatasets, a.N, a.seed)[0]
    rows = []
    for name, F, pop in (("Treasury, m=4", T, bond_books(400, 4, K=5, seed=104)),
                         ("Treasury, m=8", T, bond_books(400, 8, K=5, seed=108)),
                         ("Catastrophe", C, treaties(300, K=4, seed=0))):
        same = sum(spread(c.b) <= TOL * np.linalg.norm(c.b, axis=1).max() for c in pop)
        for r in (1, 2, 3, 4):
            U = Projection(F, r).U
            n = sum(spread(c.b - (c.b @ U) @ U.T) <= TOL * np.linalg.norm(c.b, axis=1).max() for c in pop)
            rows.append(dict(dataset=name, r=r, J=len(pop), common=int(n), identical=int(same)))
            print(f"{name:<14} r={r}: {n} of {len(pop)} share one discarded slope, {same} have identical slopes")
    dump(a.out, rows, dict(vars(a), tol=TOL))
