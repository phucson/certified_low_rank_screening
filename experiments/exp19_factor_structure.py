"""Factor structure of every catalogue (revision; experiment E7).

For each catalogue: dimension, cumulative share of variance of the leading
principal components, two effective ranks (participation ratio and entropy),
and, per rank r, the size and tail of the residual: C^e_sigma(U_r) for
TVaR(0.99) relative to the same functional of the uncompressed norm
||F - mu||, and a Hill estimate of the tail index of ||e|| from the largest
1% of the scenarios (smaller means heavier).
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import Projection, FAMILIES, weights, rho, assert_version, dump
from certproj.data import (treasury_catalogue, catastrophe_catalogue,
                           synthetic_catalogue, count_distinct_rows)


def hill(x, frac=0.01):
    x = np.sort(x)[::-1]
    k = max(int(frac * len(x)), 10)
    return float(1.0 / np.mean(np.log(x[:k] / x[k])))


def run(name, F, rows):
    N, d = F.shape
    ev = np.linalg.eigvalsh(np.cov(F, rowvar=False))[::-1]
    p = ev / ev.sum()
    g = FAMILIES["TVaR(0.99)"]; w = weights(N, g)
    full = np.linalg.norm(F - F.mean(axis=0), axis=1)
    C0 = rho(full, w)
    row = dict(dataset=name, N=N, d=d, distinct_rows=count_distinct_rows(F),
               shares=[float(x) for x in np.cumsum(p)],
               participation_ratio=float(1.0 / np.sum(p ** 2)),
               entropy_rank=float(np.exp(-np.sum(p * np.log(p)))),
               hill_full=hill(full), ranks=[])
    print(f"\n=== {name}: N={N:,}, d={d}; effective rank {row['participation_ratio']:.2f} (participation), "
          f"{row['entropy_rank']:.2f} (entropy); tail index of ||F - mu|| {row['hill_full']:.2f}")
    print(f"{'r':>3}{'var. share':>12}{'C^e / C^0':>11}{'tail index of ||e||':>21}")
    for r in range(1, min(d, 5)):
        proj = Projection(F, r)
        o = dict(r=r, share=float(np.cumsum(p)[r - 1]), Ce_ratio=float(proj.constant(g) / C0),
                 hill_e=hill(proj.enorm))
        row["ranks"].append(o)
        print(f"{r:>3}{o['share']:>12.4f}{o['Ce_ratio']:>11.3f}{o['hill_e']:>21.2f}")
    rows.append(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--casdatasets", required=True)
    ap.add_argument("-N", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="../results/factor_structure.json")
    a = ap.parse_args()
    assert_version()
    rows = []
    run("Treasury (smoothed bootstrap)", treasury_catalogue(a.casdatasets, a.N, a.seed), rows)
    run("Catastrophe", catastrophe_catalogue(a.casdatasets, a.N, a.seed)[0], rows)
    run("Synthetic Student-t, d=8", synthetic_catalogue(a.N, 0, d=8), rows)
    dump(a.out, rows, dict(N=a.N, seed=a.seed, seeds=dict(catalogue_real=a.seed, catalogue_synthetic=0),
                           sigma="TVaR(0.99)", hill_fraction=0.01))
