"""Treasury catalogue at half, once and twice the bandwidth of the paper.

Same resampled observations (seed), candidates, cells and rule; only the
kernel noise changes.  Reported per bandwidth: variance retained at ranks one
to three, median exact risk of the population, and the rows of the projection
comparison (exp29): shares decided by the cell bounds and by the bracket,
classification and search times against exact evaluation, with every label,
minimiser and bound checked against exact evaluation.
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "..")
from certproj import fast, assert_version, dump
from certproj.data import treasury_catalogue, yield_changes, silverman_bandwidth
from certproj.populations import bond_books
from exp29_projection_ablation import run, exact
from _timing import peak_rss_gb

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--casdatasets", required=True)
    ap.add_argument("-N", type=int, default=1_000_000); ap.add_argument("-J", type=int, default=8192)
    ap.add_argument("--factors", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--cells", type=int, nargs="+", default=[512]); ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--threads", type=int, nargs="+", default=[1]); ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", default="../results/bandwidth.json")
    a = ap.parse_args(); assert_version(); rows = []; info = []
    x = yield_changes(a.casdatasets); h0 = silverman_bandwidth(*x.shape)
    for f in a.factors:
        F = treasury_catalogue(a.casdatasets, a.N, a.seed, h=f * h0)
        ev = np.sort(np.linalg.eigvalsh(np.cov(F.T)))[::-1]; var = (np.cumsum(ev) / ev.sum())[:3]
        for m, s in ((4, 103), (8, 107)):
            cands = bond_books(a.J, m, K=5, seed=s + a.seed); A, B = fast.stack([c for c in cands if c.b.any()])
            fast.set_threads(a.threads[0]); Fc = np.ascontiguousarray(F - F.mean(axis=0))
            v = exact(np.ascontiguousarray(Fc.T), A, B)
            info.append(dict(factor=f, h=f * h0, m=m, variance=var.tolist(), median_risk=float(np.median(v)), iqr=float(np.subtract(*np.percentile(v, [75, 25])))))
            print(f"\n### bandwidth {f:g} x {h0:.3f}: variance retained {np.round(var, 4).tolist()}, m={m}: median risk {info[-1]['median_risk']:.6g}, IQR {info[-1]['iqr']:.4g}", flush=True)
            n0 = len(rows); run(f"Treasury, m={m}, h x {f:g}", F, cands, a, rows)
            for r in rows[n0:]: r["factor"] = f
    dump(a.out, rows, dict(vars(a), h0=h0, catalogues=info, alpha=0.99, threshold="median exact risk of the population", timing="preprocessing included", peak_rss_gb=peak_rss_gb()))
