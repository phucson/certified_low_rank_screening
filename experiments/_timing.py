"""Shared helpers of the end-to-end timing experiments (exp21, exp22, exp24)."""
import resource, time
import numpy as np


def timed(fn, repeat):
    """Run ``fn`` ``repeat`` times; return the wall-clock time of every run
    and the result of the last one.  Nothing is scaled or extrapolated."""
    ts, out = [], None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return ts, out


def summary(ts):
    """Median, range and the raw times of a list of runs."""
    return dict(median=float(np.median(ts)), min=float(np.min(ts)),
                max=float(np.max(ts)), raw=[float(t) for t in ts])


def ratio(num, den):
    """num / den, or None when the denominator is zero (standard JSON)."""
    return float(num / den) if den > 0 else None


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
