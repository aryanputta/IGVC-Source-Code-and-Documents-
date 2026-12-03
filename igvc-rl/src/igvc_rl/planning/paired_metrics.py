"""Offline paired evaluation; independent course clusters are the sampling unit."""
import numpy as np


def paired_bootstrap(candidate, baseline, *, seed=42, draws=10000):
    """Inputs are matched course-level scores, one value per independent course."""
    a, b = np.asarray(candidate, dtype=float), np.asarray(baseline, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or a.size < 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("need at least two finite paired course scores")
    if not isinstance(draws, int) or not 1 <= draws <= 100000:
        raise ValueError("invalid bootstrap count")
    delta = a - b
    if not np.isfinite(delta).all():
        raise ValueError("difference overflow")
    rng = np.random.default_rng(seed)
    means = np.array([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(draws)])
    lo, hi = np.quantile(means, [.025, .975])
    return {"mean_difference": float(delta.mean()), "ci95": [float(lo), float(hi)], "courses": len(delta)}
