"""Offline selection among precomputed scenario loss vectors."""
import numpy as np
from .tail_risk import empirical_cvar


def select_trajectory(losses, weight=1., alpha=.95):
    """Rows are candidate trajectories; columns are matched scenarios."""
    x = np.asarray(losses, dtype=float)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("invalid scenario loss matrix")
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("invalid risk weight")
    scores = np.array([row.mean() + weight * empirical_cvar(row, alpha) for row in x])
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite scores")
    return int(np.argmin(scores)), scores
