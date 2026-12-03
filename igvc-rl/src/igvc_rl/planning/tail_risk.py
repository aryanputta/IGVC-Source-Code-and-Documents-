"""Offline empirical upper-tail risk for equally weighted loss samples."""
import numpy as np


def empirical_cvar(losses, alpha=0.95):
    """Mean of the worst (1-alpha) probability mass, including fractional atoms."""
    x = np.asarray(losses, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("losses must be a finite nonempty vector")
    if not np.isfinite(alpha) or not 0 <= alpha < 1:
        raise ValueError("alpha must lie in [0,1)")
    x = np.sort(x)[::-1]
    mass = (1-alpha)*len(x)
    k = int(mass)
    weights = np.ones(k)/mass
    result = float(weights @ x[:k])
    if k < len(x):
        result += ((mass-k)/mass)*x[k]
    return result
