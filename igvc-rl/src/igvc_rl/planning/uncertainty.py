"""Experimental uncertainty utilities; not connected to vehicle commands."""
import math
import numpy as np


def directional_margin(covariance, direction, sigma=3.0):
    """Return a one-dimensional Gaussian uncertainty margin in metres."""
    p = np.asarray(covariance, dtype=float)
    n = np.asarray(direction, dtype=float)
    if p.shape != (2, 2) or n.shape != (2,) or not np.isfinite(p).all() or not np.isfinite(n).all():
        raise ValueError("invalid covariance or direction")
    if not math.isfinite(sigma) or sigma < 0 or not np.allclose(p, p.T, atol=1e-12, rtol=0):
        raise ValueError("invalid sigma or asymmetric covariance")
    if np.linalg.eigvalsh(p)[0] < -1e-12:
        raise ValueError("covariance must be positive semidefinite")
    norm = math.hypot(*n)
    if norm == 0 or not math.isfinite(norm):
        raise ValueError("invalid direction norm")
    n = n / norm
    return sigma * math.sqrt(max(0.0, float(n @ p @ n)))


def occupancy_update(prior_log_odds, evidence_log_odds, base_log_odds=0.0, limit=10.0):
    """Bayesian log-odds update with bounded accumulation."""
    if not all(math.isfinite(v) for v in (prior_log_odds, evidence_log_odds, base_log_odds, limit)) or limit <= 0:
        raise ValueError("invalid log odds")
    return max(-limit, min(limit, prior_log_odds + evidence_log_odds - base_log_odds))
