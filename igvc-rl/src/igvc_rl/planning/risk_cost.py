"""Offline clearance scoring; not a certified safety constraint."""
import math
from .uncertainty import directional_margin


def clearance_slack(distance, footprint_radius, buffer, covariance, normal, sigma=3.0):
    """Signed clearance after geometric and directional uncertainty margins."""
    if not all(math.isfinite(v) and v >= 0 for v in (distance, footprint_radius, buffer)):
        raise ValueError("distance and margins must be finite and nonnegative")
    return distance - footprint_radius - buffer - directional_margin(covariance, normal, sigma)


def clearance_penalty(slack, scale=1.0):
    """Quadratic penalty for negative clearance; zero for nonnegative slack."""
    if not math.isfinite(slack) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid slack or scale")
    return (max(0.0, -slack) / scale) ** 2
