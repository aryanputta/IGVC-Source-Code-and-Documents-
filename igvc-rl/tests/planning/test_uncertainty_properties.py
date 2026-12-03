import numpy as np
import pytest
from igvc_rl.planning.uncertainty import directional_margin, occupancy_update


def test_rotation_invariance():
    rng = np.random.default_rng(42)
    for _ in range(100):
        a = rng.normal(size=(2, 2))
        p = a @ a.T
        n = rng.normal(size=2)
        theta = rng.uniform(-np.pi, np.pi)
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s], [s, c]])
        assert directional_margin(rot @ p @ rot.T, rot @ n) == pytest.approx(directional_margin(p, n))


def test_occupancy_bounds_and_monotonicity():
    rng = np.random.default_rng(43)
    for prior, e1, e2, base in rng.normal(size=(200, 4)) * 20:
        low, high = sorted((e1, e2))
        a = occupancy_update(prior, low, base)
        b = occupancy_update(prior, high, base)
        assert -10 <= a <= b <= 10
