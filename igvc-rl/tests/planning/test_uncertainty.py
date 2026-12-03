import numpy as np
import pytest

from igvc_rl.planning.uncertainty import directional_margin, occupancy_update


def test_directional_margin():
    p = np.diag([4.0, 1.0])
    assert directional_margin(p, [2, 0]) == pytest.approx(6)
    assert directional_margin(p, [0, 1]) == pytest.approx(3)
    assert directional_margin(p, [1, 1]) == pytest.approx(3 * np.sqrt(2.5))


@pytest.mark.parametrize("p,n", [([[1, 2], [0, 1]], [1, 0]), (np.diag([-1, 1]), [1, 0]), (np.eye(2), [0, 0]), (np.eye(2), [np.nan, 0])])
def test_invalid_margin(p, n):
    with pytest.raises(ValueError):
        directional_margin(p, n)


def test_occupancy():
    assert occupancy_update(1, 2, 0.5) == 2.5
    assert occupancy_update(9, 5) == 10
    assert occupancy_update(-9, -5) == -10
    with pytest.raises(ValueError):
        occupancy_update(float("nan"), 0)
