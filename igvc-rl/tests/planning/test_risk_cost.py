import numpy as np
import pytest
from igvc_rl.planning.risk_cost import clearance_slack, clearance_penalty


def test_anisotropic_clearance():
    p = np.diag([0.04, 0.01])
    assert clearance_slack(1, .4, .1, p, [1, 0]) == pytest.approx(-.1)
    assert clearance_slack(1, .4, .1, p, [0, 1]) == pytest.approx(.2)


def test_penalty():
    assert clearance_penalty(.2) == 0
    assert clearance_penalty(-.2, .1) == pytest.approx(4)


def test_invalid():
    with pytest.raises(ValueError):
        clearance_slack(-1, .4, .1, np.eye(2), [1, 0])
    with pytest.raises(ValueError):
        clearance_penalty(1, 0)
