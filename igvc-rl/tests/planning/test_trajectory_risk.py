import numpy as np
import pytest
from igvc_rl.planning.trajectory_risk import select_trajectory


def test_tail_changes_decision():
    losses = [[1]*19+[21], [3]*20]
    assert select_trajectory(losses, 0)[0] == 0
    assert select_trajectory(losses, 1)[0] == 1


def test_ties():
    i, scores = select_trajectory([[1,2],[1,2]])
    assert i == 0
    np.testing.assert_equal(scores[0],scores[1])


def test_invalid():
    with pytest.raises(ValueError):
        select_trajectory([[1,2]], -1)
    with pytest.raises(ValueError):
        select_trajectory([[1,float("inf")]])
