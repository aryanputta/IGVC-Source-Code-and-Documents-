import numpy as np
import pytest
from igvc_rl.planning.risk_grid import risk_path


def test_risk_detour():
    blocked = np.zeros((3,5),bool)
    risk = np.zeros((3,5))
    risk[1,1:4] = 10
    direct,cost = risk_path(blocked,risk,(1,0),(1,4),0)
    assert cost == 4 and len(direct) == 5
    path,cost = risk_path(blocked,risk,(1,0),(1,4))
    assert cost == 6 and all(risk[p] == 0 for p in path)


def test_unreachable():
    blocked = np.zeros((3,3),bool)
    blocked[:,1] = True
    assert risk_path(blocked,np.zeros((3,3)),(1,0),(1,2)) == ([],float("inf"))


def test_invalid():
    with pytest.raises(ValueError):
        risk_path(np.zeros((2,2)),np.full((2,2),-1),(0,0),(1,1))
