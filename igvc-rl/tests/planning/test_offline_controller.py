import numpy as np
from igvc_rl.planning.offline_controller import choose_control


def test_open_course():
    u,ok=choose_control([0,0,0],[3,0],np.empty((0,2)),[])
    assert ok
    np.testing.assert_allclose(u,[1,0])


def test_blocked():
    u,ok=choose_control([0,0,0],[3,0],[[0,0]],[1])
    assert not ok
    np.testing.assert_allclose(u,[0,0])
