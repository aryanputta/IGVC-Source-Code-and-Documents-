import numpy as np
from igvc_rl.planning.trajectory_clearance import swept_clearance


def test_between_samples():
    x=[[[0,0,0],[2,0,0]],[[0,2,0],[2,2,0]]]
    np.testing.assert_allclose(swept_clearance(x,[[1,0]],[.2],.1),[-.3,1.7])


def test_stationary():
    np.testing.assert_allclose(swept_clearance([[[0,0,0],[0,0,0]]],[[1,0]],[.2]),[.8])


def test_empty():
    assert np.isinf(swept_clearance(np.zeros((1,2,3)),np.empty((0,2)),[])[0])
