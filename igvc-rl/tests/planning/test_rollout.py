import numpy as np
import pytest
from igvc_rl.planning.rollout import rollout
from igvc_rl.planning.estimation import predict_pose


def test_scalar_agreement():
    u = np.random.default_rng(7).normal(size=(5,20,2))
    initial = np.array([1.,2.,.3])
    states = rollout(initial,u,.1)
    for i in range(5):
        x = initial.copy()
        for t,(v,w) in enumerate(u[i]):
            x,_ = predict_pose(x,np.zeros((3,3)),v,w,.1,np.zeros((3,3)))
            np.testing.assert_allclose(states[i,t+1],x,atol=1e-12)


def test_stationary():
    np.testing.assert_allclose(rollout([0,0,0],np.zeros((2,3,2)),.1),0)


def test_invalid():
    with pytest.raises(ValueError):
        rollout([0,0,0],np.zeros((2,3,2)),0)
