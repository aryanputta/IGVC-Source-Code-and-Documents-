import numpy as np
from igvc_rl.planning.estimation import predict_pose, update_gps

def test_straight():
    x,p=predict_pose(np.zeros(3),np.eye(3),2,0,.5,np.eye(3)*.01)
    np.testing.assert_allclose(x,[1,0,0]); assert np.linalg.eigvalsh(p).min()>0

def test_gps():
    x,p,ok=update_gps(np.zeros(3),np.eye(3),[1,0],np.eye(2))
    assert ok; np.testing.assert_allclose(x,[.5,0,0]); np.testing.assert_allclose(np.diag(p),[.5,.5,1])

def test_outlier():
    x,p,ok=update_gps(np.zeros(3),np.eye(3),[100,0],np.eye(2)); assert not ok; np.testing.assert_array_equal(x,np.zeros(3))

def test_sequence():
    x=np.zeros(3); p=np.eye(3)
    for i in range(100):
        x,p=predict_pose(x,p,1,.1,.1,np.eye(3)*.001)
        if i%5==0: x,p,_=update_gps(x,p,x[:2]+.1,np.eye(2)*.1)
        assert np.linalg.eigvalsh(p).min()>=0
