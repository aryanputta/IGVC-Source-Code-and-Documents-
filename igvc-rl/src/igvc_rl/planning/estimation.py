"""Experimental linearized pose estimator, offline use only."""
import numpy as np


def predict_pose(x, p, v, omega, dt, q):
    x, p, q = map(lambda a: np.asarray(a, dtype=float), (x,p,q))
    if x.shape != (3,) or p.shape != (3,3) or q.shape != (3,3) or dt <= 0 or not all(np.isfinite(a).all() for a in (x,p,q,[v,omega,dt])):
        raise ValueError('invalid prediction input')
    for c in (p,q):
        if not np.allclose(c,c.T) or np.linalg.eigvalsh(c)[0] < -1e-10:
            raise ValueError('invalid covariance')
    theta = x[2] + omega*dt/2
    f = np.eye(3)
    f[0,2] = -v*dt*np.sin(theta)
    f[1,2] = v*dt*np.cos(theta)
    y = x + dt*np.array([v*np.cos(theta),v*np.sin(theta),omega])
    y[2] = (y[2]+np.pi)%(2*np.pi)-np.pi
    c = f@p@f.T+q
    return y,(c+c.T)/2


def update_gps(x,p,z,r,gate=9.21):
    x,p,z,r = map(lambda a: np.asarray(a,dtype=float),(x,p,z,r))
    if x.shape!=(3,) or p.shape!=(3,3) or z.shape!=(2,) or r.shape!=(2,2) or not all(np.isfinite(a).all() for a in (x,p,z,r,gate)) or gate<=0:
        raise ValueError('invalid update input')
    if not np.allclose(p,p.T) or not np.allclose(r,r.T) or np.linalg.eigvalsh(p)[0]<-1e-10 or np.linalg.eigvalsh(r)[0]<=0:
        raise ValueError('invalid covariance')
    h=np.eye(3)[:2]; innovation=z-h@x; s=h@p@h.T+r
    if innovation@np.linalg.solve(s,innovation)>gate:
        return x.copy(),p.copy(),False
    k=np.linalg.solve(s,h@p).T
    a=np.eye(3)-k@h
    c=a@p@a.T+k@r@k.T
    y=x+k@innovation; y[2]=(y[2]+np.pi)%(2*np.pi)-np.pi
    return y,(c+c.T)/2,True
