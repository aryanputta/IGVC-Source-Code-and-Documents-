"""Offline kinematic rollout; no actuator interface."""
import numpy as np


def rollout(initial, controls, dt):
    """Controls shape (candidates, horizon, 2), ordered speed and yaw rate."""
    x = np.asarray(initial, dtype=float)
    u = np.asarray(controls, dtype=float)
    if x.shape != (3,) or u.ndim != 3 or u.shape[-1] != 2 or not all(u.shape) or not np.isfinite(x).all() or not np.isfinite(u).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError("invalid rollout inputs")
    states = np.empty((u.shape[0], u.shape[1]+1, 3))
    states[:,0] = x
    for t in range(u.shape[1]):
        prev = states[:,t]
        v,w = u[:,t].T
        mid = prev[:,2]+w*dt/2
        states[:,t+1,0] = prev[:,0]+v*dt*np.cos(mid)
        states[:,t+1,1] = prev[:,1]+v*dt*np.sin(mid)
        states[:,t+1,2] = (prev[:,2]+w*dt+np.pi)%(2*np.pi)-np.pi
    if not np.isfinite(states).all():
        raise ValueError("nonfinite rollout")
    return states
