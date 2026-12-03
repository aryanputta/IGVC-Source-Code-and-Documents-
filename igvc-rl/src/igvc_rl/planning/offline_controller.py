"""Offline finite candidate controller; no hardware or ROS interface."""
import numpy as np
from .rollout import rollout
from .trajectory_clearance import swept_clearance


def choose_control(state, goal, centers, radii, *, dt=.1, horizon=20, footprint=.3):
    goal = np.asarray(goal,dtype=float)
    if goal.shape != (2,) or not np.isfinite(goal).all() or not isinstance(horizon,int) or horizon<1:
        raise ValueError("invalid goal or horizon")
    distance = float(np.linalg.norm(np.asarray(state)[:2]-goal))
    adaptive = min(1., distance/(dt*horizon))
    candidates = np.array([(v,w) for v in (0.,adaptive,.3,.6,1.) for w in (-1.,-.5,0.,.5,1.)])
    controls = np.repeat(candidates[:,None,:],horizon,axis=1)
    states = rollout(state,controls,dt)
    clearance = swept_clearance(states,centers,radii,footprint)
    score = np.linalg.norm(states[:,-1,:2]-goal,axis=1)+.05*np.abs(candidates[:,1])
    score[clearance<=.02] = np.inf
    if not np.isfinite(score).any():
        return np.zeros(2), False
    return candidates[np.argmin(score)].copy(), True
