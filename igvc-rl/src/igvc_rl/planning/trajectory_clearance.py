"""Offline geometric clearance for piecewise linear center trajectories."""
import numpy as np


def swept_clearance(states, centers, radii, footprint=0.):
    x,c,r = (np.asarray(a,dtype=float) for a in (states,centers,radii))
    if x.ndim != 3 or x.shape[1]<2 or x.shape[2]!=3 or c.ndim!=2 or c.shape[1]!=2 or r.shape!=(len(c),) or not all(np.isfinite(a).all() for a in (x,c,r,footprint)) or (r<0).any() or footprint<0:
        raise ValueError("invalid geometry")
    if not len(c):
        return np.full(x.shape[0],np.inf)
    a=x[:,:-1,None,:2]
    d=x[:,1:,None,:2]-a
    rel=c[None,None,:,:]-a
    denom=np.sum(d*d,axis=-1)
    t=np.divide(np.sum(rel*d,axis=-1),denom,out=np.zeros(rel.shape[:-1]),where=denom>0)
    nearest=a+np.clip(t,0,1)[...,None]*d
    clearance=np.linalg.norm(nearest-c,axis=-1)-r-footprint
    return clearance.min(axis=(1,2))
