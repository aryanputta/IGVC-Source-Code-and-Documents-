"""Deterministic synthetic localization benchmark; no ROS or hardware."""
import json
import numpy as np
from igvc_rl.planning.estimation import predict_pose, update_gps


def run(seed=42, steps=600):
    rng = np.random.default_rng(seed)
    truth = np.zeros(3)
    dead = truth.copy()
    estimate = truth.copy()
    p = np.eye(3)*0.01
    q = np.diag([0.003,0.003,0.0005])
    r = np.eye(2)*0.25
    errors = []
    accepted = rejected = 0
    for i in range(steps):
        omega = 0.15*np.sin(i/70)
        truth,_ = predict_pose(truth,np.zeros((3,3)),1,omega,.1,np.zeros((3,3)))
        v = 1 + (0.25 if 200 <= i < 400 else 0) + rng.normal(0,.05)
        w = omega + .01 + rng.normal(0,.02)
        dead,_ = predict_pose(dead,np.zeros((3,3)),v,w,.1,np.zeros((3,3)))
        estimate,p = predict_pose(estimate,p,v,w,.1,q)
        if i%10 == 0 and not 250 <= i < 350:
            z = truth[:2]+rng.normal(0,.5,2)
            if i == 450:
                z += 20
            estimate,p,ok = update_gps(estimate,p,z,r)
            accepted += int(ok)
            rejected += int(not ok)
        errors.append([np.sum((dead[:2]-truth[:2])**2),np.sum((estimate[:2]-truth[:2])**2)])
    rmse = np.sqrt(np.mean(errors,axis=0))
    return dict(seed=seed,steps=steps,dead_rmse_m=float(rmse[0]),ekf_rmse_m=float(rmse[1]),accepted=accepted,rejected=rejected)


if __name__ == "__main__":
    print(json.dumps([run(seed) for seed in range(20)],indent=2))
