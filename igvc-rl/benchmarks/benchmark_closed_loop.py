"""Offline closed-loop qualification, not a Gazebo or hardware test."""
import json
import numpy as np
from igvc_rl.planning.offline_controller import choose_control
from igvc_rl.planning.rollout import rollout
from igvc_rl.planning.trajectory_clearance import swept_clearance


def run(centers, radii, goal=(4.,0.), steps=150):
    centers=np.asarray(centers,dtype=float).reshape(-1,2)
    state=np.zeros(3)
    minimum=float("inf")
    for i in range(steps):
        if np.linalg.norm(state[:2]-goal)<.25:
            return {"outcome":"goal","steps":i,"clearance":minimum if np.isfinite(minimum) else None}
        u,ok=choose_control(state,goal,centers,radii)
        if not ok:
            return {"outcome":"no_feasible_control","steps":i,"clearance":minimum if np.isfinite(minimum) else None}
        path=rollout(state,u.reshape(1,1,2),.1)
        minimum=min(minimum,float(swept_clearance(path,centers,radii,.3)[0]))
        if minimum<=0:
            return {"outcome":"collision","steps":i+1,"clearance":minimum}
        state=path[0,-1]
    return {"outcome":"timeout","steps":steps,"clearance":minimum if np.isfinite(minimum) else None}


if __name__=="__main__":
    print(json.dumps({"open":run([],[]),"single":run([[2,0]],[.4]),"blocked":run([[0,0]],[1])},indent=2,allow_nan=False))
