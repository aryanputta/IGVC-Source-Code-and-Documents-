"""Illustrative paired scenario experiment, not a vehicle simulation."""
import json
import numpy as np
from igvc_rl.planning.tail_risk import empirical_cvar


def run(seed=42, samples=10000):
    rng = np.random.default_rng(seed)
    rare = rng.random(samples) < .05
    noise = rng.normal(0,.1,samples)
    routes = {"direct": 1 + noise + 20*rare, "detour": 2.5 + noise + 2*rare}
    return {name: {"mean": float(loss.mean()), "cvar95": empirical_cvar(loss)} for name,loss in routes.items()}


if __name__ == "__main__":
    print(json.dumps(run(),indent=2))
