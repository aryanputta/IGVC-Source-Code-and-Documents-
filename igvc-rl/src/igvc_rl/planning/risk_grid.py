"""Experimental four-connected risk-weighted search, offline only."""
import heapq
import math
import numpy as np


def risk_path(blocked, risk, start, goal, weight=1.0):
    """Return (path, cost), or ([], inf); cost is per entered cell."""
    blocked = np.asarray(blocked, dtype=bool)
    risk = np.asarray(risk, dtype=float)
    if blocked.ndim != 2 or risk.shape != blocked.shape or not np.isfinite(risk).all() or (risk < 0).any() or not math.isfinite(weight) or weight < 0:
        raise ValueError("invalid grid or risk weight")
    def inside(p):
        return len(p) == 2 and all(isinstance(i, (int, np.integer)) for i in p) and all(0 <= i < n for i,n in zip(p, blocked.shape))
    if not inside(start) or not inside(goal):
        raise ValueError("invalid endpoint")
    start, goal = tuple(start), tuple(goal)
    if blocked[start] or blocked[goal]:
        return [], math.inf
    def h(p):
        return abs(p[0]-goal[0])+abs(p[1]-goal[1])
    queue = [(h(start), 0., start)]
    best = {start: 0.}
    parent = {}
    while queue:
        _, cost, p = heapq.heappop(queue)
        if cost != best[p]:
            continue
        if p == goal:
            path = [p]
            while p != start:
                p = parent[p]
                path.append(p)
            return path[::-1], cost
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            n = (p[0]+dx,p[1]+dy)
            if not inside(n) or blocked[n]:
                continue
            new = cost + 1 + weight*risk[n]
            if new < best.get(n, math.inf):
                best[n] = new
                parent[n] = p
                heapq.heappush(queue,(new+h(n),new,n))
    return [], math.inf
