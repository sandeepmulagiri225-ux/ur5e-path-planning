"""
A* on a joint-space lattice.

The lattice is anchored at the start configuration:
    node(k) = start + k * res,   k = integer vector in Z^6
Each node has 12 neighbours (+-1 step on one joint). Edge cost is the joint
distance (res for every lattice move). Heuristic: Euclidean joint distance to
the goal (admissible, so A* returns the shortest lattice path when weight = 1).

The goal is generally not on the lattice. A node counts as "at the goal" when
every joint is within one grid step of the goal and the straight edge
node -> goal is valid; that final edge is appended to the path.
"""

from __future__ import annotations

import heapq
import itertools

import numpy as np

from ..config import PlanningSettings
from ..validity import ValidityChecker
from .base import PlanResult, Timer, precheck

NAME = "astar"


def plan(start, goal, checker: ValidityChecker, settings: PlanningSettings, rng=None) -> PlanResult:
    checker.reset_counter()
    start = np.asarray(start, float)
    goal = np.asarray(goal, float)
    fail = precheck(NAME, start, goal, checker)
    if fail is not None:
        return fail

    res = np.deg2rad(settings.grid_resolution_deg)
    w = settings.astar_heuristic_weight
    moves = []
    for j in range(6):
        for s in (1, -1):
            m = [0] * 6
            m[j] = s
            moves.append(tuple(m))

    def q_of(k):
        return start + res * np.asarray(k, float)

    def h(q):
        return w * float(np.linalg.norm(goal - q))

    with Timer() as t:
        k0 = (0, 0, 0, 0, 0, 0)
        tie = itertools.count()
        open_heap = [(h(start), next(tie), k0)]
        g = {k0: 0.0}
        parent = {k0: None}
        closed = set()
        node_ok = {k0: True}  # lattice node validity cache: each node is checked once
        expansions = 0
        found = None
        while open_heap and expansions < settings.astar_max_expansions:
            _, _, k = heapq.heappop(open_heap)
            if k in closed:
                continue
            closed.add(k)
            expansions += 1
            q = q_of(k)
            if np.all(np.abs(goal - q) <= res + 1e-12) and checker.edge_valid(q, goal):
                found = k
                break
            for m in moves:
                nk = tuple(a + b for a, b in zip(k, m))
                if nk in closed:
                    continue
                ng = g[k] + res
                if ng >= g.get(nk, np.inf):
                    continue
                nq = q_of(nk)
                ok = node_ok.get(nk)
                if ok is None:
                    ok = node_ok[nk] = checker.is_valid(nq)
                if not ok or not checker.edge_valid(q, nq, check_end=False):
                    continue
                g[nk] = ng
                parent[nk] = k
                heapq.heappush(open_heap, (ng + h(nq), next(tie), nk))

    if found is None:
        reason = "expansion limit reached" if expansions >= settings.astar_max_expansions else "open set empty, no path on this lattice"
        return PlanResult(NAME, False, np.empty((0, 6)), t.elapsed, expansions, checker.n_checks,
                          len(g), reason)

    keys = []
    k = found
    while k is not None:
        keys.append(k)
        k = parent[k]
    path = np.array([q_of(k) for k in reversed(keys)])
    if np.max(np.abs(path[-1] - goal)) > 1e-12:
        path = np.vstack([path, goal])
    return PlanResult(NAME, True, path, t.elapsed, expansions, checker.n_checks, len(g), "ok",
                      {"grid_resolution_deg": settings.grid_resolution_deg})
