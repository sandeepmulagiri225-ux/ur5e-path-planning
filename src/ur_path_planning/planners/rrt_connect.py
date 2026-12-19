"""
RRT-Connect (Kuffner & LaValle, 2000).

Two trees, one from the start (A) and one from the goal (B).
Each iteration:
  1. EXTEND tree A one step toward a random sample -> q_new
  2. CONNECT tree B toward q_new: keep stepping until it reaches q_new
     (trees joined, done) or is blocked
  3. swap A and B
"""

from __future__ import annotations

import numpy as np

from ..config import PlanningSettings
from ..validity import ValidityChecker
from .base import NodeStore, PlanResult, Timer, precheck, sample_bounds, steer

NAME = "rrt_connect"

TRAPPED, ADVANCED, REACHED = 0, 1, 2


def _extend(tree: NodeStore, q_target, step, checker):
    i_near = tree.nearest(q_target)
    q_near = tree.q[i_near]
    q_new = steer(q_near, q_target, step)
    if not checker.edge_valid(q_near, q_new):
        return TRAPPED, -1
    i_new = tree.add(q_new, i_near)
    if np.max(np.abs(q_new - q_target)) < 1e-12:
        return REACHED, i_new
    return ADVANCED, i_new


def _connect(tree: NodeStore, q_target, step, checker):
    while True:
        status, i = _extend(tree, q_target, step, checker)
        if status != ADVANCED:
            return status, i


def plan(start, goal, checker: ValidityChecker, settings: PlanningSettings, rng=None) -> PlanResult:
    rng = rng if rng is not None else np.random.default_rng()
    checker.reset_counter()
    start = np.asarray(start, float)
    goal = np.asarray(goal, float)
    fail = precheck(NAME, start, goal, checker)
    if fail is not None:
        return fail

    lo, hi = sample_bounds(settings, checker)
    step = settings.step_size
    ta = NodeStore(1024)
    tb = NodeStore(1024)
    ta.add(start, -1)
    tb.add(goal, -1)
    a_is_start = True

    with Timer() as t:
        direct = settings.try_direct_first and checker.edge_valid(start, goal)
        it = 0
        joined = None
        while not direct and it < settings.max_iterations:
            it += 1
            q_rand = rng.uniform(lo, hi)
            status, i_new = _extend(ta, q_rand, step, checker)
            if status != TRAPPED:
                c_status, i_conn = _connect(tb, ta.q[i_new], step, checker)
                if c_status == REACHED:
                    joined = (i_new, i_conn)
                    break
            ta, tb = tb, ta
            a_is_start = not a_is_start

    n_nodes = ta.n + tb.n
    if direct:
        return PlanResult(NAME, True, np.vstack([start, goal]), t.elapsed, 0, checker.n_checks, 2,
                          "direct connection")
    if joined is None:
        return PlanResult(NAME, False, np.empty((0, 6)), t.elapsed, it, checker.n_checks, n_nodes,
                          "iteration limit reached")
    pa = ta.path_to(joined[0])            # root(A) ... meeting point
    pb = tb.path_to(joined[1])[::-1]      # meeting point ... root(B)
    path = np.vstack([pa, pb[1:]])        # meeting point appears in both
    if not a_is_start:
        path = path[::-1]
    return PlanResult(NAME, True, path, t.elapsed, it, checker.n_checks, n_nodes, "ok")
