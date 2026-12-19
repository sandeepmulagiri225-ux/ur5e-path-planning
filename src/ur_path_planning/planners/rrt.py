"""
RRT (single tree, goal-biased).

Each iteration:
  1. sample q_rand (the goal with probability goal_bias, else uniform in bounds)
  2. find the nearest tree node q_near
  3. q_new = steer(q_near -> q_rand, step_size)
  4. add q_new if the edge q_near -> q_new is valid
  5. if q_new is within step_size of the goal and q_new -> goal is valid, done
"""

from __future__ import annotations

import numpy as np

from ..config import PlanningSettings
from ..validity import ValidityChecker
from .base import NodeStore, PlanResult, Timer, precheck, sample_bounds, steer

NAME = "rrt"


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
    tree = NodeStore(settings.max_iterations + 2)
    tree.add(start, -1)

    with Timer() as t:
        found = -1
        it = 0
        # Direct connection first: free when start and goal see each other.
        if settings.try_direct_first and checker.edge_valid(start, goal):
            found = tree.add(goal, 0)
        while found < 0 and it < settings.max_iterations:
            it += 1
            q_rand = goal if rng.random() < settings.goal_bias else rng.uniform(lo, hi)
            i_near = tree.nearest(q_rand)
            q_new = steer(tree.q[i_near], q_rand, step)
            if not checker.edge_valid(tree.q[i_near], q_new):
                continue
            i_new = tree.add(q_new, i_near)
            if np.linalg.norm(goal - q_new) <= step and checker.edge_valid(q_new, goal):
                found = i_new if np.max(np.abs(goal - q_new)) < 1e-12 else tree.add(goal, i_new)

    if found < 0:
        return PlanResult(NAME, False, np.empty((0, 6)), t.elapsed, it, checker.n_checks, tree.n,
                          "iteration limit reached")
    return PlanResult(NAME, True, tree.path_to(found), t.elapsed, it, checker.n_checks, tree.n, "ok")
