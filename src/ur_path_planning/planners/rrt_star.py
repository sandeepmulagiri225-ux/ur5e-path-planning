"""
RRT* (Karaman & Frazzoli, 2011), fixed rewiring radius.

Like RRT, but each new node:
  1. CHOOSE PARENT: among tree nodes within `rrt_star_radius`, pick the one
     giving the lowest cost-to-come with a valid edge
  2. REWIRE: every neighbour that becomes cheaper via the new node is
     re-parented to it, and the cost change is pushed to its descendants

The search keeps running after the first solution (unless
rrt_star_stop_at_first is true) so the path cost keeps improving.
The best goal connection found is returned. Cost = joint-space path length.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..config import PlanningSettings
from ..validity import ValidityChecker
from .base import NodeStore, PlanResult, Timer, precheck, sample_bounds, steer

NAME = "rrt_star"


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
    radius = settings.rrt_star_radius
    tree = NodeStore(settings.rrt_star_iterations + 2)
    tree.add(start, -1, 0.0)
    children = defaultdict(set)

    best_goal_parent = -1
    best_cost = np.inf
    first_solution_iter = None
    cost_history = []  # (iteration, best cost) whenever it improves

    def try_goal(i):
        nonlocal best_goal_parent, best_cost, first_solution_iter
        c = tree.cost[i] + np.linalg.norm(goal - tree.q[i])
        if c < best_cost - 1e-12 and np.linalg.norm(goal - tree.q[i]) <= step and checker.edge_valid(tree.q[i], goal):
            best_cost = c
            best_goal_parent = i
            if first_solution_iter is None:
                first_solution_iter = it
            cost_history.append((it, float(c)))

    def propagate(i, delta):
        stack = [i]
        while stack:
            j = stack.pop()
            for c in children[j]:
                tree.cost[c] += delta
                stack.append(c)

    with Timer() as t:
        it = 0
        direct = settings.try_direct_first and checker.edge_valid(start, goal)
        if direct:
            # The straight joint-space line is the shortest possible path: optimal, stop here.
            best_goal_parent, best_cost = 0, float(np.linalg.norm(goal - start))
            first_solution_iter = 0
            cost_history.append((0, best_cost))
        while not direct and it < settings.rrt_star_iterations:
            if settings.rrt_star_stop_at_first and best_goal_parent >= 0:
                break
            it += 1
            q_rand = goal if rng.random() < settings.goal_bias else rng.uniform(lo, hi)
            i_near = tree.nearest(q_rand)
            q_new = steer(tree.q[i_near], q_rand, step)
            if not checker.edge_valid(tree.q[i_near], q_new):
                continue

            # Choose parent
            neigh = tree.within(q_new, radius)
            best_p = i_near
            best_c = tree.cost[i_near] + np.linalg.norm(q_new - tree.q[i_near])
            for j in neigh:
                if j == i_near:
                    continue
                c = tree.cost[j] + np.linalg.norm(q_new - tree.q[j])
                if c < best_c - 1e-12 and checker.edge_valid(tree.q[j], q_new):
                    best_p, best_c = j, c
            i_new = tree.add(q_new, best_p, best_c)
            children[best_p].add(i_new)

            # Rewire
            for j in neigh:
                if j == best_p:
                    continue
                c = best_c + np.linalg.norm(tree.q[j] - q_new)
                if c < tree.cost[j] - 1e-12 and checker.edge_valid(q_new, tree.q[j]):
                    old_p = tree.parent[j]
                    children[old_p].discard(j)
                    tree.parent[j] = i_new
                    children[i_new].add(j)
                    delta = c - tree.cost[j]
                    tree.cost[j] = c
                    propagate(j, delta)

            try_goal(i_new)
            # Rewiring can make an older goal connection cheaper too.
            if best_goal_parent >= 0:
                c = tree.cost[best_goal_parent] + np.linalg.norm(goal - tree.q[best_goal_parent])
                if c < best_cost - 1e-12:
                    best_cost = c
                    cost_history.append((it, float(c)))

    if best_goal_parent < 0:
        return PlanResult(NAME, False, np.empty((0, 6)), t.elapsed, it, checker.n_checks, tree.n,
                          "no solution within iteration limit")
    path = tree.path_to(best_goal_parent)
    if np.max(np.abs(path[-1] - goal)) > 1e-12:
        path = np.vstack([path, goal])
    return PlanResult(NAME, True, path, t.elapsed, it, checker.n_checks, tree.n, "ok",
                      {"first_solution_iteration": first_solution_iter,
                       "best_cost": float(best_cost),
                       "cost_history": cost_history})
