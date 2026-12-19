"""Planner registry. Every planner has the same signature:

    plan(start, goal, checker, settings, rng=None) -> PlanResult
"""

from . import astar, rrt, rrt_connect, rrt_star
from .base import PlanResult

PLANNERS = {
    "astar": astar.plan,
    "rrt": rrt.plan,
    "rrt_connect": rrt_connect.plan,
    "rrt_star": rrt_star.plan,
}


def get_planner(name: str):
    if name not in PLANNERS:
        raise KeyError(f"Unknown planner '{name}'. Choose from {list(PLANNERS)}")
    return PLANNERS[name]


__all__ = ["PLANNERS", "PlanResult", "get_planner"]
