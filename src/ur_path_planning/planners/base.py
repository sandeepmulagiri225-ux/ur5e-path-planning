"""Shared types and helpers for all planners."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..config import PlanningSettings
from ..validity import ValidityChecker


@dataclass
class PlanResult:
    planner: str
    success: bool
    path: np.ndarray            # (N, 6) joint waypoints, start ... goal. Empty on failure.
    time_s: float
    iterations: int             # expansions (A*) or sampling iterations (RRT family)
    n_checks: int               # validity checks used
    n_nodes: int                # nodes in the search graph / trees
    message: str = ""
    extra: dict = field(default_factory=dict)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0


def precheck(name: str, start, goal, checker: ValidityChecker):
    """Common start/goal checks. Returns a failed PlanResult or None."""
    start = np.asarray(start, float)
    goal = np.asarray(goal, float)
    if not checker.is_valid(start):
        r = checker.report(start)
        return PlanResult(name, False, np.empty((0, 6)), 0.0, 0, checker.n_checks, 0,
                          "start invalid: " + "; ".join(r.reasons))
    if not checker.is_valid(goal):
        r = checker.report(goal)
        return PlanResult(name, False, np.empty((0, 6)), 0.0, 0, checker.n_checks, 0,
                          "goal invalid: " + "; ".join(r.reasons))
    if np.max(np.abs(goal - start)) < 1e-9:
        return PlanResult(name, True, np.vstack([start, goal]), 0.0, 0, checker.n_checks, 1,
                          "start equals goal")
    diff = singularity_region_mismatch(start, goal, checker)
    if diff:
        return PlanResult(name, False, np.empty((0, 6)), 0.0, 0, checker.n_checks, 0,
                          "no singularity-free path exists: start and goal differ in "
                          + ", ".join(diff))
    return None


def singularity_region(q, checker: ValidityChecker) -> tuple:
    """Which singularity-free region q is in.

    q3 and q5 may never pass a multiple of pi (sin = 0 there), and the
    shoulder term S(q) may never pass zero. All three are continuous in q, so
    a path that keeps every margin can never change:
        floor(q3 / pi), floor(q5 / pi), sign(S)
    Start and goal that differ in any of these are in disconnected regions:
    no planner can connect them. (Equal values are necessary, not
    sufficient: the regions can still be split by the floor constraint.)
    """
    kin = checker.kin
    q = np.asarray(q, float)
    S = kin.a[1] * np.cos(q[1]) + kin.a[2] * np.cos(q[1] + q[2]) + kin.d[4] * np.sin(q[1] + q[2] + q[3])
    return (int(np.floor(q[2] / np.pi)), int(np.floor(q[4] / np.pi)), int(np.sign(S)),
            _shoulder_lift_band(q[1], checker))


def _shoulder_lift_band(q2: float, checker: ValidityChecker) -> int:
    """Index of the q2 interval between floor bands.

    The elbow (frame 2 origin) height is z = d1 + a2*sin(q2). It is below
    floor + clearance when sin(q2) > r, r = (d1 - floor - clearance) / |a2|.
    That forbidden band repeats every 2*pi, so q2 can never cross it: the
    upper arm would go through the floor.
    """
    kin, L = checker.kin, checker.limits
    r = (kin.d[0] - L.floor_z - L.clearance_m) / abs(kin.a[1])
    if r >= 1.0:
        return 0  # elbow never reaches the floor
    if r <= -1.0:
        return 0  # every q2 invalid, is_valid rejects it anyway
    band_end = np.pi - np.arcsin(r)  # forbidden band is (asin r, pi - asin r) mod 2*pi
    return int(np.floor((q2 - band_end) / (2 * np.pi)))


def singularity_region_mismatch(start, goal, checker: ValidityChecker) -> list:
    names = ("q3 interval between elbow singularities (elbow up/down)",
             "q5 interval between wrist singularities (wrist flip)",
             "shoulder term sign (wrist centre left/right of the shoulder plane)",
             "q2 wrap: the upper arm would have to pass through the floor")
    a = singularity_region(start, checker)
    b = singularity_region(goal, checker)
    return [n for n, x, y in zip(names, a, b) if x != y]


def sample_bounds(settings: PlanningSettings, checker: ValidityChecker):
    """(lo, hi) arrays used for random sampling."""
    lo, hi = checker.limits.lower(), checker.limits.upper()
    if settings.sample_bounds is not None:
        b = np.asarray(settings.sample_bounds, float)
        lo = np.maximum(lo, b[:, 0])
        hi = np.minimum(hi, b[:, 1])
    return lo, hi


def steer(q_from: np.ndarray, q_to: np.ndarray, step: float) -> np.ndarray:
    """Move from q_from toward q_to by at most `step` (Euclidean, rad)."""
    d = q_to - q_from
    n = np.linalg.norm(d)
    if n <= step:
        return q_to.copy()
    return q_from + d * (step / n)


class NodeStore:
    """Growable array of joint configurations with brute-force nearest search.
    Brute force over a few thousand 6-D points is fast in numpy."""

    def __init__(self, capacity: int = 1024):
        self.q = np.empty((capacity, 6))
        self.parent = np.full(capacity, -1, dtype=int)
        self.cost = np.zeros(capacity)
        self.n = 0

    def add(self, q, parent: int, cost: float = 0.0) -> int:
        if self.n == len(self.q):
            self.q = np.vstack([self.q, np.empty_like(self.q)])
            self.parent = np.concatenate([self.parent, np.full(len(self.parent), -1)])
            self.cost = np.concatenate([self.cost, np.zeros(len(self.cost))])
        i = self.n
        self.q[i] = q
        self.parent[i] = parent
        self.cost[i] = cost
        self.n += 1
        return i

    def nearest(self, q) -> int:
        d = np.sum((self.q[: self.n] - q) ** 2, axis=1)
        return int(np.argmin(d))

    def within(self, q, radius: float) -> np.ndarray:
        d = np.sum((self.q[: self.n] - q) ** 2, axis=1)
        return np.nonzero(d <= radius * radius)[0]

    def path_to(self, i: int) -> np.ndarray:
        out = []
        while i != -1:
            out.append(self.q[i].copy())
            i = self.parent[i]
        return np.array(out[::-1])
