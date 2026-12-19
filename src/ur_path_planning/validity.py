"""
Configuration and edge validity for the UR5e.

A configuration q is valid when
  1. every joint is inside its limit,
  2. every singularity margin is above its minimum (elbow, wrist, shoulder),
  3. no skeleton point is closer than `clearance_m` to the floor,
  4. no wrist/tool point enters the keep-out cylinder around the robot base.

An edge (q_a -> q_b) is valid when every sample on the straight joint-space
line between them is valid. The samples are spaced at most
`edge_resolution` rad apart on every joint. This matches how the robot
executes a moveJ with blend 0: linear interpolation in joint space.

Obstacles are out of scope for this pass (advisor's instruction).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .kinematics import UR5eKinematics

# UR5e hardware joint ranges. The elbow is limited to +-pi by self-collision.
UR5E_JOINT_LIMITS = [
    (-2 * np.pi, 2 * np.pi),
    (-2 * np.pi, 2 * np.pi),
    (-np.pi, np.pi),
    (-2 * np.pi, 2 * np.pi),
    (-2 * np.pi, 2 * np.pi),
    (-2 * np.pi, 2 * np.pi),
]


@dataclass
class SafetyLimits:
    joint_limits: list = field(default_factory=lambda: list(UR5E_JOINT_LIMITS))
    floor_z: float = 0.0
    clearance_m: float = 0.05
    min_elbow_margin: float = 0.05     # |sin(q3)|
    min_wrist_margin: float = 0.05     # |sin(q5)|
    min_shoulder_margin_m: float = 0.05  # metres
    base_keepout_radius_m: float = 0.15
    base_keepout_height_m: float = 0.30  # cylinder from floor_z up to this height above it

    def lower(self) -> np.ndarray:
        return np.array([lo for lo, _ in self.joint_limits], dtype=float)

    def upper(self) -> np.ndarray:
        return np.array([hi for _, hi in self.joint_limits], dtype=float)


@dataclass
class CheckReport:
    """Why a configuration passed or failed. Used by `urpp check` and logs."""

    valid: bool
    reasons: list
    margins: dict
    min_point_z: float


class ValidityChecker:
    """Validity checks with a counter, so planners can report how many
    collision/validity checks they needed (a thesis comparison metric)."""

    def __init__(self, kin: UR5eKinematics, limits: SafetyLimits, edge_resolution: float = 0.05):
        self.kin = kin
        self.limits = limits
        self.edge_resolution = float(edge_resolution)
        self._lo = limits.lower()
        self._hi = limits.upper()
        self.n_checks = 0

    def reset_counter(self) -> None:
        self.n_checks = 0

    # ----------------------------------------------------------- per config
    def report(self, q) -> CheckReport:
        """Full check with reasons (slower, for diagnostics)."""
        q = np.asarray(q, dtype=float)
        L = self.limits
        reasons = []
        for i in range(6):
            if not (self._lo[i] <= q[i] <= self._hi[i]):
                reasons.append(f"joint {i + 1} = {q[i]:.3f} outside [{self._lo[i]:.3f}, {self._hi[i]:.3f}]")
        m = self.kin.singularity_margins(q)
        if m["elbow"] < L.min_elbow_margin:
            reasons.append(f"elbow singularity margin {m['elbow']:.3f} < {L.min_elbow_margin}")
        if m["wrist"] < L.min_wrist_margin:
            reasons.append(f"wrist singularity margin {m['wrist']:.3f} < {L.min_wrist_margin}")
        if m["shoulder"] < L.min_shoulder_margin_m:
            reasons.append(f"shoulder singularity margin {m['shoulder']:.3f} m < {L.min_shoulder_margin_m} m")
        pts = self.kin.skeleton_points(q)
        min_z = float(pts[:, 2].min())
        if min_z < L.floor_z + L.clearance_m:
            reasons.append(f"lowest arm point z={min_z:.3f} m below floor+clearance {L.floor_z + L.clearance_m:.3f} m")
        if self._in_base_keepout(q):
            reasons.append("wrist/tool inside base keep-out cylinder")
        return CheckReport(valid=not reasons, reasons=reasons, margins=m, min_point_z=min_z)

    def is_valid(self, q) -> bool:
        """Fast check, cheapest tests first. Increments the check counter."""
        self.n_checks += 1
        q = np.asarray(q, dtype=float)
        if np.any(q < self._lo) or np.any(q > self._hi):
            return False
        L = self.limits
        if abs(np.sin(q[2])) < L.min_elbow_margin or abs(np.sin(q[4])) < L.min_wrist_margin:
            return False
        k = self.kin
        S = k.a[1] * np.cos(q[1]) + k.a[2] * np.cos(q[1] + q[2]) + k.d[4] * np.sin(q[1] + q[2] + q[3])
        if abs(S) < L.min_shoulder_margin_m:
            return False
        pts = self.kin.skeleton_points(q)
        if pts[:, 2].min() < L.floor_z + L.clearance_m:
            return False
        if self._in_base_keepout(q, pts):
            return False
        return True

    def _in_base_keepout(self, q, pts=None) -> bool:
        L = self.limits
        if L.base_keepout_radius_m <= 0:
            return False
        if pts is None:
            pts = self.kin.skeleton_points(q)
        # Rows 3..6 of skeleton_points are frames 4, 5, 6 and the TCP.
        wrist = pts[3:7]
        r = np.hypot(wrist[:, 0], wrist[:, 1])
        inside = (r < L.base_keepout_radius_m) & (wrist[:, 2] < L.floor_z + L.base_keepout_height_m)
        return bool(np.any(inside))

    # ------------------------------------------------------------- per edge
    def n_edge_samples(self, qa, qb, resolution: float | None = None) -> int:
        res = self.edge_resolution if resolution is None else resolution
        dq = np.max(np.abs(np.asarray(qb) - np.asarray(qa)))
        return max(1, int(np.ceil(dq / res)))

    def edge_valid(self, qa, qb, resolution: float | None = None, check_end: bool = True) -> bool:
        """Every sample on the joint-space line qa -> qb is valid.

        Checks the end point first, then the rest in bisection order so that
        an invalid edge is usually rejected after only a few checks.
        qa itself is assumed already checked by the caller. With
        check_end=False, qb is assumed checked too (used by A*'s node cache).
        """
        qa = np.asarray(qa, dtype=float)
        qb = np.asarray(qb, dtype=float)
        n = self.n_edge_samples(qa, qb, resolution)
        if check_end and not self.is_valid(qb):
            return False
        for k in _bisection_order(n):
            if not self.is_valid(qa + (k / n) * (qb - qa)):
                return False
        return True

    def path_valid(self, path, resolution: float | None = None) -> tuple:
        """(ok, index_of_first_bad_segment or None)."""
        path = np.asarray(path, dtype=float)
        if len(path) == 0 or not self.is_valid(path[0]):
            return False, 0
        for i in range(len(path) - 1):
            if not self.edge_valid(path[i], path[i + 1], resolution):
                return False, i
        return True, None


def _bisection_order(n: int) -> list:
    """Interior sample indices 1..n-1 ordered coarse to fine (midpoint first)."""
    order = []
    queue = deque([(0, n)])
    while queue:
        lo, hi = queue.popleft()
        if hi - lo < 2:
            continue
        mid = (lo + hi) // 2
        order.append(mid)
        queue.append((lo, mid))
        queue.append((mid, hi))
    return order
