"""
Path post-processing and metrics.

shortcut_path : random shortcutting. Pick two waypoints i < j; if the
                straight edge between them is valid, drop everything in
                between. Fewer waypoints = fewer stops for moveJ with blend 0.
densify       : insert points so no joint moves more than max_step between
                consecutive points (for plotting and deviation checks).
path_metrics  : numbers used in the thesis comparison.
"""

from __future__ import annotations

import numpy as np

from .kinematics import UR5eKinematics
from .validity import ValidityChecker


def remove_collinear(path: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Drop waypoints that lie on the straight line between their neighbours."""
    path = np.asarray(path, float)
    if len(path) <= 2:
        return path.copy()
    keep = [path[0]]
    for i in range(1, len(path) - 1):
        a, b, c = keep[-1], path[i], path[i + 1]
        u, v = b - a, c - b
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu < tol:
            continue
        if nv > tol and np.linalg.norm(u / nu - v / nv) < 1e-9:
            continue
        keep.append(b)
    keep.append(path[-1])
    return np.array(keep)


def shortcut_path(path, checker: ValidityChecker, iterations: int = 200, rng=None) -> np.ndarray:
    rng = rng if rng is not None else np.random.default_rng()
    p = [np.asarray(q, float) for q in remove_collinear(path)]
    for _ in range(iterations):
        if len(p) <= 2:
            break
        i, j = sorted(rng.choice(len(p), size=2, replace=False))
        if j - i < 2:
            continue
        if checker.edge_valid(p[i], p[j]):
            p = p[: i + 1] + p[j:]
    # Final greedy pass: from each kept point, jump to the farthest visible one.
    out = [p[0]]
    i = 0
    while i < len(p) - 1:
        j = len(p) - 1
        while j > i + 1 and not checker.edge_valid(p[i], p[j]):
            j -= 1
        out.append(p[j])
        i = j
    return np.array(out)


def densify(path, max_step: float = 0.01) -> np.ndarray:
    path = np.asarray(path, float)
    if len(path) < 2:
        return path.copy()
    pts = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / max_step)))
        for k in range(1, n + 1):
            pts.append(a + (k / n) * (b - a))
    return np.array(pts)


def joint_length(path) -> float:
    path = np.asarray(path, float)
    if len(path) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def path_metrics(path, kin: UR5eKinematics, checker: ValidityChecker, max_step: float = 0.01) -> dict:
    """Metrics for one path. Margins are evaluated on a densified copy."""
    path = np.asarray(path, float)
    if len(path) == 0:
        return {}
    dense = densify(path, max_step)
    tcp = np.array([kin.tcp_position(q) for q in dense])
    margins = np.array([[m["elbow"], m["wrist"], m["shoulder"]]
                        for m in (kin.singularity_margins(q) for q in dense)])
    min_z = min(float(kin.skeleton_points(q)[:, 2].min()) for q in dense)
    saved = checker.n_checks
    ok, bad = checker.path_valid(path)
    checker.n_checks = saved  # metrics do not count toward planner checks
    return {
        "n_waypoints": int(len(path)),
        "joint_length_rad": joint_length(path),
        "tcp_length_m": float(np.sum(np.linalg.norm(np.diff(tcp, axis=0), axis=1))),
        "max_joint_travel_rad": float(np.max(np.sum(np.abs(np.diff(path, axis=0)), axis=0))),
        "min_elbow_margin": float(margins[:, 0].min()),
        "min_wrist_margin": float(margins[:, 1].min()),
        "min_shoulder_margin_m": float(margins[:, 2].min()),
        "min_point_z_m": min_z,
        "path_valid": bool(ok),
        "first_bad_segment": bad,
    }


def expected_motion_time(path, speed: float, accel: float) -> float:
    """Rough moveJ time with blend 0: each segment is a trapezoid on the
    leading joint (stop at every waypoint)."""
    path = np.asarray(path, float)
    total = 0.0
    for a, b in zip(path[:-1], path[1:]):
        d = float(np.max(np.abs(b - a)))
        d_acc = speed * speed / accel
        if d >= d_acc:
            total += d / speed + speed / accel
        else:
            total += 2.0 * np.sqrt(d / accel)
    return total
