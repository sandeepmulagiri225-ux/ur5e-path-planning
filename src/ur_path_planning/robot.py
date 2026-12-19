"""
Robot communication and path execution with ur_rtde.

Works the same against URSim (Docker) and the real UR5e. The only
difference is the host address and the speed limits applied by the CLI.

Execution model: the smoothed waypoint list is sent as ONE moveJ path with
blend 0. The controller moves in a straight joint-space line between
waypoints and stops at each one, which is exactly the motion the planner
validated (validity.edge_valid). While it moves, getActualQ() is logged and
compared against the planned path.

Requirements on the robot (URSim and real):
  * robot powered on, brakes released (robot mode RUNNING)
  * Remote Control mode enabled on the teach pendant (e-Series), otherwise
    RTDEControlInterface cannot upload its control script
  * no protective or emergency stop active
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from .kinematics import UR5eKinematics, rotation_angle_between, ur_pose_to_matrix
from .postprocess import densify, expected_motion_time
from .validity import ValidityChecker

ROBOT_MODES = {
    -1: "NO_CONTROLLER", 0: "DISCONNECTED", 1: "CONFIRM_SAFETY", 2: "BOOTING", 3: "POWER_OFF",
    4: "POWER_ON", 5: "IDLE", 6: "BACKDRIVE", 7: "RUNNING", 8: "UPDATING_FIRMWARE",
}
SAFETY_MODES = {
    1: "NORMAL", 2: "REDUCED", 3: "PROTECTIVE_STOP", 4: "RECOVERY", 5: "SAFEGUARD_STOP",
    6: "SYSTEM_EMERGENCY_STOP", 7: "ROBOT_EMERGENCY_STOP", 8: "VIOLATION", 9: "FAULT",
    10: "VALIDATE_JOINT_ID", 11: "UNDEFINED_SAFETY_MODE", 12: "AUTOMATIC_MODE_SAFEGUARD_STOP",
    13: "SYSTEM_THREE_POSITION_ENABLING_STOP",
}
ROBOT_MODE_RUNNING = 7
SAFETY_OK = (1, 2)  # NORMAL, REDUCED


class RobotConnection:
    """Thin wrapper around RTDEReceiveInterface (+ RTDEControlInterface).

    control=False opens a read-only connection: nothing is uploaded to the
    robot and it cannot move. Used by status, verify-fk and `plan --start current`.
    """

    def __init__(self, host: str, control: bool = False):
        try:
            import rtde_receive
        except ImportError as e:
            raise RuntimeError("ur_rtde is not installed: pip install ur_rtde") from e
        self.host = host
        self.recv = rtde_receive.RTDEReceiveInterface(host)
        self.ctrl = None
        if control:
            import rtde_control
            self.ctrl = rtde_control.RTDEControlInterface(host)

    # ------------------------------------------------------------ reading
    def q(self) -> np.ndarray:
        return np.asarray(self.recv.getActualQ(), float)

    def qd(self) -> np.ndarray:
        return np.asarray(self.recv.getActualQd(), float)

    def tcp_pose(self) -> np.ndarray:
        return np.asarray(self.recv.getActualTCPPose(), float)

    def status(self) -> dict:
        rm = int(self.recv.getRobotMode())
        sm = int(self.recv.getSafetyMode())
        return {
            "host": self.host,
            "connected": bool(self.recv.isConnected()),
            "robot_mode": f"{rm} {ROBOT_MODES.get(rm, '?')}",
            "safety_mode": f"{sm} {SAFETY_MODES.get(sm, '?')}",
            "protective_stop": bool(self.recv.isProtectiveStopped()),
            "emergency_stop": bool(self.recv.isEmergencyStopped()),
            "speed_scaling": float(self.recv.getSpeedScaling()),
            "q": self.q().round(5).tolist(),
            "_robot_mode": rm,
            "_safety_mode": sm,
        }

    def problems(self) -> list:
        """Reasons the robot is not ready to move. Empty list = ready."""
        s = self.status()
        out = []
        if not s["connected"]:
            out.append("RTDE receive interface not connected")
        if s["_robot_mode"] != ROBOT_MODE_RUNNING:
            out.append(f"robot mode is {s['robot_mode']}, needs 7 RUNNING (power on + release brakes)")
        if s["_safety_mode"] not in SAFETY_OK:
            out.append(f"safety mode is {s['safety_mode']}")
        if s["protective_stop"]:
            out.append("protective stop active")
        if s["emergency_stop"]:
            out.append("emergency stop active")
        if self.ctrl is not None and not self.ctrl.isConnected():
            out.append("RTDE control interface not connected (Remote Control mode enabled?)")
        return out

    def close(self) -> None:
        if self.ctrl is not None:
            try:
                self.ctrl.stopScript()
            finally:
                self.ctrl.disconnect()
        self.recv.disconnect()


# ---------------------------------------------------------------- checks
def verify_fk(conn: RobotConnection, kin: UR5eKinematics) -> dict:
    """Compare own FK of getActualQ() with the controller's getActualTCPPose()."""
    q = conn.q()
    T_robot = ur_pose_to_matrix(conn.tcp_pose())
    T_model = kin.fk(q)
    pos_err_mm = float(np.linalg.norm(T_robot[:3, 3] - T_model[:3, 3]) * 1000.0)
    rot_err_deg = float(np.rad2deg(rotation_angle_between(T_robot[:3, :3], T_model[:3, :3])))
    return {"q": q.tolist(), "robot_xyz": T_robot[:3, 3].tolist(), "model_xyz": T_model[:3, 3].tolist(),
            "position_error_mm": pos_err_mm, "rotation_error_deg": rot_err_deg}


def deviation_to_path(samples: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Joint-space distance (L2, rad) of each sample to the nearest point on
    the piecewise-linear planned path."""
    samples = np.atleast_2d(samples)
    best = np.full(len(samples), np.inf)
    for a, b in zip(path[:-1], path[1:]):
        ab = b - a
        L2 = float(ab @ ab)
        if L2 < 1e-18:
            d = np.linalg.norm(samples - a, axis=1)
        else:
            t = np.clip((samples - a) @ ab / L2, 0.0, 1.0)
            d = np.linalg.norm(samples - (a + t[:, None] * ab), axis=1)
        best = np.minimum(best, d)
    if len(path) == 1:
        best = np.linalg.norm(samples - path[0], axis=1)
    return best


# -------------------------------------------------------------- execution
def move_direct_sim_only(conn: RobotConnection, q_target, speed: float, accel: float) -> None:
    """Plain moveJ to q_target. ONLY used on URSim to put the simulated arm at
    a plan's start pose. Never called for the real robot."""
    if conn.ctrl is None:
        raise RuntimeError("control interface required")
    ok = conn.ctrl.moveJ(list(map(float, q_target)), speed, accel)
    if not ok:
        raise RuntimeError("moveJ to start was rejected by the controller")


def execute_path(conn: RobotConnection, path: np.ndarray, *, speed: float, accel: float, blend: float,
                 checker: ValidityChecker, exec_cfg, run_dir: Path) -> dict:
    """Execute a validated joint path and log what the robot actually did.

    Returns a summary dict with `passed` = True only when:
      - the robot reported no protective/emergency stop
      - the motion finished before the timeout
      - the final pose is within goal_tolerance_rad of the goal
      - every logged sample is within max_deviation_rad of the planned path
      - every logged sample passes the validity check
    """
    if conn.ctrl is None:
        raise RuntimeError("control interface required for execution")
    path = np.asarray(path, float)
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Robot state
    probs = conn.problems()
    if probs:
        raise RuntimeError("robot not ready:\n  - " + "\n  - ".join(probs))

    # 2. Robot must already be at the plan start
    q_now = conn.q()
    start_err = float(np.max(np.abs(q_now - path[0])))
    if start_err > exec_cfg.start_tolerance_rad:
        raise RuntimeError(f"robot is {start_err:.4f} rad from the plan start "
                           f"(tolerance {exec_cfg.start_tolerance_rad}). Re-plan from the current pose.")

    # 3. Our own validity check of the full path, once more, right before moving
    ok, bad = checker.path_valid(path)
    if not ok:
        raise RuntimeError(f"path failed validity check at segment {bad}; refusing to execute")

    # 4. Controller's own check against its safety configuration (joint limits set in PolyScope)
    for i, q in enumerate(path):
        if not conn.ctrl.isJointsWithinSafetyLimits(list(map(float, q))):
            raise RuntimeError(f"waypoint {i} is outside the robot's safety limits configured in PolyScope")

    # 5. Send the whole path as one asynchronous moveJ (blend 0 on the last point, always)
    moves = []
    for i, q in enumerate(path):
        b = 0.0 if i == len(path) - 1 else float(blend)
        moves.append(list(map(float, q)) + [float(speed), float(accel), b])
    t_expected = expected_motion_time(path, speed, accel)
    # A lowered speed slider on the pendant slows the motion; stretch the timeout to match.
    scaling = max(float(conn.recv.getSpeedScaling()), 0.05)
    timeout = exec_cfg.timeout_factor * t_expected / scaling + 10.0
    dt = 1.0 / exec_cfg.log_rate_hz

    log_t, log_q, log_qd = [], [], []
    fault = None
    aborted = False
    timed_out = False

    if not conn.ctrl.moveJ(moves, True):
        raise RuntimeError("controller rejected the moveJ path")
    t0 = time.perf_counter()
    try:
        while True:
            t = time.perf_counter() - t0
            log_t.append(t)
            log_q.append(conn.q())
            log_qd.append(conn.qd())
            if conn.recv.isProtectiveStopped():
                fault = "protective stop"
                break
            if conn.recv.isEmergencyStopped():
                fault = "emergency stop"
                break
            running = conn.ctrl.getAsyncOperationProgressEx().isAsyncOperationRunning()
            if not running and t > 0.3:
                break
            if t > timeout:
                timed_out = True
                conn.ctrl.stopJ(2.0)
                break
            time.sleep(dt)
    except KeyboardInterrupt:
        aborted = True
        conn.ctrl.stopJ(2.0)
        print("\nCtrl+C: robot stopped with stopJ.")
    t_total = time.perf_counter() - t0

    # Let the arm settle, then read the final pose
    time.sleep(0.2)
    q_final = conn.q()

    # 6. Compare actual against planned
    Q = np.array(log_q)
    dev = deviation_to_path(Q, path)
    saved = checker.n_checks
    invalid_idx = [i for i, q in enumerate(Q) if not checker.is_valid(q)]
    checker.n_checks = saved
    goal_err = float(np.max(np.abs(q_final - path[-1])))

    passed = (fault is None and not aborted and not timed_out
              and goal_err <= exec_cfg.goal_tolerance_rad
              and float(dev.max()) <= exec_cfg.max_deviation_rad
              and not invalid_idx)

    summary = {
        "host": conn.host,
        "passed": bool(passed),
        "fault": fault,
        "aborted_by_user": aborted,
        "timed_out": timed_out,
        "speed": speed, "accel": accel, "blend": blend,
        "n_waypoints": int(len(path)),
        "expected_time_s": t_expected,
        "speed_scaling_at_start": scaling,
        "actual_time_s": t_total,
        "start_error_rad": start_err,
        "goal_error_rad": goal_err,
        "max_deviation_rad": float(dev.max()),
        "mean_deviation_rad": float(dev.mean()),
        "max_deviation_limit_rad": exec_cfg.max_deviation_rad,
        "n_samples": int(len(Q)),
        "n_invalid_samples": len(invalid_idx),
    }

    # 7. Logs
    with open(run_dir / "actual.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + [f"q{i + 1}" for i in range(6)] + [f"qd{i + 1}" for i in range(6)] + ["deviation"])
        for t, q, qd, d in zip(log_t, log_q, log_qd, dev):
            w.writerow([f"{t:.4f}"] + [f"{v:.6f}" for v in q] + [f"{v:.6f}" for v in qd] + [f"{d:.6f}"])
    with open(run_dir / "planned.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"q{i + 1}" for i in range(6)])
        for q in densify(path, 0.01):
            w.writerow([f"{v:.6f}" for v in q])
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
