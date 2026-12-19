"""
End-to-end test of the execution layer against a FAKE ur_rtde.

The fake robot moves linearly in joint space between moveJ waypoints (like
a real moveJ with blend 0) in a background thread, 20x faster than real time.
This checks the logging, deviation check, sim verification record and the
real-robot gate without any hardware. It does not replace URSim.
"""

import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import LEFT, READY

TIME_SCALE = 20.0


class FakeArm:
    def __init__(self, q0):
        self.q = np.array(q0, float)
        self.qd = np.zeros(6)
        self.running = False
        self.protective = False
        self.stop_flag = False
        self.fault_after_s = None
        self.lock = threading.Lock()

    def run_path(self, moves):
        self.running = True
        self.stop_flag = False
        t_start = time.perf_counter()
        for m in moves:
            target = np.array(m[:6])
            speed = m[6] * TIME_SCALE
            start = self.q.copy()
            dist = np.max(np.abs(target - start))
            T = max(dist / speed, 1e-3)
            t0 = time.perf_counter()
            while True:
                if self.stop_flag:
                    self.running = False
                    return
                if self.fault_after_s is not None and time.perf_counter() - t_start > self.fault_after_s:
                    self.protective = True
                    self.running = False
                    return
                s = min((time.perf_counter() - t0) / T, 1.0)
                with self.lock:
                    self.q = start + s * (target - start)
                if s >= 1.0:
                    break
                time.sleep(0.002)
        self.running = False


ARM = None


def make_fake_modules(arm):
    recv_mod = types.ModuleType("rtde_receive")
    ctrl_mod = types.ModuleType("rtde_control")

    class Recv:
        def __init__(self, host):
            self.host = host

        def getActualQ(self):
            with arm.lock:
                return arm.q.tolist()

        def getActualQd(self):
            return [0.0] * 6

        def getActualTCPPose(self):
            return [0.0] * 6

        def getRobotMode(self):
            return 7

        def getSafetyMode(self):
            return 3 if arm.protective else 1

        def isProtectiveStopped(self):
            return arm.protective

        def isEmergencyStopped(self):
            return False

        def getSpeedScaling(self):
            return 1.0

        def isConnected(self):
            return True

        def disconnect(self):
            pass

    class Status:
        def __init__(self, running):
            self._r = running

        def isAsyncOperationRunning(self):
            return self._r

    class Ctrl:
        def __init__(self, host):
            self.host = host

        def moveJ(self, a, speed=None, accel=None, asynchronous=False):
            if isinstance(a[0], (list, tuple)):
                moves = a
                is_async = bool(speed) if accel is None else asynchronous
            else:
                moves = [list(a) + [speed, accel, 0.0]]
                is_async = asynchronous
            th = threading.Thread(target=arm.run_path, args=(moves,), daemon=True)
            arm.running = True
            th.start()
            if not is_async:
                th.join()
            return True

        def isJointsWithinSafetyLimits(self, q):
            return True

        def getAsyncOperationProgressEx(self):
            return Status(arm.running)

        def stopJ(self, a=2.0, asynchronous=False):
            arm.stop_flag = True

        def isConnected(self):
            return True

        def stopScript(self):
            pass

        def disconnect(self):
            pass

    recv_mod.RTDEReceiveInterface = Recv
    ctrl_mod.RTDEControlInterface = Ctrl
    return recv_mod, ctrl_mod


@pytest.fixture()
def fake_robot(monkeypatch, tmp_path):
    arm = FakeArm(READY)
    r, c = make_fake_modules(arm)
    monkeypatch.setitem(sys.modules, "rtde_receive", r)
    monkeypatch.setitem(sys.modules, "rtde_control", c)
    from ur_path_planning import plan_io
    monkeypatch.setattr(plan_io, "SIM_VERIFIED_DIR", tmp_path / "sim_verified")
    monkeypatch.setattr(plan_io, "RUNS_DIR", tmp_path / "runs")
    return arm


@pytest.fixture()
def real_cfg_file(tmp_path):
    root = Path(__file__).resolve().parents[1]
    raw = yaml.safe_load((root / "config" / "config.yaml").read_text())
    raw["robot"]["real_host"] = "192.168.0.99"
    raw["poses"]["left"] = LEFT.tolist()
    f = tmp_path / "config.yaml"
    f.write_text(yaml.safe_dump(raw))
    return f


def test_execute_path_passes_on_fake_robot(fake_robot, cfg, checker, tmp_path):
    from ur_path_planning.robot import RobotConnection, execute_path
    path = np.array([READY, (READY + LEFT) / 2, LEFT])
    conn = RobotConnection("127.0.0.1", control=True)
    s = execute_path(conn, path, speed=0.5, accel=0.5, blend=0.0, checker=checker,
                     exec_cfg=cfg.execution, run_dir=tmp_path / "run")
    conn.close()
    assert s["passed"], s
    assert s["max_deviation_rad"] < 1e-6
    assert (tmp_path / "run" / "actual.csv").is_file()


def test_execute_refuses_when_not_at_start(fake_robot, cfg, checker, tmp_path):
    from ur_path_planning.robot import RobotConnection, execute_path
    fake_robot.q = LEFT.copy()
    conn = RobotConnection("127.0.0.1", control=True)
    with pytest.raises(RuntimeError, match="from the plan start"):
        execute_path(conn, np.array([READY, LEFT]), speed=0.5, accel=0.5, blend=0.0,
                     checker=checker, exec_cfg=cfg.execution, run_dir=tmp_path / "run")


def test_protective_stop_fails_run(fake_robot, cfg, checker, tmp_path):
    from ur_path_planning.robot import RobotConnection, execute_path
    fake_robot.fault_after_s = 0.05
    conn = RobotConnection("127.0.0.1", control=True)
    s = execute_path(conn, np.array([READY, LEFT]), speed=0.5, accel=0.5, blend=0.0,
                     checker=checker, exec_cfg=cfg.execution, run_dir=tmp_path / "run")
    assert not s["passed"]
    assert s["fault"] == "protective stop"


def test_full_cli_gate_sim_then_real(fake_robot, real_cfg_file, tmp_path, monkeypatch):
    from ur_path_planning.cli import main
    plan_file = tmp_path / "p.json"
    assert main(["--config", str(real_cfg_file), "plan", "--planner", "rrt_connect",
                 "--start", "ready", "--goal", "left", "--seed", "1", "--no-direct",
                 "--out", str(plan_file)]) == 0

    # Real before URSim: refused
    with pytest.raises(SystemExit, match="No URSim verification"):
        main(["--config", str(real_cfg_file), "execute", str(plan_file), "--target", "real"])

    # URSim run passes and records verification
    assert main(["--config", str(real_cfg_file), "execute", str(plan_file), "--target", "sim",
                 "--move-sim-to-start"]) == 0

    # Real: arm is now at the goal, not the start -> refused
    with pytest.raises(SystemExit, match="from the plan start"):
        main(["--config", str(real_cfg_file), "execute", str(plan_file), "--target", "real"])

    # Put the "real" arm at the start, confirm with MOVE
    fake_robot.q = READY.copy()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "MOVE")
    assert main(["--config", str(real_cfg_file), "execute", str(plan_file), "--target", "real"]) == 0

    # Real above the speed ceiling: refused
    with pytest.raises(SystemExit, match="above the configured maximum"):
        main(["--config", str(real_cfg_file), "execute", str(plan_file), "--target", "real", "--speed", "1.0"])


def test_edited_plan_rejected(fake_robot, real_cfg_file, tmp_path):
    import json
    from ur_path_planning.cli import main
    plan_file = tmp_path / "p.json"
    assert main(["--config", str(real_cfg_file), "plan", "--planner", "rrt", "--start", "ready",
                 "--goal", "left", "--seed", "2", "--out", str(plan_file)]) == 0
    d = json.loads(plan_file.read_text())
    d["path"][-1][0] += 0.01
    plan_file.write_text(json.dumps(d))
    assert main(["--config", str(real_cfg_file), "execute", str(plan_file), "--target", "sim"]) == 2
