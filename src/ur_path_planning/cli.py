"""
Command line interface: `urpp <command>`.

  urpp poses                         list named poses and whether each is valid
  urpp check                         validity report for named poses or a joint vector
  urpp status    --target sim|real   read-only robot state
  urpp verify-fk --target sim|real   own FK vs the controller's TCP pose
  urpp plan      ...                 plan a path and save it to plans/
  urpp viz       PLAN                show a plan in the browser (viser)
  urpp execute   PLAN --target sim   run on URSim, log, record verification
  urpp execute   PLAN --target real  run on the real robot (needs a passing URSim record)
  urpp bench     --planner NAME      evaluate one planner on the fixed pairs
  urpp compare                       summary table + plots of all bench results

Run `urpp <command> -h` for the options of each command.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time

import numpy as np

from .config import PROJECT_ROOT, load_config
from .kinematics import UR5eKinematics
from .planners import PLANNERS, get_planner
from .postprocess import path_metrics, shortcut_path
from .validity import ValidityChecker


# ----------------------------------------------------------------- helpers
def _setup(args):
    cfg = load_config(args.config)
    kin = UR5eKinematics(cfg.tool_length_m)
    checker = ValidityChecker(kin, cfg.limits, cfg.planning.edge_resolution)
    return cfg, kin, checker


def _host(cfg, target: str) -> str:
    if target == "sim":
        return cfg.robot.sim_host
    if not cfg.robot.real_host:
        sys.exit("robot.real_host is not set in config/config.yaml")
    return cfg.robot.real_host


def _parse_q(text: str, cfg) -> np.ndarray:
    """A named pose, or 6 comma-separated joint values in radians."""
    if text in cfg.poses:
        return cfg.pose(text)
    try:
        vals = [float(v) for v in text.replace(" ", "").split(",")]
    except ValueError:
        sys.exit(f"'{text}' is neither a pose name {sorted(cfg.poses)} nor 6 comma-separated numbers")
    if len(vals) != 6:
        sys.exit(f"'{text}': need 6 joint values")
    return np.array(vals)


def _print_report(name, q, checker):
    r = checker.report(q)
    m = r.margins
    print(f"{name:14s} {'VALID  ' if r.valid else 'INVALID'} q={np.round(q, 3).tolist()}")
    print(f"{'':14s} margins: elbow={m['elbow']:.3f} wrist={m['wrist']:.3f} shoulder={m['shoulder']:.3f} m"
          f"  lowest point z={r.min_point_z:.3f} m")
    for reason in r.reasons:
        print(f"{'':14s}   - {reason}")
    return r.valid


# ---------------------------------------------------------------- commands
def cmd_poses(args):
    cfg, kin, checker = _setup(args)
    if not cfg.poses:
        print("No poses in config.")
    for name, q in cfg.poses.items():
        _print_report(name, q, checker)
        print(f"{'':14s} TCP xyz = {np.round(kin.tcp_position(q), 4).tolist()}")
    return 0


def cmd_check(args):
    cfg, kin, checker = _setup(args)
    print(f"Config: {cfg.path}\nSafety hash: {cfg.safety_hash()}\n")
    ok = True
    if args.q:
        ok = _print_report("q", _parse_q(args.q, cfg), checker)
    else:
        for name, q in cfg.poses.items():
            ok &= _print_report(name, q, checker)
    return 0 if ok else 1


def cmd_status(args):
    from .robot import RobotConnection
    cfg, kin, checker = _setup(args)
    conn = RobotConnection(_host(cfg, args.target), control=False)
    try:
        s = conn.status()
        for k, v in s.items():
            if not k.startswith("_"):
                print(f"{k:16s} {v}")
        print()
        _print_report("current q", conn.q(), checker)
        probs = conn.problems()
        print("\nReady to move." if not probs else "\nNOT ready:\n  - " + "\n  - ".join(probs))
    finally:
        conn.close()
    return 0


def cmd_verify_fk(args):
    from .robot import RobotConnection, verify_fk
    cfg, kin, checker = _setup(args)
    conn = RobotConnection(_host(cfg, args.target), control=False)
    try:
        r = verify_fk(conn, kin)
    finally:
        conn.close()
    print(f"q           : {np.round(r['q'], 5).tolist()}")
    print(f"robot  xyz  : {np.round(r['robot_xyz'], 5).tolist()}")
    print(f"model  xyz  : {np.round(r['model_xyz'], 5).tolist()}")
    print(f"position error : {r['position_error_mm']:.4f} mm")
    print(f"rotation error : {r['rotation_error_deg']:.4f} deg")
    ok = r["position_error_mm"] < 1.0 and r["rotation_error_deg"] < 0.1
    print("PASS" if ok else "FAIL: check tool_length_m in config against the TCP set in PolyScope")
    return 0 if ok else 1


def cmd_plan(args):
    from .plan_io import save_plan
    cfg, kin, checker = _setup(args)
    if args.no_direct:
        cfg.planning = dataclasses.replace(cfg.planning, try_direct_first=False)

    if args.start == "current":
        from .robot import RobotConnection
        conn = RobotConnection(_host(cfg, args.target), control=False)
        try:
            start = conn.q()
        finally:
            conn.close()
        start_label = f"current_{args.target}"
        print(f"Start = current {args.target} robot pose {np.round(start, 4).tolist()}")
    else:
        start = _parse_q(args.start, cfg)
        start_label = args.start if args.start in cfg.poses else "custom"
    goal = _parse_q(args.goal, cfg)
    goal_label = args.goal if args.goal in cfg.poses else "custom"

    seed = args.seed if args.seed is not None else int(time.time()) % 100000
    rng = np.random.default_rng(seed)
    res = get_planner(args.planner)(start, goal, checker, cfg.planning, rng)
    print(f"\nPlanner      : {res.planner}  (seed {seed})")
    print(f"Success      : {res.success}  {res.message}")
    print(f"Time         : {res.time_s:.3f} s   iterations: {res.iterations}   "
          f"validity checks: {res.n_checks}   nodes: {res.n_nodes}")
    if not res.success:
        return 1

    raw = res.path
    path = raw if args.no_smooth else shortcut_path(raw, checker, cfg.planning.shortcut_iterations,
                                                    np.random.default_rng(seed + 12345))
    m = path_metrics(path, kin, checker)
    m_raw = path_metrics(raw, kin, checker)
    print(f"Waypoints    : raw {len(raw)} -> executed {len(path)}")
    print(f"Joint length : raw {m_raw['joint_length_rad']:.3f} rad -> {m['joint_length_rad']:.3f} rad")
    print(f"TCP length   : raw {m_raw['tcp_length_m']:.3f} m -> {m['tcp_length_m']:.3f} m")
    print(f"Min margins  : elbow {m['min_elbow_margin']:.3f}  wrist {m['min_wrist_margin']:.3f}  "
          f"shoulder {m['min_shoulder_margin_m']:.3f} m   lowest point z {m['min_point_z_m']:.3f} m")
    print(f"Path valid   : {m['path_valid']}")
    if not m["path_valid"]:
        print("Smoothed path failed validation, not saved.")
        return 1

    out = args.out or (PROJECT_ROOT / "plans" /
                       f"{time.strftime('%Y%m%d_%H%M%S')}_{args.planner}_{start_label}_to_{goal_label}.json")
    info = {k: v for k, v in dataclasses.asdict(res).items() if k not in ("path",)}
    data = save_plan(out, cfg=cfg, planner=args.planner, start=start, goal=goal, raw_path=raw, path=path,
                     result_info=info, metrics=m, seed=seed)
    print(f"\nSaved plan   : {out}\nplan_hash    : {data['plan_hash']}")
    if args.viz:
        from .visualize import show_plan
        from .plan_io import load_plan
        show_plan(load_plan(out), kin)
    return 0


def cmd_viz(args):
    from .plan_io import load_plan
    from .visualize import show_plan
    cfg, kin, checker = _setup(args)
    show_plan(load_plan(args.plan), kin, port=args.port)
    return 0


def cmd_execute(args):
    from .plan_io import load_plan, new_run_dir, record_sim_verification, sim_verification
    from .robot import RobotConnection, execute_path, move_direct_sim_only
    cfg, kin, checker = _setup(args)
    ex = cfg.execution
    plan = load_plan(args.plan)
    path = plan["path"]

    if plan["safety_hash"] != cfg.safety_hash():
        sys.exit("This plan was made under different safety settings (tool length, limits or edge "
                 "resolution changed). Re-plan with the current config.")

    if args.target == "sim":
        speed = args.speed if args.speed is not None else ex.sim_speed
        accel = args.accel if args.accel is not None else ex.sim_accel
    else:
        speed = args.speed if args.speed is not None else ex.real_speed
        accel = args.accel if args.accel is not None else ex.real_accel
        if speed > ex.real_max_speed or accel > ex.real_max_accel:
            sys.exit(f"Real robot speed/accel above the configured maximum "
                     f"({ex.real_max_speed} rad/s, {ex.real_max_accel} rad/s^2). Refused.")
        rec = sim_verification(plan)
        if rec is None:
            sys.exit(f"No URSim verification for plan {plan['plan_hash']}. Run first:\n"
                     f"  urpp execute {args.plan} --target sim --move-sim-to-start")
        if not rec["passed"]:
            sys.exit(f"The URSim run of this plan did NOT pass (see {rec['run_dir']}). Refused.")
        if rec["safety_hash"] != cfg.safety_hash():
            sys.exit("The URSim verification was made under different safety settings. Re-run it on URSim.")

    host = _host(cfg, args.target)
    print(f"Target       : {args.target.upper()} ({host})")
    print(f"Plan         : {args.plan}  [{plan['planner']}, {len(path)} waypoints, hash {plan['plan_hash']}]")
    print(f"Start        : {np.round(path[0], 4).tolist()}")
    print(f"Goal         : {np.round(path[-1], 4).tolist()}")
    print(f"Speed/accel  : {speed} rad/s, {accel} rad/s^2, blend {ex.blend_m} m")

    conn = RobotConnection(host, control=True)
    try:
        if args.target == "real":
            err = float(np.max(np.abs(conn.q() - path[0])))
            if err > ex.start_tolerance_rad:
                sys.exit(f"Real robot is {err:.4f} rad from the plan start. Plan from the current pose:\n"
                         f"  urpp plan --planner {plan['planner']} --start current --target real --goal ...")
            print("\nREAL ROBOT. Workspace clear, hand on the emergency stop, speed low.")
            if not sys.stdin.isatty():
                sys.exit("Real execution needs an interactive terminal for confirmation.")
            if input("Type MOVE to start the motion: ").strip() != "MOVE":
                print("Cancelled.")
                return 1
        elif args.move_sim_to_start:
            err = float(np.max(np.abs(conn.q() - path[0])))
            if err > ex.start_tolerance_rad:
                print(f"URSim is {err:.3f} rad from the plan start: moving it there directly (sim only).")
                move_direct_sim_only(conn, path[0], speed, accel)

        run_dir = new_run_dir(f"{args.target}_{plan['planner']}_{plan['plan_hash']}")
        (run_dir / "plan.json").write_text(open(args.plan).read())
        summary = execute_path(conn, path, speed=speed, accel=accel, blend=ex.blend_m,
                               checker=checker, exec_cfg=ex, run_dir=run_dir)
    finally:
        conn.close()

    print()
    for k, v in summary.items():
        print(f"{k:24s} {v}")
    print(f"\nLogs: {run_dir}")
    if args.target == "sim":
        rec_file = record_sim_verification(plan, run_dir, summary)
        if summary["passed"]:
            print(f"URSim verification PASSED. Recorded in {rec_file}\n"
                  f"This exact plan may now be run with --target real.")
        else:
            print("URSim verification FAILED. This plan will not be accepted for the real robot.")
    else:
        print("Real run PASSED." if summary["passed"] else "Real run did NOT pass the checks, see logs.")
    return 0 if summary["passed"] else 1


def cmd_bench(args):
    from .benchmark import bench_planner, load_or_make_pairs
    cfg, kin, checker = _setup(args)
    if args.no_direct:
        cfg.planning = dataclasses.replace(cfg.planning, try_direct_first=False)
    if args.astar_max_expansions is not None:
        cfg.planning = dataclasses.replace(cfg.planning, astar_max_expansions=args.astar_max_expansions)
    pairs = load_or_make_pairs(cfg, checker, args.pairs, args.pair_seed, args.new_pairs)
    names = list(PLANNERS) if args.planner == "all" else [args.planner]
    seeds = list(range(args.seeds))
    for n in names:
        out = bench_planner(n, cfg, pairs, seeds)
        print(f"Wrote {out}")
    return 0


def cmd_compare(args):
    from .benchmark import compare
    summary = compare()
    keys = ["planner", "runs", "success_rate", "time_median_s", "checks_mean",
            "smooth_joint_length_rad_median", "smooth_tcp_length_m_median", "smooth_waypoints_median",
            "min_wrist_margin_worst", "all_paths_valid"]
    widths = [max(len(k), 12) for k in keys]
    print("  ".join(k.ljust(w) for k, w in zip(keys, widths)))
    for s in summary:
        cells = []
        for k, w in zip(keys, widths):
            v = s[k]
            cells.append((f"{v:.4g}" if isinstance(v, float) else str(v)).ljust(w))
        print("  ".join(cells))
    print(f"\nWrote {PROJECT_ROOT / 'results' / 'summary.csv'} and plots in {PROJECT_ROOT / 'media'}")
    return 0


# ------------------------------------------------------------------ parser
def build_parser():
    p = argparse.ArgumentParser(prog="urpp", description="UR5e joint-space path planning (no ROS, no MoveIt).")
    p.add_argument("--config", default=None, help="config YAML (default: config/config.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("poses", help="list named poses").set_defaults(func=cmd_poses)

    s = sub.add_parser("check", help="validity report")
    s.add_argument("--q", help="pose name or 6 comma-separated joint values [rad]")
    s.set_defaults(func=cmd_check)

    for name, fn, hlp in [("status", cmd_status, "read-only robot state"),
                          ("verify-fk", cmd_verify_fk, "compare own FK with the robot's TCP pose")]:
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--target", choices=["sim", "real"], required=True)
        s.set_defaults(func=fn)

    s = sub.add_parser("plan", help="plan a path and save it")
    s.add_argument("--planner", choices=list(PLANNERS), required=True)
    s.add_argument("--start", required=True, help="pose name, 6 values, or 'current' (reads the robot)")
    s.add_argument("--goal", required=True, help="pose name or 6 comma-separated values [rad]")
    s.add_argument("--target", choices=["sim", "real"], default="sim", help="robot to read for --start current")
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--no-smooth", action="store_true", help="execute the raw planner path")
    s.add_argument("--no-direct", action="store_true", help="RRT family: skip the direct start-goal try")
    s.add_argument("--out", default=None, help="plan file path (default: plans/<time>_<planner>_...json)")
    s.add_argument("--viz", action="store_true", help="open the viser view after planning")
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("viz", help="show a saved plan in the browser")
    s.add_argument("plan")
    s.add_argument("--port", type=int, default=8080)
    s.set_defaults(func=cmd_viz)

    s = sub.add_parser("execute", help="execute a saved plan")
    s.add_argument("plan")
    s.add_argument("--target", choices=["sim", "real"], required=True)
    s.add_argument("--speed", type=float, default=None, help="rad/s (default from config)")
    s.add_argument("--accel", type=float, default=None, help="rad/s^2 (default from config)")
    s.add_argument("--move-sim-to-start", action="store_true",
                   help="URSim only: first moveJ the simulated arm to the plan start")
    s.set_defaults(func=cmd_execute)

    s = sub.add_parser("bench", help="evaluate planners on fixed random pairs")
    s.add_argument("--planner", choices=list(PLANNERS) + ["all"], required=True)
    s.add_argument("--pairs", type=int, default=20)
    s.add_argument("--seeds", type=int, default=10, help="seeds per pair (A* is deterministic: 1 run)")
    s.add_argument("--pair-seed", type=int, default=0)
    s.add_argument("--new-pairs", action="store_true", help="regenerate results/pairs.json")
    s.add_argument("--no-direct", action="store_true", help="RRT family: skip the direct start-goal try")
    s.add_argument("--astar-max-expansions", type=int, default=None)
    s.set_defaults(func=cmd_bench)

    sub.add_parser("compare", help="summarise bench results").set_defaults(func=cmd_compare)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args) or 0
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
