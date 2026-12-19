# UR5e path planning (A*, RRT, RRT-Connect, RRT*), no ROS, no MoveIt

Joint-space path planning for the UR5e. Own forward kinematics, Jacobian and
singularity checks in numpy. Execution and read-back through `ur_rtde`, the same
code for URSim (Docker) and the real robot. Obstacles are out of scope for this
pass: validity = joint limits, singularity margins, floor clearance, base keep-out.

## Folder layout

```
ur-path-planning/
├── config/config.yaml            all tunable numbers (limits, planner settings, speeds, poses, robot IPs)
├── src/ur_path_planning/
│   ├── kinematics.py             UR5e DH model: FK, Jacobian, singularity margins
│   ├── validity.py               is_valid(q), edge_valid(qa, qb), path_valid(path)
│   ├── config.py                 loads config.yaml into dataclasses, safety hash
│   ├── planners/
│   │   ├── base.py               PlanResult, shared helpers, disconnected-region check
│   │   ├── astar.py              A* on a joint-space lattice
│   │   ├── rrt.py                goal-biased RRT
│   │   ├── rrt_connect.py        bidirectional RRT-Connect
│   │   └── rrt_star.py           RRT* with rewiring
│   ├── postprocess.py            shortcut smoothing, densify, path metrics
│   ├── plan_io.py                plan files, plan hash, URSim verification records
│   ├── robot.py                  ur_rtde connection, status, verify-fk, path execution + logging
│   ├── benchmark.py              fixed random pairs, per-planner CSV, comparison plots
│   ├── visualize.py              viser browser view of a plan (display only)
│   └── cli.py                    the `urpp` command
├── tests/                        pytest: kinematics, validity, planners, execution against a fake ur_rtde
├── scripts/start_ursim.sh        starts URSim (UR5e) in Docker
├── docs/REAL_ROBOT_CHECKLIST.md  manual checks before every real run
├── docs/steps/TEMPLATE.md        step log template (one file per step)
├── plans/                        saved plans (JSON)
├── results/                      bench CSVs, summary, runs/<time>_<target>_.../, sim_verified/
└── media/                        plots
```

## 1. Install

```bash
cd ~/thesis/ur-path-planning
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[viz,dev]"
```

- `python3 -m venv .venv` creates a private Python environment in the folder `.venv`, so these packages do not mix with the system ones (avoids the numpy/scipy clash from before).
- `source .venv/bin/activate` switches this terminal to that environment. Run it in every new terminal.
- `pip install -e ".[viz,dev]"` installs the project in editable mode (code changes apply without reinstalling), plus numpy, pyyaml, matplotlib, ur_rtde, the viser packages (`viz`) and pytest (`dev`). It also creates the `urpp` command.

Always run `urpp` from the project folder or below it; it finds `config/config.yaml` by itself. Use `--config other.yaml` for a different file.

## 2. Check the code

```bash
pytest -q
```

Runs all 47 tests. They check FK against the known UR5e zero pose, the Jacobian against finite differences, the singularity formula against det(J), every planner (valid path, start = goal, invalid goal, impossible goal), smoothing, and the full plan → URSim → real gate against a fake robot. All must pass before touching URSim.

```bash
urpp check
urpp poses
```

- `check` prints the config file, the safety hash, and for each named pose: valid or not, the three singularity margins, the lowest arm point, and the reason for any failure.
- `poses` prints the same plus the TCP position of each pose.

Add your own poses under `poses:` in the config (radians). Read them off the pendant or with `urpp status`.

## 3. Plan

```bash
urpp plan --planner astar       --start ready --goal <pose>
urpp plan --planner rrt         --start ready --goal <pose> --seed 1
urpp plan --planner rrt_connect --start ready --goal <pose> --seed 1
urpp plan --planner rrt_star    --start ready --goal <pose> --seed 1
```

- `--start` / `--goal`: a pose name from the config, or 6 comma-separated joint values in radians (`--goal "0.5,-1.2,1.4,-1.8,-1.57,0"`), or for start `current` (reads the robot, see section 6).
- `--seed`: fixes the random numbers so the RRT result can be reproduced. A* is deterministic.
- `--no-direct`: RRT family only. By default they first try the straight start→goal edge (without obstacles this often succeeds). Use this flag to force the tree search, e.g. to study the planners themselves.
- `--no-smooth`: execute the raw planner path instead of the shortcut-smoothed one.
- `--viz`: open the browser view after planning.
- `--out file.json`: choose the plan file name. Default: `plans/<time>_<planner>_<start>_to_<goal>.json`.

Output: success, time, iterations, validity checks, nodes, raw and smoothed waypoint count, joint and TCP path length, minimum margins, and `Path valid`. Only valid plans are saved.

What the plan file contains: start, goal, raw path, executed (smoothed) path, metrics, `plan_hash` (fingerprint of the executed waypoints) and `safety_hash` (fingerprint of tool length, limits and edge resolution). If you change any safety setting, old plans are refused and must be re-planned.

### Planner messages you will see

- `no singularity-free path exists: start and goal differ in ...`: returned instantly. The elbow (q3), wrist (q5) and shoulder singularities, and the floor band of q2, split joint space into separate regions. A path that keeps the margins can never cross from one region to another, so no planner can solve it. Example: `ready` with q5 = -1.57 and the same pose with q5 = +1.57. Choose a goal in the same region (same elbow up/down, same wrist side).
- `expansion limit reached` (A*): the 6-D grid grows very fast for long moves. Raise `astar_max_expansions`, use a coarser `grid_resolution_deg`, or set `astar_heuristic_weight` above 1 (weighted A*, faster but no longer shortest). This behaviour is a result for the comparison chapter.
- `iteration limit reached` (RRT family): raise `max_iterations` / `rrt_star_iterations`.

## 4. Look at a plan

```bash
urpp viz plans/<file>.json
```

Opens http://localhost:8080. The UR5e model plays the executed path; blue line = executed TCP path, orange = raw planner path, dots = waypoints. "Play" and the frame slider control the animation. The URDF model is only for display; all numbers come from `kinematics.py`.

## 5. URSim

Terminal 1:

```bash
bash scripts/start_ursim.sh
```

Starts the UR5e simulator in Docker and publishes its ports to localhost (web UI 6080, RTDE 30004, dashboard 29999). Ctrl+C stops it; nothing is kept.

In the browser, open http://localhost:6080/vnc.html, then on the simulated pendant:
1. Confirm the safety configuration if asked.
2. Power on and release the brakes (robot mode RUNNING).
3. Settings > System > Remote Control: Enable. Then switch Local → Remote (top right). `ur_rtde` cannot move the robot in Local mode.

Terminal 2:

```bash
urpp status --target sim
urpp verify-fk --target sim
```

- `status` reads robot mode, safety mode, stop flags and the current joint angles, checks the current pose, and says whether the robot is ready. Read-only, nothing is sent to the robot.
- `verify-fk` compares your FK of `getActualQ()` with the controller's `getActualTCPPose()`. Must be under 1 mm and 0.1 deg. If it fails, `tool_length_m` does not match the TCP set in PolyScope.

Run a plan on URSim:

```bash
urpp execute plans/<file>.json --target sim --move-sim-to-start
```

What happens, in order:
1. Plan file loaded, its hash checked (a hand-edited file is refused), safety hash compared with the current config.
2. `--move-sim-to-start`: if the simulated arm is not at the plan start, a plain moveJ puts it there. This option exists only for URSim.
3. Robot state checked (RUNNING, NORMAL, no stops), robot must be within `start_tolerance_rad` of the plan start.
4. Whole path validated again with your own checker, then each waypoint with the controller's `isJointsWithinSafetyLimits`.
5. All waypoints sent as one `moveJ` path with blend 0: straight joint-space lines, stop at each waypoint. This is exactly the motion `edge_valid` checked.
6. While moving, `getActualQ()` is logged at 50 Hz, protective/emergency stop watched. Ctrl+C stops the arm with `stopJ`.
7. Afterwards: final pose error, worst deviation of the actual from the planned path, validity of every logged sample.
8. Logs in `results/runs/<time>_sim_<planner>_<hash>/`: `actual.csv` (t, q, qd, deviation), `planned.csv`, `plan.json`, `summary.json`.
9. Result stored in `results/sim_verified/<plan_hash>.json`. Only a passing record unlocks the real robot for that exact plan.

`--speed` / `--accel` override the config speeds (rad/s, rad/s² of the leading joint).

## 6. Real robot

Go through `docs/REAL_ROBOT_CHECKLIST.md` first. Then:

```bash
urpp status    --target real
urpp verify-fk --target real
urpp plan      --planner rrt_connect --start current --target real --goal <pose> --seed 1
urpp viz       plans/<new file>.json
urpp execute   plans/<new file>.json --target sim --move-sim-to-start
urpp execute   plans/<new file>.json --target real
```

- `--start current --target real` reads the real arm's joint angles (read-only) as the start, so the plan begins exactly where the robot stands.
- The sim run proves this exact plan on URSim first.
- The real run is refused when: no passing URSim record for this plan, safety settings changed since, robot not at the plan start, speed above `real_max_speed` / accel above `real_max_accel`, or not run in an interactive terminal. It then asks you to type `MOVE`.
- Default real speed is 0.1 rad/s (`execution.real_speed`). The pendant speed slider also slows the motion; the timeout adjusts to it.
- Logs go to `results/runs/<time>_real_.../`, same files as on URSim.

## 7. Evaluation (one planner at a time)

```bash
urpp bench --planner astar --pairs 20
urpp bench --planner rrt --pairs 20 --seeds 10
urpp bench --planner rrt_connect --pairs 20 --seeds 10
urpp bench --planner rrt_star --pairs 20 --seeds 10
urpp compare
```

- The first `bench` creates `results/pairs.json`: random valid start/goal pairs, all in a connectable region. Every later planner uses the same file, so the numbers are comparable. `--new-pairs` regenerates it (then re-run all planners). `--pair-seed` changes which pairs are drawn.
- `--seeds N`: each RRT-type planner runs N times per pair with seeds 0..N-1. A* runs once per pair.
- `--no-direct`: force tree search in the RRT family. Use the same flag for all four planners.
- `--astar-max-expansions`: cap A* per pair (a failing A* query at 200 000 expansions takes about a minute).
- Each run writes `results/bench_<planner>.csv`: success, time, iterations, validity checks, nodes, raw and smoothed waypoints, joint and TCP length, minimum margins, validity.
- `compare` prints the table, writes `results/summary.csv`, and saves `media/success_rate.png`, `planning_time.png`, `joint_length.png`, `tcp_length.png`, `validity_checks.png`.

Then execute a representative plan of each planner on URSim (section 5) and, after the checklist, on the real robot (section 6), and record each in a step file copied from `docs/steps/TEMPLATE.md`.

## How validity works (for the thesis text)

A configuration is valid when all joints are inside `limits` (UR5e hardware ranges by default, elbow ±180°), and:
- elbow margin |sin q3| ≥ `min_elbow_margin`
- wrist margin |sin q5| ≥ `min_wrist_margin`
- shoulder margin |a2·cos q2 + a3·cos(q2+q3) + d5·sin(q2+q3+q4)| ≥ `min_shoulder_margin_m`

These three come from the factorisation det J = a2·a3·sin q3·sin q5·S(q), verified in `tests/test_kinematics.py`. In addition, every joint origin, link sample point and the TCP must be `clearance_m` above `floor_z`, and the wrist/TCP must stay out of a cylinder of `base_keepout_radius_m` around the base axis up to `base_keepout_height_m`.

An edge is valid when every sample on the straight joint-space line is valid, with samples at most `edge_resolution` rad apart on every joint (checked midpoint-first so bad edges are rejected early). The robot executes moveJ with blend 0 along those same lines.

## Back-up

No remote git. Keep it local and copy to the external drive:

```bash
git init && git add -A && git commit -m "baseline"
rsync -a --delete ~/thesis/ur-path-planning/ /media/$USER/<drive>/ur-path-planning/
```

- `git init` creates a local repository, `git add -A` stages every file, `git commit` saves a snapshot.
- `rsync -a --delete` copies the folder to the drive, keeps timestamps and permissions (`-a`), and removes files on the drive that you deleted locally (`--delete`). Replace `<drive>` with the drive name shown in `ls /media/$USER`.
