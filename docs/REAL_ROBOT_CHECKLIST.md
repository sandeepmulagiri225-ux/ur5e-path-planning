# Before the real UR5e

The software refuses a real run unless the exact plan (same waypoints, same
safety settings) passed on URSim. The items below are the parts software
cannot check. Tick every item for every real session.

## Once per robot / tool setup
- [ ] `robot.real_host` set in `config/config.yaml`
- [ ] PolyScope: TCP set, and `tool_length_m` in the config matches it
- [ ] PolyScope: payload set for the mounted tool/camera
- [ ] PolyScope: Remote Control enabled (Settings > System > Remote Control), robot switched to Remote mode
- [ ] PolyScope safety joint limits are at least as tight as `limits` in the config (the controller check
      `isJointsWithinSafetyLimits` uses the PolyScope ones)
- [ ] `floor_z` measured: the table or floor height in the robot base frame
- [ ] `urpp status --target real` shows robot mode 7 RUNNING, safety mode NORMAL
- [ ] `urpp verify-fk --target real` passes (< 1 mm, < 0.1 deg)

## Every run
- [ ] Plan made from the current real pose: `urpp plan --planner <name> --start current --target real --goal <pose>`
- [ ] `urpp viz <plan>` looked at: path stays clear of the table, the camera cable and the base
- [ ] Same plan passed on URSim: `urpp execute <plan> --target sim --move-sim-to-start`
- [ ] Workspace clear, nobody inside the robot's reach
- [ ] Speed low (`execution.real_speed`, start with 0.1 rad/s), pendant speed slider low for the first run
- [ ] Hand on the emergency stop
- [ ] Second person present, or a written note that start and goal poses were checked
- [ ] `urpp execute <plan> --target real`, type MOVE
- [ ] After the run: `summary.json` in the run folder shows `passed: true`; copy the numbers to the step log

If anything unexpected happens: emergency stop, write it down under Problems and fixes, go back to URSim.
