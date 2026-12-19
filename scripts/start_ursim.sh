#!/usr/bin/env bash
# Start URSim (UR e-Series simulator, UR5e model) in Docker.

set -euo pipefail

docker run --rm -it \
  -e ROBOT_MODEL=UR5 \
  -p 5900:5900 \
  -p 6080:6080 \
  -p 29999:29999 \
  -p 30001-30004:30001-30004 \
  --name ursim \
  universalrobots/ursim_e-series
