#!/usr/bin/env bash
# Record one experiment run.  Usage: ./record_run.sh <trajectory> <repetition> [extra topics...]
#   ./record_run.sh straight 1
# Produces bags/<trajectory>_r<rep>_<date-time>/ with everything needed to replay every SLAM method
# offline on identical inputs.  Start it BEFORE scripted_motion.py and stop it (Ctrl-C) after the
# robot has been still for 5 s.
set -euo pipefail
traj=${1:?trajectory}; rep=${2:?repetition}; shift 2
out="bags/${traj}_r${rep}_$(date +%Y%m%d-%H%M%S)"
mkdir -p bags
ros2 bag record -o "$out" --storage sqlite3 \
  /scan /odom /tf /tf_static /joint_states /cmd_vel \
  /ground_truth/pose /ground_truth/size_err \
  /fastslam/pose /fastslam/map /fastslam/update_ms /fastslam/neff \
  /twin/ping /twin/pong /twin/virtual_pose /twin/virtual_joint_states \
  "$@"
