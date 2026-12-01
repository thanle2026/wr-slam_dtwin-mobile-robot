#!/usr/bin/env bash
# Replay every recorded run through SLAM Toolbox on the Jetson and record its map->odom transform
# and map.  Output: runs/<run>/replay_slam_toolbox/ (read by evaluation/evaluate.py).
#   ./replay_slam_toolbox.sh runs/
# Requires: ros-humble-slam-toolbox. Not executed by the script's author; check one run by hand first.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=${1:?runs directory}
for run in "$root"/*/; do
  [ -d "$run/raw" ] || continue; out="$run/replay_slam_toolbox"; [ -d "$out" ] && continue
  ros2 launch slam_toolbox online_async_launch.py slam_params_file:="$here/slam_toolbox_offline.yaml" use_sim_time:=true & L=$!
  sleep 5
  ros2 bag record -o "$out" /tf /map & R=$!
  sleep 2
  ros2 bag play "$run/raw" --clock --topics /scan /odom /tf /tf_static
  sleep 3; kill -INT $R; sleep 2; kill -INT $L; wait $L 2>/dev/null || true
done
