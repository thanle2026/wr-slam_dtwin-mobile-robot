#!/usr/bin/env bash
# Run every FastSLAM variant of the study on every recorded run (on the Jetson).
#   ./replay_all_variants.sh runs/
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=${1:?runs directory}
for run in "$root"/*/; do
  [ -d "$run/raw" ] || continue
  for variant in original modified; do
    for n in 10 30; do
      out="$run/replay_fastslam-${variant:0:4}-N$n"
      [ -d "$out" ] && { echo "skip $out"; continue; }
      python3 "$here/offline_replay.py" "$run/raw" --variant $variant --particles $n --out "$out"
    done
  done
done
