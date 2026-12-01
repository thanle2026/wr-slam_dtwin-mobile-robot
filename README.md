# Supplementary material

## benchmark/  (all results in the paper)
* `carmen.py`  CARMEN log reader and the relation metric of Kuemmerle et al. (2009).
* `rbpf.py`    grid FastSLAM with the four variants V0 (`original`), V1 (`modified`), V2 (`robust`), V3 (`matched`).
* `run_matrix.py`  the 152-run benchmark;  `run_bias.py`  the 36 runs with injected yaw-rate error.
* `analyse.py` produces every benchmark table, figure and number macro of the manuscript.
* `results/runs.jsonl`, `results/bias.jsonl`: one line per run (errors under the relation metric, per-stage timing).
* `results/traj/`: trajectories and maps of the seed-0 runs used for the map figure and the local-error table.

Data: download `intel`, `fr079`, `aces`, `mit-csail` (`.clf` log and `.relations`) from the SLAM benchmark of
Kuemmerle et al. (http://ais.informatik.uni-freiburg.de/slamevaluation/datasets.php) into `benchmark/data/`.
Reproduce: `python3 run_matrix.py && python3 run_bias.py && python3 analyse.py <manuscript dir>`
(about 2 h on two CPU cores; Python 3, NumPy, SciPy, Matplotlib).

## hardware_validation_kit/
Tools for the on-robot validation that is still open (ground-truth camera tracker, scripted trajectories,
ROS 2 recording, SLAM Toolbox replay, twin round-trip probe, evaluation). See its README.
# wr-slam_dtwin-mobile-robot
