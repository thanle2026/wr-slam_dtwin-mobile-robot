# Hardware validation kit (for when the robot is available again)

The journal version of the paper validates the filter variants on public benchmark datasets. The
editor's remaining request, validation **on the robot itself** with independent ground truth and an
established baseline, needs one more data-collection session. Everything for that session is here.

## What the session produces
* 3 trajectories (straight 4.5 m, one circle, a 4.0 x 3.2 m loop) x 5 repetitions = 15 recorded runs
  driven by `recording/scripted_motion.py` (identical commands every repetition).
* Ground truth for every run from an overhead camera and ArUco markers (`ground_truth/`).
* Every SLAM method replayed **on the Jetson** on identical inputs:
  FastSLAM V0/V1 (and V2/V3 once ported) with N = 10 and 30 (`filter_patch/`), SLAM Toolbox (`baselines/`).
* Twin round-trip time without clock-offset error (`twin/`), and Unity->Real tracking error.
* `evaluation/evaluate.py` turns the bags into tables, figures and LaTeX macros.

## Before the session (about half a day)
1. **Clock sync.** Install chrony on the Jetson, the Unity PC and the camera PC; make the Jetson the
   server. Check `chronyc tracking` shows < 2 ms offset on the other two.
2. **Camera.** Mount a wide-angle USB camera on the ceiling near the room centre (it must see the whole
   driving area). Calibrate intrinsics with a printed 9x6 checkerboard (25 mm squares, 15-20 images):
   `python3 ground_truth/aruco_gt.py calib-intrinsics --images 'calib/*.jpg' --out cam.yaml`.
3. **Reference markers.** Print 5 ArUco markers (DICT_4X4_50, ids 0-4, 200 mm), tape them flat on the
   floor, survey their centres with a tape measure / laser meter in a room frame (x along one wall),
   write `refs.yaml`, then `aruco_gt.py calib-extrinsics ...`. Reprojection error should be < 1 px.
4. **Robot marker.** Print id 10 at 150 mm, mount it flat on top of the robot, measure its height and
   offset from base_link into `robot.yaml`. Check: place the robot on 3 taped floor points and compare
   `/ground_truth/pose` with the tape measure (expect about 1 cm).
5. **Unity.** Add `twin/TwinPingEcho.cs` to the scene (assign base link and the two logged wheels).
6. **Filter.** Make the robot's FastSLAM node publish `/fastslam/pose`, `/fastslam/update_ms`,
   `/fastslam/map` and accept parameters `particles`, `variant`; or use `filter_patch/fastslam_node.py`.
   During data runs, run NO SLAM online (all SLAM is replayed afterwards on identical inputs).

## Session (about 2 hours)
For each trajectory and repetition:
```
./recording/record_run.sh loop 1          # terminal 1 (start first)
python3 recording/scripted_motion.py --ros-args -p trajectory:=loop   # terminal 2
# Ctrl-C the recorder 5 s after the robot stops; move the robot back to the start mark
```
Twin sessions (5 min each, robot still and moving): `python3 twin/twin_rtt_probe.py` while recording;
for Unity->Real, drive from the Unity keyboard and record `/twin/virtual_pose` with ground truth.
Put each bag in `runs/<trajectory>_r<k>/raw/` (twin sessions: `runs/twin_<mode>_r<k>/raw/`).

## After the session (on the Jetson, unattended)
```
./filter_patch/replay_all_variants.sh runs/
./baselines/replay_slam_toolbox.sh runs/
python3 evaluation/evaluate.py --runs runs/ --floorplan floorplan.yaml --out results/
```
`floorplan.yaml` lists the room walls as segments `[x1, y1, x2, y2]` in the room frame.

## Status of this code
* `ground_truth/aruco_gt.py`, `filter_patch/fastslam_core.py`, `filter_patch/offline_replay.py` and
  `evaluation/*` are tested on synthetic data (`selftest/`): the tracker recovers poses to 2 mm / 1.3 deg on
  rendered images, and the full record -> replay -> evaluate chain runs on synthetic bags.
* The ROS 2 nodes, the Unity script and the SLAM Toolbox replay were written against the ROS 2 Humble /
  ROS-TCP-Connector APIs but have NOT been run on hardware. Test each one before the session.
