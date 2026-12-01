#!/usr/bin/env python3
"""Run the reference FastSLAM on a recorded bag without ROS and write its outputs to a new bag with
the same topics the live node publishes (/fastslam/pose, /fastslam/update_ms, /fastslam/neff,
/fastslam/map). Run it ON THE JETSON so that update_ms reflects the embedded computer.

  python3 offline_replay.py runs/straight_r1/raw --variant modified --particles 10 --out runs/straight_r1/replay_fastslam-mod-N10

--realtime (default on): a scan is skipped if it arrives before the previous update would have
finished, using the measured update time; this reproduces what the robot can do online.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation'))
from fastslam_core import GridFastSLAM, wrap
import bagio as B

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag'); ap.add_argument('--out', required=True)
    ap.add_argument('--variant', default='original'); ap.add_argument('--particles', type=int, default=10)
    ap.add_argument('--beam-step', type=int, default=1); ap.add_argument('--min-dist', type=float, default=0.05)
    ap.add_argument('--min-turn', type=float, default=0.05); ap.add_argument('--noise', type=float, nargs=4, default=[0.2, 0.2, 0.2, 0.2])
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--no-realtime', action='store_true')
    ap.add_argument('--time-scale', type=float, default=1.0, help='multiply measured update time (e.g. to emulate a slower CPU)')
    a = ap.parse_args()
    W = B.BagWriter(a.out); slam = None; odom = None; last = None; busy_until = -1.0; n_skip = 0; last_map_t = -1e9
    for topic, lt, m in B.iter_bag(a.bag, {'/odom', '/scan'}):
        if topic == '/odom':
            odom = np.array([m.pose.pose.position.x, m.pose.pose.position.y, B.yaw_of(m.pose.pose.orientation)]); continue
        if odom is None: continue
        ts = B.stamp_to_s(m.header.stamp)
        ang = (m.angle_min + np.arange(len(m.ranges)) * m.angle_increment)[::a.beam_step]
        rng = np.asarray(m.ranges, float)[::a.beam_step]
        if slam is None:
            slam = GridFastSLAM(a.particles, a.variant, pose0=odom, noise=(*a.noise, 0.0), seed=a.seed)
            slam.initialise(rng, ang, m.range_max); last = odom.copy(); continue
        if np.hypot(*(odom[:2] - last[:2])) < a.min_dist and abs(wrap(odom[2] - last[2])) < a.min_turn: continue
        if not a.no_realtime and ts < busy_until: n_skip += 1; continue
        est = slam.update(last, odom, rng, ang, m.range_max); last = odom.copy()
        dt = slam.last_timing['total'] * a.time_scale; busy_until = ts + dt; t_out = ts + dt
        W.write('/fastslam/pose', 'geometry_msgs/msg/PoseStamped', t_out, B.mk_pose_stamped(ts, 'map', *est))
        W.write('/fastslam/update_ms', 'std_msgs/msg/Float32', t_out, B.mk_float(dt * 1e3))
        W.write('/fastslam/neff', 'std_msgs/msg/Float32', t_out, B.mk_float(slam.neff))
        if t_out - last_map_t > 5.0:
            W.write('/fastslam/map', 'nav_msgs/msg/OccupancyGrid', t_out, B.mk_grid(t_out, 'map', slam.best_map_probability(), slam.res, slam.origin)); last_map_t = t_out
    if slam is not None:
        W.write('/fastslam/map', 'nav_msgs/msg/OccupancyGrid', t_out + 1e-3, B.mk_grid(t_out, 'map', slam.best_map_probability(), slam.res, slam.origin))
    W.close()
    print(f'{a.variant} N={a.particles}: {slam.n_updates if slam else 0} updates, {n_skip} scans skipped while busy, {slam.n_resamples if slam else 0} resamplings')

if __name__ == '__main__':
    main()
