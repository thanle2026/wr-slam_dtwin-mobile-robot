"""Write SYNTHETIC ROS 2 bags in the format of recording/record_run.sh, for testing the pipeline only.
Nothing produced here is an experimental result.  Usage: python3 make_synthetic_runs.py OUTDIR [reps]"""
import sys, math, shutil
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'evaluation')); sys.path.insert(0, str(HERE))
import bagio as B
from sim_room import SEG, raycast

T = B.T
def odom_msg(t, x, y, yaw, v, w):
    V3, Tw = T['geometry_msgs/msg/Vector3'], T['geometry_msgs/msg/Twist']
    return T['nav_msgs/msg/Odometry'](header=B.mk_header(t, 'odom'), child_frame_id='base_link',
        pose=T['geometry_msgs/msg/PoseWithCovariance'](pose=B.mk_pose(x, y, yaw), covariance=np.zeros(36)),
        twist=T['geometry_msgs/msg/TwistWithCovariance'](twist=Tw(linear=V3(x=v, y=0.0, z=0.0), angular=V3(x=0.0, y=0.0, z=w)), covariance=np.zeros(36)))

def scan_msg(t, ranges, amin, inc, rmax):
    return T['sensor_msgs/msg/LaserScan'](header=B.mk_header(t, 'laser'), angle_min=amin, angle_max=amin + inc * (len(ranges) - 1),
        angle_increment=inc, time_increment=0.0, scan_time=1 / 5.5, range_min=0.15, range_max=rmax,
        ranges=ranges.astype(np.float32), intensities=np.zeros(len(ranges), np.float32))

def js_msg(t, pos, vel):
    return T['sensor_msgs/msg/JointState'](header=B.mk_header(t, ''), name=['left_wheel', 'right_wheel'],
        position=np.array(pos, float), velocity=np.array(vel, float), effort=np.zeros(2))

def profile(name):
    if name == 'straight': seg, start = [(4.5 / 0.15, 0.15, 0.0)], (0.8, 2.75, 0.0)
    elif name == 'circle': seg, start = [(2 * math.pi / 0.10, 0.05, 0.10)], (3.0, 2.0, 0.0)
    else:
        seg, start = [], (1.0, 1.1, 0.0)
        for side in (4.0, 3.2, 4.0, 3.2): seg += [(side / 0.15, 0.15, 0.0), (1.0, 0, 0), ((math.pi / 2) / 0.3, 0.0, 0.3), (1.0, 0, 0)]
    return [(3.0, 0, 0)] + seg + [(3.0, 0, 0)], start

def make_run(out, traj, rep):
    rng = np.random.default_rng(100 * rep + {'straight': 1, 'circle': 2, 'loop': 3}[traj])
    prof, start = profile(traj); dt = 0.01; t0 = 1.7e9 + 1000 * rep
    # room frame (ground truth) is rotated/shifted relative to the odometry frame at start
    true = np.array(start, float); odom = np.zeros(3); r, b = 0.075, 0.5
    k_v = 1 + rng.normal(0, 0.02); k_w = 1 + rng.normal(0.25, 0.08); bias = rng.normal(0, 0.003)
    angles_n = 360; amin, inc, rmax = -math.pi, 2 * math.pi / angles_n, 12.0
    raw = out / f'{traj}_r{rep}'; raw.mkdir(parents=True, exist_ok=True)
    W = B.BagWriter(raw / 'raw'); t = 0.0; next_scan = 0.0; next_odom = 0.0; next_gt = 0.0; next_ping = 0.0
    wheel = np.zeros(2); pending = []; seq = 0
    total = sum(p[0] for p in prof)
    while t < total:
        acc = 0.0; v = w = 0.0
        for d, vv, ww in prof:
            if t < acc + d: v, w = vv, ww; break
            acc += d
        vt = v * (1 + rng.normal(0, 0.03)) if v else 0.0; wt = w + (rng.normal(0, 0.01) if (v or w) else 0.0)
        true += [vt * math.cos(true[2]) * dt, vt * math.sin(true[2]) * dt, wt * dt]
        vo = k_v * vt; wo = k_w * wt + (bias if (v or w) else 0.0)
        odom += [vo * math.cos(odom[2]) * dt, vo * math.sin(odom[2]) * dt, wo * dt]
        wl, wr = (vo - wo * b / 2) / r, (vo + wo * b / 2) / r; wheel += np.array([wl, wr]) * dt
        T_ = t0 + t
        if t >= next_odom:
            W.write('/odom', 'nav_msgs/msg/Odometry', T_, odom_msg(T_, *odom, vo, wo))
            W.write('/tf', 'tf2_msgs/msg/TFMessage', T_, B.mk_tf(T_, 'odom', 'base_link', *odom))
            W.write('/joint_states', 'sensor_msgs/msg/JointState', T_, js_msg(T_, wheel, [wl, wr]))
            W.write('/cmd_vel', 'geometry_msgs/msg/Twist', T_, T['geometry_msgs/msg/Twist'](
                linear=T['geometry_msgs/msg/Vector3'](x=float(v), y=0.0, z=0.0), angular=T['geometry_msgs/msg/Vector3'](x=0.0, y=0.0, z=float(w))))
            # virtual twin follows the commanded wheel speeds with a 40 ms lag and 5 % noise
            W.write('/twin/virtual_joint_states', 'sensor_msgs/msg/JointState', T_ + 0.04,
                    js_msg(T_, wheel, [wl * (1 + rng.normal(0, 0.05)), wr * (1 + rng.normal(0, 0.05))]))
            next_odom += 0.05
        if t >= next_gt:
            g = true + rng.normal(0, [0.004, 0.004, 0.005])
            W.write('/ground_truth/pose', 'geometry_msgs/msg/PoseStamped', T_ + 0.03, B.mk_pose_stamped(T_, 'room', *g))
            next_gt += 1 / 30
        if t >= next_scan:
            a = amin + inc * np.arange(angles_n)
            z = raycast(true, a, rmax); z = np.where(z < rmax, z * (1 + rng.normal(0, 0.008, z.shape)), np.inf)
            z[rng.random(angles_n) < 0.05] = np.inf
            W.write('/scan', 'sensor_msgs/msg/LaserScan', T_, scan_msg(T_, z, amin, inc, rmax)); next_scan += 1 / 5.5
        if t >= next_ping:
            h = B.mk_header(T_, f'{seq}|'); seq += 1
            W.write('/twin/ping', 'std_msgs/msg/Header', T_, h)
            rtt = 0.012 + rng.gamma(2.0, 0.008) + (0.08 * rng.random() if rng.random() < 0.03 else 0.0)
            W.write('/twin/pong', 'std_msgs/msg/Header', T_ + rtt, h); next_ping += 1 / 30
        t += dt
    W.close()
    # a fake 'external baseline' replay bag: map->odom tf so that map->base_link equals truth (in a
    # map frame = start pose) plus small noise.  Stands in for slam_toolbox in the pipeline test only.
    gt = B.read_pose_topic(raw / 'raw', '/ground_truth/pose'); od = B.read_odom(raw / 'raw')
    W2 = B.BagWriter(raw / 'replay_baseline-synthetic'); s0 = np.array(start)
    c0, s0_ = math.cos(-s0[2]), math.sin(-s0[2])
    for k in range(0, len(od), 4):
        t_, ox, oy, oyaw = od[k]; j = np.searchsorted(gt[:, 0], t_); j = min(j, len(gt) - 1)
        gx, gy, gyaw = gt[j, 1:] + rng.normal(0, [0.02, 0.02, 0.01])
        mx, my = c0 * (gx - s0[0]) - s0_ * (gy - s0[1]), s0_ * (gx - s0[0]) + c0 * (gy - s0[1]); myaw = gyaw - s0[2]
        d = myaw - oyaw; c, s = math.cos(d), math.sin(d)
        W2.write('/tf', 'tf2_msgs/msg/TFMessage', t_, B.mk_tf(t_, 'map', 'odom', mx - (c * ox - s * oy), my - (s * ox + c * oy), d))
    W2.close()
    return raw

if __name__ == '__main__':
    out = Path(sys.argv[1]); reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    if out.exists(): shutil.rmtree(out)
    for traj in ('straight', 'circle', 'loop'):
        for rep in range(1, reps + 1):
            print('wrote', make_run(out, traj, rep))
