#!/usr/bin/env python3
"""ROS 2 wrapper of fastslam_core.GridFastSLAM.

Subscribes : /scan (sensor_msgs/LaserScan), /odom (nav_msgs/Odometry)
Publishes  : /fastslam/pose (geometry_msgs/PoseStamped, frame 'map'), /fastslam/update_ms (std_msgs/Float32),
             /fastslam/neff (std_msgs/Float32), /fastslam/map (nav_msgs/OccupancyGrid, 1 Hz),
             tf map->odom if publish_tf is true.
Parameters : particles (10), variant ('original'|'modified'), beam_step (1), min_dist (0.05 m),
             min_turn (0.05 rad), publish_tf (false), noise_srr/srt/str/stt, beta (20), neff_ratio (0.5),
             laser_x/laser_y/laser_yaw (laser pose in base_link; default 0).
The filter is updated when the odometry has moved more than min_dist or min_turn since the last
update and a scan newer than that odometry is available. Scans that arrive while an update is
running are dropped, which is the realistic behaviour on the embedded computer.
Written against ROS 2 Humble message definitions; not run on the robot by the script's author.
"""
import math, time, numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry, OccupancyGrid
from geometry_msgs.msg import PoseStamped, TransformStamped
from std_msgs.msg import Float32
from tf2_ros import TransformBroadcaster
from fastslam_core import GridFastSLAM, wrap

def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

class FastSlamNode(Node):
    def __init__(self):
        super().__init__('fastslam')
        P = dict(particles=10, variant='original', beam_step=1, min_dist=0.05, min_turn=0.05, publish_tf=False,
                 noise_srr=0.2, noise_srt=0.2, noise_str=0.2, noise_stt=0.2, beta=20.0, neff_ratio=0.5,
                 laser_x=0.0, laser_y=0.0, laser_yaw=0.0, seed=0)
        for k, v in P.items(): self.declare_parameter(k, v)
        self.p = {k: self.get_parameter(k).value for k in P}
        self.slam = None; self.odom = None; self.odom_last = None; self.busy = False
        self.create_subscription(Odometry, '/odom', self.on_odom, 50)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.pub_pose = self.create_publisher(PoseStamped, '/fastslam/pose', 10)
        self.pub_ms = self.create_publisher(Float32, '/fastslam/update_ms', 10)
        self.pub_neff = self.create_publisher(Float32, '/fastslam/neff', 10)
        self.pub_map = self.create_publisher(OccupancyGrid, '/fastslam/map', 1)
        self.tfb = TransformBroadcaster(self) if self.p['publish_tf'] else None
        self.create_timer(1.0, self.publish_map)
        self.get_logger().info(f"FastSLAM {self.p['variant']} with {self.p['particles']} particles")

    def on_odom(self, m):
        self.odom = np.array([m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation)])
        self.odom_stamp = m.header.stamp

    def laser_odom(self, o):
        """Odometry pose of the laser (base_link pose composed with the laser mount)."""
        c, s = math.cos(o[2]), math.sin(o[2])
        return np.array([o[0] + c * self.p['laser_x'] - s * self.p['laser_y'],
                         o[1] + s * self.p['laser_x'] + c * self.p['laser_y'], o[2] + self.p['laser_yaw']])

    def on_scan(self, m):
        if self.odom is None or self.busy: return
        ang = (m.angle_min + np.arange(len(m.ranges)) * m.angle_increment)[::self.p['beam_step']]
        rng = np.asarray(m.ranges, float)[::self.p['beam_step']]
        o = self.laser_odom(self.odom)
        if self.slam is None:
            self.slam = GridFastSLAM(self.p['particles'], self.p['variant'], pose0=o, beta=self.p['beta'],
                                     neff_ratio=self.p['neff_ratio'], seed=self.p['seed'],
                                     noise=(self.p['noise_srr'], self.p['noise_srt'], self.p['noise_str'], self.p['noise_stt'], 0.0))
            self.slam.initialise(rng, ang, m.range_max); self.odom_last = o; self.est = o.copy(); return
        if np.hypot(*(o[:2] - self.odom_last[:2])) < self.p['min_dist'] and abs(wrap(o[2] - self.odom_last[2])) < self.p['min_turn']:
            return
        self.busy = True
        try:
            self.est = self.slam.update(self.odom_last, o, rng, ang, m.range_max); self.odom_last = o
            self.publish_pose(m.header.stamp, o)
            self.pub_ms.publish(Float32(data=float(self.slam.last_timing['total'] * 1e3)))
            self.pub_neff.publish(Float32(data=float(self.slam.neff)))
        finally:
            self.busy = False

    def publish_pose(self, stamp, o):
        e = self.est; ps = PoseStamped(); ps.header.stamp = stamp; ps.header.frame_id = 'map'
        # report base_link (not laser) pose
        c, s = math.cos(e[2] - self.p['laser_yaw']), math.sin(e[2] - self.p['laser_yaw'])
        bx = e[0] - (c * self.p['laser_x'] - s * self.p['laser_y']); by = e[1] - (s * self.p['laser_x'] + c * self.p['laser_y'])
        byaw = e[2] - self.p['laser_yaw']
        ps.pose.position.x, ps.pose.position.y = float(bx), float(by)
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(byaw / 2), math.cos(byaw / 2)
        self.pub_pose.publish(ps)
        if self.tfb:   # map->odom = map->base * (odom->base)^-1
            ob = self.odom; d = wrap(byaw - ob[2]); c, s = math.cos(d), math.sin(d)
            t = TransformStamped(); t.header.stamp = stamp; t.header.frame_id = 'map'; t.child_frame_id = 'odom'
            t.transform.translation.x = float(bx - (c * ob[0] - s * ob[1])); t.transform.translation.y = float(by - (s * ob[0] + c * ob[1]))
            t.transform.rotation.z, t.transform.rotation.w = math.sin(d / 2), math.cos(d / 2)
            self.tfb.sendTransform(t)

    def publish_map(self):
        if self.slam is None: return
        p = self.slam.best_map_probability(); g = OccupancyGrid()
        g.header.stamp = self.get_clock().now().to_msg(); g.header.frame_id = 'map'
        g.info.resolution = self.slam.res; g.info.width, g.info.height = self.slam.W, self.slam.H
        g.info.origin.position.x, g.info.origin.position.y = float(self.slam.origin[0]), float(self.slam.origin[1])
        g.info.origin.orientation.w = 1.0
        d = np.full(p.shape, -1, np.int8); known = np.abs(p - 0.5) > 1e-3; d[known] = (p[known] * 100).astype(np.int8)
        g.data = d.ravel().tolist(); self.pub_map.publish(g)

def main():
    rclpy.init(); n = FastSlamNode()
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass
    finally: n.destroy_node(); rclpy.shutdown()

if __name__ == '__main__':
    main()
