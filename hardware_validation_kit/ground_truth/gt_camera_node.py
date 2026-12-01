#!/usr/bin/env python3
"""ROS 2 node: publish the overhead-camera ground truth live as geometry_msgs/PoseStamped on
/ground_truth/pose (frame 'room'). Run it on the PC the camera is plugged into; that PC must be
clock-synchronised with the robot (chrony, see PROTOCOL). Not tested on hardware by the authors
of this script: check the published poses against tape-measured positions before the first run.

  ros2 run --prefix 'python3' ... or simply:
  python3 gt_camera_node.py --ros-args -p cam:=cam.yaml -p robot:=robot.yaml -p device:=0 -p width:=1920 -p height:=1080
"""
import math, rclpy, cv2
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float32
import aruco_gt as G

class GtNode(Node):
    def __init__(self):
        super().__init__('ground_truth_camera')
        for k, v in (('cam', 'cam.yaml'), ('robot', 'robot.yaml'), ('device', 0), ('width', 1920), ('height', 1080), ('fps', 30)):
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value
        self.tr = G.PlaneTracker(G.load(g('cam')), G.load(g('robot')))
        self.cap = cv2.VideoCapture(int(g('device')))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, g('width')); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, g('height'))
        self.cap.set(cv2.CAP_PROP_FPS, g('fps')); self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.pub = self.create_publisher(PoseStamped, '/ground_truth/pose', 10)
        self.qpub = self.create_publisher(Float32, '/ground_truth/size_err', 10)
        self.timer = self.create_timer(1.0 / g('fps') / 2, self.step)
        self.n = self.miss = 0

    def step(self):
        ok, fr = self.cap.read()
        stamp = self.get_clock().now().to_msg()          # host time at frame grab
        if not ok: return
        p = self.tr.pose(fr); self.n += 1
        if p is None:
            self.miss += 1
            if self.n % 300 == 0: self.get_logger().warn(f'robot marker missing in {self.miss}/{self.n} frames')
            return
        m = PoseStamped(); m.header.stamp = stamp; m.header.frame_id = 'room'
        m.pose.position.x, m.pose.position.y = float(p['x']), float(p['y'])
        m.pose.orientation.z, m.pose.orientation.w = math.sin(p['yaw'] / 2), math.cos(p['yaw'] / 2)
        self.pub.publish(m); self.qpub.publish(Float32(data=float(p['size_err'])))

def main():
    rclpy.init(); n = GtNode()
    try: rclpy.spin(n)
    finally: n.destroy_node(); rclpy.shutdown()

if __name__ == '__main__':
    main()
