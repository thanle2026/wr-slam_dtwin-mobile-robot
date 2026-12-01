#!/usr/bin/env python3
"""ROS 2 node: drive one of the three test trajectories with a fixed velocity profile so that
repetitions are comparable. Publishes geometry_msgs/Twist on /cmd_vel (remap if your controller
listens elsewhere, e.g. /diff_drive_controller/cmd_vel_unstamped).

  python3 scripted_motion.py --ros-args -p trajectory:=straight     # T1: 4.5 m at 0.15 m/s
  python3 scripted_motion.py --ros-args -p trajectory:=circle       # T2: one revolution, v=0.05 m/s, w=0.10 rad/s
  python3 scripted_motion.py --ros-args -p trajectory:=loop         # T3: rectangle 4.0 m x 3.2 m, 0.15 m/s, 0.3 rad/s turns

The profile starts after a 5 s still period (filter initialisation, bag start) and ends with 5 s still.
The robot stops immediately if the node is interrupted (Ctrl-C). Keep the emergency stop within reach.
For 'loop' the turns are open-loop timed, so the robot will not close the rectangle exactly; that is
intended (it is the drift the estimators must correct) but check the room has a clear margin of 0.5 m.
"""
import math, rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

def profile(name):
    seg = []                                            # (duration_s, v, w)
    if name == 'straight':
        seg = [(4.5 / 0.15, 0.15, 0.0)]
    elif name == 'circle':
        seg = [(2 * math.pi / 0.10, 0.05, 0.10)]
    elif name == 'loop':
        for side in (4.0, 3.2, 4.0, 3.2):
            seg += [(side / 0.15, 0.15, 0.0), (1.0, 0.0, 0.0), ((math.pi / 2) / 0.3, 0.0, 0.3), (1.0, 0.0, 0.0)]
    else:
        raise ValueError(name)
    return [(5.0, 0.0, 0.0)] + seg + [(5.0, 0.0, 0.0)]

class Driver(Node):
    def __init__(self):
        super().__init__('scripted_motion')
        self.declare_parameter('trajectory', 'straight'); self.declare_parameter('rate', 20.0)
        self.prof = profile(self.get_parameter('trajectory').value)
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.t0 = self.get_clock().now(); self.timer = self.create_timer(1.0 / self.get_parameter('rate').value, self.tick)
        self.get_logger().info(f'profile {self.get_parameter("trajectory").value}: {sum(p[0] for p in self.prof):.1f} s')

    def tick(self):
        t = (self.get_clock().now() - self.t0).nanoseconds * 1e-9; acc = 0.0
        for d, v, w in self.prof:
            if t < acc + d:
                m = Twist(); m.linear.x, m.angular.z = v, w; self.pub.publish(m); return
            acc += d
        self.pub.publish(Twist()); self.get_logger().info('profile finished'); raise SystemExit

def main():
    rclpy.init(); n = Driver()
    try: rclpy.spin(n)
    except (KeyboardInterrupt, SystemExit): pass
    finally:
        n.pub.publish(Twist()); n.destroy_node(); rclpy.shutdown()

if __name__ == '__main__':
    main()
