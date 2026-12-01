#!/usr/bin/env python3
"""ROS 2 node on the robot: measure the round-trip time through the Unity twin without relying on
synchronised clocks. Publishes std_msgs/Header on /twin/ping at 30 Hz (stamp = send time,
frame_id = sequence number). The Unity script TwinPingEcho.cs republishes every ping unchanged on
/twin/pong. RTT = receive time - stamp, both read from this node's clock. Logged to CSV and
published on /twin/rtt_ms. Payload size can be raised with -p pad:=N to mimic the state message.
"""
import rclpy, time
from rclpy.node import Node
from std_msgs.msg import Header, Float32

class Probe(Node):
    def __init__(self):
        super().__init__('twin_rtt_probe')
        self.declare_parameter('rate', 30.0); self.declare_parameter('pad', 0); self.declare_parameter('csv', 'rtt.csv')
        self.pub = self.create_publisher(Header, '/twin/ping', 10)
        self.rtt = self.create_publisher(Float32, '/twin/rtt_ms', 10)
        self.create_subscription(Header, '/twin/pong', self.on_pong, 10)
        self.seq = 0; self.pad = 'x' * int(self.get_parameter('pad').value)
        self.f = open(self.get_parameter('csv').value, 'w'); self.f.write('seq,t_send,t_recv,rtt_ms\n')
        self.create_timer(1.0 / self.get_parameter('rate').value, self.ping)

    def ping(self):
        h = Header(); h.stamp = self.get_clock().now().to_msg(); h.frame_id = f'{self.seq}|{self.pad}'
        self.pub.publish(h); self.seq += 1

    def on_pong(self, h):
        now = self.get_clock().now().nanoseconds * 1e-9
        sent = h.stamp.sec + h.stamp.nanosec * 1e-9; r = (now - sent) * 1e3
        self.f.write(f'{h.frame_id.split("|")[0]},{sent:.6f},{now:.6f},{r:.3f}\n')
        self.rtt.publish(Float32(data=float(r)))

def main():
    rclpy.init(); n = Probe()
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass
    finally: n.f.close(); n.destroy_node(); rclpy.shutdown()

if __name__ == '__main__':
    main()
