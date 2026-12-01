"""Minimal ROS 2 bag I/O without a ROS installation (uses the pure-Python 'rosbags' package:
pip install rosbags). Works on any PC, including the evaluation workstation."""
import math
from pathlib import Path
import numpy as np
from rosbags.rosbag2 import Reader, Writer
from rosbags.typesys import Stores, get_typestore

TS = get_typestore(Stores.ROS2_HUMBLE)
T = TS.types

def stamp_to_s(st):
    return st.sec + st.nanosec * 1e-9

def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

def iter_bag(path, topics=None):
    """Yield (topic, log_time_s, msg) in log-time order."""
    with Reader(path) as r:
        conns = [c for c in r.connections if topics is None or c.topic in topics]
        for c, t, raw in r.messages(connections=conns):
            yield c.topic, t * 1e-9, TS.deserialize_cdr(raw, c.msgtype)

def topics_of(path):
    with Reader(path) as r:
        return {c.topic: c.msgtype for c in r.connections}

# ------------------------------------------------------------------ message builders
def mk_time(t):
    s = int(math.floor(t)); return T['builtin_interfaces/msg/Time'](sec=s, nanosec=int(round((t - s) * 1e9)) % 1000000000)

def mk_header(t, frame):
    return T['std_msgs/msg/Header'](stamp=mk_time(t), frame_id=frame)

def mk_pose(x, y, yaw):
    P, Q, Pose = T['geometry_msgs/msg/Point'], T['geometry_msgs/msg/Quaternion'], T['geometry_msgs/msg/Pose']
    return Pose(position=P(x=float(x), y=float(y), z=0.0), orientation=Q(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2)))

def mk_pose_stamped(t, frame, x, y, yaw):
    return T['geometry_msgs/msg/PoseStamped'](header=mk_header(t, frame), pose=mk_pose(x, y, yaw))

def mk_float(v):
    return T['std_msgs/msg/Float32'](data=float(v))

def mk_tf(t, parent, child, x, y, yaw):
    V, Q, Tr, TSd = T['geometry_msgs/msg/Vector3'], T['geometry_msgs/msg/Quaternion'], T['geometry_msgs/msg/Transform'], T['geometry_msgs/msg/TransformStamped']
    ts = TSd(header=mk_header(t, parent), child_frame_id=child,
             transform=Tr(translation=V(x=float(x), y=float(y), z=0.0), rotation=Q(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))))
    return T['tf2_msgs/msg/TFMessage'](transforms=[ts])

def mk_grid(t, frame, prob, res, origin):
    MI, G = T['nav_msgs/msg/MapMetaData'], T['nav_msgs/msg/OccupancyGrid']
    h, w = prob.shape
    d = np.full(prob.shape, -1, np.int8); known = np.abs(prob - 0.5) > 1e-3; d[known] = (prob[known] * 100).astype(np.int8)
    info = MI(map_load_time=mk_time(t), resolution=float(res), width=w, height=h, origin=mk_pose(origin[0], origin[1], 0.0))
    return G(header=mk_header(t, frame), info=info, data=d.ravel())

class BagWriter:
    def __init__(self, path):
        self.w = Writer(Path(path), version=8); self.w.open(); self.conns = {}
    def write(self, topic, msgtype, t, msg):
        if topic not in self.conns:
            self.conns[topic] = self.w.add_connection(topic, msgtype, typestore=TS)
        self.w.write(self.conns[topic], int(round(t * 1e9)), TS.serialize_cdr(msg, msgtype))
    def close(self):
        self.w.close()

# ------------------------------------------------------------------ readers used by the evaluation
def read_pose_topic(path, topic):
    out = [(stamp_to_s(m.header.stamp), m.pose.position.x, m.pose.position.y, yaw_of(m.pose.orientation))
           for _, _, m in iter_bag(path, {topic})]
    return np.array(out).reshape(-1, 4)

def read_odom(path, topic='/odom'):
    out = [(stamp_to_s(m.header.stamp), m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation))
           for _, _, m in iter_bag(path, {topic})]
    return np.array(out).reshape(-1, 4)

def read_float(path, topic):
    return np.array([(lt, m.data) for _, lt, m in iter_bag(path, {topic})]).reshape(-1, 2)

def read_tf_chain(path, parent='map', mid='odom', child='base_link', odom_fallback=None):
    """Pose of `child` in `parent` from a bag with dynamic tf parent->mid (e.g. map->odom from a SLAM
    package) and mid->child (odom->base_link from the base controller, in /tf or from /odom).
    Each mid->child sample is composed with the latest parent->mid sample not newer than it."""
    pm, mc = [], []
    for _, _, m in iter_bag(path, {'/tf'}):
        for tr in m.transforms:
            t = stamp_to_s(tr.header.stamp); q = tr.transform.rotation; v = tr.transform.translation
            row = (t, v.x, v.y, yaw_of(q))
            if tr.header.frame_id.lstrip('/') == parent and tr.child_frame_id.lstrip('/') == mid: pm.append(row)
            elif tr.header.frame_id.lstrip('/') == mid and tr.child_frame_id.lstrip('/') == child: mc.append(row)
    mc = np.array(mc).reshape(-1, 4)
    if len(mc) == 0 and odom_fallback is not None: mc = odom_fallback
    pm = np.array(sorted(pm)).reshape(-1, 4)
    if len(pm) == 0 or len(mc) == 0: return np.zeros((0, 4))
    k = np.searchsorted(pm[:, 0], mc[:, 0], side='right') - 1
    ok = k >= 0; mc, A = mc[ok], pm[k[ok]]
    c, s = np.cos(A[:, 3]), np.sin(A[:, 3])
    x = A[:, 1] + c * mc[:, 1] - s * mc[:, 2]; y = A[:, 2] + s * mc[:, 1] + c * mc[:, 2]
    return np.c_[mc[:, 0], x, y, np.arctan2(np.sin(A[:, 3] + mc[:, 3]), np.cos(A[:, 3] + mc[:, 3]))]

def read_last_grid(path, topic):
    last = None
    for _, _, m in iter_bag(path, {topic}): last = m
    if last is None: return None
    d = np.asarray(last.data, np.int16).reshape(last.info.height, last.info.width)
    p = np.where(d < 0, 0.5, d / 100.0)
    return dict(prob=p, res=last.info.resolution, origin=(last.info.origin.position.x, last.info.origin.position.y,
                yaw_of(last.info.origin.orientation)))
