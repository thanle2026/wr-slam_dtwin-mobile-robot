"""Reader for CARMEN laser logs (FLASER records) and SLAM-benchmark relation files
(Kuemmerle et al., 2009). Only what the benchmark needs."""
import numpy as np

def read_flaser(path):
    """Returns t (ipc timestamp), ranges (n x beams), laser odometry pose (n x 3), beam angles."""
    T, R, P = [], [], []
    with open(path) as f:
        for line in f:
            if not line.startswith('FLASER'): continue
            a = line.split(); n = int(a[1])
            R.append(np.array(a[2:2 + n], float))
            P.append(np.array(a[2 + n:5 + n], float))          # laser pose x y theta (odometry frame)
            T.append(float(a[8 + n]))                         # ipc_timestamp
    R = np.array(R); n = R.shape[1]
    step = np.pi / (n - 1) if n % 2 else np.pi / n             # 361 beams: -90..+90 deg; 180/360: -90..+89(.5) deg
    ang = -np.pi / 2 + np.arange(n) * step
    return np.array(T), R, np.array(P), ang

def read_relations(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith('#')]
    a = np.array(rows, float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 7]       # t1, t2, dx, dy, dyaw

def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))

def relation_errors(t, pose, rel):
    """Kuemmerle et al. metric. pose: n x 3 estimated poses at laser timestamps t.
    Returns per-relation translational error (m) and absolute rotational error (rad),
    and the number of relations whose timestamps were found."""
    t1, t2, dx, dy, dyaw = rel
    order = np.argsort(t); ts = t[order]
    def find(x):                                               # timestamps match to 1e-4 s (some files keep 5 decimals)
        k = np.searchsorted(ts, x); best = None
        for kk in (k - 1, k):
            if 0 <= kk < len(ts) and abs(ts[kk] - x) < 1e-4: best = order[kk]
        return best
    et, er, miss = [], [], 0
    for a, b, rx, ry, ryaw in zip(t1, t2, dx, dy, dyaw):
        i, j = find(a), find(b)
        if i is None or j is None: miss += 1; continue
        c, s = np.cos(pose[i, 2]), np.sin(pose[i, 2])
        ddx, ddy = pose[j, 0] - pose[i, 0], pose[j, 1] - pose[i, 1]
        ex, ey = c * ddx + s * ddy, -s * ddx + c * ddy             # estimated relation in frame i
        eth = wrap(pose[j, 2] - pose[i, 2])
        # error = estimated relation (-) reference relation, expressed in the reference relation's frame
        cr, sr = np.cos(ryaw), np.sin(ryaw)
        qx, qy = ex - rx, ey - ry
        et.append(np.hypot(cr * qx + sr * qy, -sr * qx + cr * qy)); er.append(abs(wrap(eth - ryaw)))
    return np.array(et), np.array(er), miss

def summary(et, er):
    return dict(trans_mean=float(et.mean()), trans_sd=float(et.std()), trans_sq=float((et ** 2).mean()),
                trans_median=float(np.median(et)), frac_gt1=float((et > 1.0).mean()),
                rot_mean_deg=float(np.degrees(er).mean()), rot_sd_deg=float(np.degrees(er).std()),
                rot_sq_deg2=float((np.degrees(er) ** 2).mean()), n=int(len(et)))
