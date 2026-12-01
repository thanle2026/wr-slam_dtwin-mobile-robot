"""Ground-truth planar pose of the robot from a fixed overhead camera and ArUco markers.

Principle
---------
* The camera intrinsics K, dist are calibrated once with a checkerboard (calibrate_camera()).
* Four or more *reference* markers lie flat on the floor at surveyed positions in the room
  frame (z = 0). solvePnP on all their corners gives the camera pose in the room frame.
  The camera must not move afterwards; re-run the extrinsic step if it does.
* One *robot* marker of known size lies flat on top of the robot at known height h.
  Its corners are back-projected onto the plane z = h, which gives (x, y) of the marker
  centre and its yaw. A fixed offset (marker -> base_link) converts this to the robot pose.

Back-projection onto a known plane is used instead of a per-frame solvePnP of the small
robot marker because it is far less sensitive to corner noise when the marker is seen
almost head-on from a ceiling camera.

Command line
------------
  python3 aruco_gt.py calib-intrinsics  --images 'calib/*.jpg' --board 9x6 --square 0.025 --out cam.yaml
  python3 aruco_gt.py calib-extrinsics  --cam cam.yaml --image floor.jpg --refs refs.yaml --out cam.yaml
  python3 aruco_gt.py track --cam cam.yaml --video run.mp4 --stamps run_stamps.csv --robot robot.yaml --out gt.csv

refs.yaml : dictionary: DICT_4X4_50
            size: 0.20                      # marker side length, m
            markers: {0: [0.50, 0.50], 1: [5.50, 0.50], 2: [5.50, 5.00], 3: [0.50, 5.00]}   # centres, room frame
            yaw: {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}  # rotation of each reference marker about z, rad
robot.yaml: dictionary: DICT_4X4_50
            id: 10
            size: 0.15
            height: 0.32                    # marker plane above floor, m
            offset: [0.0, 0.0, 0.0]          # base_link pose in the marker frame: dx, dy, dyaw
run_stamps.csv: one line per video frame, host time in seconds (clock-synchronised with the robot)
"""
import argparse, glob, sys
import numpy as np, cv2, yaml

def _dict(name):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))

def _detector(name):
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(_dict(name), p)

def marker_corners_world(cx, cy, size, yaw=0.0, z=0.0):
    """Corner order used by OpenCV ArUco: top-left, top-right, bottom-right, bottom-left,
    with the marker's x axis to the right and y axis up in the marker image."""
    h = size / 2.0
    local = np.array([[-h, h], [h, h], [h, -h], [-h, -h]])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    xy = local @ R.T + [cx, cy]
    return np.c_[xy, np.full(4, z)]

def load(path):
    with open(path) as f: return yaml.safe_load(f)

def save(path, d):
    with open(path, 'w') as f: yaml.safe_dump(d, f, sort_keys=False)

# ------------------------------------------------------------------ calibration
def calibrate_camera(images, board=(9, 6), square=0.025):
    objp = np.zeros((board[0] * board[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * square
    O, I, shape = [], [], None
    for f in images:
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE); shape = g.shape[::-1]
        ok, c = cv2.findChessboardCorners(g, board)
        if not ok: continue
        c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        O.append(objp); I.append(c)
    if len(O) < 8: raise SystemExit(f'only {len(O)} usable checkerboard images; need at least 8')
    rms, K, dist, _, _ = cv2.calibrateCamera(O, I, shape, None, None)
    return dict(K=K.tolist(), dist=dist.ravel().tolist(), size=list(shape), rms_px=float(rms), n_images=len(O))

def calibrate_extrinsics(cam, image, refs):
    K, dist = np.array(cam['K']), np.array(cam['dist'])
    corners, ids, _ = _detector(refs['dictionary']).detectMarkers(image)
    if ids is None: raise SystemExit('no reference markers detected')
    W, P = [], []
    for c, i in zip(corners, ids.ravel()):
        if int(i) in refs['markers']:
            cx, cy = refs['markers'][int(i)]
            W.append(marker_corners_world(cx, cy, refs['size'], refs.get('yaw', {}).get(int(i), 0.0)))
            P.append(c.reshape(4, 2))
    if len(W) < 4: raise SystemExit(f'only {len(W)} reference markers seen; need at least 4')
    W, P = np.vstack(W).astype(np.float64), np.vstack(P).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(W, P, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    rvec, tvec = cv2.solvePnPRefineLM(W, P, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(W, rvec, tvec, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - P, axis=1)
    cam = dict(cam); cam.update(rvec=rvec.ravel().tolist(), tvec=tvec.ravel().tolist(),
                                ext_reproj_px=float(np.sqrt((err ** 2).mean())), ext_markers=len(W) // 4)
    return cam

# ------------------------------------------------------------------ tracking
class PlaneTracker:
    def __init__(self, cam, robot):
        self.K, self.dist = np.array(cam['K']), np.array(cam['dist'])
        R, _ = cv2.Rodrigues(np.array(cam['rvec']))
        t = np.array(cam['tvec']).reshape(3)
        self.Rwc, self.Cw = R.T, -R.T @ t                 # camera-to-world rotation, camera centre in world
        self.robot = robot; self.det = _detector(robot['dictionary'])

    def _ray_plane(self, px, z):
        uv = cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), self.K, self.dist).reshape(-1, 2)
        d = (self.Rwc @ np.c_[uv, np.ones(len(uv))].T).T     # ray directions in world
        s = (z - self.Cw[2]) / d[:, 2]
        return self.Cw + s[:, None] * d

    def pose(self, image):
        corners, ids, _ = self.det.detectMarkers(image)
        if ids is None: return None
        sel = [c for c, i in zip(corners, ids.ravel()) if int(i) == self.robot['id']]
        if not sel: return None
        P = self._ray_plane(sel[0].reshape(4, 2), self.robot['height'])[:, :2]
        centre = P.mean(0)
        xdir = (P[1] - P[0]) + (P[2] - P[3])               # marker x axis: left -> right edges
        yaw = np.arctan2(xdir[1], xdir[0])
        side = np.mean([np.linalg.norm(P[(k + 1) % 4] - P[k]) for k in range(4)])
        dx, dy, dyaw = self.robot.get('offset', [0, 0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        return dict(x=centre[0] + c * dx - s * dy, y=centre[1] + s * dx + c * dy,
                    yaw=float(np.arctan2(np.sin(yaw + dyaw), np.cos(yaw + dyaw))),
                    size_err=float(side - self.robot['size']))

def track_video(cam, robot, video, stamps, out):
    tr = PlaneTracker(cam, robot); cap = cv2.VideoCapture(video)
    T = np.loadtxt(stamps, delimiter=',', ndmin=1)
    rows, k, miss = [], 0, 0
    while True:
        ok, fr = cap.read()
        if not ok or k >= len(T): break
        p = tr.pose(fr)
        if p is None: miss += 1
        else: rows.append((T[k], p['x'], p['y'], p['yaw'], p['size_err']))
        k += 1
    np.savetxt(out, np.array(rows), delimiter=',', header='t,x,y,yaw,size_err', comments='', fmt='%.6f')
    print(f'{len(rows)} poses, {miss} frames without the robot marker')

def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    a = sp.add_parser('calib-intrinsics'); a.add_argument('--images'); a.add_argument('--board', default='9x6'); a.add_argument('--square', type=float, default=0.025); a.add_argument('--out')
    b = sp.add_parser('calib-extrinsics'); b.add_argument('--cam'); b.add_argument('--image'); b.add_argument('--refs'); b.add_argument('--out')
    c = sp.add_parser('track'); [c.add_argument(k) for k in ('--cam', '--video', '--stamps', '--robot', '--out')]
    a_ = ap.parse_args()
    if a_.cmd == 'calib-intrinsics':
        bw, bh = map(int, a_.board.split('x'))
        r = calibrate_camera(sorted(glob.glob(a_.images)), (bw, bh), a_.square); save(a_.out, r); print('RMS reprojection', r['rms_px'], 'px')
    elif a_.cmd == 'calib-extrinsics':
        r = calibrate_extrinsics(load(a_.cam), cv2.imread(a_.image), load(a_.refs)); save(a_.out, r); print('extrinsic RMS', r['ext_reproj_px'], 'px from', r['ext_markers'], 'markers')
    else:
        track_video(load(a_.cam), load(a_.robot), a_.video, a_.stamps, a_.out)

if __name__ == '__main__':
    main()
