"""Synthetic check of aruco_gt: render a ceiling-camera view of the room with reference markers
on the floor and the robot marker at height h, then compare the recovered pose with the truth."""
import sys, numpy as np, cv2
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else 'ground_truth')
import aruco_gt as G
rng = np.random.default_rng(0)
Wpx, Hpx, f = 1920, 1080, 650.0
K = np.array([[f, 0, Wpx / 2], [0, f, Hpx / 2], [0, 0, 1]]); dist = np.zeros(5)
# camera at (3.0, 2.75, 3.2) m looking down (camera z towards -world z), small tilt
R_wc = cv2.Rodrigues(np.array([np.pi + 0.03, 0.02, 0.01]))[0]        # camera axes in world
C = np.array([3.0, 2.75, 3.2]); R = R_wc.T; t = -R @ C
D = G._dict('DICT_4X4_50')
def render(img, corners_w, mid, px=200):
    P, _ = cv2.projectPoints(corners_w, cv2.Rodrigues(R)[0], t, K, dist)
    m = cv2.aruco.generateImageMarker(D, mid, px); m = cv2.copyMakeBorder(m, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    s = px + 40; b = 20 / px  # include the white border in the quad
    src = np.float32([[0, 0], [s, 0], [s, s], [0, s]])
    # expand world corners to include the quiet zone
    cw = corners_w.mean(0); ext = cw + (corners_w - cw) * (1 + 2 * b)
    Pq, _ = cv2.projectPoints(ext, cv2.Rodrigues(R)[0], t, K, dist)
    H = cv2.getPerspectiveTransform(src, np.float32(Pq.reshape(4, 2)))
    warped = cv2.warpPerspective(cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), H, (Wpx, Hpx), borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((s, s), 255, np.uint8), H, (Wpx, Hpx))
    img[mask > 0] = warped[mask > 0]
refs = dict(dictionary='DICT_4X4_50', size=0.20, markers={0: [0.6, 0.7], 1: [5.4, 0.7], 2: [5.4, 4.8], 3: [0.6, 4.8], 4: [3.0, 0.7]})
robot = dict(dictionary='DICT_4X4_50', id=10, size=0.15, height=0.32, offset=[0.0, 0.0, 0.0])
floor = np.full((Hpx, Wpx, 3), 120, np.uint8)
for i, (x, y) in refs['markers'].items(): render(floor, G.marker_corners_world(x, y, refs['size']), i)
floor_noisy = np.clip(floor + rng.normal(0, 3, floor.shape), 0, 255).astype(np.uint8)
cam = G.calibrate_extrinsics(dict(K=K.tolist(), dist=dist.tolist()), floor_noisy, refs)
print('extrinsic reprojection RMS %.3f px from %d markers' % (cam['ext_reproj_px'], cam['ext_markers']))
tr = G.PlaneTracker(cam, robot); errs = []
for k in range(40):
    x, y, yaw = rng.uniform(1.2, 4.8), rng.uniform(1.0, 4.5), rng.uniform(-np.pi, np.pi)
    img = floor.copy(); render(img, G.marker_corners_world(x, y, robot['size'], yaw, robot['height']), robot['id'], px=150)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    p = tr.pose(img)
    if p is None: print('missed', k); continue
    errs.append((np.hypot(p['x'] - x, p['y'] - y), abs(np.arctan2(np.sin(p['yaw'] - yaw), np.cos(p['yaw'] - yaw)))))
e = np.array(errs)
print('frames %d  position error mean %.1f mm max %.1f mm  yaw error mean %.2f deg max %.2f deg' %
      (len(e), 1e3 * e[:, 0].mean(), 1e3 * e[:, 0].max(), np.degrees(e[:, 1].mean()), np.degrees(e[:, 1].max())))
assert e[:, 0].max() < 0.02 and np.degrees(e[:, 1].max()) < 2.0, 'ground-truth tracker outside tolerance'
print('PASS')
