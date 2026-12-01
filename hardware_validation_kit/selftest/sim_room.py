"""Room outline and exact ray casting used by the synthetic self-test."""
import numpy as np

def room_segments():
    """Rectangular room of about 6.05 m x 5.50 m with door recesses and two chamfered corners,
    representative of the classroom used in the hardware tests (dimensions simplified)."""
    P = [(0, 0), (6.05, 0), (6.05, 3.90), (5.72, 3.90), (5.72, 4.20), (6.05, 4.20), (6.05, 4.95),
         (5.50, 5.50), (1.00, 5.50), (1.00, 5.60), (0.30, 5.60), (0.30, 5.50), (0, 5.50),
         (0, 4.25), (0.20, 4.25), (0.20, 3.95), (0, 3.95)]
    P = np.array(P, float)
    return np.c_[P, np.roll(P, -1, axis=0)]            # (S,4): x1,y1,x2,y2

SEG = room_segments()

def raycast(pose, angles, zmax):
    """Exact ranges from pose along angles (robot frame) to the wall segments."""
    x, y, th = pose
    d = np.c_[np.cos(th + angles), np.sin(th + angles)]              # (B,2)
    p1 = SEG[:, :2]; e = SEG[:, 2:] - p1                                # (S,2)
    den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]  # (B,S)
    w = p1[None] - np.array([x, y])                                     # (1,S,2)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / den
        u = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / den
    t[(den == 0) | (t < 0) | (u < 0) | (u > 1)] = np.inf
    return np.minimum(t.min(1), zmax)

