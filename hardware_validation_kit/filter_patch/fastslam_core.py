"""Grid-based FastSLAM (Rao-Blackwellised particle filter with one occupancy grid per particle).

Reference implementation of the filter described in the manuscript, with the two variants compared
in the experiments:

  variant 'original' : weight = correlation clipped at zero, resampling at every update
  variant 'modified' : weight = previous weight * exp(beta * (c - max c)), resampling only when
                       N_eff = 1 / sum(w^2) < neff_ratio * N

No ROS dependency: fastslam_node.py wraps it as a ROS 2 node, offline_replay.py runs it on a bag.
"""
import time
import numpy as np

def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))

class GridFastSLAM:
    def __init__(self, n_particles=10, variant='original', pose0=(0.0, 0.0, 0.0), res=0.05,
                 size=(16.0, 16.0), noise=(0.2, 0.2, 0.2, 0.2, 0.0), l_occ=0.85, l_free=-0.4,
                 beta=20.0, neff_ratio=0.5, free_offset=3, seed=None):
        if variant not in ('original', 'modified'):
            raise ValueError(variant)
        self.n, self.variant, self.res = int(n_particles), variant, float(res)
        self.W, self.H = int(round(size[0] / res)), int(round(size[1] / res))
        self.origin = np.array(pose0[:2], float) - np.array(size) / 2.0      # map centred on start
        self.logodds = np.zeros((self.n, self.H, self.W), np.float32)
        self.poses = np.tile(np.array(pose0, float), (self.n, 1))
        self.w = np.full(self.n, 1.0 / self.n)
        self.srr, self.srt, self.str_, self.stt, self.sxy = noise
        self.l_occ, self.l_free, self.beta, self.neff_ratio = l_occ, l_free, beta, neff_ratio
        self.free_offset = free_offset
        self.rng = np.random.default_rng(seed)
        self.last_timing = {}; self.neff = float(self.n); self.n_updates = 0; self.n_resamples = 0

    # ---------------------------------------------------------------- motion
    def sample(self, odom_prev, odom_now):
        dx, dy = odom_now[0] - odom_prev[0], odom_now[1] - odom_prev[1]
        dth = wrap(odom_now[2] - odom_prev[2])
        c, s = np.cos(odom_prev[2]), np.sin(odom_prev[2])
        ex, ey = c * dx + s * dy, -s * dx + c * dy
        g = self.rng.standard_normal((self.n, 3))
        nx = ex + g[:, 0] * (self.srr * abs(ex) + self.str_ * abs(dth) + self.sxy * abs(ey))
        ny = ey + g[:, 1] * (self.srr * abs(ey) + self.str_ * abs(dth) + self.sxy * abs(ex))
        nt = dth + g[:, 2] * (self.stt * abs(dth) + self.srt * np.hypot(ex, ey))
        c1, s1 = np.cos(self.poses[:, 2]), np.sin(self.poses[:, 2])
        self.poses[:, 0] += c1 * nx - s1 * ny
        self.poses[:, 1] += s1 * nx + c1 * ny
        self.poses[:, 2] = wrap(self.poses[:, 2] + nt)

    def _cells(self, xy):
        ij = np.floor((xy - self.origin) / self.res).astype(np.int64)
        ok = (ij[..., 0] >= 0) & (ij[..., 0] < self.W) & (ij[..., 1] >= 0) & (ij[..., 1] < self.H)
        return ij, ok

    # ---------------------------------------------------------------- weight
    def correlation(self, ranges, angles, hit):
        c = np.empty(self.n)
        r, a = ranges[hit], angles[hit]
        for k in range(self.n):
            x, y, th = self.poses[k]
            d = np.c_[np.cos(th + a), np.sin(th + a)]
            end = np.array([x, y]) + d * r[:, None]
            free = np.array([x, y]) + d * np.maximum(r - self.free_offset * self.res, 0.0)[:, None]
            pts = np.r_[end, free]
            exp = np.r_[np.ones(len(end)), np.zeros(len(free))]
            ij, ok = self._cells(pts)
            p = np.full(len(pts), 0.5)
            p[ok] = 1.0 - 1.0 / (1.0 + np.exp(self.logodds[k, ij[ok, 1], ij[ok, 0]]))
            m = 0.5 * (p.mean() + exp.mean())
            num = ((p - m) * (exp - m)).sum()
            den = np.sqrt(((p - m) ** 2).sum() * ((exp - m) ** 2).sum()) + 1e-12
            c[k] = num / den
        return c

    def weight(self, c):
        if self.variant == 'original':
            w = np.maximum(c, 0.0) + 1e-6
        else:
            w = self.w * np.exp(self.beta * (c - c.max()))
        self.w = w / w.sum()
        self.neff = float(1.0 / (self.w ** 2).sum())

    # ---------------------------------------------------------------- map
    def update_maps(self, ranges, angles, hit, rmax):
        K = int(np.ceil(rmax / self.res))
        rr = (np.arange(K) + 0.5) * self.res
        for k in range(self.n):
            x, y, th = self.poses[k]
            ca, sa = np.cos(th + angles), np.sin(th + angles)
            fm = rr[None, :] < (ranges[:, None] - 0.5 * self.res)
            px = x + ca[:, None] * rr[None, :]; py = y + sa[:, None] * rr[None, :]
            ij, ok = self._cells(np.stack([px[fm], py[fm]], -1))
            free = np.unique(ij[ok, 1] * self.W + ij[ok, 0])
            ije, oke = self._cells(np.c_[x + ca[hit] * ranges[hit], y + sa[hit] * ranges[hit]])
            occ = np.unique(ije[oke, 1] * self.W + ije[oke, 0])
            free = np.setdiff1d(free, occ, assume_unique=True)
            m = self.logodds[k].reshape(-1)
            m[free] += self.l_free; m[occ] += self.l_occ
            np.clip(m, -8.0, 8.0, out=m)

    # ---------------------------------------------------------------- resampling (wheel)
    def resample(self):
        if self.variant == 'modified' and self.neff >= self.neff_ratio * self.n:
            return False
        n = self.n; idx = np.empty(n, np.int64)
        i = int(self.rng.integers(n)); beta = 0.0; mw = self.w.max()
        for j in range(n):
            beta += self.rng.random() * 2.0 * mw
            while beta > self.w[i]:
                beta -= self.w[i]; i = (i + 1) % n
            idx[j] = i
        self.poses = self.poses[idx].copy(); self.logodds = self.logodds[idx].copy()
        self.w = np.full(n, 1.0 / n); self.n_resamples += 1
        return True

    # ---------------------------------------------------------------- public
    def initialise(self, ranges, angles, rmax):
        ranges, hit = self._clean(ranges, rmax)
        self.update_maps(ranges, angles, hit, rmax)

    @staticmethod
    def _clean(ranges, rmax):
        r = np.asarray(ranges, float).copy()
        bad = ~np.isfinite(r) | (r <= 0.0)
        hit = ~bad & (r < rmax - 1e-6)
        r[~hit] = rmax
        return r, hit

    def update(self, odom_prev, odom_now, ranges, angles, rmax):
        """One filter update. Returns the reported pose (highest-weight particle)."""
        ranges, hit = self._clean(ranges, rmax)
        t0 = time.perf_counter(); self.sample(odom_prev, odom_now)
        t1 = time.perf_counter(); c = self.correlation(ranges, angles, hit); self.weight(c)
        best = int(np.argmax(self.w)); est = self.poses[best].copy()
        t2 = time.perf_counter(); self.update_maps(ranges, angles, hit, rmax)
        self.best_logodds = self.logodds[best]
        t3 = time.perf_counter(); self.resample()
        t4 = time.perf_counter()
        self.last_timing = dict(sample=t1 - t0, weight=t2 - t1, map=t3 - t2, resample=t4 - t3, total=t4 - t0)
        self.n_updates += 1
        return est

    def best_map_probability(self):
        lo = getattr(self, 'best_logodds', self.logodds[int(np.argmax(self.w))])
        return 1.0 - 1.0 / (1.0 + np.exp(lo))
