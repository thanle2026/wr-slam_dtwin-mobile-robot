"""Vectorised grid-based FastSLAM for benchmark runs on recorded datasets.

Same algorithm as experiments/filter_patch/fastslam_core.py (odometry proposal, scan-to-map
correlation weight, log-odds inverse sensor model, resampling wheel), with the 'original' and
'modified' weighting/resampling variants.  Differences are implementation only:
  * all particles are processed in one array operation,
  * a cell hit by several beams of one scan is updated once (as in the reference version, which
    de-duplicates with np.unique) using NumPy's buffered fancy-index assignment,
  * the particle ancestry is stored so that the trajectory of the final best particle can be
    reconstructed (needed for the relation metric; GMapping is evaluated the same way).
"""
import time
import numpy as np

def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))

def compose(p, d):
    c, s = np.cos(p[..., 2]), np.sin(p[..., 2])
    return np.stack([p[..., 0] + c * d[..., 0] - s * d[..., 1], p[..., 1] + s * d[..., 0] + c * d[..., 1], wrap(p[..., 2] + d[..., 2])], -1)

def between(a, b):
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2]); dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    return np.stack([c * dx + s * dy, -s * dx + c * dy, wrap(b[..., 2] - a[..., 2])], -1)

class RBPF:
    VARIANTS = {   # name: (exponential weight + N_eff resampling, neighbourhood lookup, scan-matching refinement)
        'original': (False, False, False), 'modified': (True, False, False),
        'robust': (True, True, False), 'matched': (True, True, True)}

    def __init__(self, n, variant, bounds, res=0.05, noise=(0.2, 0.2, 0.2, 0.2), l_occ=0.85, l_free=-0.4,
                 beta=20.0, neff_ratio=0.5, free_offset=3, rmax_use=15.0, seed=0, sm_iters=10, sm_beam_step=2):
        self.n, self.variant, self.res = n, variant, res
        self.sharp, self.nbhd, self.match = self.VARIANTS[variant]
        self.lookup_mode = ('soft' if self.match else 'max') if self.nbhd else 'exact'
        self.sm_iters, self.sm_beam_step = sm_iters, sm_beam_step
        (x0, x1), (y0, y1) = bounds
        self.origin = np.array([x0, y0]); self.W = int(np.ceil((x1 - x0) / res)); self.H = int(np.ceil((y1 - y0) / res))
        self.HW = self.W * self.H
        self.m = np.zeros((n, self.HW), np.float16)
        self.poses = np.zeros((n, 3)); self.w = np.full(n, 1.0 / n)
        self.srr, self.srt, self.str_, self.stt = noise
        self.l_occ, self.l_free, self.beta, self.neff_ratio = l_occ, l_free, beta, neff_ratio
        self.free_offset, self.rmax = free_offset, rmax_use
        self.rng = np.random.default_rng(seed)
        self.hist_pose, self.hist_parent = [], []
        self.K = int(np.ceil(rmax_use / res)); self.rr = ((np.arange(self.K) + 0.5) * res).astype(np.float32)
        self.timing = dict(sample=0.0, match=0.0, weight=0.0, map=0.0, resample=0.0); self.updates = 0; self.resamples = 0

    def _flat(self, xy):
        i = np.floor((xy[..., 0] - self.origin[0]) / self.res).astype(np.int64)
        j = np.floor((xy[..., 1] - self.origin[1]) / self.res).astype(np.int64)
        ok = (i >= 0) & (i < self.W) & (j >= 0) & (j < self.H)
        return j * self.W + i, ok

    def _clean(self, r):
        r = r.astype(np.float32).copy(); hit = np.isfinite(r) & (r > 0.05) & (r < self.rmax)
        r[~hit] = self.rmax; return r, hit

    def sample(self, d):
        ex, ey, dth = d; g = self.rng.standard_normal((self.n, 3))
        nx = ex + g[:, 0] * (self.srr * abs(ex) + self.str_ * abs(dth))
        ny = ey + g[:, 1] * (self.srr * abs(ey) + self.str_ * abs(dth))
        nt = dth + g[:, 2] * (self.stt * abs(dth) + self.srt * np.hypot(ex, ey))
        self.poses = compose(self.poses, np.c_[nx, ny, nt])

    KERNEL = {(-1, -1): 0.4, (0, -1): 0.6, (1, -1): 0.4, (-1, 0): 0.6, (0, 0): 1.0, (1, 0): 0.6, (-1, 1): 0.4, (0, 1): 0.6, (1, 1): 0.4}

    def _lookup(self, owner, idx, ok, mode):
        """Occupancy probability at flat cell idx of particle maps `owner`.
        mode 'exact': the cell itself; 'max': max over the 3x3 neighbourhood; 'soft': max over the 3x3
        neighbourhood of kernel-weighted probability (a cheap smooth score with a unique peak)."""
        flat = self.m.reshape(-1); base = owner[:, None] * self.HW
        prob = lambda k, o: np.where(o, 1 - 1 / (1 + np.exp(flat[np.where(o, k, 0) + base].astype(np.float32))), 0.5)
        if mode == 'exact':
            return np.where(ok, prob(idx, ok), 0.5)
        best = np.zeros(idx.shape, np.float32)
        for (di, dj), wk in self.KERNEL.items():
            k = idx + di + dj * self.W; okk = ok & (k >= 0) & (k < self.HW)
            v = prob(k, okk) * (wk if mode == 'soft' else 1.0)
            np.maximum(best, v, out=best)
        return np.where(ok, best, 0.5)

    def corr_poses(self, poses, owner, rh, ah, nbhd):
        """Correlation between the scan and map `owner[i]` seen from poses[i]; poses (M,3)."""
        th = poses[:, 2:3] + ah[None]; c, s = np.cos(th), np.sin(th)
        end = np.stack([poses[:, 0:1] + c * rh, poses[:, 1:2] + s * rh], -1)
        rf = np.maximum(rh - self.free_offset * self.res, 0)
        free = np.stack([poses[:, 0:1] + c * rf, poses[:, 1:2] + s * rf], -1)
        ie, oke = self._flat(end); i_f, okf = self._flat(free)
        p = np.concatenate([self._lookup(owner, ie, oke, nbhd), self._lookup(owner, i_f, okf, 'exact')], 1)
        q = np.r_[np.ones(len(rh)), np.zeros(len(rh))][None]
        a = 0.5 * (p.mean(1, keepdims=True) + q.mean())
        num = ((p - a) * (q - a)).sum(1); den = np.sqrt(((p - a) ** 2).sum(1) * ((q - a) ** 2).sum(1)) + 1e-12
        return num / den

    def correlation(self, r, hit, ang):
        return self.corr_poses(self.poses, np.arange(self.n), r[hit], ang[hit], self.lookup_mode)

    def scan_match(self, r, hit, ang):
        """Greedy hill climbing of every particle on the scan-to-map correlation (GMapping-style
        refinement of the odometry proposal); all particles are moved in one array operation."""
        rh, ah = r[hit][::self.sm_beam_step], ang[hit][::self.sm_beam_step]
        step = np.tile(np.array([0.10, 0.10, 0.05]), (self.n, 1)); owner = np.arange(self.n)
        cur = self.corr_poses(self.poses, owner, rh, ah, 'soft')
        D = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
        for _ in range(self.sm_iters):
            cand = self.poses[:, None, :] + D[None] * step[:, None, :]           # (N,6,3) moves in map frame
            sc = self.corr_poses(cand.reshape(-1, 3), np.repeat(owner, 6), rh, ah, 'soft').reshape(self.n, 6)
            k = sc.argmax(1); better = sc[owner, k] > cur
            self.poses[better] = cand[owner[better], k[better]]; cur[better] = sc[owner[better], k[better]]
            step[~better] *= 0.5
        self.poses[:, 2] = wrap(self.poses[:, 2])

    def weight(self, c):
        w = self.w * np.exp(self.beta * (c - c.max())) if self.sharp else (np.maximum(c, 0) + 1e-6)
        self.w = w / w.sum(); self.neff = 1.0 / (self.w ** 2).sum()

    def update_maps(self, r, hit, ang):
        th = self.poses[:, 2:3] + ang[None]; c, s = np.cos(th), np.sin(th)        # (N,B)
        fm = self.rr[None, :] < (r[:, None] - 0.5 * self.res)                    # (B,K)
        bi, ki = np.nonzero(fm)
        px = self.poses[:, 0:1] + c[:, bi] * self.rr[ki][None]; py = self.poses[:, 1:2] + s[:, bi] * self.rr[ki][None]
        fidx, fok = self._flat(np.stack([px, py], -1))
        ex = self.poses[:, 0:1] + c[:, hit] * r[hit]; ey = self.poses[:, 1:2] + s[:, hit] * r[hit]
        oidx, ook = self._flat(np.stack([ex, ey], -1))
        off = (np.arange(self.n) * self.HW)[:, None]
        F = (fidx + off)[fok]; O = (oidx + off)[ook]
        flat = self.m.reshape(-1)
        before = flat[O].copy()
        flat[F] += self.l_free                                                   # buffered: once per cell
        flat[O] = before + self.l_occ                                            # occupied overrides free
        flat[F] = np.clip(flat[F], -8, 8); flat[O] = np.clip(flat[O], -8, 8)   # float16 storage, |l| <= 8

    def resample(self):
        if self.sharp and self.neff >= self.neff_ratio * self.n:
            self.hist_parent.append(np.arange(self.n)); return
        n = self.n; idx = np.empty(n, np.int64); i = int(self.rng.integers(n)); beta = 0.0; mw = self.w.max()
        for j in range(n):
            beta += self.rng.random() * 2.0 * mw
            while beta > self.w[i]:
                beta -= self.w[i]; i = (i + 1) % n
            idx[j] = i
        self.poses = self.poses[idx]; self.m = self.m[idx]; self.w = np.full(n, 1.0 / n)
        self.hist_parent.append(idx); self.resamples += 1

    def init(self, pose, r, ang):
        self.poses[:] = pose; r, hit = self._clean(r); self.update_maps(r, hit, ang)

    def step(self, d, r, ang):
        r, hit = self._clean(r)
        t0 = time.perf_counter(); self.sample(d)
        tm = time.perf_counter()
        if self.match: self.scan_match(r, hit, ang)
        t1 = time.perf_counter(); self.timing['match'] += t1 - tm; self.weight(self.correlation(r, hit, ang))
        best = int(np.argmax(self.w)); online = self.poses[best].copy()
        t2 = time.perf_counter(); self.update_maps(r, hit, ang)
        self.hist_pose.append(self.poses.copy())
        t3 = time.perf_counter(); self.resample(); t4 = time.perf_counter()
        for k, v in zip(('sample', 'weight', 'map', 'resample'), (tm - t0, t2 - t1, t3 - t2, t4 - t3)): self.timing[k] += v
        self.updates += 1; self.last_total = t4 - t0
        return online

    def best_path(self):
        """Trajectory (one pose per update) of the particle that is best at the end, via ancestry."""
        k = int(np.argmax(self.w)); out = np.empty((len(self.hist_pose), 3))
        for u in range(len(self.hist_pose) - 1, -1, -1):
            out[u] = self.hist_pose[u][k]; k = int(self.hist_parent[u][k])
        return out

def run_dataset(t, R, P, ang, n, variant, seed=0, res=0.05, lin=0.25, rot=0.15, margin=8.0, beam_step=1, noise=(0.2, 0.2, 0.2, 0.2), rmax_use=15.0):
    """Run on one dataset. Returns poses at every scan for the final-best trajectory and the online
    estimate, plus statistics. The map frame is the odometry frame of the first scan."""
    Prel = np.array([between(P[0], p) for p in P])
    bx = (Prel[:, 0].min() - margin, Prel[:, 0].max() + margin); by = (Prel[:, 1].min() - margin, Prel[:, 1].max() + margin)
    f = RBPF(n, variant, (bx, by), res=res, noise=noise, seed=seed, rmax_use=rmax_use)
    a = ang[::beam_step]; f.init(np.zeros(3), R[0, ::beam_step], a)
    upd_scan, online = [0], [np.zeros(3)]; last = 0; t0 = time.perf_counter()
    for k in range(1, len(t)):
        d = between(P[last], P[k])
        if np.hypot(d[0], d[1]) < lin and abs(d[2]) < rot: continue
        online.append(f.step(d, R[k, ::beam_step], a)); upd_scan.append(k); last = k
    wall = time.perf_counter() - t0
    path = np.vstack([np.zeros((1, 3)), f.best_path()])                  # pose at each update scan (incl. init)
    online = np.array(online)
    def per_scan(at_updates):
        out = np.empty((len(t), 3)); j = 0
        for k in range(len(t)):
            while j + 1 < len(upd_scan) and upd_scan[j + 1] <= k: j += 1
            out[k] = compose(at_updates[j], between(P[upd_scan[j]], P[k]))
        return out
    return dict(final=per_scan(path), online=per_scan(online), updates=f.updates, resamples=f.resamples, wall=wall,
                timing={k: v / max(f.updates, 1) for k, v in f.timing.items()}, map=f.m[int(np.argmax(f.w))].reshape(f.H, f.W).astype(np.float32),
                origin=f.origin, res=res)
