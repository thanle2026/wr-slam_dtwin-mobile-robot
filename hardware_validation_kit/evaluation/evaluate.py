#!/usr/bin/env python3
"""Evaluate all runs and write the numbers, tables and figures used by the manuscript.

  python3 evaluate.py --runs runs/ --floorplan floorplan.yaml --out ../../manuscript/results

Directory layout expected (one directory per run, named <trajectory>_r<k>):
  runs/loop_r1/raw/                       bag recorded with recording/record_run.sh
  runs/loop_r1/replay_fastslam-orig-N10/  bag written by filter_patch/offline_replay.py
  runs/loop_r1/replay_slam_toolbox/       bag recorded while replaying raw/ through slam_toolbox (baselines/)
  runs/loop_r1/cpu.csv                    optional, from recording/cpu_log.py during the replay
Twin sessions (no SLAM) go in runs/twin_<mode>_r<k>/raw/ with mode = real2unity or unity2real.

Every number in the manuscript's results is read from <out>/macros.tex through \\res{group}{method}{metric};
nothing is typed by hand.
"""
import argparse, json, math, re, sys
from pathlib import Path
import numpy as np, yaml
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bagio as B

wrap = lambda a: np.arctan2(np.sin(a), np.cos(a))
LABEL = {'odometry': 'Wheel odometry', 'fastslam-orig-N10': 'FastSLAM original, $N{=}10$',
         'fastslam-orig-N30': 'FastSLAM original, $N{=}30$', 'fastslam-modi-N10': 'FastSLAM modified, $N{=}10$',
         'fastslam-modi-N30': 'FastSLAM modified, $N{=}30$', 'slam_toolbox': 'SLAM Toolbox', 'cartographer': 'Cartographer',
         'gmapping': 'GMapping', 'baseline-synthetic': 'Synthetic baseline (test only)'}
ORDER = list(LABEL)
TRAJ = ['straight', 'circle', 'loop']

# ------------------------------------------------------------------ geometry
def associate(est, gt, max_gap=0.1):
    """Interpolate ground truth at estimate times; drop estimates outside gt coverage or in gt gaps."""
    t = est[:, 0]; ok = (t >= gt[0, 0]) & (t <= gt[-1, 0])
    k = np.clip(np.searchsorted(gt[:, 0], t), 1, len(gt) - 1)
    gap = gt[k, 0] - gt[k - 1, 0]; ok &= gap <= max_gap
    e, k = est[ok], k[ok]; t = e[:, 0]
    a = ((t - gt[k - 1, 0]) / np.maximum(gt[k, 0] - gt[k - 1, 0], 1e-9))[:, None]
    g = gt[k - 1, 1:3] * (1 - a) + gt[k, 1:3] * a
    yaw = gt[k - 1, 3] + a[:, 0] * wrap(gt[k, 3] - gt[k - 1, 3])
    return e, np.c_[t, g, wrap(yaw)]

def align_se2(src, dst):
    """Rigid 2-D (Umeyama, no scale) transform mapping src xy onto dst xy."""
    ms, md = src.mean(0), dst.mean(0); H = (src - ms).T @ (dst - md)
    U, _, Vt = np.linalg.svd(H); D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T; return R, md - R @ ms

def apply(R, t, P):
    th = math.atan2(R[1, 0], R[0, 0]); xy = P[:, 1:3] @ R.T + t
    return np.c_[P[:, 0], xy, wrap(P[:, 3] + th)]

def path_length(g):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(g[:, 1:3], axis=0).T))]

def traj_metrics(est, gt, rpe_dist=1.0):
    e, g = associate(est, gt)
    if len(e) < 10: return None
    R, t = align_se2(e[:, 1:3], g[:, 1:3]); ea = apply(R, t, e)
    d = np.hypot(*(ea[:, 1:3] - g[:, 1:3]).T); dth = wrap(ea[:, 3] - g[:, 3])
    s = path_length(g); rpe_t, rpe_r = [], []
    j = np.searchsorted(s, s + rpe_dist)
    for i in np.where(j < len(g))[0]:
        k = j[i]
        def rel(P):
            c, sn = math.cos(P[i, 3]), math.sin(P[i, 3]); dx, dy = P[k, 1] - P[i, 1], P[k, 2] - P[i, 2]
            return np.array([c * dx + sn * dy, -sn * dx + c * dy, wrap(P[k, 3] - P[i, 3])])
        r = rel(ea) - rel(g); rpe_t.append(np.hypot(r[0], r[1])); rpe_r.append(abs(wrap(r[2])))
    tail = ea[:, 0] >= ea[-1, 0] - 1.0
    return dict(ate=float(np.sqrt((d ** 2).mean())), ate_max=float(d.max()), heading=float(np.sqrt((dth ** 2).mean())),
                final=float(d[tail].mean()), rpe_t=float(np.mean(rpe_t)) if rpe_t else float('nan'),
                rpe_r=float(np.mean(rpe_r)) if rpe_r else float('nan'), length=float(s[-1]), n=int(len(e)),
                coverage=float((e[-1, 0] - e[0, 0]) / max(gt[-1, 0] - gt[0, 0], 1e-9)), align=(R.tolist(), t.tolist()))

def seg_distance(P, S):
    p1, e = S[:, :2], S[:, 2:] - S[:, :2]
    u = np.clip(((P[:, None] - p1[None]) * e[None]).sum(-1) / (e ** 2).sum(-1)[None], 0, 1)
    return np.hypot(*np.moveaxis(P[:, None] - (p1[None] + u[..., None] * e[None]), -1, 0)).min(1)

def map_metrics(grid, align, floor, thr=0.65):
    if grid is None or align is None: return None
    occ = np.argwhere(grid['prob'] > thr)
    if len(occ) == 0: return None
    ox, oy, oyaw = grid['origin']; c, s = math.cos(oyaw), math.sin(oyaw)
    lx = (occ[:, 1] + 0.5) * grid['res']; ly = (occ[:, 0] + 0.5) * grid['res']
    P = np.c_[ox + c * lx - s * ly, oy + s * lx + c * ly]
    R, t = np.array(align[0]), np.array(align[1]); P = P @ R.T + t
    d = seg_distance(P, floor)
    return dict(map_mean=float(d.mean()), map_p95=float(np.percentile(d, 95)), map_spurious=float((d > 0.10).mean()),
                map_cells=int(len(d)), map_points=P)

# ------------------------------------------------------------------ loading
def load_run(run, floor):
    raw = run / 'raw'; gt = B.read_pose_topic(raw, '/ground_truth/pose'); od = B.read_odom(raw)
    out = dict(run=run.name, traj=run.name.split('_r')[0], methods={})
    if len(gt) < 10: print('  no ground truth in', run); return out
    out['gt'] = gt
    m = traj_metrics(od, gt); m['est'] = od; out['methods']['odometry'] = m
    for rep in sorted(run.glob('replay_*')):
        name = rep.name[len('replay_'):]; tops = B.topics_of(rep)
        if '/fastslam/pose' in tops:
            est = B.read_pose_topic(rep, '/fastslam/pose'); grid = B.read_last_grid(rep, '/fastslam/map')
        elif '/tf' in tops:
            est = B.read_tf_chain(rep, odom_fallback=od); grid = B.read_last_grid(rep, '/map') if '/map' in tops else None
        else:
            print('  nothing usable in', rep); continue
        if len(est) < 10: print('  too few poses in', rep); continue
        m = traj_metrics(est, gt)
        if m is None: continue
        m['est'] = est
        mm = map_metrics(grid, m['align'], floor)
        if mm: m.update(mm)
        if '/fastslam/update_ms' in tops:
            u = B.read_float(rep, '/fastslam/update_ms')[:, 1]
            m.update(upd_mean=float(u.mean()), upd_p95=float(np.percentile(u, 95)), upd_rate=float(len(u) / max(est[-1, 0] - est[0, 0], 1e-9)))
            lag = np.array([lt - B.stamp_to_s(msg.header.stamp) for _, lt, msg in B.iter_bag(rep, {'/fastslam/pose'})])
            m['staleness'] = float(lag.mean())
        cpu = run / f'cpu_{name}.csv'
        if cpu.exists():
            c = np.genfromtxt(cpu, delimiter=',', names=True); m['cpu_mean'] = float(np.mean(c['cpu_percent']))
        out['methods'][name] = m
    return out

def twin_metrics(raw):
    r = {}; tops = B.topics_of(raw)
    if '/twin/pong' in tops:
        rtt = np.array([lt - B.stamp_to_s(m.stamp) for _, lt, m in B.iter_bag(raw, {'/twin/pong'})]) * 1e3
        r.update(rtt=rtt, rtt_mean=float(rtt.mean()), rtt_median=float(np.median(rtt)), rtt_p95=float(np.percentile(rtt, 95)),
                 rtt_p99=float(np.percentile(rtt, 99)), rtt_max=float(rtt.max()), oneway_mean=float(rtt.mean() / 2),
                 late_frac=float((rtt / 2 > 1000 / 30).mean()), rtt_n=int(len(rtt)))
        ping = sum(1 for _ in B.iter_bag(raw, {'/twin/ping'})); r['loss'] = float(1 - len(rtt) / max(ping, 1))
    if '/joint_states' in tops and '/twin/virtual_joint_states' in tops:
        rob = [(B.stamp_to_s(m.header.stamp), *m.velocity[:2]) for _, _, m in B.iter_bag(raw, {'/joint_states'})]
        vir = [(B.stamp_to_s(m.header.stamp), *m.velocity[:2]) for _, _, m in B.iter_bag(raw, {'/twin/virtual_joint_states'})]
        rob, vir = np.array(rob), np.array(vir); moving = np.abs(rob[:, 1:]).max(1) > 0.2
        lags = np.arange(0, 0.31, 0.01); best = (np.inf, 0.0)
        for lag in lags:
            v = np.c_[np.interp(rob[:, 0] + lag, vir[:, 0], vir[:, 1]), np.interp(rob[:, 0] + lag, vir[:, 0], vir[:, 2])]
            e = (v - rob[:, 1:])[moving]; rms = float(np.sqrt((e ** 2).mean()))
            if rms < best[0]: best = (rms, lag, e)
        e = best[2]; ref = np.abs(rob[moving, 1:]).mean()
        r.update(wheel_rms=float(np.degrees(best[0])), wheel_bias=float(np.degrees(e.mean())), wheel_rel=float(best[0] / ref),
                 wheel_lag=float(best[1] * 1e3))
    if '/twin/virtual_pose' in tops and '/ground_truth/pose' in tops:
        gt = B.read_pose_topic(raw, '/ground_truth/pose'); vp = B.read_pose_topic(raw, '/twin/virtual_pose')
        m = traj_metrics(vp, gt)
        if m: r.update(track_rmse=m['ate'], track_heading=m['heading'], track_final=m['final'])
    return r

# ------------------------------------------------------------------ statistics and output
def summarise(vals):
    v = np.array([x for x in vals if np.isfinite(x)])
    if len(v) == 0: return None
    return dict(n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, median=float(np.median(v)),
                q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)))

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(p) - r) * p[i])); adj[i] = run
    return adj

def fmt(x, d=2):
    return '--' if x is None or not np.isfinite(x) else f'{x:.{d}f}'

def write_macros(path, res, synthetic):
    lines = ['% generated by evaluate.py -- do not edit', '\\makeatletter']
    if synthetic: lines.append('\\def\\res@synthetic{1}')
    def put(g, m, k, v):
        lines.append(f'\\expandafter\\def\\csname res@{g}@{m}@{k}\\endcsname{{{v}}}')
    for (g, m, k), v in res.items(): put(g, m, k, v)
    lines.append('\\makeatother'); Path(path).write_text('\n'.join(lines) + '\n')

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--floorplan', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--reference', default='fastslam-modi-N10')
    ap.add_argument('--synthetic', action='store_true', help='mark every output as synthetic test data')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fp = yaml.safe_load(open(a.floorplan)); floor = np.array(fp['segments'], float)
    runs, twins = [], []
    for run in sorted(Path(a.runs).iterdir()):
        if not (run / 'raw').exists(): continue
        print('run', run.name)
        if run.name.startswith('twin_'): twins.append((run.name, twin_metrics(run / 'raw'))); continue
        r = load_run(run, floor); r['twin'] = twin_metrics(run / 'raw'); runs.append(r)
    methods = [m for m in ORDER if any(m in r['methods'] for r in runs)] + \
              sorted({m for r in runs for m in r['methods']} - set(ORDER))
    trajs = [t for t in TRAJ if any(r['traj'] == t for r in runs)]
    metrics = ['ate', 'heading', 'final', 'rpe_t', 'map_mean', 'map_p95', 'map_spurious', 'upd_mean', 'upd_p95', 'upd_rate', 'staleness', 'cpu_mean']
    S, M = {}, {}
    for t in trajs + ['all']:
        for m in methods:
            for k in metrics:
                s = summarise([r['methods'][m].get(k, np.nan) for r in runs if (t == 'all' or r['traj'] == t) and m in r['methods']])
                if s: S[(t, m, k)] = s
    # paired tests against the reference method over all runs that have both
    tests = []
    for m in methods:
        if m == a.reference: continue
        pairs = [(r['methods'][a.reference]['ate'], r['methods'][m]['ate']) for r in runs if a.reference in r['methods'] and m in r['methods']]
        if len(pairs) >= 6:
            x, y = np.array(pairs).T; w = stats.wilcoxon(x, y)
            tests.append(dict(method=m, n=len(pairs), median_diff=float(np.median(y - x)), p=float(w.pvalue)))
    for t_, p in zip(tests, holm([t['p'] for t in tests]) if tests else []): t_['p_holm'] = float(p)
    # twin summary over all runs/sessions that carry twin data
    tw = {}
    allrtt = np.concatenate([d['rtt'] for _, d in twins if 'rtt' in d] + [r['twin']['rtt'] for r in runs if 'rtt' in r['twin']]) \
        if any('rtt' in d for _, d in twins) or any('rtt' in r['twin'] for r in runs) else None
    if allrtt is not None:
        tw.update(rtt_n=len(allrtt), rtt_mean=allrtt.mean(), rtt_median=np.median(allrtt), rtt_p95=np.percentile(allrtt, 95),
                  rtt_p99=np.percentile(allrtt, 99), rtt_max=allrtt.max(), oneway_mean=allrtt.mean() / 2, late_frac=(allrtt / 2 > 1000 / 30).mean())
    for key in ('wheel_rms', 'wheel_bias', 'wheel_rel', 'wheel_lag', 'track_rmse', 'track_heading', 'loss'):
        v = [d[key] for _, d in twins if key in d] + [r['twin'][key] for r in runs if key in r['twin']]
        if v: tw[key] = float(np.mean(v)); tw[key + '_n'] = len(v)
    # ---- macros
    R = {}
    for (t, m, k), s in S.items():
        sc = 100 if k in ('ate', 'final', 'rpe_t', 'map_mean', 'map_p95') else (1e3 if k == 'staleness' else 1)
        dp = 0 if k in ('upd_mean', 'upd_p95', 'staleness', 'cpu_mean') else (2 if k in ('heading', 'map_spurious', 'upd_rate') else 1)
        R[(t, m, k)] = fmt(s['mean'] * sc, dp); R[(t, m, k + 'sd')] = fmt(s['sd'] * sc, dp)
        R[(t, m, k + 'med')] = fmt(s['median'] * sc, dp); R[(t, m, 'n')] = str(s['n'])
    for d in tests: R[('test', d['method'], 'p')] = f"{d['p_holm']:.3g}"; R[('test', d['method'], 'n')] = str(d['n'])
    for k, v in tw.items():
        dp = 0 if k.endswith('_n') else (2 if k in ('late_frac', 'wheel_rel', 'loss') else 1)
        R[('twin', 'all', k)] = fmt(float(v) * (100 if k in ('late_frac', 'wheel_rel', 'loss', 'track_rmse') else 1), dp)
    R[('meta', 'all', 'runs')] = str(len(runs)); R[('meta', 'all', 'reps')] = str(max([sum(r['traj'] == t for r in runs) for t in trajs] or [0]))
    write_macros(out / 'macros.tex', R, a.synthetic)
    # ---- tables
    rows = []
    for m in methods:
        cells = []
        for t in trajs:
            s = S.get((t, m, 'ate')); cells.append('--' if s is None else f"{s['mean']*100:.1f} $\\pm$ {s['sd']*100:.1f}")
        mp = S.get(('loop', m, 'map_mean')); up = S.get(('all', m, 'upd_mean'))
        cells.append('--' if mp is None else f"{mp['mean']*100:.1f}"); cells.append('--' if up is None else f"{up['mean']:.0f}")
        rows.append(f"{LABEL.get(m, m)} & " + ' & '.join(cells) + r' \\')
    head = ' & '.join([f'ATE {t}' for t in trajs])
    (out / 'tab_slam.tex').write_text('\\begin{tabular}{@{}l' + 'c' * (len(trajs) + 2) + '@{}}\n\\toprule\n'
        f'Method & {head} & Map err.\\ (loop) & Update \\\\\n & ' + ' & '.join(['(cm)'] * len(trajs)) + ' & (cm) & (ms) \\\\\n\\midrule\n'
        + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
    trow = [f"{LABEL.get(d['method'], d['method'])} & {d['n']} & {d['median_diff']*100:+.1f} & {d['p_holm']:.3g} \\\\" for d in tests]
    (out / 'tab_tests.tex').write_text('\\begin{tabular}{@{}lccc@{}}\n\\toprule\nMethod & Pairs & Median $\\Delta$ATE (cm) & $p$ (Holm) \\\\\n\\midrule\n'
        + '\n'.join(trow) + '\n\\bottomrule\n\\end{tabular}\n')
    json.dump(dict(synthetic=a.synthetic, summary={'|'.join(k): v for k, v in S.items()}, tests=tests,
                   twin={k: float(v) for k, v in tw.items()},
                   per_run=[{**{'run': r['run']}, **{m: {k: v for k, v in d.items() if k not in ('est', 'map_points', 'align')}
                             for m, d in r['methods'].items()}} for r in runs]),
              open(out / 'results.json', 'w'), indent=1)
    import plots; plots.make_all(runs, methods, trajs, S, twins, allrtt, floor, out, LABEL, a.synthetic)
    print('wrote', out)

if __name__ == '__main__':
    main()
