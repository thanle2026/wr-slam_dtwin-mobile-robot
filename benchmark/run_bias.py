"""Systematic yaw-rate error injected into benchmark odometry (the failure mode of the skid-steered
robot): every odometry heading increment is multiplied by k. Ground-truth relations are unchanged."""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import carmen as C, rbpf as F
OUT = Path('results')

def biased(P, k):
    d = np.array([F.between(P[i - 1], P[i]) for i in range(1, len(P))]); d[:, 2] *= k
    Q = np.empty_like(P); Q[0] = P[0]
    for i in range(1, len(P)): Q[i] = F.compose(Q[i - 1], d[i - 1])
    return Q

def jobs():
    return [(d, v, 30, s, k) for s in range(3) for k in (1.5, 2.0) for d in ('aces', 'mit-csail') for v in ('original', 'modified', 'matched')]

def work(job):
    d, v, n, s, k = job
    t, R, P, ang = C.read_flaser(f'data/{d}.clf'); rel = C.read_relations(f'data/{d}.relations'); Q = biased(P, k)
    o = F.run_dataset(t, R, Q, ang, n, v, seed=s)
    r = dict(dataset=d, variant=v, n=n, seed=s, k=k, updates=o['updates'], wall=o['wall'], ms={a: b * 1e3 for a, b in o['timing'].items()})
    for key in ('final', 'online'):
        et, er, _ = C.relation_errors(t, o[key], rel); r[key] = C.summary(et, er)
    et, er, _ = C.relation_errors(t, Q, rel); r['odometry'] = C.summary(et, er)
    return r

if __name__ == '__main__':
    f = OUT / 'bias.jsonl'; done = set()
    if f.exists():
        for l in open(f): j = json.loads(l); done.add((j['dataset'], j['variant'], j['n'], j['seed'], j['k']))
    todo = [j for j in jobs() if j not in done]; t0 = time.time(); print(len(todo), 'bias jobs', flush=True)
    with Pool(2) as pool, open(f, 'a') as fh:
        for i, r in enumerate(pool.imap_unordered(work, todo), 1):
            fh.write(json.dumps(r) + '\n'); fh.flush()
            print(f"[{i}/{len(todo)} {time.time()-t0:5.0f}s] {r['dataset']} {r['variant']} k={r['k']} s={r['seed']} trans {r['final']['trans_mean']:.3f} odom {r['odometry']['trans_mean']:.3f}", flush=True)
