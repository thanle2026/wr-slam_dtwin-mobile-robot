"""Full benchmark: every job writes one JSON line to results/runs.jsonl as soon as it finishes,
so the run can be interrupted and resumed (finished jobs are skipped)."""
import json, sys, os, time, itertools
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import carmen as C, rbpf as F
OUT = Path('results'); OUT.mkdir(exist_ok=True); (OUT / 'traj').mkdir(exist_ok=True)
DATASETS = ['intel', 'fr079', 'aces', 'mit-csail']

def jobs():
    J = []
    for s in range(5):
        for n in (10, 30, 50):
            for d in DATASETS: J.append((d, 'matched', n, s))
    for s in range(3):
        for v in ('original', 'modified', 'robust'):
            for n in (10, 30):
                for d in DATASETS: J.append((d, v, n, s))
    for s in range(5):
        for d in DATASETS: J.append((d, 'matched', 5, s))
    return J

_cache = {}
def data(d):
    if d not in _cache:
        _cache[d] = (*C.read_flaser(f'data/{d}.clf'), C.read_relations(f'data/{d}.relations'))
    return _cache[d]

def work(job):
    d, v, n, s = job; t, R, P, ang, rel = data(d)
    o = F.run_dataset(t, R, P, ang, n, v, seed=s)
    r = dict(dataset=d, variant=v, n=n, seed=s, updates=o['updates'], resamples=o['resamples'], wall=o['wall'],
             ms={k: v_ * 1e3 for k, v_ in o['timing'].items()})
    for key in ('final', 'online'):
        et, er, miss = C.relation_errors(t, o[key], rel); r[key] = C.summary(et, er); r[key]['missing'] = miss
    if s == 0 and n in (10, 30) and v in ('matched', 'original'):
        np.savez_compressed(OUT / 'traj' / f'{d}_{v}_N{n}.npz', t=t, final=o['final'], online=o['online'], odom=P,
                            map=o['map'][::2, ::2].astype(np.float16), origin=o['origin'], res=o['res'] * 2)
    return r

if __name__ == '__main__':
    done = set()
    f = OUT / 'runs.jsonl'
    if f.exists():
        for line in open(f): j = json.loads(line); done.add((j['dataset'], j['variant'], j['n'], j['seed']))
    todo = [j for j in jobs() if j not in done]
    print(f'{len(todo)} jobs to run, {len(done)} already done', flush=True); t0 = time.time()
    with Pool(2) as pool, open(f, 'a') as fh:
        for k, r in enumerate(pool.imap_unordered(work, todo), 1):
            fh.write(json.dumps(r) + '\n'); fh.flush()
            print(f"[{k}/{len(todo)} {time.time()-t0:6.0f}s] {r['dataset']:9s} {r['variant']:8s} N={r['n']:2d} s={r['seed']} "
                  f"trans {r['final']['trans_mean']:.3f} m  online {r['online']['trans_mean']:.3f} m  wall {r['wall']:.0f}s", flush=True)
