import sys, json, time, numpy as np
sys.path.insert(0, '.'); import carmen as C, rbpf as F
d, n, variant, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
res = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
t, R, P, ang = C.read_flaser(f'data/{d}.clf'); rel = C.read_relations(f'data/{d}.relations')
out = F.run_dataset(t, R, P, ang, n, variant, seed=seed, res=res)
r = {}
for key in ('final', 'online'):
    et, er, miss = C.relation_errors(t, out[key], rel); r[key] = C.summary(et, er)
print(json.dumps(dict(dataset=d, n=n, variant=variant, seed=seed, res=res, updates=out['updates'], resamples=out['resamples'], wall=round(out['wall'], 1),
      ms={k: round(v * 1e3, 2) for k, v in out['timing'].items()},
      final={k: round(v, 4) for k, v in r['final'].items()}, online={k: round(v, 4) for k, v in r['online'].items()})))
