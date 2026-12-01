import sys, json, numpy as np
sys.path.insert(0, '.'); import carmen as C, rbpf as F
d, n, rmax = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
t, R, P, ang = C.read_flaser(f'data/{d}.clf'); rel = C.read_relations(f'data/{d}.relations')
o = F.run_dataset(t, R, P, ang, n, 'matched', seed=0, rmax_use=rmax)
et, er, _ = C.relation_errors(t, o['final'], rel); s = C.summary(et, er)
et2, er2, _ = C.relation_errors(t, o['online'], rel)
print(json.dumps(dict(dataset=d, n=n, rmax=rmax, final=round(s['trans_mean'], 3), online=round(float(et2.mean()), 3), rot=round(s['rot_mean_deg'], 2), wall=round(o['wall']), ms={k: round(v * 1e3, 1) for k, v in o['timing'].items()})))
