import sys, json, numpy as np
sys.path.insert(0, '.'); import carmen as C, rbpf as F, run_bias as RB
d, k, stt, v = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
t, R, P, ang = C.read_flaser(f'data/{d}.clf'); rel = C.read_relations(f'data/{d}.relations'); Q = RB.biased(P, k)
o = F.run_dataset(t, R, Q, ang, 30, v, seed=0, noise=(0.2, 0.2, 0.2, stt))
et, er, _ = C.relation_errors(t, o['final'], rel)
print(json.dumps(dict(dataset=d, k=k, stt=stt, variant=v, trans=round(float(et.mean()), 3), median=round(float(np.median(et)), 3), rot=round(float(np.degrees(er).mean()), 2), wall=round(o['wall']))))
