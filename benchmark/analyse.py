"""Turn results/runs.jsonl and results/bias.jsonl into the manuscript's tables, figures and number macros.
  python3 analyse.py ../manuscript"""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
import carmen as C
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else '../manuscript'); FIG = OUT / 'figs'; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'lines.linewidth': 1.2, 'legend.frameon': False, 'savefig.dpi': 300,
                     'axes.grid': True, 'grid.linewidth': 0.3, 'grid.color': '#d9d9d9', 'pdf.fonttype': 42})
DS = ['intel', 'fr079', 'aces', 'mit-csail']
KEY = {'intel': 'intel', 'fr079': 'fr', 'aces': 'aces', 'mit-csail': 'csail'}
DSN = {'intel': 'Intel', 'fr079': 'FR079', 'aces': 'ACES', 'mit-csail': 'MIT-CSAIL'}
VAR = ['original', 'modified', 'robust', 'matched']
VN = {'original': 'V0 original', 'modified': 'V1 + sharpened weight, $N_\\mathrm{eff}$', 'robust': 'V2 + tolerant lookup', 'matched': 'V3 + scan matching'}
VC = {'original': '#D55E00', 'modified': '#E69F00', 'robust': '#56B4E9', 'matched': '#0072B2'}
VM = {'original': 'o', 'modified': 's', 'robust': '^', 'matched': 'D'}
# published reference values (Burgard et al., IROS 2009; same relations and metric): trans abs (m), rot abs (deg)
PUB = {'GMapping (50)': {'intel': (0.070, 0.083, 3.0, 5.3), 'fr079': (0.061, 0.044, 0.6, 0.6), 'aces': (0.060, 0.049, 1.2, 1.3), 'mit-csail': (0.049, 0.049, 0.6, 1.2)},
       'Scan matching': {'intel': (0.220, 0.296, 1.7, 4.8), 'fr079': (0.258, 0.427, 1.7, 2.1), 'aces': (0.173, 0.614, 1.2, 1.5), 'mit-csail': (0.106, 0.325, 1.4, 4.5)},
       'Graph mapping': {'intel': (0.031, 0.026, 1.3, 4.7), 'fr079': (0.056, 0.042, 0.6, 0.6), 'aces': (0.044, 0.044, 0.4, 0.4), 'mit-csail': (0.004, 0.009, 0.05, 0.08)}}

runs = [json.loads(l) for l in open('results/runs.jsonl')]
bias = [json.loads(l) for l in open('results/bias.jsonl')] if Path('results/bias.jsonl').exists() else []
odo = {}
for d in DS:
    t, R, P, ang = C.read_flaser(f'data/{d}.clf'); et, er, _ = C.relation_errors(t, P, C.read_relations(f'data/{d}.relations'))
    odo[d] = C.summary(et, er); odo[d]['path'] = float(np.hypot(*np.diff(P[:, :2], axis=0).T).sum()); odo[d]['scans'] = len(t); odo[d]['beams'] = R.shape[1]
    odo[d]['rels'] = len(et)

def sel(d, v, n, key='final', field='trans_mean'):
    return np.array([r[key][field] for r in runs if r['dataset'] == d and r['variant'] == v and r['n'] == n])
def ms(d, v, n):
    rr = [r for r in runs if r['dataset'] == d and r['variant'] == v and r['n'] == n]
    return {k: float(np.mean([r['ms'][k] for r in rr])) for k in rr[0]['ms']} if rr else None
Ns = sorted({r['n'] for r in runs})

M = {}                                                   # macros
W = {5: 'five', 10: 'ten', 30: 'thirty', 50: 'fifty'}
def put(name, val): M[name] = val
def f2(x, d=3): return f'{x:.{d}f}'
# ---------------------------------------------------------------- main table
lines = []
cols = [('original', 30), ('modified', 30), ('robust', 30), ('matched', 10), ('matched', 30), ('matched', 50)]
for d in DS:
    cells = [f"{odo[d]['trans_mean']:.2f}"]
    best = min([sel(d, v, n).mean() for v, n in cols if len(sel(d, v, n))] or [np.inf])
    for v, n in cols:
        x = sel(d, v, n)
        if len(x) == 0: cells.append('--'); continue
        s = f"{x.mean():.2f}" if v != 'matched' else f"{x.mean():.3f}" + (f" ({x.std(ddof=1):.3f})" if len(x) > 1 else '')
        cells.append(f"\\textbf{{{s}}}" if np.isclose(x.mean(), best) else s)
    for p in ('GMapping (50)', 'Graph mapping'): cells.append(f"{PUB[p][d][0]:.3f}")
    lines.append(f"{DSN[d]} & " + ' & '.join(cells) + r' \\')
(OUT / 'tab_bench_trans.tex').write_text(
    '\\begin{tabular}{@{}lccccccc|cc@{}}\n\\toprule\n'
    ' & & \\multicolumn{3}{c}{$N=30$} & \\multicolumn{3}{c|}{V3 (scan matching)} & \\multicolumn{2}{c}{Published \\cite{burgard2009}}\\\\\n'
    '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-10}\n'
    'Dataset & Odometry & V0 & V1 & V2 & $N=10$ & $N=30$ & $N=50$ & GMapping & Graph \\\\\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
lines = []
for d in DS:
    cells = [f"{odo[d]['rot_mean_deg']:.1f}"]
    for v, n in cols:
        x = sel(d, v, n, field='rot_mean_deg'); cells.append('--' if len(x) == 0 else f"{x.mean():.2f}")
    for p in ('GMapping (50)', 'Graph mapping'): cells.append(f"{PUB[p][d][2]:.2f}")
    lines.append(f"{DSN[d]} & " + ' & '.join(cells) + r' \\')
(OUT / 'tab_bench_rot.tex').write_text(
    '\\begin{tabular}{@{}lccccccc|cc@{}}\n\\toprule\n'
    'Dataset & Odometry & V0 & V1 & V2 & V3, 10 & V3, 30 & V3, 50 & GMapping & Graph \\\\\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
# datasets table
rows = [f"{DSN[d]} & {odo[d]['scans']} & {odo[d]['beams']} & {odo[d]['path']:.0f} & {odo[d]['rels']} & {odo[d]['trans_mean']:.2f} & {odo[d]['rot_mean_deg']:.1f} \\\\" for d in DS]
(OUT / 'tab_datasets.tex').write_text('\\begin{tabular}{@{}lrrrrcc@{}}\n\\toprule\nDataset & Scans & Beams & Path (m) & Relations & Odom.\\ trans.\\ (m) & Odom.\\ rot.\\ (deg) \\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
# timing table: per update, averaged over datasets
trow = []
for v in VAR:
    for n in (10, 30):
        T = [ms(d, v, n) for d in DS if ms(d, v, n)]
        if not T: continue
        m = {k: np.mean([t[k] for t in T]) for k in T[0]}; tot = sum(m.values())
        trow.append(f"{VN[v].split(' ')[0]} & {n} & {m['sample']:.2f} & {m['match']:.1f} & {m['weight']:.2f} & {m['map']:.1f} & {m['resample']:.1f} & {tot:.1f} \\\\")
        put(f'ms{v}{"ten" if n == 10 else "thirty"}', f'{tot:.0f}')
        if v == 'matched': put(f'budget{"ten" if n == 10 else "thirty"}', f'{182.0 / tot:.1f}')
(OUT / 'tab_time.tex').write_text('\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\nVariant & $N$ & Sample & Match & Weight & Map & Resample & Total \\\\\n\\midrule\n' + '\n'.join(trow) + '\n\\bottomrule\n\\end{tabular}\n')
# ---------------------------------------------------------------- statistics
def paired(v1, n1, v2, n2):
    a, b = [], []
    for r in runs:
        if r['variant'] == v1 and r['n'] == n1:
            o = [q for q in runs if q['variant'] == v2 and q['n'] == n2 and q['dataset'] == r['dataset'] and q['seed'] == r['seed']]
            if o: a.append(r['final']['trans_mean']); b.append(o[0]['final']['trans_mean'])
    if len(a) < 6: return None
    w = stats.wilcoxon(a, b); return dict(n=len(a), p=float(w.pvalue), better=int(np.sum(np.array(b) < np.array(a))))
tests = {'VonevsVzero': paired('original', 30, 'modified', 30), 'VtwovsVone': paired('modified', 30, 'robust', 30),
         'VthreevsVtwo': paired('robust', 30, 'matched', 30), 'VthreevsVzero': paired('original', 30, 'matched', 30),
         'VthreeNthirtyvsNten': paired('matched', 10, 'matched', 30), 'VthreeNfiftyvsNthirty': paired('matched', 30, 'matched', 50)}
for k, t in tests.items():
    if t: put(f'p{k}', f"{t['p']:.2g}"); put(f'n{k}', str(t['n'])); put(f'b{k}', str(t['better']))
for d in DS:
    key = KEY[d]
    put(f'odo{key}', f2(odo[d]['trans_mean'], 2))
    for v, n in cols:
        x = sel(d, v, n)
        if len(x): put(f'{v}{key}{W[n]}', f2(x.mean()))
    for n in Ns:
        x = sel(d, 'matched', n)
        if len(x):
            put(f'medseed{key}{W[n]}', f2(np.median(x))); put(f'minseed{key}{W[n]}', f2(x.min())); put(f'maxseed{key}{W[n]}', f2(x.max()))
            put(f'nseed{key}{W[n]}', str(len(x)))
        x = sel(d, 'matched', n, 'online')
        if len(x): put(f'online{key}{W[n]}', f2(x.mean()))
put('nruns', str(len(runs)))
# V3 N=10 vs V0 N=30: cheaper and better?
wins = 0; tot = 0
for d in DS:
    a, b = sel(d, 'matched', 10), sel(d, 'original', 30)
    if len(a) and len(b): tot += 1; wins += int(np.median(a) < np.median(b))
put('cheapwins', str(wins)); put('cheaptot', str(tot))
put('gmapratiointel', f"{np.median(sel('intel', 'matched', 30)) / PUB['GMapping (50)']['intel'][0]:.1f}" if len(sel('intel', 'matched', 30)) else '--')
for d in DS:
    x = sel(d, 'matched', 30)
    if len(x): put(f'ratio{KEY[d]}', f"{np.median(x) / PUB['GMapping (50)'][d][0]:.1f}")
    x = sel(d, 'matched', 30, 'online')
    if len(x): put(f'onlinemed{KEY[d]}', f2(np.median(x))); put('nbias', str(len(bias)))
# ---------------------------------------------------------------- figure: error vs N
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=False)
for a, d in zip(axs, DS):
    for v in VAR:
        nn = [n for n in Ns if len(sel(d, v, n))]
        if not nn: continue
        mu = [sel(d, v, n).mean() for n in nn]; lo = [sel(d, v, n).min() for n in nn]; hi = [sel(d, v, n).max() for n in nn]
        a.errorbar(nn, mu, yerr=[np.subtract(mu, lo), np.subtract(hi, mu)], color=VC[v], marker=VM[v], ms=3, capsize=1.5, lw=1, label=VN[v])
    a.axhline(odo[d]['trans_mean'], color='#555', ls=':', lw=1, label='odometry')
    a.axhline(PUB['GMapping (50)'][d][0], color='#009E73', ls='--', lw=1, label='GMapping, 50 particles [pub.]')
    a.set_yscale('log'); a.set_xscale('log'); a.set_xticks([5, 10, 30, 50]); a.set_xticklabels(['5', '10', '30', '50']); a.minorticks_off()
    a.set_title(DSN[d], fontsize=8); a.set_xlabel('Particles $N$')
axs[0].set_ylabel('Mean translational error (m)')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, loc='upper center', fontsize=6.5, bbox_to_anchor=(0.5, 1.12))
fig.tight_layout(w_pad=0.5); fig.savefig(FIG / 'fig_bench_N.pdf', bbox_inches='tight'); plt.close(fig)
# ---------------------------------------------------------------- figure: trade-off
fig, a = plt.subplots(figsize=(4.2, 2.6))
mk = {'intel': 'o', 'fr079': 's', 'aces': '^', 'mit-csail': 'D'}
for d in DS:
    for v in VAR:
        for n in Ns:
            x = sel(d, v, n)
            if len(x) == 0: continue
            m = ms(d, v, n); a.scatter(sum(m.values()), x.mean() / PUB['GMapping (50)'][d][0], color=VC[v], marker=mk[d], s=10 + n / 2, alpha=0.85, lw=0)
a.axhline(1, color='#009E73', ls='--', lw=1); a.text(1.05, 1.08, 'GMapping, 50 particles', fontsize=6, color='#009E73', transform=a.get_yaxis_transform())
a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel('Time per filter update (ms, workstation, 1 core)'); a.set_ylabel('Error / GMapping error')
from matplotlib.lines import Line2D
hv = [Line2D([], [], color=VC[v], marker='o', ls='', ms=4, label=VN[v].split(' ')[0]) for v in VAR]
hd = [Line2D([], [], color='#555', marker=mk[d], ls='', ms=4, label=DSN[d]) for d in DS]
a.legend(handles=hv + hd, fontsize=6, ncol=1, loc='upper left', bbox_to_anchor=(1.01, 1.0))
fig.tight_layout(); fig.savefig(FIG / 'fig_tradeoff.pdf', bbox_inches='tight'); plt.close(fig)
# ---------------------------------------------------------------- figure: maps
pairs = [(d, v) for d in ('intel', 'fr079') for v in ('original', 'matched') if (Path('results/traj') / f'{d}_{v}_N30.npz').exists()]
if pairs:
    fig, axs = plt.subplots(1, len(pairs), figsize=(7.2, 2.3))
    axs = np.atleast_1d(axs)
    for a, (d, v) in zip(axs, pairs):
        z = np.load(Path('results/traj') / f'{d}_{v}_N30.npz'); m = z['map'].astype(np.float32)
        p = 1 - 1 / (1 + np.exp(m)); ox, oy = z['origin']; r = float(z['res'])
        known = np.abs(m) > 0.05; ys, xs = np.nonzero(known)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        img = np.full(p.shape, 0.82); img[p < 0.35] = 1.0; img[p > 0.65] = 0.0
        a.imshow(img[y0:y1 + 1, x0:x1 + 1], cmap='gray', vmin=0, vmax=1, origin='lower', interpolation='nearest',
                 extent=(ox + x0 * r, ox + (x1 + 1) * r, oy + y0 * r, oy + (y1 + 1) * r))
        rel = C.read_relations(f'data/{d}.relations'); et, _, _ = C.relation_errors(z['t'], z['final'], rel)
        a.set_title(f"{DSN[d]}, {VN[v].split(' ')[0]}, $N=30$, seed 0\nmean error {et.mean():.2f} m", fontsize=7)
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.tight_layout(w_pad=0.3); fig.savefig(FIG / 'fig_bench_maps.pdf', bbox_inches='tight', dpi=250); plt.close(fig)
# ---------------------------------------------------------------- bias experiment
if bias:
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.1))
    brow = []
    for a, d in zip(axs, ('aces', 'mit-csail')):
        ks = [1.0, 1.5, 2.0]
        for v in ('original', 'modified', 'matched'):
            mu, lo, hi = [], [], []
            for k in ks:
                x = sel(d, v, 30) if k == 1.0 else np.array([r['final']['trans_mean'] for r in bias if r['dataset'] == d and r['variant'] == v and r['k'] == k])
                if len(x) == 0: mu.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
                mu.append(x.mean()); lo.append(x.min()); hi.append(x.max())
            a.errorbar(ks, mu, yerr=[np.subtract(mu, lo), np.subtract(hi, mu)], color=VC[v], marker=VM[v], ms=3, capsize=2, label=VN[v])
            brow.append((d, v, mu))
        oo = [odo[d]['trans_mean']] + [np.mean([r['odometry']['trans_mean'] for r in bias if r['dataset'] == d and r['k'] == k]) for k in ks[1:]]
        a.plot(ks, oo, color='#555', ls=':', marker='x', label='odometry'); brow.append((d, 'odometry', oo))
        a.set_yscale('log'); a.set_xticks(ks); a.set_xlabel('Yaw-rate scale error $k$ of odometry'); a.set_title(DSN[d], fontsize=8)
        from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
        a.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5])); a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
        a.yaxis.set_minor_locator(NullLocator())
    axs[0].set_ylabel('Mean translational error (m)')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, ncol=4, loc='upper center', fontsize=6.5, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(); fig.savefig(FIG / 'fig_bias.pdf', bbox_inches='tight'); plt.close(fig)
    for d, v, mu in brow:
        for k, x in zip(('one', 'onefive', 'two'), mu):
            if np.isfinite(x): put(f"bias{KEY[d]}{v}{k}", f2(x, 2))

# ---------------------------------------------------------------- local vs global error (seed-0 runs with stored trajectories)
loc = []
for d in DS:
    rel = C.read_relations(f'data/{d}.relations'); cells = []
    for v, n in (('original', 30), ('matched', 10), ('matched', 30)):
        fz = Path('results/traj') / f'{d}_{v}_N{n}.npz'
        if not fz.exists(): cells += ['--'] * 3; continue
        z = np.load(fz); et, er, _ = C.relation_errors(z['t'], z['final'], rel)
        cells += [f'{np.median(et):.3f}', f'{et.mean():.3f}', f'{100 * (et > 1).mean():.1f}']
        put(f'med{KEY[d]}{v}{W[n]}', f'{np.median(et):.3f}'); put(f'gtone{KEY[d]}{v}{W[n]}', f'{100 * (et > 1).mean():.1f}')
    loc.append(f"{DSN[d]} & " + ' & '.join(cells) + f" & {PUB['GMapping (50)'][d][0]:.3f} \\\\")
(OUT / 'tab_local.tex').write_text('\\begin{tabular}{@{}lccccccccc|c@{}}\n\\toprule\n'
    ' & \\multicolumn{3}{c}{V0, $N=30$} & \\multicolumn{3}{c}{V3, $N=10$} & \\multicolumn{3}{c|}{V3, $N=30$} & GMapping\\\\\n'
    '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n'
    'Dataset & median & mean & $>$\\SI{1}{\\metre} (\\%) & median & mean & $>$\\SI{1}{\\metre} (\\%) & median & mean & $>$\\SI{1}{\\metre} (\\%) & mean \\\\\n\\midrule\n'
    + '\n'.join(loc) + '\n\\bottomrule\n\\end{tabular}\n')
# ---------------------------------------------------------------- macros
(OUT / 'bench_macros.tex').write_text('% generated by benchmark/analyse.py\n' + '\n'.join(f'\\newcommand{{\\B{k}}}{{{v}}}' for k, v in M.items()) + '\n')
json.dump(dict(macros=M, tests=tests, odometry=odo), open(OUT / 'bench_summary.json', 'w'), indent=1)
print(f'{len(runs)} runs, {len(bias)} bias runs'); print(json.dumps(tests, indent=0))
