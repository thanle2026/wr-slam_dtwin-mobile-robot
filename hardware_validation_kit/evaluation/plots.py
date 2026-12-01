"""Figures for evaluate.py."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'savefig.dpi': 300, 'axes.grid': True, 'grid.linewidth': 0.3, 'pdf.fonttype': 42})

def _mark(fig, synthetic):
    if synthetic: fig.text(0.5, 0.5, 'SYNTHETIC TEST DATA', ha='center', va='center', fontsize=28, color='red', alpha=0.25, rotation=20)

def make_all(runs, methods, trajs, S, twins, rtt, floor, out, label, synthetic):
    # ATE per trajectory and method
    fig, axs = plt.subplots(1, max(len(trajs), 1), figsize=(7.2, 2.4), squeeze=False)
    for a, t in zip(axs[0], trajs):
        data = [[r['methods'][m]['ate'] * 100 for r in runs if r['traj'] == t and m in r['methods']] for m in methods]
        a.boxplot(data, showfliers=False); a.set_xticks(range(1, len(methods) + 1))
        a.set_xticklabels([label.get(m, m).replace('$', '').replace('N{=}', 'N=') for m in methods], rotation=60, ha='right', fontsize=6)
        a.set_title(t, fontsize=8); a.set_yscale('log')
    axs[0][0].set_ylabel('ATE RMSE (cm)'); _mark(fig, synthetic)
    fig.tight_layout(); fig.savefig(out / 'fig_ate.pdf', bbox_inches='tight'); plt.close(fig)
    # update time
    fm = [m for m in methods if any('upd_mean' in r['methods'].get(m, {}) for r in runs)]
    if fm:
        fig, a = plt.subplots(figsize=(3.5, 2.2))
        a.bar(range(len(fm)), [S[('all', m, 'upd_mean')]['mean'] for m in fm], yerr=[S[('all', m, 'upd_mean')]['sd'] for m in fm], color='#0072B2')
        a.axhline(1000 / 5.5, color='#D55E00', ls='--', lw=1); a.text(len(fm) - 0.5, 1000 / 5.5, 'scan period', color='#D55E00', fontsize=6, ha='right', va='bottom')
        a.set_xticks(range(len(fm))); a.set_xticklabels([label.get(m, m).replace('$', '').replace('N{=}', 'N=') for m in fm], rotation=45, ha='right', fontsize=6)
        a.set_ylabel('Update time (ms)'); _mark(fig, synthetic); fig.tight_layout(); fig.savefig(out / 'fig_update_time.pdf', bbox_inches='tight'); plt.close(fig)
    # round-trip time
    if rtt is not None and len(rtt):
        fig, a = plt.subplots(figsize=(3.5, 2.2)); a.hist(rtt / 2, bins=60, color='#0072B2')
        a.axvline(1000 / 30, color='#D55E00', ls='--', lw=1); a.set_xlabel('One-way delay = RTT/2 (ms)'); a.set_ylabel('Messages')
        _mark(fig, synthetic); fig.tight_layout(); fig.savefig(out / 'fig_rtt.pdf', bbox_inches='tight'); plt.close(fig)
    # example trajectories (first repetition of each trajectory), aligned to ground truth
    ex = [next((r for r in runs if r['traj'] == t), None) for t in trajs]
    fig, axs = plt.subplots(1, max(len(trajs), 1), figsize=(7.2, 2.6), squeeze=False)
    for a, r in zip(axs[0], ex):
        if r is None: continue
        for s in floor: a.plot(s[[0, 2]], s[[1, 3]], color='#999', lw=0.8)
        a.plot(r['gt'][:, 1], r['gt'][:, 2], 'k--', lw=1, label='ground truth')
        for m in methods:
            d = r['methods'].get(m)
            if not d: continue
            R, t = np.array(d['align'][0]), np.array(d['align'][1]); P = d['est'][:, 1:3] @ R.T + t
            a.plot(P[:, 0], P[:, 1], lw=0.8, label=label.get(m, m))
        a.set_aspect('equal'); a.set_title(r['run'], fontsize=8)
    axs[0][0].legend(fontsize=5, loc='best'); _mark(fig, synthetic)
    fig.tight_layout(); fig.savefig(out / 'fig_trajectories.pdf', bbox_inches='tight'); plt.close(fig)
