"""Six-class macro-F1 vs test SNR: (a) trained on clean data, (b) noise-aware training."""
import glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from score_ext import score
D = score(sorted(glob.glob('/home/claude/w3/res_ext_*.jsonl'))); S = ['clean', '40', '30', '20', '10']; xs = np.arange(5)
SHOW = [('pigt5', 'PI-GT (proposed)', 'k', '-', 2.0), ('pigt5dt', 'PI-GT + DT aug.', '0.45', '--', 1.6), ('gt1', 'Graph transformer only', '#1f77b4', '-', 1.0),
        ('bb_gat', 'GAT on physics graph', '#17becf', '-', 1.0), ('ji', 'Ji et al.', '#d62728', '-', 1.0), ('zhang', 'Zhang et al. (CNN)', '#ff7f0e', '-', 1.0),
        ('acgan', 'ACGAN', '#9467bd', '-', 1.0), ('mmhcan', 'MM-HCAN', '#8c564b', '-', 1.0), ('mrfgcn', 'MRF-GCN', '#2ca02c', '-', 1.0)]
plt.rcParams.update({'font.size': 7, 'font.family': 'serif'}); fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.2), sharey=True)
for ax, sp, ttl in [(axs[0], 'load5', '(a) clean training'), (axs[1], 'load5_naug', '(b) noise-aware training')]:
    for m, lab, c, ls, lw in SHOW:
        g = D[(D.split == sp) & (D.method == m)]
        if len(g) == 0: continue
        ax.plot(xs, [g[g.snr == s].T4.mean() * 100 for s in S], ls, color=c, lw=lw, marker='o', ms=2.2, label=lab)
    ax.set_xticks(xs, ['clean', '40', '30', '20', '10']); ax.set_xlabel('Test SNR (dB)'); ax.set_title(ttl, fontsize=7); ax.grid(alpha=0.3); ax.set_ylim(0, 90)
axs[0].set_ylabel('Six-class macro-F1 (%)'); h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, fontsize=5.5, frameon=False); fig.tight_layout(rect=(0, 0.2, 1, 1))
fig.savefig('/home/claude/paper/figures/fig_noise.pdf'); fig.savefig('/home/claude/paper/figures/fig_noise.png', dpi=220)
