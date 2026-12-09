import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 7.5, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
A = pd.read_csv('audit_dso.csv'); A = A[A.fault != 'healthy']
rows = [('brb', '(1-2s)f1', 'BRB  $(1-2s)f_1$'), ('brb', '(1+2s)f1', 'BRB  $(1+2s)f_1$'), ('ber', '(1-2s)f1', 'BER  $(1-2s)f_1$'), ('ber', '(1+2s)f1', 'BER  $(1+2s)f_1$'),
        ('inner', 'f1-fr', 'Inner  $f_1-f_r$'), ('inner', 'f1+fr', 'Inner  $f_1+f_r$'), ('inner', 'f1-BPFI', 'Inner  $|f_1-f_{BPFI}|$'),
        ('outer', 'f1-fr', 'Outer  $f_1-f_r$'), ('outer', 'f1+fr', 'Outer  $f_1+f_r$'), ('outer', 'f1-BPFO', 'Outer  $|f_1-f_{BPFO}|$'),
        ('ball', 'f1-fr', 'Ball  $f_1-f_r$'), ('ball', 'f1-2BSF', 'Ball  $|f_1-2f_{BSF}|$')]
fig, ax = plt.subplots(figsize=(3.45, 3.15)); y = np.arange(len(rows))[::-1]
for yi, (c, f, lab) in zip(y, rows):
    r = A[(A.fault == c) & (A.feature == f)].set_index('dom')
    xr, xd = r.loc['real', 'median'], r.loc['dt', 'median']; sr, sd = r.loc['real', 'p_bonf'] < 0.05, r.loc['dt', 'p_bonf'] < 0.05
    ax.plot([xd, xr], [yi, yi], color='#c8c8c8', lw=1, zorder=1)
    ax.scatter(xr, yi, s=26, color='#2a78d6' if sr else 'white', edgecolor='#2a78d6', lw=1.2, zorder=3)
    ax.scatter(xd, yi, s=26, marker='s', color='#eb6834' if sd else 'white', edgecolor='#eb6834', lw=1.2, zorder=3)
ax.axvline(0, color='#555555', lw=0.7); ax.set_yticks(y, [r[2] for r in rows]); ax.set_xlabel('Change vs. healthy at the same load (dB re $f_1$)')
ax.scatter([], [], s=26, color='#2a78d6', label='Measured (DSO)'); ax.scatter([], [], s=26, marker='s', color='#eb6834', label='Digital twin')
ax.scatter([], [], s=26, color='white', edgecolor='#777777', label='not significant'); ax.legend(frameon=False, fontsize=6.3, loc='lower center', bbox_to_anchor=(0.35, 1.0), ncol=3, handletextpad=0.2, columnspacing=0.8)
ax.grid(axis='x', color='#eeeeee', lw=0.6); plt.tight_layout(); plt.savefig('/home/claude/paper/figures/fig_audit.pdf'); plt.savefig('/home/claude/paper/figures/fig_audit.png', dpi=300); print('ok')
