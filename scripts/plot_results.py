"""Figures from run logs: confusion matrix, per-class recall, noise robustness and ablation.

  python scripts/plot_results.py confusion results/dataset_a/res_ext_pigt.jsonl --method pigt5 --out figures/confusion.png
  python scripts/plot_results.py perclass results/dataset_a/res_ext_*.jsonl --methods pigt5,pigt5dt,gt1 --out figures/perclass.png
  python scripts/plot_results.py noise results/dataset_a/res_ext_pigt.jsonl results/dataset_a/res_ext_naug.jsonl \\
         --curves "pigt5@load5=PI-GT, clean-trained;pigt5@load5_naug=PI-GT, noise-aware" --out figures/noise.png
  python scripts/plot_results.py ablation results/dataset_a/res_abl.jsonl results/dataset_a/res_ext_b.jsonl --out figures/ablation.png
  python scripts/plot_results.py all          # the four figures of the paper's logs into figures/

Scores follow scripts/score.py (T4 = six-class macro-F1, pooled over the folds of each seed; mean and SD over
seeds). Figures are drawn at IEEE column width (3.5 in).
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from pigt.metrics import CLASSES, LABELS, confusion, score_logs     # noqa: E402

COL = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#000000']   # colour-blind safe
NAMES = {'pigt5': 'PI-GT', 'pigt5dt': 'PI-GT + DT fusion', 'gt1': 'Graph transformer only', 'pigt': 'PI-GT',
         'pigt_dt': 'PI-GT + DT fusion', 'pigt5nr': 'PI-GT, no residual'}
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})


def labels(meta):
    return pd.read_csv(meta).cls.map({c: i for i, c in enumerate(CLASSES)}).values


def save(fig, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out); plt.close(fig); print('->', out)


def plot_confusion(logs, y, method, split, snr, out):
    C = confusion(logs, y, method, split, snr)
    if C.sum() == 0:
        raise SystemExit(f'no complete run of {method} ({split}, {snr}) in the logs')
    R = C / C.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.imshow(R, cmap='Blues', vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f'{100 * R[i, j]:.0f}', ha='center', va='center', fontsize=7, color='white' if R[i, j] > 0.6 else 'black')
    ax.set_xticks(range(6), LABELS, rotation=45, ha='right'); ax.set_yticks(range(6), LABELS)
    ax.set_xlabel('Predicted class'); ax.set_ylabel('True class')
    n_seeds = C.sum() // len(y)
    ax.set_title(f'{NAMES.get(method, method)}: recall per true class (%), {n_seeds} seed(s) pooled', loc='left')
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, out)


def plot_perclass(logs, y, methods, split, out):
    D = score_logs(logs, y)
    D = D[(D.split == split) & (D.snr.astype(str) == 'clean') & D.method.isin(methods)]
    if D.empty:
        raise SystemExit('none of the methods has complete clean runs in the logs')
    rec = D.groupby('method')[[f'rec_{c}' for c in CLASSES]].agg(['mean', 'std'])
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    w = 0.8 / len(methods)
    for k, m in enumerate([m for m in methods if m in rec.index]):
        mu = np.array([rec.loc[m, (f'rec_{c}', 'mean')] for c in CLASSES]) * 100
        sd = np.nan_to_num(np.array([rec.loc[m, (f'rec_{c}', 'std')] for c in CLASSES]) * 100)
        ax.bar(np.arange(6) + (k - (len(methods) - 1) / 2) * w, mu, w, yerr=sd, color=COL[k % len(COL)], label=NAMES.get(m, m),
               error_kw=dict(lw=0.6, capsize=1.5))
    ax.set_xticks(range(6), LABELS); ax.set_ylabel('Recall (%)'); ax.set_ylim(0, 105)
    ax.legend(frameon=False, ncol=min(3, len(methods)), loc='lower left', bbox_to_anchor=(0, 1.0))
    save(fig, out)


def plot_noise(logs, y, curves, out):
    D = score_logs(logs, y)
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    order = ['clean', '40', '30', '20', '10']
    for k, (key, name) in enumerate(curves):
        m, sp = key.split('@')
        g = D[(D.method == m) & (D.split == sp)]
        if g.empty:
            print('no runs for', key); continue
        s = g.groupby(g.snr.astype(str)).T4.agg(['mean', 'std']).reindex(order) * 100
        ax.errorbar(range(len(order)), s['mean'], yerr=s['std'], marker='o', ms=3, lw=1.2, capsize=2, color=COL[k % len(COL)], label=name)
    ax.set_xticks(range(len(order)), ['clean', '40 dB', '30 dB', '20 dB', '10 dB'])
    ax.set_xlabel('Test SNR'); ax.set_ylabel('Six-class macro-F1 (%)'); ax.set_ylim(0, 105)
    ax.axhline(100 / 6, color='0.6', lw=0.6, ls=':'); ax.text(len(order) - 1, 100 / 6 + 1.5, 'chance', ha='right', fontsize=6.5, color='0.4')
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, columnspacing=1.0)
    save(fig, out)


ABLATION = [('abl/P0_graph', 'Physics graph, plain softmax'), ('abl/P1_resid', '+ operating-point residual'),
            ('abl/P2_group', '+ group-first output'), ('abl/P3_supcon', '+ contrastive term'),
            ('abl/P4_views9', '+ nine views'), ('abl/P5_mlp', '+ feature branch'), ('pigt5', '+ three-member ensemble (PI-GT)'),
            ('bb_gcn', 'GCN layers, same graph'), ('bb_cheb', 'ChebNet layers'), ('bb_gat', 'GAT layers'),
            ('bb_gin', 'GIN layers'), ('bb_sage', 'GraphSAGE layers'), ('abl/MLP_only', 'Feature MLP alone')]


def plot_ablation(logs, y, out):
    D = score_logs(logs, y)
    D = D[(D.split == 'load5') & (D.snr.astype(str) == 'clean')]
    rows = [(k, n) for k, n in ABLATION if k in set(D.method)]
    if not rows:
        raise SystemExit('no ablation runs found (give res_abl.jsonl, res_ext_b.jsonl and res_ext_pigt.jsonl)')
    fig, ax = plt.subplots(figsize=(3.5, 0.2 * len(rows) + 0.6))
    for i, (k, n) in enumerate(rows):
        v = D[D.method == k].T4.values * 100
        c = COL[0] if k.startswith('abl/P') or k == 'pigt5' else ('0.45' if k.startswith('bb_') else COL[1])
        ax.scatter(v, np.full(len(v), i), s=9, color=c, alpha=0.6, lw=0)
        ax.plot([v.mean()], [i], marker='|', ms=9, mew=1.6, color=c)
        ax.text(101, i, f'{v.mean():.1f}', va='center', fontsize=6.5)
    ax.set_yticks(range(len(rows)), [n for _, n in rows]); ax.invert_yaxis()
    ax.set_xlabel('Six-class macro-F1 (%); dots: seeds, bar: mean'); ax.set_xlim(50, 100)
    ax.grid(axis='x', color='0.92', lw=0.5)
    save(fig, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kind', choices=['confusion', 'perclass', 'noise', 'ablation', 'all'])
    ap.add_argument('logs', nargs='*')
    ap.add_argument('--meta', default=os.path.join(ROOT, 'data', 'dataset_a', 'meta.csv'))
    ap.add_argument('--method', default='pigt5')
    ap.add_argument('--methods', default='pigt5,pigt5dt,gt1')
    ap.add_argument('--split', default='load5')
    ap.add_argument('--snr', default='clean')
    ap.add_argument('--curves', default='pigt5@load5=PI-GT, clean-trained;pigt5@load5_naug=PI-GT, noise-aware',
                    help='semicolon-separated METHOD@SPLIT=label entries')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    y = labels(a.meta)
    if a.kind == 'all':
        R = os.path.join(ROOT, 'results', 'dataset_a')
        F = os.path.join(ROOT, 'figures')
        plot_confusion([os.path.join(R, 'res_ext_pigt.jsonl')], y, 'pigt5', 'load5', 'clean', os.path.join(F, 'confusion_pigt.png'))
        plot_perclass(sorted(glob.glob(os.path.join(R, 'res_ext_*.jsonl'))), y, ['pigt5', 'pigt5dt', 'gt1'], 'load5', os.path.join(F, 'perclass_recall.png'))
        plot_noise([os.path.join(R, 'res_ext_pigt.jsonl'), os.path.join(R, 'res_ext_pigtdt.jsonl'), os.path.join(R, 'res_ext_naug.jsonl')], y,
                   [('pigt5@load5', 'PI-GT, clean-trained'), ('pigt5dt@load5', 'PI-GT + DT fusion'), ('pigt5@load5_naug', 'PI-GT, noise-aware')],
                   os.path.join(F, 'noise_robustness.png'))
        plot_ablation([os.path.join(R, f) for f in ('res_abl.jsonl', 'res_ext_b.jsonl', 'res_ext_pigt.jsonl')], y, os.path.join(F, 'ablation.png'))
        return
    out = a.out or os.path.join('figures', f'{a.kind}.png')
    if a.kind == 'confusion':
        plot_confusion(a.logs, y, a.method, a.split, a.snr, out)
    elif a.kind == 'perclass':
        plot_perclass(a.logs, y, a.methods.split(','), a.split, out)
    elif a.kind == 'noise':
        plot_noise(a.logs, y, [tuple(c.split('=', 1)) for c in a.curves.split(';') if c], out)
    else:
        plot_ablation(a.logs, y, out)


if __name__ == '__main__':
    main()
