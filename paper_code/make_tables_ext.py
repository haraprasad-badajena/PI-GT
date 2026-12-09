"""LaTeX tables for the extended benchmark (reads every res_ext_*.jsonl present)."""
import glob, numpy as np, pandas as pd, torch
from score_ext import score
D = score(sorted(glob.glob('/home/claude/w3/res_ext_*.jsonl')))
INFO = {  # key: (label, family, venue)
    'chen': ('Chen et al.~\\cite{chen2025dtitsc}', 'DT', 'Energies 2025'), 'ji': ('Ji et al.~\\cite{ji2025sim2real}', 'DT', 'SDEMPED 2025'),
    'zhang': ('Zhang et al.~\\cite{zhang2025dtitsc}', 'DT', 'MST 2025'),
    'plavos': ('Plavos et al.~\\cite{plavos2026gcn}', 'GNN', 'TIA 2026'), 'gnnase': ('GNN-ASE~\\cite{bentrad2025gnnase}', 'GNN', 'arXiv 2025'),
    'mrfgcn': ('MRF-GCN~\\cite{li2021mrfgcn}', 'GNN', 'TIE 2021'), 'dagcn': ('DAGCN$^\\dagger$~\\cite{li2021dagcn}', 'GNN', 'TIM 2021'),
    'chebgat': ('ChebNet-GAT~\\cite{liao2024chebgat}', 'GNN', 'Appl. Sci. 2024'), 'resgcn': ('Res-GCN~\\cite{sun2025resgcn}', 'GNN', 'EMC 2025'),
    'mmhcan': ('MM-HCAN~\\cite{ali2025mmhcan}', 'GNN', 'arXiv 2025'),
    'acgan': ('ACGAN~\\cite{shao2019acgan}', 'GAN', 'Comput. Ind. 2019'), 'wgangp': ('cWGAN-GP~\\cite{jalayer2022wgangp}', 'GAN', 'Machines 2022'),
    'fsgan': ('Few-shot GAN~\\cite{ren2023fsgan}', 'GAN', 'TIM 2023'), 'cyclegan': ('CycleGAN sim$\\to$real~\\cite{dimaggio2023cyclegan}', 'GAN', 'Appl. Sci. 2023'),
    'gt1': ('Graph transformer (PI-GT branch, single model)', 'BB', ''), 'pigt5': ('\\textbf{PI-GT (proposed)}', 'Ours', ''), 'pigt5dt': ('\\textbf{PI-GT + DT augmentation}', 'Ours', ''), 'pigt5nr': ('PI-GT without operating-point residual', 'Ours', ''),
    **{f'bb_{k}': (f'{v} on physics graph', 'BB', '') for k, v in [('gcn', 'GCN'), ('cheb', 'ChebNet'), ('gat', 'GAT'), ('gin', 'GIN'), ('sage', 'GraphSAGE')]},
}
ORDER = ['chen', 'ji', 'zhang', 'plavos', 'gnnase', 'mrfgcn', 'dagcn', 'chebgat', 'resgcn', 'mmhcan', 'acgan', 'wgangp', 'fsgan', 'cyclegan', 'pigt5', 'pigt5dt', 'pigt5nr']
def ms(g, k): v = g[k] * 100; return f'{v.mean():.1f}' + (f'$\\pm${v.std():.1f}' if len(v) > 1 else '')

def main_table():
    rows = []; G = D[(D.split == 'load5') & (D.snr == 'clean')]
    for m in [o for o in ORDER if o != 'pigt5nr']:
        g = G[G.method == m]
        if len(g) == 0: continue
        lab, fam, ven = INFO[m]; rows.append(f'{lab} & {fam} & ' + ' & '.join(ms(g, k) for k in ['T1', 'T2', 'T3', 'T4', 'acc']) + f' & {len(g)} \\\\')
    return '\n'.join(rows)

def noise_table(split='load5'):
    rows = []; G = D[D.split.isin([split, split + '_naug'])]
    for sp in [split, split + '_naug']:
        for m in [o for o in ORDER if o not in ('pigt5nr', 'gnnase')]:
            g = G[(G.method == m) & (G.split == sp)]
            if len(g) == 0: continue
            cells = [ms(g[g.snr == s], 'T4') if (g.snr == s).any() else '--' for s in ['clean', '40', '30', '20', '10']]
            rows.append(f"{INFO[m][0]}{' (noise-aware)' if sp.endswith('naug') else ''} & " + ' & '.join(cells) + ' \\\\')
    return '\n'.join(rows)

def proto_table():
    rows = []; G = D[D.snr == 'clean']
    for m in ORDER:
        cells = []
        for sp in ['load5', 'extrap_lh', 'extrap_hl', 'few6', 'few3']:
            g = G[(G.method == m) & (G.split == sp)]; cells.append(ms(g, 'T4') if len(g) else '--')
        if any(c != '--' for c in cells[1:]): rows.append(f'{INFO[m][0]} & ' + ' & '.join(cells) + ' \\\\')
    return '\n'.join(rows)

def backbone_table():
    rows = []; G = D[(D.split == 'load5') & (D.snr == 'clean')]
    for m in [k for k in INFO if k.startswith('bb_')] + ['gt1', 'pigt5']:
        g = G[G.method == m]
        if len(g): rows.append(f'{INFO[m][0]} & ' + ' & '.join(ms(g, k) for k in ['T1', 'T2', 'T3', 'T4']) + ' \\\\')
    return '\n'.join(rows)

if __name__ == '__main__':
    for name, f in [('MAIN', main_table), ('NOISE', noise_table), ('PROTO', proto_table), ('BACKBONE', backbone_table)]:
        print(f'%% ---- {name} ----'); print(f())
