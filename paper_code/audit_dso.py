"""Per-fault DT fidelity audit against the DSO recordings (same motor, same 50 Hz supply, same loads).
For each fault and each domain: median change vs healthy at the same load, share of loads with that sign, Wilcoxon p (Bonferroni)."""
import numpy as np, pandas as pd, scipy.stats as st
R = np.load('dso_feats.npz')['G'].mean(1); Mr = pd.read_csv('dso_meta.csv')
D = np.load('dt_feats.npz')['G'].mean(1); Md = pd.read_csv('dt_meta.csv'); keep = Md.phase.values == 0; D = D[keep]; Md = Md[keep].reset_index(drop=True)
FEAT = {'(1-2s)f1': (7, 0), '(1+2s)f1': (7, 1), 'f1-fr': (8, 0), 'f1+fr': (8, 1), 'f1-BPFI': (12, 0), 'f1+BPFI': (12, 1), 'f1-BPFO': (11, 0), 'f1+BPFO': (11, 1),
        'f1-2BSF': (10, 0), 'f1+2BSF': (10, 1), 'H5': (2, 0), 'H7': (3, 0), 'floor@f1': (0, 5), 'slip%': (7, 6)}
SIG = {'brb': ['(1-2s)f1', '(1+2s)f1'], 'ber': ['(1-2s)f1', '(1+2s)f1'], 'inner': ['f1-BPFI', 'f1+BPFI', 'f1-fr', 'f1+fr'], 'outer': ['f1-BPFO', 'f1+BPFO', 'f1-fr', 'f1+fr'], 'ball': ['f1-2BSF', 'f1+2BSF', 'f1-fr', 'f1+fr']}
rows = []
for dom, X, M in [('real', R, Mr), ('dt', D, Md)]:
    df = pd.DataFrame({k: X[:, n, f] for k, (n, f) in FEAT.items()}); df['cls'] = M.cls.values; df['load'] = M.load.values
    H = df[df.cls == 'healthy'].set_index('load')
    for c, feats in SIG.items():
        Xc = df[df.cls == c].set_index('load'); L = Xc.index.intersection(H.index)
        for k in feats:
            d = (Xc.loc[L, k] - H.loc[L, k]).values; med = np.median(d)
            rows.append(dict(dom=dom, fault=c, feature=k, n=len(L), median=med, same_sign=(np.sign(d) == np.sign(med)).mean(), p_bonf=min(1, st.wilcoxon(d).pvalue * 14) if np.abs(d).sum() else 1))
    rows += [dict(dom=dom, fault='healthy', feature=k, n=len(H), median=float(np.median(H[k])), same_sign=np.nan, p_bonf=np.nan) for k in ['H5', 'H7', 'floor@f1', 'slip%']]
A = pd.DataFrame(rows); A.to_csv('audit_dso.csv', index=False)
P = A[A.fault != 'healthy'].pivot_table(index=['fault', 'feature'], columns='dom', values=['median', 'same_sign', 'p_bonf']).round(3)
pd.set_option('display.width', 200); print(P.to_string()); print(A[A.fault == 'healthy'].pivot(index='feature', columns='dom', values='median').round(2))
