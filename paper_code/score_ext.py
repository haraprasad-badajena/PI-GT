"""Score run_ext.py outputs: T1 rotor diagnosis (bal. acc. healthy/BRB/BER), T2 rotor detection, T3 group
(healthy/rotor/bearing, bal. acc.), T4 six-class macro-F1, six-class accuracy; mean +- std over seeds."""
import json, sys, numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as bacc, f1_score
C = ['healthy', 'brb', 'ber', 'inner', 'outer', 'ball']; M = pd.read_csv('/home/claude/w3/dso_meta.csv'); y = M.cls.map({c: i for i, c in enumerate(C)}).values
T1 = np.array([0, 1, 2, 0, 0, 0]); T2 = np.array([0, 1, 1, 0, 0, 0]); T3 = np.array([0, 1, 1, 2, 2, 2])
NF = lambda s: 1 if s.startswith('extrap') else 5
def score(files):
    P = pd.DataFrame([json.loads(l) for f in files for l in open(f)]); out = []
    for (m, sp, sn, s), g in P.groupby(['method', 'split', 'snr', 'seed']):
        g = g.drop_duplicates('fold', keep='last')
        if g.fold.nunique() < NF(sp): continue
        te = np.concatenate(g.te.values); pr = np.concatenate(g.pred.values); t = y[te]
        r = dict(method=m, split=sp, snr=sn, seed=s, T1=bacc(T1[t], T1[pr]), T2=bacc(T2[t], T2[pr]), T3=bacc(T3[t], T3[pr]), T4=f1_score(t, pr, average='macro'), acc=(t == pr).mean())
        r.update({f'rec_{c}': (pr[t == i] == i).mean() for i, c in enumerate(C)}); out.append(r)
    return pd.DataFrame(out)
if __name__ == '__main__':
    D = score(sys.argv[1:]); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    A = D.groupby(['split', 'snr', 'method']).agg(n=('seed', 'size'), **{f'{k}_{f}': (k, f) for k in ['T1', 'T2', 'T3', 'T4', 'acc'] for f in ['mean', 'std']})
    A.iloc[:, 1:] = A.iloc[:, 1:] * 100; print(A.round(1).to_string())
