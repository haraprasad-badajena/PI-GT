"""Score run logs (JSON lines with te / pred per seed and fold) with the four tasks of the paper.

  T1  rotor-fault diagnosis (none, BRB, BER), balanced accuracy
  T2  rotor-fault detection (rotor fault or not), balanced accuracy
  T3  fault group (healthy, rotor, bearing), balanced accuracy
  T4  six-class diagnosis, macro-F1
  acc six-class accuracy; rec_<class> per-class recall
Each metric is computed on the pooled test predictions of one seed (all folds), then averaged over seeds
(mean and SD, in %).

  python scripts/score.py results/dataset_a/res_ext_pigt.jsonl
  python scripts/score.py results/dataset_a/*.jsonl --per-seed per_seed.csv
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as bacc, f1_score

CLASSES = ['healthy', 'brb', 'ber', 'inner', 'outer', 'ball']
T1 = np.array([0, 1, 2, 0, 0, 0]); T2 = np.array([0, 1, 1, 0, 0, 0]); T3 = np.array([0, 1, 1, 2, 2, 2])


def n_folds(split):
    return 1 if split.startswith('extrap') else 5


def score(files, y):
    rows = [json.loads(l) for f in files for l in open(f)]
    P = pd.DataFrame(rows)
    for col, default in [('split', 'load5'), ('snr', 'clean'), ('ablation', '')]:   # ablation logs have no split/snr
        P[col] = P[col].fillna(default) if col in P else default
    P['method'] = np.where(P['ablation'] != '', P['method'] + '/' + P['ablation'], P['method'])
    out = []
    for (m, sp, sn, s), g in P.groupby(['method', 'split', 'snr', 'seed']):
        g = g.drop_duplicates('fold', keep='last')
        if g.fold.nunique() < n_folds(sp):
            continue
        te = np.concatenate(g.te.values); pr = np.concatenate(g.pred.values); t = y[te]
        r = dict(method=m, split=sp, snr=sn, seed=s, T1=bacc(T1[t], T1[pr]), T2=bacc(T2[t], T2[pr]), T3=bacc(T3[t], T3[pr]),
                 T4=f1_score(t, pr, average='macro'), acc=(t == pr).mean())
        r.update({f'rec_{c}': (pr[t == i] == i).mean() for i, c in enumerate(CLASSES)})
        out.append(r)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--meta', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'dataset_a', 'meta.csv'))
    ap.add_argument('--per-seed', default='', help='also write the per-seed scores to this CSV')
    a = ap.parse_args()
    y = pd.read_csv(a.meta).cls.map({c: i for i, c in enumerate(CLASSES)}).values
    D = score(a.logs, y)
    if a.per_seed:
        D.to_csv(a.per_seed, index=False)
    agg = {f'{k}_{f}': (k, f) for k in ['T1', 'T2', 'T3', 'T4', 'acc'] for f in ['mean', 'std']}
    A = D.groupby(['split', 'snr', 'method']).agg(seeds=('seed', 'size'), **agg)
    A.iloc[:, 1:] = A.iloc[:, 1:] * 100
    pd.set_option('display.width', 200); pd.set_option('display.max_rows', 500)
    print(A.round(1).to_string())


if __name__ == '__main__':
    main()
