"""Scores of the paper (Section IV-B): four tasks derived from the six-class predictions.

  T1  rotor-fault diagnosis (none, BRB, BER), balanced accuracy
  T2  rotor-fault detection (rotor fault or not), balanced accuracy
  T3  fault group (healthy, rotor, bearing), balanced accuracy
  T4  six-class diagnosis, macro-F1
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as bacc, confusion_matrix, f1_score

CLASSES = ['healthy', 'brb', 'ber', 'inner', 'outer', 'ball']
LABELS = ['Healthy', 'BRB', 'BER', 'Inner', 'Outer', 'Ball']
T1 = np.array([0, 1, 2, 0, 0, 0])
T2 = np.array([0, 1, 1, 0, 0, 0])
T3 = np.array([0, 1, 1, 2, 2, 2])


def task_scores(t, p):
    """All task scores of one set of true / predicted six-class labels."""
    t, p = np.asarray(t), np.asarray(p)
    r = dict(T1=bacc(T1[t], T1[p]), T2=bacc(T2[t], T2[p]), T3=bacc(T3[t], T3[p]),
             T4=f1_score(t, p, average='macro', labels=range(6)), acc=float((t == p).mean()))
    r.update({f'rec_{c}': float((p[t == i] == i).mean()) for i, c in enumerate(CLASSES) if (t == i).any()})
    return r


def load_logs(files):
    """Run logs (JSON lines) as one DataFrame with method, split, snr, seed, fold, te, pred."""
    P = pd.DataFrame([json.loads(l) for f in files for l in open(f)])
    for col, default in [('split', 'load5'), ('snr', 'clean'), ('ablation', '')]:   # ablation logs have no split/snr
        P[col] = P[col].fillna(default) if col in P else default
    P['method'] = np.where(P['ablation'] != '', P['method'] + '/' + P['ablation'], P['method'])
    return P


def n_folds(split):
    return 1 if str(split).startswith('extrap') else 5


def pooled(P, y):
    """Per (method, split, snr, seed): pooled true and predicted labels over all folds (complete runs only)."""
    for (m, sp, sn, s), g in P.groupby(['method', 'split', 'snr', 'seed']):
        g = g.drop_duplicates('fold', keep='last')
        if g.fold.nunique() < n_folds(sp):
            continue
        te = np.concatenate(g.te.values)
        yield (m, sp, sn, s), y[te], np.concatenate(g.pred.values)


def score_logs(files, y):
    rows = []
    for (m, sp, sn, s), t, p in pooled(load_logs(files), y):
        rows.append(dict(method=m, split=sp, snr=sn, seed=s, **task_scores(t, p)))
    return pd.DataFrame(rows)


def confusion(files, y, method, split='load5', snr='clean'):
    """Confusion matrix (rows: true class) summed over seeds."""
    C = np.zeros((6, 6), int)
    for (m, sp, sn, s), t, p in pooled(load_logs(files), y):
        if m == method and sp == split and str(sn) == str(snr):
            C += confusion_matrix(t, p, labels=range(6))
    return C
