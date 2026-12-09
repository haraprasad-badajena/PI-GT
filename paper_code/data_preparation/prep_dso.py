"""Harmonise DSO recordings: trim trailing blanks, keep the longest valid segment, re-quantise every file to the
coarsest grid in the set (Ch 2 healthy, 8.04 mV) so that quantisation noise cannot identify the class."""
import numpy as np, pandas as pd
X = np.load('dso_X.npy').astype(float); M = pd.read_csv('dso_meta.csv'); Q = pd.read_csv('dso_quality.csv')
QSTEP = float(Q[Q.cls == 'healthy'].q_step_mV.median()) * 1e-3
segs = []
for i in range(len(X)):
    x = X[i]; v = ~np.isnan(x); best, s = (0, 0), None
    for k, b in enumerate(np.r_[v, False]):
        if b and s is None: s = k
        if not b and s is not None:
            if k - s > best[1] - best[0]: best = (k, k) if False else (s, k)
            s = None
    seg = x[best[0]:best[1]]; seg = np.round(seg / QSTEP) * QSTEP; segs.append(seg.astype(np.float32))
L = np.array([len(s) for s in segs]); M['valid_n'] = L; M.to_csv('dso_meta.csv', index=False)
np.save('dso_segs.npy', np.array(segs, dtype=object), allow_pickle=True); print('qstep %.4f V' % QSTEP, 'valid s min/median', L.min() / 1e4, np.median(L) / 1e4)
