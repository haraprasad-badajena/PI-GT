"""DT 50 Hz runs: comparison-method inputs (raw R, log spectrum S, hand-crafted H), 9 views, same order as dt_meta9.csv."""
import numpy as np, pandas as pd
from scipy.signal import decimate
import dso_feat as Fz
Xs = np.load('/home/claude/work/real_X.npy', mmap_mode='r'); Ms = pd.read_csv('/home/claude/work/real_meta.csv')
C = ['healthy', 'brb', 'ber', 'inner', 'outer', 'ball']; idx = Ms.index[(Ms.freq == 50) & Ms.cls.isin(C)]; V = 9; R, S = [], []
for j in idx:
    for ph in range(3):
        d = decimate(np.asarray(Xs[j, ph], float), 3, ftype='fir', zero_phase=True); offs = np.linspace(0, len(d) - Fz.L, V).astype(int); r, s = [], []
        for off in offs: a = Fz.light(d[off:off + Fz.L]); r.append(a[0]); s.append(a[1])
        R.append(r); S.append(s)
np.savez_compressed('dt_spec9.npz', R=np.array(R, np.float32), S=np.array(S, np.float32)); print(np.array(S).shape)
