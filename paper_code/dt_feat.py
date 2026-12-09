"""19-node features for the DT 50 Hz runs (same extractor as the DSO set): 5 kHz -> 1666.7 Hz (FIR, zero phase),
phases R, Y, B as separate samples, five 4096-sample views spread over the 10 s record."""
import numpy as np, pandas as pd
from scipy.signal import decimate
import dso_feat as Fz
Xs = np.load('/home/claude/work/real_X.npy', mmap_mode='r'); Ms = pd.read_csv('/home/claude/work/real_meta.csv')
C = ['healthy', 'brb', 'ber', 'inner', 'outer', 'ball']
idx = Ms.index[(Ms.freq == 50) & Ms.cls.isin(C)]
G, OP, rows = [], [], []
for j in idx:
    for ph in range(3):
        d = decimate(np.asarray(Xs[j, ph], float), 3, ftype='fir', zero_phase=True); offs = np.linspace(0, len(d) - Fz.L, 5).astype(int)
        g, o = [], []
        for off in offs:
            a, a1, f1, fr, s = Fz.analyse(d[off:off + Fz.L]); g.append(a); o.append([a1, f1, fr, s])
        G.append(g); OP.append(o); rows.append(dict(cls=Ms.cls[j], load=int(Ms.load[j]), phase=ph))
np.savez_compressed('dt_feats.npz', G=np.array(G, np.float32), OP=np.array(OP, np.float32)); pd.DataFrame(rows).to_csv('dt_meta.csv', index=False)
print(np.array(G).shape, pd.DataFrame(rows).groupby('cls').size().to_dict())
