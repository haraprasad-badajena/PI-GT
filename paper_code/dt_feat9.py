"""DT 50 Hz runs with the 9-view extractor (graph G, operating point OP, hand-crafted H) for DT-augmented PI-GT v5."""
import numpy as np, pandas as pd
from scipy.signal import decimate
import dso_feat as Fz
Xs = np.load('/home/claude/work/real_X.npy', mmap_mode='r'); Ms = pd.read_csv('/home/claude/work/real_meta.csv')
C = ['healthy', 'brb', 'ber', 'inner', 'outer', 'ball']; idx = Ms.index[(Ms.freq == 50) & Ms.cls.isin(C)]; V = 9
G, OP, H, rows = [], [], [], []
for j in idx:
    for ph in range(3):
        d = decimate(np.asarray(Xs[j, ph], float), 3, ftype='fir', zero_phase=True); offs = np.linspace(0, len(d) - Fz.L, V).astype(int); g, o, h = [], [], []
        for off in offs:
            seg = d[off:off + Fz.L]; a, a1, f1, fr, s = Fz.analyse(seg); g.append(a); o.append([a1, f1, fr, s]); h.append(Fz.light(seg)[2])
        G.append(g); OP.append(o); H.append(h); rows.append(dict(cls=Ms.cls[j], load=Ms.load[j], phase=ph))
np.savez_compressed('dt_feats9.npz', G=np.array(G, np.float32), OP=np.array(OP, np.float32), H=np.array(H, np.float32)); pd.DataFrame(rows).to_csv('dt_meta9.csv', index=False)
print(np.array(G).shape)
