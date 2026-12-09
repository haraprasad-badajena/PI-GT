"""Test-time noise robustness: white Gaussian noise added to each harmonised recording at a given SNR (dB re the
recording's total power) before view extraction; same 9 views and the same feature pipeline as dso_feats9.npz."""
import os, sys, numpy as np
from dso_feat import analyse, light, L
snr = float(sys.argv[1]); V = 9
S = np.load('dso_h.npy', allow_pickle=True); D = np.load('dso_feats9.npz')
G = np.zeros((len(S), V, 19, 8), np.float32); OPm = np.zeros((len(S), V, 4), np.float32); Rr = np.zeros((len(S), V, 4000), np.float32)
Sp = np.zeros((len(S), V, 800), np.float32); Hh = np.zeros((len(S), V, 106), np.float32)
for i, x in enumerate(S):
    x = np.asarray(x, float); rng = np.random.default_rng(1000 + i)
    x = x + rng.standard_normal(len(x)) * np.sqrt(np.var(x) / 10 ** (snr / 10))
    offs = np.linspace(0, len(x) - L, V).astype(int)
    for v, o in enumerate(offs):
        seg = x[o:o + L]; G[i, v], a1, f1, fr, s = analyse(seg); OPm[i, v] = [a1, f1, fr, s]; Rr[i, v], Sp[i, v], Hh[i, v] = light(seg)
np.savez_compressed(f'dso_feats9_snr{int(snr)}.npz', G=G, OP=OPm, R=Rr, S=Sp, H=Hh, ref_loads=D['ref_loads'], ref=D['ref'])
print(snr, np.isfinite(G).all())
