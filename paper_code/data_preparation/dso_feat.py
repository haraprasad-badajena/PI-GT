"""Features for the harmonised DSO set (fs = 1666.7 Hz, 8.04 mV grid). Five 4096-sample (2.46 s) views per
recording, identical length for every file. Graph: 19 physics nodes x 8 scale-free features (dB re fitted f1).
Also the comparison-method inputs (raw 4000, spectrum 0-500 Hz on 800 bins, 6 stats + 100 band energies) and the
DT healthy reference (Chen et al.)."""
import numpy as np, pandas as pd
from scipy.signal import decimate
from scipy.stats import kurtosis, skew
import os
FS = 1e4 / 6; L = 4096; NF = 1 << 15; V = int(os.environ.get('NVIEW', '5'))
FACT = {'FTF': 0.3805, '2BSF': 3.936, 'BPFO': 3.042, 'BPFI': 4.9575}
HARM = [1, 3, 5, 7, 9, 11, 13]; BANDS = [(2, 50), (50, 100), (100, 200), (200, 350), (350, 500), (500, 650)]
f = np.fft.rfftfreq(NF, 1 / FS); w = np.hanning(L); t = np.arange(L) / FS

def analyse(x):
    x = np.asarray(x, float); x = x - x.mean(); P0 = np.abs(np.fft.rfft(x * w, NF)); f1 = f[np.argmax(P0 * ((f > 45) & (f < 55)))]
    cols = []
    for h in HARM: cols += [np.cos(2 * np.pi * h * f1 * t), np.sin(2 * np.pi * h * f1 * t)]
    A = np.stack(cols, 1); c, *_ = np.linalg.lstsq(A, x, rcond=None); amp = np.hypot(c[0::2], c[1::2]); r = x - A @ c
    R = 10 * np.log10(np.abs(np.fft.rfft(r * w, NF)) ** 2 / (amp[0] * w.sum() / 2) ** 2 + 1e-18)
    lv = lambda q, tol=0.25: R[np.abs(f - abs(q)) <= tol].max() if abs(q) < FS / 2 - 1 else -120.0
    fl = lambda q: np.median(R[np.abs(f - abs(q)) <= 5]) if abs(q) < FS / 2 - 6 else -120.0
    cand = np.arange(22.5, 24.99, 0.02); fr = cand[int(np.argmax([lv(f1 - q) + lv(f1 + q) for q in cand]))]; s = 1 - 2 * fr / f1
    nodes = []
    for i, h in enumerate(HARM):                               # harmonic nodes
        hf = h * f1; a = 0.0 if h == 1 else 20 * np.log10(amp[i] / amp[0])
        nodes.append([a, lv(hf - 2 * s * f1), lv(hf + 2 * s * f1), lv(hf - fr), lv(hf + fr), fl(hf), lv(hf - 2 * s * f1) - fl(hf), lv(hf + 2 * s * f1) - fl(hf)])
    nodes.append([lv((1 - 2 * s) * f1), lv((1 + 2 * s) * f1), lv((1 - 4 * s) * f1), lv((1 + 4 * s) * f1),
                  lv((1 - 2 * s) * f1) - fl(f1), lv((1 + 2 * s) * f1) - fl(f1), 100 * s, fr / 25])          # rotor node
    nodes.append([lv(f1 - fr), lv(f1 + fr), lv(f1 - 2 * fr), lv(f1 + 2 * fr), lv(3 * f1 - fr), lv(3 * f1 + fr), lv(fr), lv(2 * fr)])  # eccentricity
    for k, cf in FACT.items():                                 # bearing nodes, exact 6309/6310 factors
        fd = cf * fr
        nodes.append([lv(f1 - fd), lv(f1 + fd), lv(f1 - 2 * fd), lv(f1 + 2 * fd), lv(3 * f1 - fd), lv(3 * f1 + fd), lv(f1 - fd) - fl(f1 - fd), lv(f1 + fd) - fl(f1 + fd)])
    for lo, hi in BANDS:                                       # residual band nodes
        b = R[(f >= lo) & (f < hi)]; lin = 10 ** (b / 10)
        nodes.append([np.median(b), np.percentile(b, 90), b.max(), 10 * np.log10(np.exp(np.mean(np.log(lin))) / lin.mean()), b.std(),
                      kurtosis(lin), np.mean(b), np.percentile(b, 10)])
    return np.array(nodes, np.float32), amp[0], f1, fr, s

def light(x):                                                  # comparison-method inputs, same views
    x = np.asarray(x, float); x = x - x.mean(); r = (x[:4000] / (x.std() + 1e-12)).astype(np.float32)
    P = np.abs(np.fft.rfft(x * w)) ** 2; fq = np.fft.rfftfreq(L, 1 / FS); g = np.linspace(0, 500, 800, endpoint=False)
    Pg = np.interp(g, fq, P); sp = 10 * np.log10(Pg / P.max() + 1e-14)
    st = [x.std() / (np.sqrt(P.max()) * 2 / w.sum() + 1e-12), kurtosis(x), skew(x), np.abs(x).max() / (x.std() + 1e-12), np.mean(np.abs(np.diff(x))) / (x.std() + 1e-12), 50.0]
    be = 10 * np.log10(np.add.reduceat(Pg, np.arange(0, 800, 8)) / P.sum() + 1e-14)
    return r, sp.astype(np.float32), np.concatenate([st, be]).astype(np.float32)

if __name__ == '__main__':
    S = np.load('dso_h.npy', allow_pickle=True); M = pd.read_csv('dso_meta.csv')
    G = np.zeros((len(S), V, 19, 8), np.float32); OPm = np.zeros((len(S), V, 4), np.float32); Rr = np.zeros((len(S), V, 4000), np.float32)
    Sp = np.zeros((len(S), V, 800), np.float32); Hh = np.zeros((len(S), V, 106), np.float32)
    for i, x in enumerate(S):
        offs = np.linspace(0, len(x) - L, V).astype(int)
        for v, o in enumerate(offs):
            seg = x[o:o + L]; G[i, v], a1, f1, fr, s = analyse(seg); OPm[i, v] = [a1, f1, fr, s]; Rr[i, v], Sp[i, v], Hh[i, v] = light(seg)
    ref = {}
    np.savez_compressed(os.environ.get('FEATS_OUT', 'dso_feats.npz'), G=G, OP=OPm, R=Rr, S=Sp, H=Hh, ref_loads=np.array(sorted(ref)), ref=(np.stack([ref[k] for k in sorted(ref)]) if ref else np.zeros((0,106),np.float32)))
    print(G.shape, np.isfinite(G).all(), 'fr median', np.median(OPm[..., 2]), 'slip median', np.median(OPm[..., 3]))
