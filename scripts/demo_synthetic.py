"""Smoke test of the whole pipeline on synthetic stator currents (no data download needed, about 1 min on one CPU thread).

Six conditions are simulated at 23 loads with the textbook MCSA lines of each fault: broken-bar sidebands
(1 -/+ 2s) f1, weaker end-ring sidebands, and bearing lines f1 -/+ f_v at the defect frequencies of Dataset A, on
top of a supply component with odd harmonics, load-dependent slip and white noise. The signals are a test of the
code path (features -> graph -> training -> prediction), not a model of a real machine, and the score says nothing
about performance on measured data.

  python scripts/demo_synthetic.py            # one fold, one member, 15 epochs
"""
import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pigt.features import DATASET_A, record_features      # noqa: E402
from pigt.train import fit_predict                         # noqa: E402

CLASSES = ['healthy', 'brb', 'ber', 'inner', 'outer', 'ball']


def synth_record(cls, load, rng, fs=DATASET_A.fs, T=5.0):
    """One synthetic record at the given load (kW, 0-22)."""
    t = np.arange(int(T * fs)) / fs
    f1 = 50.0 + rng.normal(0, 0.02)
    s = 0.003 + 0.0011 * load + rng.normal(0, 0.0003)       # slip grows with load
    fr = f1 * (1 - s) / 2                                   # four-pole machine
    a1 = 10 + 0.6 * load
    x = a1 * np.cos(2 * np.pi * f1 * t + rng.uniform(0, 2 * np.pi))
    for h, db in [(3, -32), (5, -36), (7, -40), (9, -48), (11, -50), (13, -52)]:
        x += a1 * 10 ** (db / 20) * np.cos(2 * np.pi * h * f1 * t + rng.uniform(0, 2 * np.pi))

    def line(f, db):
        return a1 * 10 ** ((db + rng.normal(0, 1.5)) / 20) * np.cos(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))

    x += line(f1 - fr, -62) + line(f1 + fr, -62)            # residual eccentricity of every machine
    k = load / 22
    if cls == 'brb':
        x += line((1 - 2 * s) * f1, -48 + 6 * k) + line((1 + 2 * s) * f1, -50 + 6 * k)
    elif cls == 'ber':
        x += line((1 - 2 * s) * f1, -55 + 4 * k) + line((1 + 2 * s) * f1, -54 + 4 * k) + line((1 - 4 * s) * f1, -60)
    elif cls in ('inner', 'outer', 'ball'):
        fv = {'inner': 4.9575, 'outer': 3.042, 'ball': 3.936}[cls] * fr
        x += line(f1 - fv, -56) + line(f1 + fv, -57) + line(f1 - fr, -57) + line(f1 + fr, -57)
    x += rng.normal(0, a1 * 10 ** (-50 / 20), len(t))      # white noise, residual floor near -78 dB re f1
    return x.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--members', type=int, default=1)
    ap.add_argument('--fold', type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    t0 = time.time()
    y, loads, G, OP, H = [], [], [], [], []
    for c, name in enumerate(CLASSES):
        for load in range(23):
            g, o, h = record_features(synth_record(name, load, rng), n_views=9)
            G.append(g); OP.append(o); H.append(h); y.append(c); loads.append(load)
    G, OP, H, y, loads = map(np.array, (G, OP, H, y, loads))
    print(f'features of {len(y)} synthetic records: {G.shape}  ({time.time() - t0:.0f} s)')
    tr, te = np.where(loads % 5 != a.fold)[0], np.where(loads % 5 == a.fold)[0]
    t0 = time.time()
    pred = fit_predict(G, OP, H, y, tr, te, seed=0, members=a.members, epochs=a.epochs)
    print(f'trained on loads l mod 5 != {a.fold}, tested on {len(te)} records at unseen loads: '
          f'accuracy {np.mean(pred == y[te]):.3f}  ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
