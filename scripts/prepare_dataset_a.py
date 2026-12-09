"""Dataset A: oscilloscope (DSO) exports -> harmonised records -> PI-GT features (Section IV-A of the paper).

Input: a folder with one subfolder per condition, each holding the DSO exports <stem>.csv (two header lines, then
time and current columns, 10 kHz) and <stem>.txt (scope settings); the load in kW is the number in <stem>.

  healthy/  broken rotor bar/  broken end ring/  inner raceway fault/  outer racway fault/  ball drilled fault/

Steps
  1. read the first 50,000 samples (5 s at 10 kHz) of every record;
  2. keep the longest run of valid samples;
  3. requantise to the coarsest grid in the set (8.04 mV, the healthy records were taken on another scope channel),
     so that quantisation noise cannot identify the class;
  4. low-pass and decimate by 6 (FIR, zero phase) to fs = 1666.7 Hz, which keeps the band below 650 Hz where the
     two channels agree;
  5. extract V = 9 views per record (pigt.features.record_features).

  python scripts/prepare_dataset_a.py --raw "path/to/dso files only all faults collected" --out data/dataset_a

The raw recordings are not part of this repository (see data/README.md); data/dataset_a/features_9views.npz is the
output of this script.
"""
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd
from scipy.signal import decimate

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pigt.features import record_features          # noqa: E402

FOLDERS = {'healthy': 'healthy', 'brb': 'broken rotor bar', 'ber': 'broken end ring', 'inner': 'inner raceway fault',
           'outer': 'outer racway fault', 'ball': 'ball drilled fault'}
N_RAW = 50000


def read_records(raw):
    rows, X = [], []
    for c, d in FOLDERS.items():
        for f in sorted(glob.glob(os.path.join(raw, d, '*.csv'))):
            stem = os.path.basename(f)[:-4]
            a = pd.read_csv(f, skiprows=2, header=None).values.astype(float)
            v = a[:, 1]
            ch = None
            if os.path.exists(f[:-4] + '.txt'):
                m = re.search(r'Ch (\d) Scale', open(f[:-4] + '.txt').read())
                ch = int(m.group(1)) if m else None
            rows.append(dict(cls=c, load=int(re.sub(r'\D', '', stem)), file=stem, dso_channel=ch))
            X.append(v[:N_RAW] if len(v) >= N_RAW else np.pad(v, (0, N_RAW - len(v)), constant_values=np.nan))
    return np.array(X, np.float32), pd.DataFrame(rows)


def longest_valid_run(x):
    v = ~np.isnan(x); best, s = (0, 0), None
    for k, b in enumerate(np.r_[v, False]):
        if b and s is None:
            s = k
        if not b and s is not None:
            if k - s > best[1] - best[0]:
                best = (s, k)
            s = None
    return x[best[0]:best[1]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', default='data/dataset_a')
    ap.add_argument('--quality', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'dataset_a', 'recording_quality.csv'),
                    help='table with the quantisation step of every record (q_step_mV); the grid is the median over the healthy records')
    ap.add_argument('--views', type=int, default=9)
    a = ap.parse_args()
    X, M = read_records(a.raw)
    Q = pd.read_csv(a.quality)
    qstep = float(Q[Q.cls == 'healthy'].q_step_mV.median()) * 1e-3
    recs = []
    for x in X.astype(float):
        seg = longest_valid_run(x)
        seg = (np.round(seg / qstep) * qstep).astype(np.float32)                        # requantise
        recs.append(decimate(np.asarray(seg, float), 6, ftype='fir', zero_phase=True).astype(np.float32))
    G, OP, H = map(np.stack, zip(*[record_features(h, a.views) for h in recs]))
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, f'features_{a.views}views.npz'), G=G, OP=OP, H=H)
    M['samples_10kHz'] = [len(longest_valid_run(x)) for x in X.astype(float)]               # valid samples kept
    M.insert(0, 'record', range(len(M)))
    M[['record', 'cls', 'load', 'file', 'dso_channel', 'samples_10kHz']].to_csv(os.path.join(a.out, 'meta.csv'), index=False)
    print(f'{len(M)} records, grid {qstep * 1e3:.2f} mV, features {G.shape} -> {a.out}')


if __name__ == '__main__':
    main()
