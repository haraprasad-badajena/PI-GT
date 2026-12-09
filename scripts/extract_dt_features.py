"""Digital-twin (DT) runs -> PI-GT features (Sections II-F and IV-D of the paper).

The coupled-circuit DT of the test motor (Section II) was run at the same 23 loads as the measurements for the
healthy machine and the five faults. Each run is exported as a CSV file with the three stator phase currents
(columns 'r phase', 'y phase', 'b phase') sampled at 5 kHz for 10 s:

  <root>/Healthy/50 Hz/hl_50_<load>kw.csv          (<load> = 1 ... 22, 'nl' = no load)
  <root>/Broken Rotor Bar Fault/50 Hz/brb_50_*.csv
  <root>/Broken End Ring/50 Hz/ber_50_*.csv
  <root>/Bearing_Inner Raceway Fault/50 Hz/irf_50_*.csv
  <root>/Bearing_Outer Raceway Fault/50 Hz/orf_50_*.csv
  <root>/Bearing_Ball Drilled Fault/50 Hz/bdf_50_*.csv

Every phase of every run is treated as one record: it is low-pass filtered and decimated by 3 (FIR, zero phase) to
the 1666.7-Hz rate of the measurements, and nine 4096-sample views are spread over it, exactly as for Dataset A.

  python scripts/extract_dt_features.py --root "path/to/simulated_current_signature_at_different_frequencies" \\
         --out data/digital_twin

writes features_9views.npz (G, OP, H) and meta.csv (cls, load, phase). These rows enter PI-GT through
`scripts/run_pigt.py --dt data/digital_twin/features_9views.npz --dt-meta data/digital_twin/meta.csv`, where each
DT run is referred to the DT's own healthy runs (operating-point residual) before fusion.
"""
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd
from scipy.signal import decimate

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pigt.features import DATASET_A, analyse_view, global_descriptors, view_offsets      # noqa: E402

FOLDERS = {'healthy': 'Healthy', 'brb': 'Broken Rotor Bar Fault', 'ber': 'Broken End Ring',
           'inner': 'Bearing_Inner Raceway Fault', 'outer': 'Bearing_Outer Raceway Fault', 'ball': 'Bearing_Ball Drilled Fault'}


def load_of(stem):
    """'hl_50_12kw' -> 12, 'hl_50_nl' -> 0 (no load)."""
    m = re.search(r'_(\d+)kw$', stem)
    return int(m.group(1)) if m else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True)
    ap.add_argument('--supply', default='50 Hz', help='supply-frequency subfolder')
    ap.add_argument('--fs', type=float, default=5000.0, help='sampling rate of the DT export, Hz')
    ap.add_argument('--decimate', type=int, default=3, help='decimation factor to the feature rate (5000 / 3 = 1666.7 Hz)')
    ap.add_argument('--views', type=int, default=9)
    ap.add_argument('--classes', default=','.join(FOLDERS), help='subset of classes to process (comma-separated)')
    ap.add_argument('--out', default='data/digital_twin')
    a = ap.parse_args()
    cfg = DATASET_A
    G, OP, H, rows = [], [], [], []
    for c in a.classes.split(','):
        for f in sorted(glob.glob(os.path.join(a.root, FOLDERS[c], a.supply, '*.csv'))):
            X = pd.read_csv(f).select_dtypes('number').values.astype(np.float32)[:, :3]      # r, y, b phases
            for ph in range(X.shape[1]):
                d = decimate(np.asarray(X[:, ph], float), a.decimate, ftype='fir', zero_phase=True)
                g, o, h = [], [], []
                for off in view_offsets(len(d), a.views, cfg):
                    seg = d[off:off + cfg.view_len]
                    nodes, a1, f1, fr, s = analyse_view(seg, cfg)
                    g.append(nodes); o.append([a1, f1, fr, s]); h.append(global_descriptors(seg, cfg))
                G.append(g); OP.append(o); H.append(h)
                rows.append(dict(cls=c, load=load_of(os.path.basename(f)[:-4]), phase=ph))
        print(c, 'runs:', sum(r['cls'] == c for r in rows) // 3, flush=True)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, f'features_{a.views}views.npz'), G=np.array(G, np.float32),
                        OP=np.array(OP, np.float32), H=np.array(H, np.float32))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'meta.csv'), index=False)
    print(f'{len(rows)} DT records (runs x phases) -> {a.out}')


if __name__ == '__main__':
    main()
