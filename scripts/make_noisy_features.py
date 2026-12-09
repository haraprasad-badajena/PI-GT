"""Noisy test copies of a record set (Section IV-G of the paper): white Gaussian noise at a given SNR, in dB
relative to the power of each record, is added to the harmonised record before view extraction.

  python scripts/make_noisy_features.py --records harmonised.npy --snr 40 30 20 10 --out data/dataset_a/noisy

`harmonised.npy` is an object array of 1-D records at the feature sampling rate (the output of steps 1-4 of
scripts/prepare_dataset_a.py). The noise of record i is drawn from numpy's default_rng(1000 + i), so the files in
data/dataset_a/noisy are reproduced exactly from the same records. The test records are then scored with the
training-fold statistics of the clean data:

  python scripts/run_pigt.py --noisy 40=data/dataset_a/noisy/features_9views_snr40.npz,... --out results/noise.jsonl
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pigt.features import record_features          # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--records', required=True)
    ap.add_argument('--snr', type=float, nargs='+', default=[40, 30, 20, 10])
    ap.add_argument('--views', type=int, default=9)
    ap.add_argument('--out', default='data/dataset_a/noisy')
    a = ap.parse_args()
    S = np.load(a.records, allow_pickle=True)
    os.makedirs(a.out, exist_ok=True)
    for snr in a.snr:
        G, OP, H = [], [], []
        for i, x in enumerate(S):
            x = np.asarray(x, float); rng = np.random.default_rng(1000 + i)
            x = x + rng.standard_normal(len(x)) * np.sqrt(np.var(x) / 10 ** (snr / 10))
            g, o, h = record_features(x, a.views); G.append(g); OP.append(o); H.append(h)
        path = os.path.join(a.out, f'features_{a.views}views_snr{int(snr)}.npz')
        np.savez_compressed(path, G=np.array(G), OP=np.array(OP), H=np.array(H))
        print(f'SNR {snr:g} dB -> {path}')


if __name__ == '__main__':
    main()
