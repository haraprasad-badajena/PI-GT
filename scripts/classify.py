"""Classify stator-current recordings with a trained PI-GT model (scripts/train_final.py).

  python scripts/classify.py --model models/pigt_dataset_a.pt --fs 10000 recording1.csv recording2.npy
  python scripts/classify.py --model models/pigt_dataset_a.pt --fs 10000 --column 1 --skiprows 2 dso_export.csv

Each file holds one phase current: a .npy array, or a CSV/text file read with pandas (choose the column with
--column; header lines with --skiprows). The current is resampled from --fs to the feature rate of the model's
motor configuration (1666.7 Hz for Dataset A) and needs at least 2.46 s after resampling. For each file the script
prints the predicted condition and normalised scores of the six classes.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from pigt.pipeline import PIGTClassifier          # noqa: E402


def read_current(path, column, skiprows):
    if path.endswith('.npy'):
        return np.load(path).astype(float).ravel()
    df = pd.read_csv(path, skiprows=skiprows, header=None if skiprows else 'infer')
    x = df.select_dtypes('number').iloc[:, column] if column is not None else df.select_dtypes('number').iloc[:, -1]
    return x.dropna().values.astype(float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='+')
    ap.add_argument('--model', default=os.path.join(ROOT, 'models', 'pigt_dataset_a.pt'))
    ap.add_argument('--fs', type=float, required=True, help='sampling rate of the files, Hz')
    ap.add_argument('--column', type=int, default=None, help='numeric column holding the current (default: last)')
    ap.add_argument('--skiprows', type=int, default=0)
    ap.add_argument('--views', type=int, default=9)
    a = ap.parse_args()
    torch.set_num_threads(1)
    clf = PIGTClassifier.load(a.model)
    for f in a.files:
        label, scores = clf.predict_record(read_current(f, a.column, a.skiprows), a.fs, a.views)
        print(f'{os.path.basename(f)}: {label}   ' + '  '.join(f'{k} {v:.2f}' for k, v in scores.items()))


if __name__ == '__main__':
    main()
