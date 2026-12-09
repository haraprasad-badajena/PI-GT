"""Score run logs (JSON lines with te / pred per seed and fold) with the four tasks of the paper.

  T1  rotor-fault diagnosis (none, BRB, BER), balanced accuracy
  T2  rotor-fault detection (rotor fault or not), balanced accuracy
  T3  fault group (healthy, rotor, bearing), balanced accuracy
  T4  six-class diagnosis, macro-F1
  acc six-class accuracy; rec_<class> per-class recall
Each metric is computed on the pooled test predictions of one seed (all folds), then averaged over seeds
(mean and SD, in %).

  python scripts/score.py results/dataset_a/res_ext_pigt.jsonl
  python scripts/score.py results/dataset_a/*.jsonl --per-seed per_seed.csv
"""
import argparse, os, sys
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pigt.metrics import CLASSES, score_logs          # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--meta', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'dataset_a', 'meta.csv'))
    ap.add_argument('--per-seed', default='', help='also write the per-seed scores to this CSV')
    a = ap.parse_args()
    y = pd.read_csv(a.meta).cls.map({c: i for i, c in enumerate(CLASSES)}).values
    D = score_logs(a.logs, y)
    if a.per_seed:
        D.to_csv(a.per_seed, index=False)
    agg = {f'{k}_{f}': (k, f) for k in ['T1', 'T2', 'T3', 'T4', 'acc'] for f in ['mean', 'std']}
    A = D.groupby(['split', 'snr', 'method']).agg(seeds=('seed', 'size'), **agg)
    A.iloc[:, 1:] = A.iloc[:, 1:] * 100
    pd.set_option('display.width', 200); pd.set_option('display.max_rows', 500)
    print(A.round(1).to_string())


if __name__ == '__main__':
    main()
