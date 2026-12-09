"""Train and test PI-GT on a feature file under the protocols of the paper; one JSON line per (seed, fold).

Examples
  # interleaved leave-loads-out protocol of the paper (Table IV), three seeds
  python scripts/run_pigt.py --out results/my_pigt.jsonl
  # quick check: seed 0, first fold only (about 6 min on one CPU thread)
  python scripts/run_pigt.py --seeds 0 --folds 0 --out /tmp/check.jsonl
  # load extrapolation (Table V) and few-shot training with 3 records per class
  python scripts/run_pigt.py --split extrap_lh --out results/extrap_lh.jsonl
  python scripts/run_pigt.py --split few3 --out results/few3.jsonl
  # ablations
  python scripts/run_pigt.py --no-residual --tag no_residual --out results/abl.jsonl
  python scripts/run_pigt.py --members 1 --no-feature-branch --tag gt_only --out results/abl.jsonl

  # everything from a configuration file (command-line options override it)
  python scripts/run_pigt.py --config configs/pigt_dataset_a.yaml --out results/pigt.jsonl

Splits (load l of record, class c):
  load5      5 folds, test loads l mod 5 == k (no training record of any class from a test load)
  extrap_lh  train on loads 0-11, test on 12-22;   extrap_hl  train on loads 11-22, test on 0-10
  fewN       as load5, but only N training records per class, drawn per seed and fold
Score the output with scripts/score.py.
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pigt.train import DEFAULT_HP, fit_predict, residual_rows, view_index          # noqa: E402

CLASSES = ['healthy', 'brb', 'ber', 'inner', 'outer', 'ball']


def splits(name, y, loads, seed):
    if name == 'load5':
        for k in range(5):
            yield k, np.where(loads % 5 != k)[0], np.where(loads % 5 == k)[0]
    elif name == 'extrap_lh':
        yield 0, np.where(loads <= 11)[0], np.where(loads >= 12)[0]
    elif name == 'extrap_hl':
        yield 0, np.where(loads >= 11)[0], np.where(loads <= 10)[0]
    elif name.startswith('few'):
        n = int(name[3:])
        for k in range(5):
            tr, te = np.where(loads % 5 != k)[0], np.where(loads % 5 == k)[0]
            rng = np.random.default_rng(1000 * seed + k)
            yield k, np.concatenate([rng.choice(tr[y[tr] == c], n, replace=False) for c in range(len(CLASSES))]), te
    else:
        raise ValueError(name)


def load_features(path):
    d = np.load(path)
    return d['G'], d['OP'], d['H']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'dataset_a')
    ap.add_argument('--features', default=os.path.join(root, 'features_9views.npz'))
    ap.add_argument('--meta', default=os.path.join(root, 'meta.csv'))
    ap.add_argument('--split', default='load5')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--folds', default='', help='comma-separated fold numbers to run (default: all)')
    ap.add_argument('--members', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=75)
    ap.add_argument('--no-residual', action='store_true', help='drop the operating-point residual (8 inputs per node)')
    ap.add_argument('--no-group', action='store_true', help='plain softmax output instead of the group-first decision')
    ap.add_argument('--no-supcon', action='store_true', help='drop the supervised contrastive term')
    ap.add_argument('--no-feature-branch', action='store_true', help='graph transformer only')
    ap.add_argument('--noisy', default='', help='comma-separated name=path feature files of the same records with added '
                                                'noise, evaluated with the clean training-fold statistics')
    ap.add_argument('--noise-aware', action='store_true', help='train on random draws over the clean and the --noisy '
                                                                 'versions (pass --noisy in the order 40,30,20,10)')
    ap.add_argument('--dt', default='', help='digital-twin feature file (G, OP, H of DT runs) for DT-measurement fusion')
    ap.add_argument('--dt-meta', default='', help='CSV with a cls column for the DT runs')
    ap.add_argument('--tag', default='pigt')
    ap.add_argument('--threads', type=int, default=1)
    hp = ap.add_argument_group('hyperparameters (defaults: the paper)')
    for k, v in DEFAULT_HP.items():
        hp.add_argument('--' + k.replace('_', '-'), dest=k, type=type(v), default=v)
    hp.add_argument('--lambda-contrast', dest='lambda_contrast', type=float, default=0.1)
    ap.add_argument('--config', default='', help='YAML run configuration (configs/pigt_*.yaml); options given here override it')
    ap.add_argument('--out', required=True)
    pre, _ = ap.parse_known_args()
    if pre.config:
        from pigt.config import run_defaults
        ap.set_defaults(**run_defaults(pre.config))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    G, OP, H = load_features(a.features)
    M = pd.read_csv(a.meta)
    y = M.cls.map({c: i for i, c in enumerate(CLASSES)}).values
    loads = M.load.values
    V = G.shape[1]
    test_sets = {k: load_features(p) for k, p in (q.split('=') for q in a.noisy.split(',') if q)} or None
    dt = None
    if a.dt:
        Gd, OPd, Hd = load_features(a.dt)
        yd_rec = pd.read_csv(a.dt_meta).cls.map({c: i for i, c in enumerate(CLASSES)}).values
        dt = dict(X=residual_rows(Gd, OPd, yd_rec), H=Hd.reshape(-1, Hd.shape[-1]), y=np.repeat(yd_rec, Gd.shape[1]))
    folds = [int(f) for f in a.folds.split(',') if f]

    with open(a.out, 'a') as fh:
        for seed in map(int, a.seeds.split(',')):
            for fold, tr, te in splits(a.split, y, loads, seed):
                if folds and fold not in folds:
                    continue
                t0 = time.time()
                extra = None
                if dt is not None:      # one DT view per measured training view, balanced over classes (seeded)
                    rs = np.random.default_rng(seed * 100 + 7); n_per = len(view_index(tr, V)) // len(CLASSES)
                    short = [CLASSES[c] for c in range(len(CLASSES)) if (dt['y'] == c).sum() < n_per]
                    if short:
                        raise SystemExit(f'DT fusion adds {n_per} DT views per class; too few DT views for {short}')
                    keep = np.concatenate([rs.choice(np.where(dt['y'] == c)[0], n_per, replace=False) for c in range(len(CLASSES))])
                    extra = {k: v[keep] for k, v in dt.items()}
                pred = fit_predict(G, OP, H, y, tr, te, seed, members=a.members, epochs=a.epochs,
                                   feature_branch=not a.no_feature_branch, residual=not a.no_residual,
                                   group_first=not a.no_group, lambda_c=0.0 if a.no_supcon else a.lambda_contrast,
                                   extra=extra, test_sets=test_sets, noise_aware=a.noise_aware,
                                   hp={k: getattr(a, k) for k in DEFAULT_HP})
                preds = pred if isinstance(pred, dict) else {'clean': pred}
                for snr, p in preds.items():
                    rec = dict(method=a.tag, split=a.split + ('_naug' if a.noise_aware else ''), snr=snr, seed=seed, fold=fold, te=te.tolist(), pred=np.asarray(p).tolist())
                    fh.write(json.dumps(rec) + '\n'); fh.flush()
                    print(f'{a.tag} {a.split} {snr} seed={seed} fold={fold} acc={(np.asarray(p) == y[te]).mean():.3f} '
                          f'({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
