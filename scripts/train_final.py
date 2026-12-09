"""Train PI-GT on all records of a feature file and save it for classifying new recordings.

  python scripts/train_final.py --out models/pigt_dataset_a.pt                    # Dataset A, settings of the paper
  python scripts/train_final.py --features my_feats.npz --meta my_meta.csv --motor-config configs/my_motor.yaml \\
         --out models/my_motor.pt

The meta CSV needs a `cls` column with the class names healthy, brb, ber, inner, outer, ball. The model applies
only to the machine (and range of operating conditions) whose records it was trained on.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
from pigt.config import load_yaml, motor_config            # noqa: E402
from pigt.pipeline import CLASSES, PIGTClassifier          # noqa: E402
from pigt.train import DEFAULT_HP                          # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', default=os.path.join(ROOT, 'data', 'dataset_a', 'features_9views.npz'))
    ap.add_argument('--meta', default=os.path.join(ROOT, 'data', 'dataset_a', 'meta.csv'))
    ap.add_argument('--motor-config', default='', help='YAML with the MotorConfig used to extract the features (default: Dataset A)')
    ap.add_argument('--config', default='', help='YAML run configuration for the hyperparameters (configs/pigt_dataset_a.yaml)')
    ap.add_argument('--members', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=75)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(ROOT, 'models', 'pigt_dataset_a.pt'))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    d = np.load(a.features)
    y = pd.read_csv(a.meta).cls.map({c: i for i, c in enumerate(CLASSES)}).values
    if np.isnan(y.astype(float)).any():
        raise SystemExit(f'unknown class names in {a.meta}; expected {CLASSES}')
    hp = {}
    if a.config:
        t = load_yaml(a.config)
        hp = {k: v for sec in ('model', 'training') for k, v in t.get(sec, {}).items() if k in DEFAULT_HP}
    clf = PIGTClassifier(members=a.members, epochs=a.epochs, hp=hp, motor=motor_config(a.motor_config or None))
    clf.fit(d['G'], d['OP'], d['H'], y, seed=a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    clf.save(a.out)
    acc = (clf.predict(d['G'], d['OP'], d['H']) == y).mean()
    print(f'trained on {len(y)} records ({a.members} members, {a.epochs} epochs); training accuracy {acc:.3f} -> {a.out}')


if __name__ == '__main__':
    main()
