"""Fault-classification pipeline: train PI-GT on a labelled record set, save it, and classify new current records.

    from pigt.pipeline import PIGTClassifier
    clf = PIGTClassifier(members=3, epochs=75).fit(G, OP, H, y)          # features from pigt.features
    clf.save('models/pigt_dataset_a.pt')
    clf = PIGTClassifier.load('models/pigt_dataset_a.pt')
    labels, scores = clf.predict_record(current, fs=10000)              # raw stator current of one phase

Training follows fit_predict in pigt.train (same inputs, losses and ensemble), with all given records used for
training. The trained model applies only to the machine and operating range it was trained on.
"""
from dataclasses import asdict
from fractions import Fraction
import numpy as np
import torch
from scipy.signal import resample_poly

from .features import MotorConfig, record_features
from .graph import MASK, NODE_TYPES, N_NODES
from .model import PIGT, FeatureMLP
from .train import (DEFAULT_HP, adjacency_batch, descriptor_inputs, graph_inputs, train_feature_mlp,
                    train_graph_transformer, view_index)

CLASSES = ['healthy', 'brb', 'ber', 'inner', 'outer', 'ball']


class PIGTClassifier:
    def __init__(self, members=3, epochs=75, hp=None, residual=True, group_first=True, feature_branch=True,
                 lambda_c=0.1, motor=None, classes=CLASSES):
        self.members, self.epochs = members, epochs
        self.hp = {**DEFAULT_HP, **(hp or {})}
        self.residual, self.group_first, self.feature_branch, self.lambda_c = residual, group_first, feature_branch, lambda_c
        self.motor = motor or MotorConfig()
        self.classes = list(classes)
        self.models, self.st, self.sth = [], None, None

    # ---------------------------------------------------------------- training
    def fit(self, G, OP, H, y, seed=0, records=None):
        """Train on the records `records` (default: all) of G (n, V, 19, 8), OP (n, V, 4), H (n, V, 106), y (n,)."""
        n, V = G.shape[:2]
        tr = np.arange(n) if records is None else np.asarray(records)
        yy = np.repeat(y, V)
        X, self.st = graph_inputs(G, OP, tr, y, residual=self.residual)
        Hx, self.sth = descriptor_inputs(H, tr)
        idx = view_index(tr, V)
        Wd = adjacency_batch(len(X))
        rng = np.random.default_rng(seed)
        self.models = []
        hp = self.hp
        for j in range(self.members):
            torch.manual_seed(seed * 10 + j)
            m = self._new_graph_model(X.shape[-1])
            m = train_graph_transformer(m, X, idx, yy, self.epochs, rng, lambda_c=self.lambda_c, lambda_g=hp['lambda_group'],
                                        noise=hp['input_noise'], batch=hp['batch'], lr=hp['lr'], wd=hp['weight_decay'],
                                        temperature=hp['temperature'], Wd=Wd).eval()
            mlp = None
            if self.feature_branch:
                torch.manual_seed(seed * 10 + j + 500)
                mlp = train_feature_mlp(self._new_mlp(Hx.shape[-1]), Hx, idx, yy, self.epochs, rng, batch=hp['batch'],
                                        lr=hp['lr'], wd=hp['weight_decay'], smoothing=hp['label_smoothing']).eval()
            self.models.append((m, mlp))
        return self

    def _new_graph_model(self, fin):
        hp = self.hp
        return PIGT(fin, N_NODES, len(self.classes), np.zeros((N_NODES, N_NODES), np.float32), MASK, NODE_TYPES,
                    d=hp['d'], H=hp['heads'], L=hp['layers'], drop=hp['dropout'], group_first=self.group_first)

    def _new_mlp(self, fin):
        return FeatureMLP(fin, len(self.classes), d=self.hp['mlp_width'], drop=self.hp['mlp_dropout'])

    # ---------------------------------------------------------------- prediction
    @torch.no_grad()
    def decision_scores(self, G, OP, H):
        """Summed log-probabilities of Eq. (25) for every record of (G, OP, H), shape (n, n_classes)."""
        n, V = G.shape[:2]
        rec = np.arange(n)
        X = graph_inputs(G, OP, rec, np.zeros(n, int), stats=self.st, residual=self.residual)[0]
        Hx = descriptor_inputs(H, rec, self.sth)[0]
        W = adjacency_batch(len(X))
        out = 0
        for m, mlp in self.models:
            out = out + m(X, W).view(n, V, -1).mean(1)
            if mlp is not None:
                out = out + torch.log_softmax(mlp(Hx), -1).view(n, V, -1).mean(1)
        return out.numpy()

    def predict(self, G, OP, H):
        return self.decision_scores(G, OP, H).argmax(1)

    def predict_record(self, x, fs, n_views=9):
        """Classify one raw current record x sampled at fs Hz. Returns (class name, {class: normalised score})."""
        x = np.asarray(x, float)
        if abs(fs - self.motor.fs) > 1e-6:
            r = Fraction(self.motor.fs / fs).limit_denominator(1000)
            x = resample_poly(x, r.numerator, r.denominator)
        G, OP, H = record_features(x, n_views, self.motor)
        s = self.decision_scores(G[None], OP[None], H[None])[0]
        p = np.exp(s / (2 * len(self.models)) - (s / (2 * len(self.models))).max()); p /= p.sum()
        return self.classes[int(s.argmax())], dict(zip(self.classes, p.round(3).tolist()))

    # ---------------------------------------------------------------- persistence
    def save(self, path):
        torch.save(dict(version=1, members=self.members, epochs=self.epochs, hp=self.hp, residual=self.residual,
                        group_first=self.group_first, feature_branch=self.feature_branch, lambda_c=self.lambda_c,
                        motor=asdict(self.motor), classes=self.classes, st=self.st, sth=self.sth,
                        fin=self.models[0][0].enc[0][0].in_features, fin_h=(self.models[0][1].f[0].in_features if self.models[0][1] else None),
                        weights=[(m.state_dict(), mlp.state_dict() if mlp is not None else None) for m, mlp in self.models]), path)

    @classmethod
    def load(cls, path):
        c = torch.load(path, map_location='cpu', weights_only=False)
        motor = c['motor']
        for k in ('f1_range', 'fr_grid'):
            motor[k] = tuple(motor[k])
        self = cls(c['members'], c['epochs'], c['hp'], c['residual'], c['group_first'], c['feature_branch'], c['lambda_c'],
                   MotorConfig(**motor), c['classes'])
        self.st, self.sth = c['st'], c['sth']
        for sd, sd_mlp in c['weights']:
            m = self._new_graph_model(c['fin']); m.load_state_dict(sd); m.eval()
            mlp = None
            if sd_mlp is not None:
                mlp = self._new_mlp(c['fin_h']); mlp.load_state_dict(sd_mlp); mlp.eval()
            self.models.append((m, mlp))
        return self
