"""Inputs, training and prediction of PI-GT (Sections III-D and III-F of the paper).

The functions follow the research code step by step (same order of random draws), so `fit_predict` with the
default arguments reproduces the PI-GT runs logged in results/.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .graph import EDGES, MASK, NODE_TYPES, N_NODES
from .model import PIGT, FeatureMLP, GROUPS

GROUP_OF = np.array(GROUPS)

# hyperparameters of the paper (Section IV-B and Table S-IV of the supplementary material)
DEFAULT_HP = dict(d=64, heads=4, layers=3, dropout=0.25,            # graph transformer
                  batch=16, lr=1e-3, weight_decay=1e-4,             # AdamW, fixed number of epochs
                  input_noise=0.1, lambda_group=0.5, temperature=0.2,
                  mlp_width=128, mlp_dropout=0.3, label_smoothing=0.05)


def view_index(records, V):
    """Row indices of all views of the given records in a (n_records * V, ...) array."""
    return (np.asarray(records)[:, None] * V + np.arange(V)[None]).ravel()


# ------------------------------------------------------------------ inputs
def operating_point_residual(G, OP, healthy):
    """Eq. (15): fit the healthy trend beta0 + beta1 a + beta2 a^2 of every node feature on the healthy training
    records and return (coef, Z) with Z = [1, a, a^2] per record. a = fundamental amplitude averaged over views."""
    n, V = G.shape[:2]
    Fx = G.reshape(n, V, -1)
    a = OP[..., 0].mean(1)
    Z = np.stack([np.ones(n), a, a ** 2], 1)
    coef = np.linalg.lstsq(Z[healthy], Fx[healthy].mean(1), rcond=None)[0]
    return coef, Z


def graph_inputs(G, OP, train, y, stats=None, residual=True):
    """Node inputs x_hat = [x, x - trend] standardised with training-fold statistics.

    G: (n, V, 19, 8) graph features; OP: (n, V, 4); train: record indices of the training fold; y: labels.
    Returns a float32 tensor (n * V, 19, 16) (19, 8 without residual) and the statistics, which can be passed back
    to transform other data (e.g. noisy test records) with the training-fold reference."""
    n, V, N, _ = G.shape
    Fx = G.reshape(n, V, -1)
    stats = {} if stats is None else dict(stats)
    if 'coef' not in stats:
        stats['coef'], _ = operating_point_residual(G, OP, train[y[train] == 0])
    a = OP[..., 0].mean(1)
    Z = np.stack([np.ones(n), a, a ** 2], 1)
    Rz = Fx - (Z @ stats['coef'])[:, None]
    if residual:
        X = np.concatenate([Fx.reshape(n, V, N, -1), Rz.reshape(n, V, N, -1)], -1).reshape(n * V, N, -1)
    else:
        X = Fx.reshape(n * V, N, -1)
    if 'mu' not in stats:
        ref = X[view_index(train, V)]
        stats['mu'], stats['sd'] = ref.mean(0, keepdims=True), ref.std(0, keepdims=True) + 1e-6
    return torch.tensor(((X - stats['mu']) / stats['sd']).astype(np.float32)), stats


def descriptor_inputs(H, train, stats=None):
    """Global descriptors (n, V, 106) standardised with training-fold statistics -> tensor (n * V, 106)."""
    n, V, k = H.shape
    A = H.reshape(-1, k)
    if stats is None:
        idx = view_index(train, V)
        stats = {'mu': A[idx].mean(0), 'sd': A[idx].std(0) + 1e-6}
    return torch.tensor(((A - stats['mu']) / stats['sd']).astype(np.float32)), stats


class NoiseMix:
    """Noise-aware training set: every access to a training view draws it from a random noise condition (clean or
    one of the noisy copies), all standardised with the clean training-fold statistics."""
    def __init__(self, stack):
        self.st = stack
        self.shape = stack.shape[1:]

    def __len__(self):
        return self.st.shape[1]

    def __getitem__(self, b):
        b = torch.as_tensor(b)
        r = torch.randint(0, self.st.shape[0], (len(b),))
        return self.st[r, b]


# ------------------------------------------------------------------ losses
def supcon_loss(z, yb, t=0.2):
    """Supervised contrastive loss, Eq. (24), temperature t."""
    z = F.normalize(z, dim=1)
    S = z @ z.T / t - torch.eye(len(z)) * 1e9
    pos = (yb[:, None] == yb[None]).float() - torch.eye(len(z))
    lp = S - torch.logsumexp(S, 1, keepdim=True)
    n = pos.sum(1); ok = n > 0
    return -(lp * pos).sum(1)[ok].div(n[ok]).mean() if ok.any() else z.sum() * 0


# ------------------------------------------------------------------ training
def adjacency_batch(n):
    """Per-sample adjacency W, shape (n, N, N). The graph is fixed, but a materialised batch keeps the gradient
    reductions in the order of the research code (bitwise-identical training)."""
    W = torch.zeros(n, N_NODES, N_NODES)
    W[:, EDGES[0], EDGES[1]] = 1.0
    return W


def train_graph_transformer(m, X, idx, yy, epochs, rng, lambda_c=0.1, lambda_g=0.5, noise=0.1, batch=16, lr=1e-3, wd=1e-4,
                            temperature=0.2, Wd=None):
    """Loss of Eq. (23): -log p(c|z) + lambda_g CE(u, g) + lambda_c L_sc; Gaussian input noise; AdamW, fixed epochs."""
    Wd = adjacency_batch(len(X)) if Wd is None else Wd
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=wd)
    for e in range(epochs):
        m.train(); p = rng.permutation(idx)
        for s in range(0, len(p), batch):
            b = p[s:s + batch]
            out = m(X[b] + noise * torch.randn_like(X[b]), Wd[b])
            yb = torch.tensor(yy[b])
            loss = F.nll_loss(out, yb) + (lambda_g if m.group_first else 0) * F.cross_entropy(m.glogits, torch.tensor(GROUP_OF[yy[b]]))
            if lambda_c:
                loss = loss + lambda_c * supcon_loss(m.z, yb, temperature)
            opt.zero_grad(); loss.backward(); opt.step()
    return m


def train_feature_mlp(mlp, H, idx, yy, epochs, rng, batch=16, lr=1e-3, wd=1e-4, smoothing=0.05):
    opt = torch.optim.AdamW(mlp.parameters(), lr, weight_decay=wd)
    for e in range(epochs):
        mlp.train(); p = rng.permutation(idx)
        for s in range(0, len(p), batch):
            b = p[s:s + batch]
            loss = F.cross_entropy(mlp(H[b]), torch.tensor(yy[b]), label_smoothing=smoothing)
            opt.zero_grad(); loss.backward(); opt.step()
    return mlp


# ------------------------------------------------------------------ PI-GT on one split
def fit_predict(G, OP, H, y, train, test, seed, members=3, epochs=75, feature_branch=True, residual=True,
                group_first=True, lambda_c=0.1, n_classes=6, extra=None, test_sets=None, noise_aware=False,
                return_models=False, hp=None):
    """Train PI-GT on the records `train` and predict the records `test`, Eq. (25).

    G, OP, H: features of all records, shapes (n, V, 19, 8), (n, V, 4), (n, V, 106); y: (n,) labels.
    extra: optional dict(X=(m, 19, 16) node inputs [x, x - trend], H=(m, 106), y=(m,)) of additional training
           views, e.g. digital-twin views whose residual is referred to the twin's own healthy runs
           (see pigt.train.residual_rows and scripts/run_pigt.py --dt). Inputs are then standardised with the
           statistics of the union, as in the paper's DT-measurement fusion.
    test_sets: optional dict name -> (G, OP, H) of alternative versions of all n records (e.g. with added noise);
           they are normalised with the clean training-fold statistics and predicted on `test`.
    noise_aware: train on random draws over the clean data and the test_sets versions of the training records
           (noise-aware training of Section IV-G)
    hp: optional dict of hyperparameters overriding the defaults of the paper (DEFAULT_HP)
    Returns predicted classes for `test` (dict per test set if test_sets is given) and, if return_models, the
    trained members."""
    hp = {**DEFAULT_HP, **(hp or {})}
    n, V = G.shape[:2]
    yy = np.repeat(y, V)
    X, st = graph_inputs(G, OP, train, y, residual=residual)
    Hx, sth = descriptor_inputs(H, train)
    idx = view_index(train, V)
    if extra is not None:
        X, Hx, yy, idx, st, sth = _add_extra(G, OP, H, y, train, extra, st, residual)
    sets = {'clean': (X[:n * V], Hx[:n * V])}
    for k, (Gk, OPk, Hk) in (test_sets or {}).items():
        sets[k] = (graph_inputs(Gk, OPk, train, y, stats=st, residual=residual)[0], descriptor_inputs(Hk, train, sth)[0])
    if noise_aware:
        if extra is not None or not test_sets:
            raise ValueError('noise-aware training needs test_sets and no extra training rows')
        X = NoiseMix(torch.stack([v[0] for v in sets.values()]))
        Hx = NoiseMix(torch.stack([v[1] for v in sets.values()]))
    te = view_index(test, V)
    Wd = adjacency_batch(len(X)); Wte = Wd[:len(te)]
    lp = {k: 0 for k in sets}
    rng = np.random.default_rng(seed)
    models = []
    for j in range(members):
        torch.manual_seed(seed * 10 + j)
        m = PIGT(X.shape[-1], N_NODES, n_classes, np.zeros((N_NODES, N_NODES), np.float32), MASK, NODE_TYPES,
                 d=hp['d'], H=hp['heads'], L=hp['layers'], drop=hp['dropout'], group_first=group_first)
        m = train_graph_transformer(m, X, idx, yy, epochs, rng, lambda_c=lambda_c, lambda_g=hp['lambda_group'],
                                    noise=hp['input_noise'], batch=hp['batch'], lr=hp['lr'], wd=hp['weight_decay'],
                                    temperature=hp['temperature'], Wd=Wd); m.eval()
        mlp = None
        if feature_branch:
            torch.manual_seed(seed * 10 + j + 500)
            mlp = train_feature_mlp(FeatureMLP(Hx.shape[-1], n_classes, d=hp['mlp_width'], drop=hp['mlp_dropout']), Hx, idx, yy,
                                    epochs, rng, batch=hp['batch'], lr=hp['lr'], wd=hp['weight_decay'],
                                    smoothing=hp['label_smoothing']); mlp.eval()
        with torch.no_grad():
            for k, (Xk, Hk) in sets.items():                              # Eq. (25): sum of log-probabilities
                out = lp[k] + m(Xk[te], Wte).view(len(test), V, -1).mean(1)
                if mlp is not None:
                    out = out + torch.log_softmax(mlp(Hk[te]), -1).view(len(test), V, -1).mean(1)
                lp[k] = out
        models.append((m, mlp))
    pred = {k: v.argmax(1).numpy() for k, v in lp.items()}
    pred = pred if test_sets else pred['clean']
    return (pred, models) if return_models else pred


def residual_rows(G, OP, y):
    """Unstandardised node inputs [x, x - trend] of a separate record set (e.g. digital-twin runs, one view per
    row), with the trend fitted on that set's own healthy records. G (n, V, 19, 8), OP (n, V, 4) -> (n * V, 19, 16)."""
    n, V, N, _ = G.shape
    coef, Z = operating_point_residual(G, OP, np.where(y == 0)[0])
    Fx = G.reshape(n, V, -1); Rz = Fx - (Z @ coef)[:, None]
    return np.concatenate([Fx.reshape(n, V, N, -1), Rz.reshape(n, V, N, -1)], -1).reshape(n * V, N, -1)


def _add_extra(G, OP, H, y, train, extra, st, residual):
    """Training set = measured training views + extra rows; inputs standardised with the statistics of the union."""
    n, V = G.shape[:2]
    raw = graph_inputs(G, OP, train, y, stats={'coef': st['coef'], 'mu': 0, 'sd': 1}, residual=residual)[0].numpy()
    Gd, Hd, yd = extra['X'], extra['H'], extra['y']
    allg = np.concatenate([raw[view_index(train, V)], Gd])
    st = {'coef': st['coef'], 'mu': allg.mean(0, keepdims=True), 'sd': allg.std(0, keepdims=True) + 1e-6}
    X = torch.cat([torch.tensor(((raw - st['mu']) / st['sd']).astype(np.float32)), torch.tensor(((Gd - st['mu']) / st['sd']).astype(np.float32))])
    Hm = H.reshape(n * V, -1)
    allh = np.concatenate([Hm[view_index(train, V)], Hd])
    sth = {'mu': allh.mean(0), 'sd': allh.std(0) + 1e-6}
    Hx = torch.cat([torch.tensor(((Hm - sth['mu']) / sth['sd']).astype(np.float32)), torch.tensor(((Hd - sth['mu']) / sth['sd']).astype(np.float32))])
    yy = np.concatenate([np.repeat(y, V), yd])
    idx = np.concatenate([view_index(train, V), n * V + np.arange(len(yd))])
    return X, Hx, yy, idx, st, sth
