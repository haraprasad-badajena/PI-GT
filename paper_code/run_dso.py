"""PI-GT v4 (corrected) on the harmonised DSO set: physics graph (19 nodes), operating-point residual on the
fundamental amplitude (fitted on training-fold healthy only), graph transformer, group-first head, supervised
contrastive loss, 3-model ensemble, 5 views. 5-fold by load (test loads l % 5 == k), seeds 0-2."""
import sys, os, json, argparse, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/home/claude/w2'); import methods as Mm
torch.set_num_threads(int(os.environ.get('NT', '2')))
C = ['healthy', 'brb', 'ber', 'inner', 'outer', 'ball']; GRP = np.array([0, 1, 1, 2, 2, 2])
M = pd.read_csv('/home/claude/w3/dso_meta.csv'); y = M.cls.map({c: i for i, c in enumerate(C)}).values; loads = M.load.values
D = np.load(os.environ.get('FEATS', '/home/claude/w3/dso_feats.npz')); G = D['G']; A1 = D['OP'][..., 0].mean(1); NREC, V, N, FD = G.shape
NT = np.array([0] * 7 + [1, 2] + [3] * 4 + [4] * 6)
E = set()
for i in range(6): E |= {(i, i + 1), (i + 1, i)}                                   # harmonic chain
for j in [7, 8] + list(range(9, 13)): E |= {(0, j), (j, 0)}                       # fundamental - rotor, ecc, bearings
E |= {(7, 8), (8, 7)}
for a in range(9, 13):
    for b in range(9, 13):
        if a != b: E.add((a, b))
for i in range(13, 18): E |= {(i, i + 1), (i + 1, i)}                             # band chain
for h, hf in enumerate([1, 3, 5, 7, 9, 11, 13]):                                  # harmonic in band
    for bi, (lo, hi) in enumerate([(2, 50), (50, 100), (100, 200), (200, 350), (350, 500), (500, 650)]):
        if lo <= hf * 50 < hi or (hf * 50 == 50 and bi == 1): E |= {(h, 13 + bi), (13 + bi, h)}
for a in range(9, 13):
    for bi in (0, 1, 2): E |= {(a, 13 + bi), (13 + bi, a)}                        # bearing lines lie below 200 Hz
E |= {(8, 13), (13, 8)}
E = np.array(sorted(E)).T; MASK = np.eye(N, dtype=bool); MASK[E[0], E[1]] = True
Wd = torch.zeros(NREC * V, N, N); Wd[:, E[0], E[1]] = 1.0
def ex(i): return (np.asarray(i)[:, None] * V + np.arange(V)[None]).ravel()
def folds():
    for k in range(5): yield k, np.where(loads % 5 != k)[0], np.where(loads % 5 == k)[0]
def pick(tr, k, seed):
    if k == 'all': return tr
    rng = np.random.default_rng(seed); return np.concatenate([rng.choice(tr[y[tr] == c], min(k, (y[tr] == c).sum()), replace=False) for c in range(6)])
def features(tr, resid=True):
    Fx = G.reshape(NREC, V, -1)
    if resid:   # healthy reference as a quadratic in the fundamental amplitude, training-fold healthy recordings only
        h = tr[y[tr] == 0]; Z = np.stack([np.ones(NREC), A1, A1 ** 2], 1); coef = np.linalg.lstsq(Z[h], Fx[h].mean(1), rcond=None)[0]
        Rz = Fx - (Z @ coef)[:, None]; Fx = np.concatenate([Fx.reshape(NREC, V, N, FD), Rz.reshape(NREC, V, N, FD)], -1)
    else: Fx = Fx.reshape(NREC, V, N, FD)
    Fx = Fx.reshape(NREC * V, N, -1); ref = Fx[ex(tr)]; mu, sd = ref.mean(0, keepdims=True), ref.std(0, keepdims=True) + 1e-6
    return torch.tensor(((Fx - mu) / sd).astype(np.float32))
class PIGT4(Mm.PIGT2):
    nogroup = False
    def forward(s, x, W):
        h = torch.zeros(x.shape[0], x.shape[1], s.pos.shape[-1])
        for t, e in enumerate(s.enc):
            m = s.nt == t
            if m.any(): h[:, m] = e(x[:, m])
        h = h + s.pos
        for l in s.layers: h = l(h, W, s.mask, s.prior)
        a = torch.softmax(s.gate(h), 1); s.pool = a.detach().squeeze(-1); z = (a * h).sum(1); s.z = z
        lc, lg = s.head(z), s.ghead(z); s.glogits = lg
        if s.nogroup: return torch.log_softmax(lc, -1)
        out = torch.empty_like(lc)
        for g in range(3):
            m = s.g == g; out[:, m] = torch.log_softmax(lc[:, m], -1)
        return out + torch.log_softmax(lg, -1)[:, s.g]
def supcon(z, yb, t=0.2):
    z = F.normalize(z, dim=1); S = z @ z.T / t - torch.eye(len(z)) * 1e9; pos = (yb[:, None] == yb[None]).float() - torch.eye(len(z))
    lp = S - torch.logsumexp(S, 1, keepdim=True); n = pos.sum(1); ok = n > 0
    return -(lp * pos).sum(1)[ok].div(n[ok]).mean() if ok.any() else z.sum() * 0
def train(m, X, idx, yy, ep, rng, sc):
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    for e in range(ep):
        m.train(); p = rng.permutation(idx)
        for s in range(0, len(p), 16):
            b = p[s:s + 16]; out = m(X[b] + 0.1 * torch.randn_like(X[b]), Wd[b]); yb = torch.tensor(yy[b])
            loss = F.nll_loss(out, yb) + (0 if m.nogroup else 0.5) * F.cross_entropy(m.glogits, torch.tensor(GRP[yy[b]]))
            if sc: loss = loss + sc * supcon(m.z, yb)
            opt.zero_grad(); loss.backward(); opt.step()
    return m
def run(a, log):
    yy = np.repeat(y, V)
    for seed in map(int, a.seeds.split(',')):
        for fold, tr, te in folds():
            X = features(tr, not a.noresid)
            for k in a.k.split(','):
                k = k if k == 'all' else int(k); sub = pick(tr, k, seed * 100 + fold); rng = np.random.default_rng(seed); lp = 0
                for j in range(a.nens):
                    if not a.mlponly:
                        torch.manual_seed(seed * 10 + j); m = PIGT4(X.shape[2], N, 6, np.zeros((N, N), np.float32), MASK, NT); m.nogroup = a.nogroup
                        m = train(m, X, ex(sub), yy, a.ep, rng, a.supcon); m.eval()
                        with torch.no_grad(): lp = lp + m(X[ex(te)], Wd[ex(te)]).view(len(te), V, -1).mean(1)
                    if a.hetero or a.mlponly:   # feature MLP (Ji-style hand-crafted inputs), trained separately, averaged in log-prob space
                        Hf = D['H'].reshape(NREC * V, -1); mu, sd = Hf[ex(tr)].mean(0), Hf[ex(tr)].std(0) + 1e-6; Hx = torch.tensor(((Hf - mu) / sd).astype(np.float32))
                        torch.manual_seed(seed * 10 + j + 500); mlp = Mm.DANN(Hx.shape[1], 6); opt = torch.optim.AdamW(mlp.parameters(), 1e-3, weight_decay=1e-4); idx = ex(sub)
                        for e in range(a.ep):
                            mlp.train(); p = rng.permutation(idx)
                            for s0 in range(0, len(p), 16):
                                b = p[s0:s0 + 16]; loss = F.cross_entropy(mlp(Hx[b]), torch.tensor(yy[b]), label_smoothing=0.05); opt.zero_grad(); loss.backward(); opt.step()
                        mlp.eval()
                        with torch.no_grad(): lp = lp + torch.log_softmax(mlp(Hx[ex(te)]), -1).view(len(te), V, -1).mean(1)
                log(dict(method=a.method, ablation=a.tag, k=str(k), seed=seed, fold=fold, te=te.tolist(), pred=lp.argmax(1).numpy().tolist()))
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for k, v in [('--seeds', '0,1,2'), ('--tag', 'full'), ('--out', 'res_dso.jsonl'), ('--method', 'pigt4'), ('--k', 'all')]: ap.add_argument(k, default=v)
    ap.add_argument('--noresid', action='store_true'); ap.add_argument('--hetero', action='store_true'); ap.add_argument('--nogroup', action='store_true'); ap.add_argument('--mlponly', action='store_true'); ap.add_argument('--supcon', type=float, default=0.1)
    ap.add_argument('--nens', type=int, default=3); ap.add_argument('--ep', type=int, default=75)
    a = ap.parse_args(); fh = open(a.out, 'a')
    def log(d):
        fh.write(json.dumps(d) + '\n'); fh.flush(); print(d['method'], d['ablation'], d['k'], d['seed'], d['fold'], 'acc=%.3f' % (np.array(d['pred']) == y[np.array(d['te'])]).mean(), flush=True)
    run(a, log)
