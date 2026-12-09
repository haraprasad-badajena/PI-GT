"""Extended benchmark on the harmonised DSO set (9 views): PI-GT v5, the five original comparison methods, five
further graph-network methods and five generic GNN backbones on the PI-GT graph, under several protocols.

  --split load5      5-fold by load (test loads l % 5 == k), the main protocol
          extrap_lh  train on loads 0-11, test on 12-22 (load extrapolation, light -> heavy)
          extrap_hl  train on loads 11-22, test on 0-10 (heavy -> light)
          fewN       5-fold by load, but only N training recordings (loads) per class, drawn at random per seed/fold
  --snr 40,30,...    also evaluate the same trained models on test recordings with added white noise (features
                     recomputed from noisy signals; all normalisation statistics from the clean training fold)

Every method: same views, folds, seeds 0-2, 75 epochs, AdamW 1e-3, no test-label use; per-recording prediction =
mean log-probability over the 9 views."""
import sys, os, json, argparse, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/home/claude/w2'); sys.path.insert(0, '/home/claude/w3')
os.environ.setdefault('FEATS', '/home/claude/w3/dso_feats9.npz')
import methods as Mm, methods_gnn as Mg, methods_gan as Mgan, run_dso as R
torch.set_num_threads(int(os.environ.get('NT', '1')))
C = R.C; GRP = R.GRP; y = R.y; loads = R.loads; V = 9; NC = 6; N, NREC = R.N, R.NREC; EP = int(os.environ.get("EP", "75"))
def load_bundle(p):
    d = np.load(p); return {k: d[k] for k in d.files}
CLEAN = load_bundle('/home/claude/w3/dso_feats9.npz')
def ex(i): return (np.asarray(i)[:, None] * V + np.arange(V)[None]).ravel()
EI = torch.tensor(R.E, dtype=torch.long)

class MixX:
    """Noise-aware training: each training view is drawn, at every access, from a random noise condition
    (clean or one of the SNR bundles); normalisation statistics stay those of the clean training fold."""
    def __init__(s, stack): s.st = stack; s.shape = stack.shape[1:]
    def __len__(s): return s.st.shape[1]
    def __getitem__(s, b):
        b = torch.as_tensor(b); r = torch.randint(0, s.st.shape[0], (len(b),)); return s.st[r, b]
NOISEAUG = False
NORES = False

def splits(name, seed):
    if name == 'load5':
        for k in range(5): yield k, np.where(loads % 5 != k)[0], np.where(loads % 5 == k)[0]
    elif name == 'extrap_lh': yield 0, np.where(loads <= 11)[0], np.where(loads >= 12)[0]
    elif name == 'extrap_hl': yield 0, np.where(loads >= 11)[0], np.where(loads <= 10)[0]
    elif name.startswith('few'):
        n = int(name[3:])
        for k in range(5):
            tr, te = np.where(loads % 5 != k)[0], np.where(loads % 5 == k)[0]; rng = np.random.default_rng(1000 * seed + k)
            yield k, np.concatenate([rng.choice(tr[y[tr] == c], n, replace=False) for c in range(NC)]), te

# ---------------- inputs (normalisation from the clean training fold only) ----------------
def graph_feats(B, tr, st=None):
    Fx = B['G'].reshape(NREC, V, -1); A1 = B['OP'][..., 0].mean(1); Z = np.stack([np.ones(NREC), A1, A1 ** 2], 1)
    if st is None:
        h = tr[y[tr] == 0]; coef = np.linalg.lstsq(Z[h], Fx[h].mean(1), rcond=None)[0]; st = {'coef': coef}
    Rz = Fx - (Z @ st['coef'])[:, None]; X = np.concatenate([Fx.reshape(NREC, V, N, -1), Rz.reshape(NREC, V, N, -1)], -1).reshape(NREC * V, N, -1)
    if NORES: X = Fx.reshape(NREC * V, N, -1)
    if 'mu' not in st: ref = X[ex(tr)]; st['mu'], st['sd'] = ref.mean(0, keepdims=True), ref.std(0, keepdims=True) + 1e-6
    return torch.tensor(((X - st['mu']) / st['sd']).astype(np.float32)), st
def zfeat(A, tr, st=None):
    if st is None: st = {'mu': A[ex(tr)].mean(0), 'sd': A[ex(tr)].std(0) + 1e-6}
    return torch.tensor(((A - st['mu']) / st['sd']).astype(np.float32)), st
def inputs(method, B, tr, st=None):
    if method in ('pigt5',) or method.startswith('bb_'): return graph_feats(B, tr, st)
    if method in ('ji', 'mlp'): return zfeat(B['H'].reshape(-1, 106), tr, st)
    if method in ('mrfgcn', 'chebgat', 'dagcn'): return zfeat(B['S'].reshape(-1, 800), tr, st)
    if method in ('zhang', 'resgcn'): return torch.tensor(B['S'].reshape(-1, 800) / 20.0), {}
    return torch.tensor(B['R'].reshape(-1, 4000)), {}                       # plavos, gnnase, dagcn, mmhcan

def make(method):
    if method == 'ji' or method == 'mlp': return Mm.DANN(106, NC)
    if method == 'zhang': return Mm.SpecCNN(NC)
    if method == 'plavos': return Mm.PlavosGCNLSTM(NC, seg=200, nseg=20)
    if method == 'gnnase': return Mm.GNNASE(NC, seg=80, nseg=50)
    if method == 'mrfgcn': return Mg.MRFGCN(800, NC)
    if method == 'chebgat': return Mg.ChebGAT(800, NC)
    if method == 'dagcn': return Mg.DAGCN(NC)
    if method == 'resgcn': return Mg.ResGCN(NC)
    if method == 'mmhcan': return Mg.MMHCAN(NC)
    if method.startswith('bb_'): return Mg.Backbone(method[3:], 16, NC, EI, N)
    raise ValueError(method)

def train_std(method, m, X, idx, tgt, yy, rng):
    inst = getattr(m, 'instance', False); bs = 32 if inst else 16; opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    nstep = EP * int(np.ceil(len(idx) / bs)); step = 0
    for e in range(EP):
        m.train(); p = rng.permutation(idx)
        for s in range(0, len(p), bs):
            b = p[s:s + bs]
            if len(b) < 4: continue
            yb = torch.tensor(yy[b]); lam = 2 / (1 + np.exp(-10 * step / nstep)) - 1; step += 1
            if getattr(m, 'uda', False):          # DAGCN: source batch + unlabelled target batch in one instance graph
                tb = rng.choice(tgt, len(b), replace=False if len(tgt) >= len(b) else True); xb = torch.cat([X[b], X[tb]])
                out = m(xb, lam); ns = len(b)
                dl = F.cross_entropy(m.dlog, torch.cat([torch.zeros(ns), torch.ones(len(tb))]).long())
                loss = F.cross_entropy(out[:ns], yb, label_smoothing=0.05) + dl + lam * Mg.mmd(m.z[:ns], m.z[ns:])
            else:
                if hasattr(m, 'yb'): m.yb = yb
                out = m(X[b]); loss = F.cross_entropy(out, yb, label_smoothing=0.05)
                if getattr(m, 'recon', False): loss = loss + 0.5 * m.rl
                if getattr(m, 'triplet', False): loss = loss + 0.1 * sum(Mg.triplet(e_, yb) for e_ in m.emb)
            opt.zero_grad(); loss.backward(); opt.step()
    return m

def predict(m, X, idx, rng):
    m.eval(); out = torch.zeros(len(idx), NC)
    with torch.no_grad():
        if getattr(m, 'instance', False):     # instance graphs of 32 test views (test samples only)
            p = np.random.default_rng(7).permutation(len(idx))
            for s in range(0, len(p), 32):
                b = p[s:s + 32]
                if len(b) < 6: b = np.concatenate([b, p[:6 - len(b)]])
                o = torch.log_softmax(m(X[idx[b]]), -1); out[torch.tensor(p[s:s + 32])] = o[:len(p[s:s + 32])]
        else:
            for s in range(0, len(idx), 256): out[s:s + 256] = torch.log_softmax(m(X[idx[s:s + 256]]), -1)
    return out

def chen_pred(B, tr, te):
    Hr = B['H'][:, :, 6:].reshape(-1, 100); ref = dict(zip(CLEAN['ref_loads'], CLEAN['ref'][:, 6:])); Lr = np.repeat(loads, V); yy = np.repeat(y, V)
    res = Hr - np.stack([ref[l] for l in Lr]); Hc = CLEAN['H'][:, :, 6:].reshape(-1, 100); resc = Hc - np.stack([ref[l] for l in Lr]); e = ex(tr)
    cent = np.stack([resc[e][yy[e] == c].mean(0) for c in range(NC)]); cn = cent / np.linalg.norm(cent, axis=1, keepdims=True)
    xt = res[ex(te)]; xt = xt / np.linalg.norm(xt, axis=1, keepdims=True); return (xt @ cn.T).reshape(len(te), V, NC).mean(1).argmax(1)

DTF = None
def dt_bundle():
    """DT 50 Hz runs (3 phases x 138 runs, 9 views): graph features with the residual referred to the DT's own healthy runs."""
    global DTF
    if DTF is None:
        d = np.load('/home/claude/w3/dt_feats9.npz'); mt = pd.read_csv('/home/claude/w3/dt_meta9.csv'); yt = mt.cls.map({c: i for i, c in enumerate(C)}).values
        n = len(yt); Fx = d['G'].reshape(n, V, -1); A1 = d['OP'][..., 0].mean(1); Z = np.stack([np.ones(n), A1, A1 ** 2], 1); h = np.where(yt == 0)[0]
        coef = np.linalg.lstsq(Z[h], Fx[h].mean(1), rcond=None)[0]; Rz = Fx - (Z @ coef)[:, None]
        G2 = np.concatenate([Fx.reshape(n, V, N, -1), Rz.reshape(n, V, N, -1)], -1).reshape(n * V, N, -1); DTF = (G2, d['H'].reshape(n * V, 106), np.repeat(yt, V))
    return DTF
def pigt5(tr, te, seed, bundles, dt=False):
    """PI-GT v5 exactly as run_dso.py --hetero --nens 3 (graph transformer + feature MLP per member).
    dt=True: the DT runs are added to the training set of both branches (normalisation fitted on real-train + DT)."""
    yy = np.repeat(y, V); X, st = graph_feats(CLEAN, tr); H, sth = zfeat(CLEAN['H'].reshape(-1, 106), tr); idx = ex(tr)
    if dt:
        Gd, Hd, yd = dt_bundle(); rs = np.random.default_rng(seed * 100 + 7); n_per = len(idx) // NC     # DT views added 1:1 per class (same budget as the GANs)
        keep = np.concatenate([rs.choice(np.where(yd == c)[0], n_per, replace=False) for c in range(NC)]); Gd, Hd, yd = Gd[keep], Hd[keep], yd[keep]
        raw = graph_feats(CLEAN, tr, {'coef': st['coef'], 'mu': 0, 'sd': 1})[0].numpy()
        allg = np.concatenate([raw[ex(tr)], Gd]); st = {'coef': st['coef'], 'mu': allg.mean(0, keepdims=True), 'sd': allg.std(0, keepdims=True) + 1e-6}
        X = torch.cat([torch.tensor(((raw - st['mu']) / st['sd']).astype(np.float32)), torch.tensor(((Gd - st['mu']) / st['sd']).astype(np.float32))])
        allh = np.concatenate([CLEAN['H'].reshape(-1, 106)[ex(tr)], Hd]); sth = {'mu': allh.mean(0), 'sd': allh.std(0) + 1e-6}
        H = torch.cat([zfeat(CLEAN['H'].reshape(-1, 106), tr, sth)[0], torch.tensor(((Hd - sth['mu']) / sth['sd']).astype(np.float32))])
        yy = np.concatenate([yy, yd]); idx = np.concatenate([idx, NREC * V + np.arange(len(yd))])
    Xs = {k: graph_feats(b, tr, dict(st))[0] for k, b in bundles.items()}; Hs = {k: zfeat(b['H'].reshape(-1, 106), tr, sth)[0] for k, b in bundles.items()}
    if NOISEAUG and not dt: X = MixX(torch.stack([Xs[k] for k in bundles])); H = MixX(torch.stack([Hs[k] for k in bundles]))
    R.Wd = torch.zeros(len(X), N, N); R.Wd[:, R.E[0], R.E[1]] = 1.0
    Wte = R.Wd[:len(ex(te))]; lp = {k: 0 for k in bundles}; rng = np.random.default_rng(seed)
    for j in range(3):
        torch.manual_seed(seed * 10 + j); m = R.PIGT4(X.shape[-1], N, 6, np.zeros((N, N), np.float32), R.MASK, R.NT)
        m = R.train(m, X, idx, yy, EP, rng, 0.1); m.eval()
        torch.manual_seed(seed * 10 + j + 500); mlp = Mm.DANN(106, 6); opt = torch.optim.AdamW(mlp.parameters(), 1e-3, weight_decay=1e-4)
        for e in range(EP):
            mlp.train(); p = rng.permutation(idx)
            for s0 in range(0, len(p), 16):
                b = p[s0:s0 + 16]; loss = F.cross_entropy(mlp(H[b]), torch.tensor(yy[b]), label_smoothing=0.05); opt.zero_grad(); loss.backward(); opt.step()
        mlp.eval()
        with torch.no_grad():
            for k in bundles:
                lp[k] = lp[k] + m(Xs[k][ex(te)], Wte).view(len(te), V, -1).mean(1) + torch.log_softmax(mlp(Hs[k][ex(te)]), -1).view(len(te), V, -1).mean(1)
    return {k: v.argmax(1).numpy() for k, v in lp.items()}

def gt1(tr, te, seed, bundles):
    """Graph-transformer branch of PI-GT alone: one model, no feature MLP, no ensemble (for the backbone comparison)."""
    yy = np.repeat(y, V); X, st = graph_feats(CLEAN, tr); Xs = {k: graph_feats(b, tr, dict(st))[0] for k, b in bundles.items()}
    if NOISEAUG: X = MixX(torch.stack([Xs[k] for k in bundles]))
    R.Wd = torch.zeros(NREC * V, N, N); R.Wd[:, R.E[0], R.E[1]] = 1.0; rng = np.random.default_rng(seed)
    torch.manual_seed(seed * 10); m = R.PIGT4(X.shape[-1], N, 6, np.zeros((N, N), np.float32), R.MASK, R.NT); m = R.train(m, X, ex(tr), yy, EP, rng, 0.1); m.eval()
    with torch.no_grad(): return {k: m(Xs[k][ex(te)], R.Wd[:len(ex(te))]).view(len(te), V, -1).mean(1).argmax(1).numpy() for k in bundles}

def gan_pred(method, tr, te, seed, bundles):
    """Train the generator on the training fold, add synthetic/translated samples 1:1 per class, train the classifier."""
    yy = np.repeat(y, V); idx = ex(tr); torch.manual_seed(seed); rng = np.random.default_rng(seed); n_per = len(idx) // NC
    key = 'S'; sc = 1 / 20.0
    X = torch.tensor(CLEAN[key].reshape(NREC * V, -1) * sc)
    if method == 'acgan': Xs, ys = Mgan.acgan_synth(X[idx], yy[idx], NC, n_per, rng); clf = Mm.SpecCNN(NC)
    elif method == 'wgangp': Xs, ys = Mgan.wgangp_synth(X[idx], yy[idx], NC, n_per, rng); clf = Mm.SpecCNN(NC)
    elif method == 'fsgan': Xs, ys = Mgan.fsgan_synth(X[idx], yy[idx], NC, n_per, rng); clf = Mgan.AMSpecCNN(NC)
    elif method == 'cyclegan':
        d = np.load('/home/claude/w3/dt_spec9.npz'); mt = pd.read_csv('/home/claude/w3/dt_meta9.csv')
        XA = torch.tensor(d['S'].reshape(-1, 800) * sc); ys = np.repeat(mt.cls.map({c: i for i, c in enumerate(C)}).values, V)
        Xs = Mgan.cyclegan_translate(XA, X[idx], rng); clf = Mm.SpecCNN(NC)
        keep = np.concatenate([rng.choice(np.where(ys == c)[0], n_per, replace=False) for c in range(NC)]); Xs, ys = Xs[keep], ys[keep]   # 1:1 per class
    Xc = torch.cat([X, Xs.float()]); yc = np.concatenate([yy, ys]); ic = np.concatenate([idx, NREC * V + np.arange(len(ys))])
    m = train_std(method, clf, Xc, ic, None, yc, rng); out = {}
    for k, b in bundles.items():
        Xk = torch.tensor(b[key].reshape(NREC * V, -1) * sc); out[k] = predict(m, Xk, ex(te), rng).view(len(te), V, -1).mean(1).argmax(1).numpy()
    return out

def run(method, split, seed, bundles, log):
    yy = np.repeat(y, V)
    for fold, tr, te in splits(split, seed):
        if method == 'chen': preds = {k: chen_pred(b, tr, te) for k, b in bundles.items()}
        elif method == 'pigt5': preds = pigt5(tr, te, seed, bundles)
        elif method == 'pigt5dt': preds = pigt5(tr, te, seed, bundles, dt=True)
        elif method == 'gt1': preds = gt1(tr, te, seed, bundles)
        elif method == 'pigt5nr':
            global NORES; NORES = True; preds = pigt5(tr, te, seed, bundles); NORES = False
        elif method in ('acgan', 'wgangp', 'cyclegan', 'fsgan'): preds = gan_pred(method, tr, te, seed, bundles)
        else:
            X, st = inputs(method, CLEAN, tr); torch.manual_seed(seed); rng = np.random.default_rng(seed)
            Xtr = MixX(torch.stack([X] + [inputs(method, b, tr, dict(st))[0] for k, b in bundles.items() if k != 'clean'])) if NOISEAUG else X
            m = train_std(method, make(method), Xtr, ex(tr), ex(te), yy, rng); preds = {}
            for k, b in bundles.items():
                Xk = X if k == 'clean' else inputs(method, b, tr, dict(st))[0]
                if getattr(m, 'uda', False) and k != 'clean': Xk = Xk     # DAGCN adapted to clean target; noisy eval as-is
                preds[k] = predict(m, Xk, ex(te), rng).view(len(te), V, -1).mean(1).argmax(1).numpy()
        for k, pr in preds.items():
            log(dict(method=method, split=split, snr=k, seed=seed, fold=fold, te=te.tolist(), pred=np.asarray(pr).tolist()))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--methods'); ap.add_argument('--split', default='load5'); ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--snr', default=''); ap.add_argument('--out', default='res_ext.jsonl'); ap.add_argument('--noiseaug', action='store_true'); a = ap.parse_args()
    NOISEAUG = a.noiseaug
    bundles = {'clean': CLEAN}
    for s in [q for q in a.snr.split(',') if q]: bundles[s] = load_bundle(f'/home/claude/w3/dso_feats9_snr{s}.npz')
    fh = open(a.out, 'a')
    def log(d):
        if NOISEAUG: d['split'] = d['split'] + '_naug'
        fh.write(json.dumps(d) + '\n'); fh.flush()
        print(d['method'], d['split'], d['snr'], d['seed'], d['fold'], 'acc=%.3f' % (np.array(d['pred']) == y[np.array(d['te'])]).mean(), flush=True)
    for mth in a.methods.split(','):
        for s in map(int, a.seeds.split(',')): run(mth, a.split, s, bundles, log)
