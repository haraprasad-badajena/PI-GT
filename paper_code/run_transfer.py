"""Does the DT help on the DSO data? Same PI-GT (group head + supervised contrastive; no operating-point residual so that
DT and real are treated identically). Variants: real-only, DT-only (zero-shot on real), DT + real fused training.
5-fold by load on the DSO recordings; DT runs (50 Hz, 3 phases, all loads) added to training where used. Seeds 0-2, single model."""
import sys, os, json, argparse, numpy as np, torch
sys.path.insert(0, '/home/claude/w3'); import run_dso as R
torch.set_num_threads(int(os.environ.get('NT', '1')))
Dt = np.load('/home/claude/w3/dt_feats.npz')['G']; import pandas as pd; Mt = pd.read_csv('/home/claude/w3/dt_meta.csv')
yt = Mt.cls.map({c: i for i, c in enumerate(R.C)}).values
G = np.concatenate([R.G, Dt]); y = np.concatenate([R.y, yt]); NR, NA, V = len(R.G), len(G), R.V
Fx = G.reshape(NA * V, R.N, -1); Wd = torch.zeros(NA * V, R.N, R.N); Wd[:, R.E[0], R.E[1]] = 1.0; R.Wd = Wd
def ex(i): return (np.asarray(i)[:, None] * V + np.arange(V)[None]).ravel()
DT = np.arange(NR, NA)
A1all = np.concatenate([R.A1, np.load('/home/claude/w3/dt_feats.npz')['OP'][..., 0].mean(1)])
ap = argparse.ArgumentParser(); ap.add_argument('--variant'); ap.add_argument('--resid', action='store_true'); ap.add_argument('--tag', default=None); ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--out', default='res_transfer.jsonl'); a = ap.parse_args()
fh = open(a.out, 'a'); yy = np.repeat(y, V)
for seed in map(int, a.seeds.split(',')):
    for fold, tr, te in R.folds():
        trn = {'real': tr, 'dt': DT, 'fused': np.concatenate([tr, DT])}[a.variant]
        F2 = Fx
        if a.resid:   # operating-point residual, each domain referred to its own healthy reference (DSO: training-fold healthy; DT: DT healthy)
            Gr = G.reshape(NA, V, -1); Z = np.stack([np.ones(NA), A1all, A1all ** 2], 1); Rz = np.zeros_like(Gr)
            hd = tr[R.y[tr] == 0]; cd = np.linalg.lstsq(Z[hd], Gr[hd].mean(1), rcond=None)[0]; Rz[:NR] = Gr[:NR] - (Z[:NR] @ cd)[:, None]
            ht = DT[yt == 0]; ct = np.linalg.lstsq(Z[ht], Gr[ht].mean(1), rcond=None)[0]; Rz[NR:] = Gr[NR:] - (Z[NR:] @ ct)[:, None]
            F2 = np.concatenate([Gr.reshape(NA, V, R.N, -1), Rz.reshape(NA, V, R.N, -1)], -1).reshape(NA * V, R.N, -1)
        ref = F2[ex(trn)]; mu, sd = ref.mean(0, keepdims=True), ref.std(0, keepdims=True) + 1e-6; X = torch.tensor(((F2 - mu) / sd).astype(np.float32))
        torch.manual_seed(seed * 10); rng = np.random.default_rng(seed)
        m = R.PIGT4(X.shape[2], R.N, 6, np.zeros((R.N, R.N), np.float32), R.MASK, R.NT); m = R.train(m, X, ex(trn), yy, 75, rng, 0.1); m.eval()
        with torch.no_grad(): lp = m(X[ex(te)], Wd[ex(te)]).view(len(te), V, -1).mean(1)
        d = dict(method='transfer', ablation=a.tag or a.variant, k='all', seed=seed, fold=fold, te=te.tolist(), pred=lp.argmax(1).numpy().tolist())
        fh.write(json.dumps(d) + '\n'); fh.flush(); print(a.variant, seed, fold, 'acc=%.3f' % (lp.argmax(1).numpy() == R.y[te]).mean(), flush=True)
