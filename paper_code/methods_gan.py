"""GAN-based comparison methods (current-only re-implementations; not the authors' code). In every case the
generator is trained on the training fold only and synthetic samples are added 1:1 per class to the real
training views. To isolate the effect of the generator, every GAN method operates on the same log-spectrum and
feeds the same 1-D CNN as Zhang et al. (which is therefore the no-augmentation reference), trained for the same
75 epochs; Few-shot GAN keeps its large-margin head because it is part of that method. Departures: ACGAN
generates spectra rather than time signals (Shao et al. generate raw vibration); cWGAN-GP is not followed by the
CLSTM-WELM stage of Jalayer et al. (a CLSTM on these spectra reached only 20 % accuracy without augmentation).

  acgan    : Shao, Wang and Yan, "Generative adversarial networks for data augmentation in machine fault
             diagnosis", Comput. Ind. 106, 2019. ACGAN generating 1-D raw signals (here 4000-sample current
             views), batch-normalised transposed-conv generator, conv discriminator with auxiliary classifier;
             1-D CNN classifier on raw signals.
  wgangp   : Jalayer et al., "Fault detection and diagnosis with imbalanced and noisy data: a hybrid framework
             for rotating machinery", Machines 10(4), 237, 2022. Conditional WGAN-GP (5 critic steps, lambda 10)
             on the FFT spectrum; convolutional-LSTM classifier (the weighted-ELM output stage is replaced by a
             softmax layer).
  cyclegan : Di Maggio, Brusa and Delprete, "Zero-shot generative AI for rotating machinery fault diagnosis:
             synthesizing highly realistic training data via cycle-consistent adversarial networks", Appl. Sci.
             13(22), 12458, 2023. Unpaired CycleGAN translating simulated (our DT, 50 Hz, all loads, 3 phases)
             spectra into the measured domain (LSGAN, cycle 10, identity 5; residual 1-D generators with 3 blocks of
             16 channels and 1000 iterations, for CPU training); CNN trained on translated DT + real.
             (The paper translates wavelet images of vibration; the current log-spectrum is used here.)
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


def _labels(n_per, ncls): return torch.tensor(np.repeat(np.arange(ncls), n_per))


# ---------------- ACGAN on raw current (Shao et al. 2019) ----------------
class GenRaw(nn.Module):
    def __init__(s, ncls, z=100, L=4000):
        super().__init__(); s.L0 = L // 16; s.emb = nn.Embedding(ncls, z); s.fc = nn.Linear(z, 128 * s.L0)
        def up(i, o): return nn.Sequential(nn.ConvTranspose1d(i, o, 4, 2, 1), nn.BatchNorm1d(o), nn.ReLU())
        s.net = nn.Sequential(nn.BatchNorm1d(128), nn.ReLU(), up(128, 64), up(64, 32), up(32, 16), nn.ConvTranspose1d(16, 1, 4, 2, 1))
    def forward(s, z, c): return 2.5 * torch.tanh(s.net(s.fc(z * s.emb(c)).view(-1, 128, s.L0)).squeeze(1) / 2.5)


class DiscRaw(nn.Module):
    def __init__(s, ncls):
        super().__init__()
        def b(i, o): return nn.Sequential(nn.Conv1d(i, o, 9, 4, 4), nn.LeakyReLU(0.2), nn.Dropout(0.25))
        s.f = nn.Sequential(b(1, 16), b(16, 32), b(32, 64), b(64, 64), nn.AdaptiveAvgPool1d(4), nn.Flatten())
        s.adv = nn.Linear(256, 1); s.aux = nn.Linear(256, ncls)
    def forward(s, x): h = s.f(x.unsqueeze(1)); return s.adv(h).squeeze(1), s.aux(h)


def acgan_synth(X, yb, ncls, n_per, rng, iters=1500, bs=64):
    G, D = GenRaw(ncls, L=X.shape[1]), DiscRaw(ncls); oG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999)); oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    yt = torch.tensor(yb)
    for it in range(iters):
        b = rng.integers(0, len(X), bs); xr, cr = X[b], yt[b]; z = torch.randn(bs, 100); cf = torch.randint(0, ncls, (bs,)); xf = G(z, cf)
        ar, pr = D(xr); af, pf = D(xf.detach())
        ld = F.binary_cross_entropy_with_logits(ar, torch.full_like(ar, 0.9)) + F.binary_cross_entropy_with_logits(af, torch.zeros_like(af)) + F.cross_entropy(pr, cr) + F.cross_entropy(pf, cf)
        oD.zero_grad(); ld.backward(); oD.step()
        af, pf = D(xf); lg = F.binary_cross_entropy_with_logits(af, torch.ones_like(af)) + F.cross_entropy(pf, cf); oG.zero_grad(); lg.backward(); oG.step()
    G.eval(); c = _labels(n_per, ncls)
    with torch.no_grad(): return G(torch.randn(len(c), 100), c), c.numpy()


class RawCNN(nn.Module):
    def __init__(s, ncls):
        super().__init__()
        def b(i, o, k, st): return nn.Sequential(nn.Conv1d(i, o, k, st, k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
        s.f = nn.Sequential(b(1, 16, 64, 8), b(16, 32, 3, 1), b(32, 64, 3, 1), b(64, 64, 3, 1), nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, ncls))
    def forward(s, r): return s.f(r.unsqueeze(1))


# ---------------- conditional WGAN-GP on the spectrum (Jalayer et al. 2022) ----------------
class GenSp(nn.Module):
    def __init__(s, ncls, n=800, z=64):
        super().__init__(); s.emb = nn.Embedding(ncls, 16)
        s.net = nn.Sequential(nn.Linear(z + 16, 256), nn.LeakyReLU(0.2), nn.Linear(256, 512), nn.LeakyReLU(0.2), nn.Linear(512, n))
    def forward(s, z, c): return s.net(torch.cat([z, s.emb(c)], 1))


class CriticSp(nn.Module):
    def __init__(s, ncls, n=800):
        super().__init__(); s.emb = nn.Embedding(ncls, 16)
        s.net = nn.Sequential(nn.Linear(n + 16, 512), nn.LeakyReLU(0.2), nn.Linear(512, 256), nn.LeakyReLU(0.2), nn.Linear(256, 1))
    def forward(s, x, c): return s.net(torch.cat([x, s.emb(c)], 1)).squeeze(1)


def wgangp_synth(X, yb, ncls, n_per, rng, iters=1500, bs=64, ncrit=5, lam=10.0):
    G, D = GenSp(ncls, X.shape[1]), CriticSp(ncls, X.shape[1]); oG = torch.optim.Adam(G.parameters(), 1e-4, betas=(0.5, 0.9)); oD = torch.optim.Adam(D.parameters(), 1e-4, betas=(0.5, 0.9))
    yt = torch.tensor(yb)
    for it in range(iters):
        for _ in range(ncrit):
            b = rng.integers(0, len(X), bs); xr, c = X[b], yt[b]; xf = G(torch.randn(bs, 64), c).detach()
            e = torch.rand(bs, 1); xi = (e * xr + (1 - e) * xf).requires_grad_(True)
            gr = torch.autograd.grad(D(xi, c).sum(), xi, create_graph=True)[0]
            ld = D(xf, c).mean() - D(xr, c).mean() + lam * ((gr.norm(dim=1) - 1) ** 2).mean(); oD.zero_grad(); ld.backward(); oD.step()
        c = torch.randint(0, ncls, (bs,)); lg = -D(G(torch.randn(bs, 64), c), c).mean(); oG.zero_grad(); lg.backward(); oG.step()
    G.eval(); c = _labels(n_per, ncls)
    with torch.no_grad(): return G(torch.randn(len(c), 64), c), c.numpy()


class CLSTM(nn.Module):
    def __init__(s, ncls):
        super().__init__()
        s.c = nn.Sequential(nn.Conv1d(1, 32, 7, 1, 3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4), nn.Conv1d(32, 64, 5, 1, 2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(4))
        s.l = nn.LSTM(64, 64, batch_first=True); s.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, ncls))
    def forward(s, x): _, (h, _) = s.l(s.c(x.unsqueeze(1)).transpose(1, 2)); return s.h(h[-1])


# ---------------- CycleGAN DT -> measured (Di Maggio et al. 2023) ----------------
class ResG(nn.Module):
    def __init__(s, ch=16, nb=3):
        super().__init__(); s.inp = nn.Sequential(nn.Conv1d(1, ch, 7, 1, 3), nn.InstanceNorm1d(ch), nn.ReLU())
        s.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(ch, ch, 5, 1, 2), nn.InstanceNorm1d(ch), nn.ReLU(), nn.Conv1d(ch, ch, 5, 1, 2), nn.InstanceNorm1d(ch)) for _ in range(nb)])
        s.out = nn.Conv1d(ch, 1, 7, 1, 3)
    def forward(s, x):
        h = s.inp(x.unsqueeze(1))
        for b in s.blocks: h = h + b(h)
        return x + s.out(h).squeeze(1)


class PatchD(nn.Module):
    def __init__(s):
        super().__init__(); s.net = nn.Sequential(nn.Conv1d(1, 32, 8, 4, 2), nn.LeakyReLU(0.2), nn.Conv1d(32, 64, 8, 4, 2), nn.InstanceNorm1d(64), nn.LeakyReLU(0.2), nn.Conv1d(64, 1, 4, 1, 1))
    def forward(s, x): return s.net(x.unsqueeze(1))


def cyclegan_translate(XA, XB, rng, iters=1000, bs=32, lc=10.0, li=5.0):
    GAB, GBA, DA, DB = ResG(), ResG(), PatchD(), PatchD()
    oG = torch.optim.Adam(list(GAB.parameters()) + list(GBA.parameters()), 2e-4, betas=(0.5, 0.999)); oD = torch.optim.Adam(list(DA.parameters()) + list(DB.parameters()), 2e-4, betas=(0.5, 0.999))
    mse = lambda p, t: ((p - t) ** 2).mean()
    for it in range(iters):
        a = XA[rng.integers(0, len(XA), bs)]; b = XB[rng.integers(0, len(XB), bs)]
        fb, fa = GAB(a), GBA(b)
        lg = mse(DB(fb), 1) + mse(DA(fa), 1) + lc * ((GBA(fb) - a).abs().mean() + (GAB(fa) - b).abs().mean()) + li * ((GAB(b) - b).abs().mean() + (GBA(a) - a).abs().mean())
        oG.zero_grad(); lg.backward(); oG.step()
        ld = mse(DB(b), 1) + mse(DB(fb.detach()), 0) + mse(DA(a), 1) + mse(DA(fa.detach()), 0); oD.zero_grad(); ld.backward(); oD.step()
    GAB.eval()
    with torch.no_grad(): return torch.cat([GAB(XA[s:s + 256]) for s in range(0, len(XA), 256)])


# ---------------- Few-shot GAN (Ren, Zhu, Liu and Feng, IEEE TIM 72, 3516814, 2023) ----------------
# A GAN pre-trained on the sample-rich class (healthy) is fine-tuned per fault class with an anchor loss that
# ties fixed latent codes to real samples of that class; the classifier uses large-margin (additive-margin
# softmax) learning. Spectrum domain, WGAN-GP objective, as for wgangp.
def _wgan_steps(G, D, oG, oD, X, rng, iters, bs, ncrit=5, lam=10.0, anchors=None, la=10.0):
    c0 = torch.zeros(bs, dtype=torch.long)
    for it in range(iters):
        for _ in range(ncrit):
            b = rng.integers(0, len(X), bs); xr = X[b]; xf = G(torch.randn(bs, 64), c0).detach()
            e = torch.rand(bs, 1); xi = (e * xr + (1 - e) * xf).requires_grad_(True)
            gr = torch.autograd.grad(D(xi, c0).sum(), xi, create_graph=True)[0]
            ld = D(xf, c0).mean() - D(xr, c0).mean() + lam * ((gr.norm(dim=1) - 1) ** 2).mean(); oD.zero_grad(); ld.backward(); oD.step()
        lg = -D(G(torch.randn(bs, 64), c0), c0).mean()
        if anchors is not None:
            za, xa = anchors; lg = lg + la * ((G(za, torch.zeros(len(za), dtype=torch.long)) - xa) ** 2).mean()
        oG.zero_grad(); lg.backward(); oG.step()


def fsgan_synth(X, yb, ncls, n_per, rng, iters=800, ft_iters=300, bs=64, n_anchor=8):
    import copy
    G, D = GenSp(1, X.shape[1]), CriticSp(1, X.shape[1]); mk = lambda m: torch.optim.Adam(m.parameters(), 1e-4, betas=(0.5, 0.9))
    oG, oD = mk(G), mk(D); _wgan_steps(G, D, oG, oD, X[yb == 0], rng, iters, bs)
    out, lab = [], []
    for c in range(ncls):
        if c == 0: Gc = G
        else:
            Gc, Dc = copy.deepcopy(G), copy.deepcopy(D); Xc = X[yb == c]; k = min(n_anchor, len(Xc))
            anc = (torch.randn(k, 64), Xc[rng.choice(len(Xc), k, replace=False)]); _wgan_steps(Gc, Dc, mk(Gc), mk(Dc), Xc, rng, ft_iters, bs, anchors=anc)
        Gc.eval()
        with torch.no_grad(): out.append(Gc(torch.randn(n_per, 64), torch.zeros(n_per, dtype=torch.long)))
        Gc.train(); lab += [c] * n_per
    return torch.cat(out), np.array(lab)


class AMSpecCNN(nn.Module):
    """1-D CNN on the spectrum with an additive-margin softmax head (s = 30, m = 0.35) for large-margin learning."""
    def __init__(s, ncls, sc=30.0, m=0.35):
        super().__init__()
        def b(i, o, k): return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
        s.f = nn.Sequential(b(1, 16, 9), b(16, 32, 7), b(32, 64, 5), b(64, 64, 3), nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 64))
        s.W = nn.Parameter(torch.randn(ncls, 64) * 0.1); s.s, s.m = sc, m; s.yb = None
    def forward(s, x):
        cos = F.normalize(s.f(x.unsqueeze(1)), dim=1) @ F.normalize(s.W, dim=1).T
        if s.training and s.yb is not None: cos = cos - s.m * F.one_hot(s.yb, cos.shape[1])
        return s.s * cos
