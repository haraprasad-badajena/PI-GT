"""Re-implementations of five further graph-network fault-diagnosis methods, and generic GNN backbones on the
PI-GT physics graph. Current-only adaptations; none of this is the authors' code. Details a paper does not give
are our choices and are listed next to each class.

  mrfgcn  : Li et al., "Multireceptive field graph convolutional networks for machine fault diagnosis",
            IEEE TIE 68(12), 2021. Instance graph (node = sample, kNN, Gaussian edge weights) built on the FFT
            spectrum; parallel 1-, 2-, 3-hop graph convolutions fused with learned weights; node classification.
            Graphs are formed from mini-batches of 32 samples, at training and at test (test graphs contain test
            samples only, so no label leaks). k = 5.
  dagcn   : Li et al., "Domain adversarial graph convolutional network for fault diagnosis under variable
            working conditions", IEEE TIM 70, 2021. 1-D CNN on the FFT spectrum (the frequency-domain input
            option of the authors' code base; on the raw current the CNN did not train) -> graph-generation layer
            (with a residual connection from the CNN features: without it the randomly initialised generated
            graph averaged class information away and the network did not train within 75 epochs)
            (learned similarity, top-k) -> MRF-GCN -> classifier; domain discriminator (gradient reversal) and
            MMD between source and target features. Unsupervised domain adaptation: the unlabelled test-fold
            recordings are the target domain (an advantage no other method receives).
  resgcn  : Sun, Tang and Xu, "Fault diagnosis of motor bearing based on data fusion and improved graph
            convolutional network", Electric Machines and Control 29(5), 2025. Node = frequency bin of the
            spectrum, kNN on node features (edge weight 1), three GCN layers (128/64/16) with initial residual
            alpha = 0.4, pooling, FC. Only the current spectrum is available (the paper fuses vibration), so each
            node has the current amplitude (dB) and its first difference as features. k = 8. Nodes are the 400
            bins from 0 to 250 Hz (0.625 Hz resolution), the band containing every rotor and bearing line.
  chebgat : Liao et al., "Research on Chebyshev graph convolutional neural network modeling method for rotating
            equipment fault diagnosis under variable working conditions", Appl. Sci. 14(20), 9208, 2024.
            Instance kNN graph on the spectrum; ChebConv (K = 3) + GAT; self-supervised masked node-feature
            reconstruction trained jointly with node classification (weight 0.5, 20 % masked).
  mmhcan  : Ali et al., "Hypergraph contrastive sensor fusion for multimodal fault diagnosis in induction
            motors" (MM-HCAN), arXiv:2510.15547, 2025. Temporal branch Conv1D(64,7)-pool-Conv1D(128,5)-LSTM;
            spectral branch residual CNN on a 64x64 log-STFT image (ResNet-18 replaced by a stride-2 stem and one
            residual block per stage, widths 32-256, given ~1k training images and CPU training; LSTM hidden 128
            projected to 512); embeddings split into 32 nodes, top-5 cosine hyperedges, 2-layer
            HGNN per modality and cross-modal; attention fusion; triplet loss (margin 0.27, weight 0.1; the
            paper does not give the weight).
  bb_*    : generic GNN backbones (GCN, ChebNet, GAT, GIN, GraphSAGE; as benchmarked by Li et al., MSSP 168,
            108653, 2022) on exactly the PI-GT physics graph and node features, 3 layers, d = 64, mean+max
            readout. Isolates the graph-transformer layer from the graph and features.
"""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GCNConv, ChebConv, GATConv, GINConv, SAGEConv, global_mean_pool, global_max_pool


class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l): ctx.l = l; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.l * g, None


def knn_adj(z, k, gauss=True):
    """Dense symmetric-normalised kNN adjacency with self loops for an instance graph of B samples."""
    B = z.shape[0]; k = min(k, B - 1)
    d = torch.cdist(z, z); d2 = d + torch.eye(B) * 1e9
    idx = d2.topk(k, largest=False).indices
    A = torch.zeros(B, B)
    if gauss:
        sig = d.gather(1, idx).mean().clamp_min(1e-6)
        w = torch.exp(-d.gather(1, idx) ** 2 / sig ** 2)
    else: w = torch.ones(B, k)
    A.scatter_(1, idx, w); A = torch.maximum(A, A.T) + torch.eye(B)
    dg = A.sum(1).rsqrt(); return dg[:, None] * A * dg[None]


class MRF(nn.Module):
    """Multi-receptive-field graph convolution on a dense normalised adjacency: hop-1/2/3 branches, learned fusion."""
    def __init__(s, fin, d, ncls, drop):
        super().__init__()
        s.br = nn.ModuleList([nn.ModuleList([nn.Linear(fin, d), nn.Linear(d, d)]) for _ in range(3)])
        s.w = nn.Parameter(torch.zeros(3)); s.dr = drop; s.head = nn.Linear(d, ncls)
    def feats(s, x, A):
        outs = []
        for hop, (l1, l2) in enumerate(s.br, 1):
            Ah = torch.linalg.matrix_power(A, hop)
            h = F.dropout(F.relu(Ah @ l1(x)), s.dr, s.training); h = F.relu(Ah @ l2(h)); outs.append(h)
        a = torch.softmax(s.w, 0); return sum(a[i] * outs[i] for i in range(3))
    def forward(s, x, A): return s.head(F.dropout(s.feats(x, A), s.dr, s.training))


class MRFGCN(nn.Module):
    instance = True
    def __init__(s, fin, ncls, d=128, k=5, drop=0.3):
        super().__init__(); s.k = k; s.inp = nn.Sequential(nn.Linear(fin, 256), nn.ReLU(), nn.Dropout(drop)); s.mrf = MRF(256, d, ncls, drop)
    def forward(s, x):
        A = knn_adj(x, s.k); return s.mrf(s.inp(x), A)


class CNN1D(nn.Module):
    def __init__(s, d=128):
        super().__init__()
        def b(i, o, k, st): return nn.Sequential(nn.Conv1d(i, o, k, st, k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
        s.f = nn.Sequential(b(1, 16, 15, 2), b(16, 32, 9, 1), b(32, 64, 5, 1), b(64, 64, 3, 1), nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(256, d), nn.ReLU())
    def forward(s, r): return s.f(r.unsqueeze(1))


class DAGCN(nn.Module):
    instance = True; uda = True
    def __init__(s, ncls, d=128, k=5, drop=0.3):
        super().__init__(); s.k = k; s.cnn = CNN1D(d); s.gen = nn.Linear(d, d); s.mrf = MRF(d, d, ncls, drop)
        s.disc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 2)); s.z = None
    def adj(s, h):
        e = F.normalize(s.gen(h), dim=1); S = e @ e.T; B = len(h); k = min(s.k, B - 1)
        S2 = S - torch.eye(B) * 1e9; idx = S2.topk(k).indices; A = torch.zeros(B, B).scatter(1, idx, torch.softmax(S2.gather(1, idx), 1))
        A = (A + A.T) / 2 + torch.eye(B); dg = A.sum(1).rsqrt(); return dg[:, None] * A * dg[None]
    def forward(s, r, lam=0.0):
        h = s.cnn(r); z = s.mrf.feats(h, s.adj(h)) + h; s.z = z; s.dlog = s.disc(GradRev.apply(z, lam))   # residual from CNN features
        return s.mrf.head(F.dropout(z, s.mrf.dr, s.training))


def mmd(a, b):
    def k(x, y):
        d = torch.cdist(x, y) ** 2; bw = d.detach().mean().clamp_min(1e-6)
        return sum(torch.exp(-d / (bw * m)) for m in (0.25, 0.5, 1, 2, 4))
    return k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean()


class ResGCN(nn.Module):
    instance = False
    def __init__(s, ncls, nbin=400, k=8, alpha=0.4, drop=0.2):
        super().__init__(); s.k, s.a, s.n = k, alpha, nbin
        dims = [128, 64, 16]; s.inp = nn.Linear(2, 128); s.convs = nn.ModuleList([GCNConv(i, o) for i, o in zip([128, 128, 64], dims)])
        s.h0 = nn.ModuleList([nn.Linear(128, o) for o in dims]); s.dr = drop; s.head = nn.Linear(32, ncls)
    def forward(s, sp):
        sp = sp[:, :s.n]; B, n = sp.shape; f = torch.stack([sp, F.pad(sp[:, 1:] - sp[:, :-1], (0, 1))], -1)          # (B, n, 2)
        d = torch.cdist(f, f) + torch.eye(n) * 1e9; nb = d.topk(s.k, largest=False).indices      # kNN on node features
        off = (torch.arange(B) * n).view(B, 1, 1); src = (torch.arange(n).view(1, n, 1).expand(B, n, s.k) + off).reshape(-1); dst = (nb + off).reshape(-1)
        ei = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
        x0 = F.relu(s.inp(f.reshape(B * n, 2))); h = x0
        for c, p in zip(s.convs, s.h0):
            h = F.dropout(F.relu((1 - s.a) * c(h, ei) + s.a * p(x0)), s.dr, s.training)
        bt = torch.arange(B).repeat_interleave(n)
        return s.head(torch.cat([global_mean_pool(h, bt), global_max_pool(h, bt)], 1))


class ChebGAT(nn.Module):
    instance = True; recon = True
    def __init__(s, fin, ncls, d=128, k=5, drop=0.3):
        super().__init__(); s.k = k; s.inp = nn.Linear(fin, 256); s.c1 = ChebConv(256, d, K=3); s.c2 = ChebConv(d, d, K=3)
        s.gat = GATConv(d, d // 4, heads=4); s.dr = drop; s.head = nn.Linear(d, ncls); s.dec = nn.Linear(d, fin); s.rl = None
    def forward(s, x):
        B = x.shape[0]; xin = x
        if s.training:
            m = (torch.rand(B, 1) < 0.2).float(); xin = x * (1 - m)
        A = knn_adj(x, s.k, gauss=False) > 0; ei = A.nonzero().T; ei = ei[:, ei[0] != ei[1]]
        h = F.dropout(F.relu(s.inp(xin)), s.dr, s.training); h = F.relu(s.c1(h, ei)); h = F.dropout(F.relu(s.c2(h, ei)), s.dr, s.training); h = F.elu(s.gat(h, ei))
        if s.training: s.rl = (((s.dec(h) - x) ** 2).mean(1) * m.squeeze(1)).sum() / m.sum().clamp_min(1)
        return s.head(F.dropout(h, s.dr, s.training))


def stft_img(r, n=64):
    X = torch.stft(r, 128, 32, window=torch.hann_window(128), return_complex=True).abs()   # (B, 65, T)
    X = torch.log1p(X[:, :64]).unsqueeze(1); X = F.interpolate(X, size=(n, n), mode='bilinear', align_corners=False)
    mn, mx = X.amin((2, 3), keepdim=True), X.amax((2, 3), keepdim=True); return (X - mn) / (mx - mn + 1e-6)


class RB(nn.Module):
    def __init__(s, i, o, st):
        super().__init__(); s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.b1 = nn.BatchNorm2d(o); s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(o)
        s.sk = nn.Sequential() if (i == o and st == 1) else nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o))
    def forward(s, x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sk(x))


class HGNN(nn.Module):
    def __init__(s, d, K=5):
        super().__init__(); s.K = K; s.l1 = nn.Linear(d, d); s.l2 = nn.Linear(d, d)
    def lap(s, h):                               # h (B, N, d): hyperedge j = node j + its top-K cosine neighbours
        B, N, _ = h.shape; hn = F.normalize(h.detach(), dim=-1); S = hn @ hn.transpose(1, 2)
        idx = S.topk(s.K + 1, -1).indices; Hm = torch.zeros(B, N, N).scatter(2, idx, 1.0).transpose(1, 2)   # incidence (node, edge)
        Dv = Hm.sum(2).clamp_min(1).rsqrt(); De = Hm.sum(1).clamp_min(1).reciprocal()
        return Dv[:, :, None] * (Hm * De[:, None]) @ Hm.transpose(1, 2) * Dv[:, None]
    def forward(s, h):
        P = s.lap(h); h = F.relu(P @ s.l1(h)); h = F.relu(P @ s.l2(h)); return h.mean(1)


class MMHCAN(nn.Module):
    instance = False; triplet = True
    def __init__(s, ncls, d=512, nn_=32, drop=0.3):
        super().__init__(); s.nn = nn_; s.dn = d // nn_
        s.tc = nn.Sequential(nn.Conv1d(1, 64, 7, 1, 3), nn.MaxPool1d(2, 2), nn.Conv1d(64, 128, 5, 1, 2), nn.ReLU(), nn.MaxPool1d(16))
        s.lstm = nn.LSTM(128, 128, batch_first=True); s.tp = nn.Linear(128, d)
        s.sc = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(), RB(16, 32, 1), RB(32, 64, 2), RB(64, 128, 2), RB(128, 256, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, d))
        s.ht, s.hs, s.hc = HGNN(s.dn), HGNN(s.dn), HGNN(s.dn)
        s.att = nn.ModuleList([nn.Linear(s.dn, 1) for _ in range(3)]); s.dr = drop; s.head = nn.Linear(s.dn, ncls); s.emb = None
    def forward(s, r):
        B = r.shape[0]; t = s.tc(r.unsqueeze(1)).transpose(1, 2); _, (hT, _) = s.lstm(t); ft = s.tp(hT[-1])
        fs = s.sc(stft_img(r)); nt, ns = ft.view(B, s.nn, s.dn), fs.view(B, s.nn, s.dn)
        et, es, ec = s.ht(nt), s.hs(ns), s.hc(torch.cat([nt, ns], 1)); s.emb = [et, es, ec]
        E = torch.stack([et, es, ec], 1); a = torch.softmax(torch.cat([s.att[i](E[:, i]) for i in range(3)], 1), 1)
        return s.head(F.dropout((a.unsqueeze(-1) * E).sum(1), s.dr, s.training))


def triplet(e, yb, margin=0.27):
    d = torch.cdist(e, e); same = yb[:, None] == yb[None]; eye = torch.eye(len(yb), dtype=torch.bool)
    pos = same & ~eye; neg = ~same; ok = pos.any(1) & neg.any(1)
    if not ok.any(): return e.sum() * 0
    dp = (d * pos).max(1).values; dn = torch.where(neg, d, torch.full_like(d, 1e9)).min(1).values
    return F.relu(dp - dn + margin)[ok].mean()


class Backbone(nn.Module):
    """Generic GNN on the PI-GT physics graph (19 nodes, same features and edges)."""
    instance = False
    def __init__(s, kind, fin, ncls, ei, N, d=64, L=3, drop=0.25):
        super().__init__(); s.register_buffer('ei0', ei); s.N = N; s.inp = nn.Linear(fin, d); s.dr = drop
        def mk():
            if kind == 'gcn': return GCNConv(d, d)
            if kind == 'cheb': return ChebConv(d, d, K=2)
            if kind == 'gat': return GATConv(d, d // 4, heads=4)
            if kind == 'gin': return GINConv(nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d)))
            if kind == 'sage': return SAGEConv(d, d)
        s.convs = nn.ModuleList([mk() for _ in range(L)]); s.head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(drop), nn.Linear(d, ncls))
    def forward(s, x):
        B = x.shape[0]; E = s.ei0.shape[1]; ei = s.ei0.repeat(1, B) + (torch.arange(B) * s.N).repeat_interleave(E)
        h = F.relu(s.inp(x.reshape(B * s.N, -1)))
        for c in s.convs: h = F.dropout(F.relu(c(h, ei)) + h, s.dr, s.training)
        bt = torch.arange(B).repeat_interleave(s.N); return s.head(torch.cat([global_mean_pool(h, bt), global_max_pool(h, bt)], 1))
