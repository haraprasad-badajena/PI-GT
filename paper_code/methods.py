"""PI-GT-DT and re-implementations of the five comparison papers (current-only adaptations).

Re-implementations follow each paper's description; details not given in the papers are our choices and
are documented here. None of these is the authors' code.

  plavos  : Plavos et al., IEEE TIA 2026  - time segments of the current as graph nodes, edges from segment
            similarity (cosine kNN, per sample), GCN layers, LSTM over the node sequence.  (stray flux not available)
  gnnase  : Bentrad et al., GNN-ASE, arXiv 2025 - GNN on raw signals without preprocessing; raw-segment nodes,
            fixed temporal topology, GraphSAGE, mean+max readout. (vibration channel not available)
  zhang   : Zhang et al., 2025 - DT-assisted: a deep network trained on a physically-virtually fused dataset
            (DT synthetic + limited measured, mixed in one training set). 1D-CNN on the current spectrum.
            (temperature channel not available)
  chen    : Chen et al., Energies 2025 - DT residual: residual between measured current spectrum and the DT's
            healthy output at the same operating point; faults identified from the residual
            (nearest-template classification).
  ji      : Ji et al. (MERL), SDEMPED 2025 - physics-model simulation + feature extraction + domain adaptation
            to align simulation with limited real data. DQ transform impossible with one phase, so
            hand-crafted time/spectral features are used; DANN for alignment.
  pigt    : proposed PI-GT-DT - physics-informed order-band graph + graph transformer with DT attention prior,
            pre-trained on DT data, fine-tuned on real.
"""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, global_mean_pool, global_max_pool


# ---------------- PI-GT (proposed) ----------------
class GTLayer(nn.Module):
    def __init__(s, d, H, drop):
        super().__init__(); s.H, s.dh = H, d // H
        s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
        s.we = nn.Parameter(torch.zeros(H)); s.alpha = nn.Parameter(torch.ones(H))
        s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d)); s.dr = nn.Dropout(drop)
        s.attn = None

    def forward(s, h, W, mask, prior):
        B, N, D = h.shape
        q, k, v = s.qkv(h).view(B, N, 3, s.H, s.dh).permute(2, 0, 3, 1, 4)
        lg = q @ k.transpose(-1, -2) / math.sqrt(s.dh) + s.we.view(1, -1, 1, 1) * W.unsqueeze(1) \
            + s.alpha.view(1, -1, 1, 1) * prior.view(1, 1, N, N)
        lg = lg.masked_fill(~mask.view(1, 1, N, N), float('-inf'))
        a = torch.softmax(lg, -1); s.attn = a.detach()
        h = s.n1(h + s.dr(s.o((s.dr(a) @ v).transpose(1, 2).reshape(B, N, D))))
        return s.n2(h + s.dr(s.ff(h)))


class PIGT(nn.Module):
    def __init__(s, fin, N, ncls, prior, mask, d=64, H=4, L=3, drop=0.2):
        super().__init__()
        s.register_buffer('prior', torch.tensor(prior)); s.register_buffer('mask', torch.tensor(mask))
        s.enc = nn.Sequential(nn.Linear(fin, d), nn.GELU(), nn.Linear(d, d)); s.pos = nn.Parameter(torch.zeros(1, N, d))
        s.layers = nn.ModuleList([GTLayer(d, H, drop) for _ in range(L)])
        s.gate = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        s.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, ncls)); s.pool = None

    def forward(s, x, W):
        h = s.enc(x) + s.pos
        for l in s.layers: h = l(h, W, s.mask, s.prior)
        a = torch.softmax(s.gate(h), 1); s.pool = a.detach().squeeze(-1)
        return s.head((a * h).sum(1))


# ---------------- Plavos et al. (TIA 2026): similarity graph + GCN + LSTM ----------------
class PlavosGCNLSTM(nn.Module):
    def __init__(s, ncls, seg=250, nseg=20, d=64, knn=4, drop=0.2):
        super().__init__(); s.seg, s.nseg, s.knn = seg, nseg, knn
        s.emb = nn.Linear(seg, d); s.g1 = GCNConv(d, d); s.g2 = GCNConv(d, d)
        s.lstm = nn.LSTM(d, d, batch_first=True); s.dr = drop; s.head = nn.Linear(d, ncls)

    def forward(s, r):
        B = r.shape[0]; x = r[:, :s.seg * s.nseg].reshape(B, s.nseg, s.seg)
        xn = F.normalize(x, dim=-1); sim = xn @ xn.transpose(1, 2)
        sim = sim - 2 * torch.eye(s.nseg).unsqueeze(0)                      # exclude self
        nb = sim.topk(s.knn, -1).indices                                     # (B, n, k)
        src = (torch.arange(s.nseg).view(1, -1, 1).expand(B, -1, s.knn) + (torch.arange(B) * s.nseg).view(-1, 1, 1)).reshape(-1)
        dst = (nb + (torch.arange(B) * s.nseg).view(-1, 1, 1)).reshape(-1)
        ei = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
        h = s.emb(x).reshape(B * s.nseg, -1)
        h = F.dropout(F.relu(s.g1(h, ei)), s.dr, s.training); h = F.relu(s.g2(h, ei))
        o, _ = s.lstm(h.reshape(B, s.nseg, -1))
        return s.head(F.dropout(o[:, -1], s.dr, s.training))


# ---------------- Bentrad et al. GNN-ASE (2025): GNN on raw signal, fixed topology ----------------
class GNNASE(nn.Module):
    def __init__(s, ncls, seg=100, nseg=50, d=64, drop=0.2):
        super().__init__(); s.seg, s.nseg = seg, nseg
        e = [(i, i + 1) for i in range(nseg - 1)] + [(i, i + 2) for i in range(nseg - 2)]
        ei = torch.tensor(e).T; s.register_buffer('ei', torch.cat([ei, ei.flip(0)], 1))
        s.emb = nn.Linear(seg, d); s.c = nn.ModuleList([SAGEConv(d, d) for _ in range(3)]); s.dr = drop
        s.head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(drop), nn.Linear(d, ncls))

    def forward(s, r):
        B = r.shape[0]; x = r[:, :s.seg * s.nseg].reshape(B * s.nseg, s.seg)
        E = s.ei.shape[1]; ei = s.ei.repeat(1, B) + (torch.arange(B) * s.nseg).repeat_interleave(E)
        batch = torch.arange(B).repeat_interleave(s.nseg)
        h = s.emb(x)
        for c in s.c: h = F.dropout(F.relu(c(h, ei)), s.dr, s.training)
        return s.head(torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], 1))


# ---------------- Zhang et al. (2025): CNN on fused DT + measured data ----------------
class SpecCNN(nn.Module):
    def __init__(s, ncls, drop=0.3):
        super().__init__()
        def b(i, o, k): return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
        s.f = nn.Sequential(b(1, 16, 9), b(16, 32, 7), b(32, 64, 5), b(64, 64, 3), nn.AdaptiveAvgPool1d(4))
        s.h = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(256, ncls))

    def forward(s, sp):
        return s.h(s.f(sp.unsqueeze(1)))


# ---------------- Ji et al. (SDEMPED 2025): features + DANN ----------------
class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l): ctx.l = l; return x.view_as(x)

    @staticmethod
    def backward(ctx, g): return -ctx.l * g, None


class DANN(nn.Module):
    def __init__(s, fin, ncls, d=128, drop=0.3):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(fin, d), nn.ReLU(), nn.Dropout(drop), nn.Linear(d, d), nn.ReLU())
        s.c = nn.Linear(d, ncls); s.d = nn.Sequential(nn.Linear(d, d // 2), nn.ReLU(), nn.Linear(d // 2, 2))

    def forward(s, x, lam=0.0, domain=False):
        z = s.f(x)
        return (s.c(z), s.d(GradRev.apply(z, lam))) if domain else s.c(z)


# ---------------- PI-GT-DT v2 (proposed, improved) ----------------
class PIGT2(nn.Module):
    """Node-type-aware encoders (order band / fault-frequency pair / high-band envelope), graph transformer with
    edge-weight and DT-prior attention bias on the physics topology, attention pooling, and a two-level head:
    fault group (healthy / rotor / bearing) + fault class. Prediction combines both: p(c) * p(group(c))."""
    GROUP = [0, 1, 1, 2, 2, 2]

    def __init__(s, fin, N, ncls, prior, mask, node_type, d=64, H=4, L=3, drop=0.25):
        super().__init__()
        s.register_buffer('prior', torch.tensor(prior)); s.register_buffer('mask', torch.tensor(mask))
        s.register_buffer('nt', torch.tensor(node_type)); nT = int(node_type.max()) + 1
        s.enc = nn.ModuleList([nn.Sequential(nn.Linear(fin, d), nn.GELU(), nn.Linear(d, d)) for _ in range(nT)])
        s.pos = nn.Parameter(torch.zeros(1, N, d))
        s.layers = nn.ModuleList([GTLayer(d, H, drop) for _ in range(L)])
        s.gate = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        s.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, ncls))
        s.ghead = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, 3))
        s.register_buffer('g', torch.tensor(PIGT2.GROUP)); s.pool = None; s.glogits = None

    def forward(s, x, W):
        h = torch.zeros(x.shape[0], x.shape[1], s.pos.shape[-1])
        for t, e in enumerate(s.enc):
            m = s.nt == t
            if m.any(): h[:, m] = e(x[:, m])
        h = h + s.pos
        for l in s.layers: h = l(h, W, s.mask, s.prior)
        a = torch.softmax(s.gate(h), 1); s.pool = a.detach().squeeze(-1); z = (a * h).sum(1)
        lc, lg = s.head(z), s.ghead(z); s.glogits = lg
        return torch.log_softmax(lc, -1) + torch.log_softmax(lg, -1)[:, s.g]
