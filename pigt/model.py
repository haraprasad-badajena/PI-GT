"""PI-GT model: type-specific node encoders, graph transformer with physics-restricted attention, attention pooling
and the group-first decision (Section III-E and III-F of the paper), plus the feature-branch MLP.

The layers are those used for every result in the paper. Module construction order is kept as in the research
code, so that a given seed gives the same initial weights and reproduces the logged runs.
"""
import math
import torch
import torch.nn as nn

GROUPS = [0, 1, 1, 2, 2, 2]          # healthy | rotor (BRB, BER) | bearing (inner, outer, ball)


class GTLayer(nn.Module):
    """One graph-transformer layer, Eqs. (17)-(20).

    Score of head m:  e_ij = q_i.k_j / sqrt(d_h) + we_m * W_ij (+ alpha_m * P_ij),  softmax over the admissible
    pairs given by `mask` (graph neighbours and the node itself). `we` starts at zero. P is an optional fixed
    prior (all zeros in the paper, so `alpha` has no effect there). Post-LN residual blocks, FFN width 2d, GELU."""

    def __init__(self, d, H, drop):
        super().__init__()
        self.H, self.dh = H, d // H
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.we = nn.Parameter(torch.zeros(H))
        self.alpha = nn.Parameter(torch.ones(H))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.dr = nn.Dropout(drop)
        self.attn = None                                   # last attention weights (B, H, N, N), for inspection

    def forward(self, h, W, mask, prior):
        B, N, D = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        W = W if W.dim() == 3 else W.unsqueeze(0)
        lg = (q @ k.transpose(-1, -2) / math.sqrt(self.dh) + self.we.view(1, -1, 1, 1) * W.unsqueeze(1)
              + self.alpha.view(1, -1, 1, 1) * prior.view(1, 1, N, N))
        lg = lg.masked_fill(~mask.view(1, 1, N, N), float('-inf'))
        a = torch.softmax(lg, -1)
        self.attn = a.detach()
        h = self.n1(h + self.dr(self.o((self.dr(a) @ v).transpose(1, 2).reshape(B, N, D))))
        return self.n2(h + self.dr(self.ff(h)))


class PIGT(nn.Module):
    """Graph branch of PI-GT.

    Args:
        fin:        features per node (16 = 8 graph features + their operating-point residuals)
        n_nodes:    number of graph nodes (19)
        n_classes:  number of classes (6)
        prior:      (N, N) fixed attention prior (zeros in the paper)
        mask:       (N, N) boolean admissible pairs (pigt.graph.MASK)
        node_type:  (N,) node-type index (pigt.graph.NODE_TYPES)
        group_first: use the group-first decision of Eq. (22); False gives a plain softmax head
    forward(x, W) returns log p(c | x) of shape (B, n_classes); the group logits of the last call are kept in
    `glogits`, the record embedding in `z` and the pooling weights in `pool`."""

    def __init__(self, fin, n_nodes, n_classes, prior, mask, node_type, d=64, H=4, L=3, drop=0.25,
                 groups=GROUPS, group_first=True):
        super().__init__()
        self.register_buffer('prior', torch.as_tensor(prior, dtype=torch.float32))
        self.register_buffer('mask', torch.as_tensor(mask, dtype=torch.bool))
        self.register_buffer('nt', torch.as_tensor(node_type))
        n_types = int(max(node_type)) + 1
        n_groups = int(max(groups)) + 1
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(fin, d), nn.GELU(), nn.Linear(d, d)) for _ in range(n_types)])
        self.pos = nn.Parameter(torch.zeros(1, n_nodes, d))                 # learned node embedding e_i, Eq. (16)
        self.layers = nn.ModuleList([GTLayer(d, H, drop) for _ in range(L)])
        self.gate = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))   # attention pooling, Eq. (21)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, n_classes))
        self.ghead = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, n_groups))
        self.register_buffer('g', torch.as_tensor(groups))
        self.group_first = group_first
        self.pool = self.glogits = self.z = None

    def forward(self, x, W):
        h = torch.zeros(x.shape[0], x.shape[1], self.pos.shape[-1])
        for t, e in enumerate(self.enc):                                    # type-specific encoders
            m = self.nt == t
            if m.any():
                h[:, m] = e(x[:, m])
        h = h + self.pos
        for layer in self.layers:
            h = layer(h, W, self.mask, self.prior)
        a = torch.softmax(self.gate(h), 1)
        self.pool = a.detach().squeeze(-1)
        z = (a * h).sum(1)
        self.z = z
        lc, lg = self.head(z), self.ghead(z)
        self.glogits = lg
        if not self.group_first:
            return torch.log_softmax(lc, -1)
        out = torch.empty_like(lc)                                          # Eq. (22): log p(g) + log p(c | g)
        for gi in range(lg.shape[1]):
            m = self.g == gi
            out[:, m] = torch.log_softmax(lc[:, m], -1)
        return out + torch.log_softmax(lg, -1)[:, self.g]


class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class FeatureMLP(nn.Module):
    """Feature branch: MLP with two hidden layers of 128 units on the 106 global descriptors.

    The research code reused its DANN module for this branch, which also builds a small domain-classifier head
    `d`. PI-GT never calls it (forward with domain=False), so it receives no gradient; it is kept because its
    initialisation consumes random numbers, and removing it would change the seeded runs."""

    def __init__(self, fin, n_classes, d=128, drop=0.3):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(fin, d), nn.ReLU(), nn.Dropout(drop), nn.Linear(d, d), nn.ReLU())
        self.c = nn.Linear(d, n_classes)
        self.d = nn.Sequential(nn.Linear(d, d // 2), nn.ReLU(), nn.Linear(d // 2, 2))

    def forward(self, x, lam=0.0, domain=False):
        z = self.f(x)
        return (self.c(z), self.d(GradRev.apply(z, lam))) if domain else self.c(z)


def count_parameters(module, trainable_only=True):
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
