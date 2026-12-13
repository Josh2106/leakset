"""Leak-localization models.

All neural models are written with dense matrix products over a fixed, constant
normalised adjacency matrix. Our graphs are small and static (32-97 nodes), so this
is mathematically identical to sparse message passing (GCNConv / SAGEConv) but
exports to ONNX as plain MatMul/Gemm ops, which ONNX Runtime can fully INT8-quantize.

Input x: (B, N, F) node features. Output: (B, NJ) logits over junctions
(junctions are the first NJ nodes).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Baseline: MLP on the sensor residual vector (no graph)."""

    def __init__(self, in_dim, nj, hidden=256, layers=3, dropout=0.1):
        super().__init__()
        mods, d = [], in_dim
        for _ in range(layers - 1):
            mods += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        mods.append(nn.Linear(d, nj))
        self.net = nn.Sequential(*mods)

    def forward(self, s):  # s: (B, in_dim)
        return self.net(s)


class GCN(nn.Module):
    """Baseline: Kipf & Welling GCN, H' = relu(A_hat H W), per-node linear readout."""

    def __init__(self, A_hat, nj, in_dim, hidden=64, layers=3, dropout=0.1):
        super().__init__()
        self.register_buffer("A", torch.tensor(A_hat, dtype=torch.float32))
        self.nj = nj
        dims = [in_dim] + [hidden] * layers
        self.lins = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
        self.out = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x):
        h = x
        for lin in self.lins:
            h = F.relu(torch.matmul(self.A, lin(h)))
            h = F.dropout(h, self.dropout, self.training)
        return self.out(h[:, : self.nj]).squeeze(-1)


class LeakSAGE(nn.Module):
    """Ours: conductance-weighted GraphSAGE-style GNN with learnable node embeddings.

    h' = LayerNorm(h + relu(W_self h + W_nbr (A_w h)))
    - A_w: symmetric-normalised Hazen-Williams conductance adjacency (hydraulic prior)
    - node embedding: learnable per-node vector so the model knows *which* node it is
      (positional information that plain GCNs lack on a fixed graph)
    - residual connections + LayerNorm for stable deeper propagation
    """

    def __init__(self, A_w, n, nj, in_dim, hidden=64, layers=4, emb=16, dropout=0.1):
        super().__init__()
        self.register_buffer("A", torch.tensor(A_w, dtype=torch.float32))
        self.nj = nj
        self.emb = nn.Parameter(0.1 * torch.randn(n, emb)) if emb > 0 else None
        self.inp = nn.Linear(in_dim + max(emb, 0), hidden)
        self.self_l = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.nbr_l = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.dropout = dropout

    def forward(self, x):
        if self.emb is not None:
            x = torch.cat([x, self.emb.unsqueeze(0).expand(x.shape[0], -1, -1)], -1)
        h = F.relu(self.inp(x))
        for sl, nl, ln in zip(self.self_l, self.nbr_l, self.norms):
            m = sl(h) + nl(torch.matmul(self.A, h))
            h = ln(h + F.dropout(F.relu(m), self.dropout, self.training))
        return self.out(h[:, : self.nj]).squeeze(-1)


def sensitivity_signatures(R_sensors, y, nj):
    """Classic model-based baseline: mean normalised residual signature per leak node."""
    sig = np.zeros((nj, R_sensors.shape[1]))
    for j in range(nj):
        m = y == j
        if m.any():
            sig[j] = R_sensors[m].mean(0)
    sig /= np.linalg.norm(sig, axis=1, keepdims=True) + 1e-12
    return sig


def sensitivity_scores(R_sensors, sig, temp=0.05):
    """Cosine similarity of observed residual to each signature -> softmax 'probabilities'."""
    r = R_sensors / (np.linalg.norm(R_sensors, axis=1, keepdims=True) + 1e-12)
    c = r @ sig.T
    z = (c - c.max(1, keepdims=True)) / temp
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
