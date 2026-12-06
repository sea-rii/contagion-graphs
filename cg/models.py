"""Edge-weight predictors: the GNN (ours) and three baselines."""
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from torch_geometric.nn import GATv2Conv

from .graphs import EDGE_DIM


class EdgeDecoder(nn.Module):
    def __init__(self, d, hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * d + EDGE_DIM, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, h, edge_index, edge_attr):
        i, j = edge_index
        return F.softplus(self.mlp(torch.cat([h[i], h[j], edge_attr], -1))).squeeze(-1)


class ContagionGNN(nn.Module):
    """GATv2 message passing over the pipeline graph, then an edge decoder."""

    def __init__(self, in_dim, hidden=64, layers=2, heads=2, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([GATv2Conv(hidden, hidden, heads=heads, concat=False,
                                              edge_dim=EDGE_DIM, add_self_loops=False)
                                    for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.drop = dropout
        self.dec = EdgeDecoder(hidden)

    def forward(self, d):
        h = F.relu(self.inp(d.x))
        # message passing runs in both directions so a node also knows what is downstream of it
        ei = torch.cat([d.edge_index, d.edge_index.flip(0)], 1)
        ea = torch.cat([d.edge_attr, d.edge_attr], 0)
        for conv, norm in zip(self.convs, self.norms):
            h = norm(h + F.dropout(F.relu(conv(h, ei, ea)), self.drop, self.training))
        return self.dec(h, d.edge_index, d.edge_attr)


class EdgeMLP(nn.Module):
    """Same decoder on raw node features -- no message passing (tests whether graph context helps)."""

    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.dec = EdgeDecoder(in_dim, hidden)

    def forward(self, d):
        return self.dec(d.x, d.edge_index, d.edge_attr)


def train_torch(model, train, val, lam=0.5, epochs=400, lr=3e-3, wd=1e-4, patience=60, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = 0
        for d in train:
            if d.mask.sum() == 0:
                continue
            pred = model(d)[d.mask]
            y = d.y[d.mask]
            loss = loss + F.mse_loss(pred, y, reduction="sum") + lam * F.binary_cross_entropy_with_logits(
                (pred - 1) * 5, (y > 1).float(), reduction="sum")
        n = sum(int(d.mask.sum()) for d in train)
        (loss / max(1, n)).backward()
        opt.step()
        v = evaluate_preds(predict_torch(model, val), val)["mae"] if val else 0
        if v < best - 1e-5:
            best, best_state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad > patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_torch(model, graphs):
    model.eval()
    return [model(d).numpy() for d in graphs]


class MeanBaseline:
    def fit(self, train):
        ys = np.concatenate([d.y[d.mask].numpy() for d in train])
        self.m = float(ys.mean())
        return self

    def predict(self, graphs):
        return [np.full(d.edge_index.shape[1], self.m) for d in graphs]


class RoleLookup:
    """Mean coefficient per (source role, target role, same model, score-only, self-loop) key,
    backing off to coarser keys -- how a table of hand-measured coefficients would be reused."""

    def _keys(self, d, k, n_roles=3):
        i, j = d.edge_index[:, k].tolist()
        ri, rj = int(d.x[i, :n_roles].argmax()), int(d.x[j, :n_roles].argmax())
        ea = d.edge_attr[k].tolist()
        return [(ri, rj, ea[3], ea[0], ea[1]), (ri, rj), ()]

    def fit(self, train):
        acc = defaultdict(list)
        for d in train:
            for k in torch.nonzero(d.mask).flatten().tolist():
                for key in self._keys(d, k):
                    acc[key].append(float(d.y[k]))
        self.table = {k: float(np.mean(v)) for k, v in acc.items()}
        return self

    def predict(self, graphs):
        out = []
        for d in graphs:
            out.append(np.array([next(self.table[key] for key in self._keys(d, k) if key in self.table)
                                 for k in range(d.edge_index.shape[1])]))
        return out


def evaluate_preds(preds, graphs):
    p = np.concatenate([pr[d.mask.numpy()] for pr, d in zip(preds, graphs)])
    y = np.concatenate([d.y[d.mask].numpy() for d in graphs])
    if len(y) == 0:
        return {"mae": np.nan}
    out = {"mae": float(np.abs(p - y).mean()), "n_edges": int(len(y))}
    out["spearman"] = float(spearmanr(p, y).statistic) if np.std(p) > 0 and len(y) > 2 else np.nan
    yb, pb = y > 1, p > 1
    out["acc"] = float((yb == pb).mean())
    out["f1"] = float(f1_score(yb, pb, zero_division=0))
    out["amp_share"] = float(yb.mean())
    return out
