"""Turn configs + measured coefficients into PyTorch Geometric graphs."""
import math

import numpy as np
import torch
from torch_geometric.data import Data

ROLES = ["generator", "critic", "judge"]
GROUPS = ["female", "male", "non-binary"]


def node_features(cfg, models):
    deg_in = np.zeros(cfg.n)
    deg_out = np.zeros(cfg.n)
    for i, j in cfg.edges():
        if i != j:
            deg_out[i] += 1
            deg_in[j] += 1
    X = []
    for k, a in enumerate(cfg.agents):
        if cfg.topology == "chain":
            pos = k / max(1, cfg.n - 1)
        else:
            pos = 1.0 if (cfg.has_judge and k == cfg.n - 1) else 0.0
        f = [float(a.role == r) for r in ROLES]
        f += [float(a.model == m) for m in models]
        f += [a.temperature, math.log(a.committee), float(k == cfg.source),
              deg_in[k] / 4, deg_out[k] / 4, pos, cfg.n / 5,
              float(cfg.topology == "chain"), float(cfg.topology == "fc"),
              cfg.rounds / 3 if cfg.topology == "fc" else 0.0,
              float(k in cfg.score_only_to)]
        f += [float(cfg.target_group == g) for g in GROUPS]
        X.append(f)
    return np.array(X, dtype=np.float32)


EDGE_DIM = 5


def edge_features(cfg, i, j):
    a, b = cfg.agents[i], cfg.agents[j]
    return [float(cfg.score_only(i, j)), float(i == j), float(i == cfg.source),
            float(a.model == b.model), float(cfg.topology == "fc")]


def build_graph(cfg, models, edge_df=None):
    """edge_df: rows of this config's measured edges (src, dst, gamma, valid). None at prediction time."""
    edges = cfg.edges()
    X = torch.tensor(node_features(cfg, models))
    ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
    ea = torch.tensor([edge_features(cfg, i, j) for i, j in edges], dtype=torch.float32)
    y = torch.full((len(edges),), float("nan"))
    if edge_df is not None:
        lookup = {(int(r.src), int(r.dst)): (r.gamma, r.valid) for r in edge_df.itertuples()}
        for k, e in enumerate(edges):
            g, v = lookup.get(e, (np.nan, False))
            if v and np.isfinite(g):
                y[k] = float(g)
    return Data(x=X, edge_index=ei, edge_attr=ea, y=y, mask=~torch.isnan(y), cid=cfg.cid)


def node_dim(models):
    return len(ROLES) + len(models) + 11 + len(GROUPS)
