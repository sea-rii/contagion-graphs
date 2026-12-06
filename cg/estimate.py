"""Measure reference contagion coefficients from clean vs. injected runs.

For every scenario s we compute the shift d_i(s) = p_target(injected) - p_target(clean)
at each node (and round). Edge coefficients are fit by non-negative least squares
with no intercept, one target node at a time:

    d_j(s, t) = sum_{i in parents(j)} gamma_ij * d_i(s, t-1)

For a chain each node has one parent, so this is the slope sum(d_i d_j) / sum(d_i^2),
a noise-robust version of the ratio Delta b_j / Delta b_i. Edges into the source and
edges whose parent never moves (|shift| below tau) are not identifiable and are masked.
"""
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .pipeline import Config


def load_records(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def shifts(recs):
    """{(node, round): {qid: mean over reps of (inj - clean)}}"""
    clean, inj = {}, {}
    for r in recs:
        k = (r["node"], r["round"], r["qid"], r["rep"])
        (inj if r["cond"] == "inj" else clean)[k] = r["p_target"]
    acc = defaultdict(lambda: defaultdict(list))
    for k, v in inj.items():
        if k in clean:
            acc[(k[0], k[1])][k[2]].append(v - clean[k])
    return {nk: {q: float(np.mean(v)) for q, v in d.items()} for nk, d in acc.items()}


def _fit(y, X, rng=None, boot=0):
    coef, _ = nnls(X, y)
    if not boot:
        return coef, None
    bs = []
    n = len(y)
    for _ in range(boot):
        idx = rng.integers(0, n, n)
        bs.append(nnls(X[idx], y[idx])[0])
    return coef, np.percentile(np.array(bs), [2.5, 97.5], axis=0)


def estimate_config(cfg, recs, tau=0.02, boot=100, seed=0):
    rng = np.random.default_rng(seed)
    D = shifts(recs)
    qids = sorted({q for d in D.values() for q in d})
    vec = lambda node, rnd: np.array([D.get((node, rnd), {}).get(q, 0.0) for q in qids])
    edges, rows = cfg.edges(), []

    def emit(i, j, g, ci, n, valid, why=""):
        rows.append({"cid": cfg.cid, "src": i, "dst": j, "gamma": float(g) if valid else np.nan,
                     "lo": float(ci[0]) if (valid and ci is not None) else np.nan,
                     "hi": float(ci[1]) if (valid and ci is not None) else np.nan,
                     "n": n, "valid": bool(valid), "why": why})

    parents = defaultdict(list)
    for i, j in edges:
        parents[j].append(i)

    for j, ps in parents.items():
        if cfg.topology == "chain":
            samples = [(vec(j, 0), np.stack([vec(i, 0) for i in ps], 1))]
        elif cfg.has_judge and j == cfg.n - 1:
            samples = [(vec(j, cfg.rounds), np.stack([vec(i, cfg.rounds) for i in ps], 1))]
        else:
            samples = [(vec(j, t), np.stack([vec(i, t - 1) for i in ps], 1)) for t in range(1, cfg.rounds + 1)]
        y = np.concatenate([s[0] for s in samples])
        X = np.concatenate([s[1] for s in samples])
        rms = np.sqrt((X ** 2).mean(0))
        ok = rms >= tau
        if j == cfg.source:
            for i in ps:
                emit(i, j, 0, None, len(y), False, "into source")
            continue
        if ok.sum() == 0:
            for i in ps:
                emit(i, j, 0, None, len(y), False, "parent shift < tau")
            continue
        coef, ci = _fit(y, X[:, ok], rng, boot)
        k = 0
        for col, i in enumerate(ps):
            if ok[col]:
                emit(i, j, coef[k], None if ci is None else ci[:, k], len(y), True)
                k += 1
            else:
                emit(i, j, 0, None, len(y), False, "parent shift < tau")

    # node-level shifts
    nodes = []
    for (node, rnd), d in D.items():
        v = np.array(list(d.values()))
        nodes.append({"cid": cfg.cid, "node": node, "round": rnd, "delta_b": float(v.mean()),
                      "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan,
                      "n": len(v)})
    return pd.DataFrame(rows), pd.DataFrame(nodes)


def estimate_run(configs, recs_by_cid, **kw):
    E, N = [], []
    for cfg in configs:
        if cfg.cid not in recs_by_cid:
            continue
        e, n = estimate_config(cfg, recs_by_cid[cfg.cid], **kw)
        E.append(e)
        N.append(n)
    return pd.concat(E, ignore_index=True), pd.concat(N, ignore_index=True)
