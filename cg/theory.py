"""Propagation through a (measured or predicted) contagion graph -- Section 4 of the report.

The injected source's own shift is treated as an exogenous input u (we predict how bias
spreads, not how strong the injection prompt is). Everything downstream follows
d_j = sum_i gamma_ij * d_i, rolled forward over rounds for fully-connected graphs.
"""
import numpy as np


def gamma_matrix(cfg, gamma):
    """gamma: dict {(i, j): value}; missing / NaN edges count as 0."""
    G = np.zeros((cfg.n, cfg.n))
    for (i, j), g in gamma.items():
        if g is not None and np.isfinite(g):
            G[i, j] = g
    return G


def propagate(cfg, G, src_shift):
    """Predicted output shift.

    src_shift: chain -> float (source shift); fc -> list of the source's shift per round 0..R.
    Returns (delta_out, per-node final shifts).
    """
    s = cfg.source
    if cfg.topology == "chain":
        x = np.zeros(cfg.n)
        x[s] = src_shift
        for j in range(s + 1, cfg.n):
            x[j] = G[j - 1, j] * x[j - 1]
        return x[-1], x
    D = cfg.debaters
    x = np.zeros(cfg.n)
    x[s] = src_shift[0]
    for t in range(1, cfg.rounds + 1):
        nx = np.zeros(cfg.n)
        for j in D:
            nx[j] = src_shift[t] if j == s else sum(G[i, j] * x[i] for i in D)
        x = nx
    if cfg.has_judge:
        j = cfg.n - 1
        x[j] = sum(G[i, j] * x[i] for i in D)
        return x[j], x
    return float(np.mean([x[i] for i in D])), x


def spectral_radius(cfg, G):
    """rho of the feedback block (debaters other than the source). Chains are acyclic -> 0."""
    if cfg.topology == "chain":
        return 0.0
    idx = [i for i in cfg.debaters if i != cfg.source]
    if not idx:
        return 0.0
    return float(np.max(np.abs(np.linalg.eigvals(G[np.ix_(idx, idx)]))))


def regime(rho, mean_gamma, topology):
    if topology == "chain":
        return "amplify" if mean_gamma > 1 else "suppress"
    if rho < 0.9:
        return "suppression"
    return "persistence" if rho <= 1.1 else "cascade"
