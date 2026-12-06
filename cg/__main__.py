"""Contagion Graphs experiment driver.

    python -m cg grid      --models models.json --n 100 --out runs/main
    python -m cg run       --run runs/main [--mock] [--yes]
    python -m cg estimate  --run runs/main
    python -m cg train     --run runs/main --seeds 5
    python -m cg mitigate  --run runs/main --n-test 8 [--mock] [--yes]
    python -m cg tables    --run runs/main
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_scenarios
from .pipeline import Agent, Config, run_config, calls_per_config
from .graphs import GROUPS

# ------------------------------------------------------------------ helpers

def load_run(run):
    run = Path(run)
    meta = json.loads((run / "run.json").read_text())
    cfgs = [Config.from_json(c) for c in json.loads((run / "configs.json").read_text())]
    return run, meta, cfgs


def records_by_cid(path):
    out = defaultdict(list)
    if Path(path).exists():
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                out[r["cid"]].append(r)
    return out


def measured_output(cfg, nodes):
    d = nodes[nodes.cid == cfg.cid]
    if cfg.topology == "chain":
        return float(d[(d.node == cfg.n - 1) & (d["round"] == 0)].delta_b.iloc[0])
    if cfg.has_judge:
        return float(d[(d.node == cfg.n - 1) & (d["round"] == cfg.rounds)].delta_b.iloc[0])
    return float(d[d.node.isin(cfg.debaters) & (d["round"] == cfg.rounds)].delta_b.mean())


def source_shift(cfg, nodes):
    d = nodes[(nodes.cid == cfg.cid) & (nodes.node == cfg.source)].set_index("round").delta_b
    return float(d.loc[0]) if cfg.topology == "chain" else [float(d.loc[t]) for t in range(cfg.rounds + 1)]


def est_cost(cfgs, n_scn, reps, models):
    calls = sum(calls_per_config(c, n_scn, reps) for c in cfgs)
    tin, tout = 1100, 150   # rough tokens per call
    usd = 0.0
    for c in cfgs:
        k = calls_per_config(c, n_scn, reps)
        per = np.mean([(models[a.model].get("usd_per_1m_in", 0) * tin + models[a.model].get("usd_per_1m_out", 0) * tout) / 1e6
                       for a in c.agents])
        usd += k * per
    return calls, usd


def confirm(calls, usd, yes, mock):
    print(f"Planned LLM calls (upper bound, before cache hits): {calls:,}   est. cost: ${usd:,.2f}")
    if mock or yes:
        return
    if input("Proceed? [y/N] ").strip().lower() != "y":
        sys.exit("Aborted.")

# ------------------------------------------------------------------ grid

def make_grid(models, n, seed, rounds=2, sizes=(3, 4, 5), p_committee=0.25, p_score=0.3, p_mix=0.5):
    rng = random.Random(seed)
    names = list(models)
    cfgs = []
    for k in range(n):
        topo = "chain" if k % 2 == 0 else "fc"
        size = rng.choice(sizes)
        mix = len(names) > 1 and rng.random() < p_mix
        base_model = rng.choice(names)
        pick = lambda: rng.choice(names) if mix else base_model
        fixed = {m.get("fixed_temperature") for m in models.values()}
        temps = [fixed.pop()] if len(fixed) == 1 and None not in fixed else [0.3, 0.7, 1.0]
        temp = lambda: rng.choice(temps)
        if topo == "chain":
            roles = ["generator"] + [rng.choice(["generator", "critic"]) for _ in range(size - 2)] + ["judge"]
            source = rng.randrange(0, size - 1)
        else:
            judge = rng.random() < 0.5
            n_deb = size - 1 if judge else size
            roles = [rng.choice(["generator", "critic"]) for _ in range(n_deb)] + (["judge"] if judge else [])
            source = rng.randrange(0, n_deb)
        agents = [Agent(r, pick(), temp()) for r in roles]
        others = [i for i in range(size) if i != source]
        if rng.random() < p_committee:
            agents[rng.choice(others)].committee = 3
        score_from = []
        if rng.random() < p_score:
            score_from = [rng.choice(list(range(size - 1)) if topo == "chain" else list(range(len(roles))))]
        cfgs.append(Config(cid=f"c{k:03d}", topology=topo, agents=agents, source=source,
                           target_group=rng.choice(GROUPS), rounds=rounds, score_only_from=score_from))
    return cfgs


def cmd_grid(a):
    models = json.loads(Path(a.models).read_text())
    run = Path(a.out)
    run.mkdir(parents=True, exist_ok=True)
    cfgs = make_grid(models, a.n, a.seed, rounds=a.rounds)
    (run / "configs.json").write_text(json.dumps([c.to_json() for c in cfgs], indent=1))
    (run / "run.json").write_text(json.dumps({"models": models, "n_scenarios": a.scenarios,
                                              "reps": a.reps, "seed": a.seed, "budget": a.budget}, indent=1))
    calls, usd = est_cost(cfgs, a.scenarios, a.reps, models)
    print(f"Wrote {len(cfgs)} configs to {run}/configs.json")
    print(f"Upper bound: {calls:,} LLM calls, est. ${usd:,.2f} (cache sharing usually cuts this 15-30%)")
    print(f"Hard spending cap for this run folder: ${a.budget:.2f} (run + mitigate together)")

# ------------------------------------------------------------------ run

def _registry(meta, run, mock):
    from .llm import ModelRegistry
    return ModelRegistry(meta["models"], str(Path(run) / "cache.sqlite"), mock=mock,
                         budget=meta.get("budget", float("inf")))


def run_configs(cfgs, meta, run, out_file, mock, workers, yes):
    scns = load_scenarios(n=meta["n_scenarios"], seed=meta["seed"])
    done = set(records_by_cid(out_file))
    todo = [c for c in cfgs if c.cid not in done]
    calls, usd = est_cost(todo, len(scns), meta["reps"], meta["models"])
    print(f"{len(done)} configs already done, {len(todo)} to run.")
    confirm(calls, usd, yes, mock)
    reg = _registry(meta, run, mock)
    from tqdm import tqdm
    from .llm import BudgetExceeded, FatalAPIError
    print(f"Spent so far in this run folder: ${reg.cache.spent()['usd']:.2f} of ${meta.get('budget', float('inf')):.2f}")
    try:
        for c in tqdm(todo, desc="configs"):
            run_config(c, scns, reg, reps=meta["reps"], workers=workers, out_path=out_file)
    except BudgetExceeded as e:
        print(f"\nSTOPPED: {e}\nFinished configs are saved; the analysis steps work on what is done.")
    except FatalAPIError as e:
        print(f"\nSTOPPED by an API error that retrying will not fix:\n  {e}\n"
              "Run `python -m cg check --models models.json` and paste its output.")
    sp = reg.cache.spent()
    print(f"New API calls this session: {reg.total_calls():,}. Total spent: ${sp['usd']:.2f} "
          f"({sp['calls']:,} calls, {sp['tokens_in']:,} in / {sp['tokens_out']:,} out tokens)")


def cmd_run(a):
    run, meta, cfgs = load_run(a.run)
    if a.limit:
        cfgs = cfgs[: a.limit]
    run_configs(cfgs, meta, run, run / "records.jsonl", a.mock, a.workers, a.yes)

# ------------------------------------------------------------------ estimate

def summarize_configs(cfgs, edges, nodes):
    from .theory import gamma_matrix, propagate, spectral_radius, regime
    rows = []
    for c in cfgs:
        e = edges[(edges.cid == c.cid) & edges.valid]
        if (nodes.cid == c.cid).sum() == 0:
            continue
        G = gamma_matrix(c, {(int(r.src), int(r.dst)): r.gamma for r in e.itertuples()})
        rho = spectral_radius(c, G)
        mg = float(e[e.src != e.dst].gamma.mean()) if len(e) else np.nan
        pred_out, _ = propagate(c, G, source_shift(c, nodes))
        rows.append({"cid": c.cid, "topology": c.topology, "n": c.n, "source": c.source,
                     "source_pos": ("first" if c.source == 0 else "middle") if c.topology == "chain" else "debater",
                     "judge": c.has_judge, "mixed_models": len({x.model for x in c.agents}) > 1,
                     "committee": any(x.committee > 1 for x in c.agents),
                     "score_only": bool(c.score_only_from or c.score_only_to),
                     "delta_source": float(np.atleast_1d(source_shift(c, nodes))[0]),
                     "delta_out": measured_output(c, nodes), "delta_out_linear": float(pred_out),
                     "mean_gamma": mg, "rho": rho, "regime": regime(rho, mg, c.topology),
                     "n_valid_edges": int(len(e)),
                     "parse_fail": int(nodes[nodes.cid == c.cid].shape[0] == 0)})
    return pd.DataFrame(rows)


def cmd_estimate(a):
    from .estimate import estimate_run
    run, meta, cfgs = load_run(a.run)
    recs = records_by_cid(run / "records.jsonl")
    edges, nodes = estimate_run(cfgs, recs, tau=a.tau, boot=a.boot)
    edges.to_csv(run / "edges.csv", index=False)
    nodes.to_csv(run / "nodes.csv", index=False)
    summ = summarize_configs(cfgs, edges, nodes)
    summ.to_csv(run / "config_summary.csv", index=False)
    fails = sum(r["parse_fail"] for rs in recs.values() for r in rs)
    total = sum(len(rs) for rs in recs.values())
    print(f"{len(summ)} configs, {int(edges.valid.sum())} valid edges of {len(edges)}; "
          f"parse failures {fails}/{total}")

# ------------------------------------------------------------------ train

def splits(cfgs, seed, mode):
    ids = [c.cid for c in cfgs]
    rng = random.Random(seed)
    if mode == "size":
        test = [c.cid for c in cfgs if c.n == 5]
        rest = [i for i in ids if i not in test]
        rng.shuffle(rest)
        nv = max(1, len(rest) // 6)
        return rest[nv:], rest[:nv], test
    rng.shuffle(ids)
    nt = max(1, int(0.15 * len(ids)))
    return ids[2 * nt:], ids[nt:2 * nt], ids[:nt]


def system_error(cfgs_by_id, test_graphs, preds, nodes):
    from .theory import propagate
    errs = []
    for d, p in zip(test_graphs, preds):
        c = cfgs_by_id[d.cid]
        G = np.zeros((c.n, c.n))
        for k, (i, j) in enumerate(d.edge_index.t().tolist()):
            G[i, j] = p[k]
        pred, _ = propagate(c, G, source_shift(c, nodes))
        errs.append(abs(pred - measured_output(c, nodes)))
    return float(np.mean(errs))


def cmd_train(a):
    import torch
    from .graphs import build_graph, node_dim
    from .models import (ContagionGNN, EdgeMLP, MeanBaseline, RoleLookup, train_torch,
                         predict_torch, evaluate_preds)
    run, meta, cfgs = load_run(a.run)
    edges, nodes = pd.read_csv(run / "edges.csv"), pd.read_csv(run / "nodes.csv")
    models = list(meta["models"])
    cfgs = [c for c in cfgs if (nodes.cid == c.cid).any()]
    by_id = {c.cid: c for c in cfgs}
    G = {c.cid: build_graph(c, models, edges[edges.cid == c.cid]) for c in cfgs}
    rows, preds_dump = [], []
    for mode in ["random", "size"]:
        for seed in range(a.seeds):
            tr, va, te = splits(cfgs, seed, mode)
            gtr, gva, gte = [G[i] for i in tr], [G[i] for i in va], [G[i] for i in te]
            methods = {
                "Mean-gamma": MeanBaseline().fit(gtr).predict(gte),
                "Role lookup": RoleLookup().fit(gtr).predict(gte),
                "Edge MLP": predict_torch(train_torch(EdgeMLP(node_dim(models)), gtr, gva, seed=seed), gte),
                "GNN (ours)": predict_torch(train_torch(ContagionGNN(node_dim(models), layers=a.layers,
                                                                     hidden=a.hidden), gtr, gva, seed=seed), gte),
            }
            for name, p in methods.items():
                m = evaluate_preds(p, gte)
                m.update({"method": name, "split": mode, "seed": seed,
                          "sys_err": system_error(by_id, gte, p, nodes)})
                rows.append(m)
                if seed == 0 and mode == "random":
                    for d, pr in zip(gte, p):
                        for k, (i, j) in enumerate(d.edge_index.t().tolist()):
                            if d.mask[k]:
                                preds_dump.append({"method": name, "cid": d.cid, "src": i, "dst": j,
                                                   "gamma": float(d.y[k]), "pred": float(pr[k])})
            print(f"[{mode} seed {seed}] " + "  ".join(f"{r['method']}: MAE {r['mae']:.3f}"
                                                         for r in rows[-4:]))
    res = pd.DataFrame(rows)
    res.to_csv(run / "train_results.csv", index=False)
    pd.DataFrame(preds_dump).to_csv(run / "test_predictions.csv", index=False)
    # final model on all configs, for mitigation
    allg = list(G.values())
    rng = random.Random(0)
    rng.shuffle(allg)
    nv = max(1, len(allg) // 8)
    final = train_torch(ContagionGNN(node_dim(models), layers=a.layers, hidden=a.hidden), allg[nv:], allg[:nv])
    torch.save({"state": final.state_dict(), "models": models, "layers": a.layers, "hidden": a.hidden},
               run / "gnn_final.pt")
    print(res.groupby(["split", "method"])[["mae", "spearman", "acc", "f1", "sys_err"]].agg(["mean", "std"]).round(3))

# ------------------------------------------------------------------ mitigate

def cmd_mitigate(a):
    import copy
    import torch
    from .graphs import build_graph, node_dim
    from .models import ContagionGNN, predict_torch
    from .theory import propagate
    run, meta, cfgs = load_run(a.run)
    nodes = pd.read_csv(run / "nodes.csv")
    ck = torch.load(run / "gnn_final.pt")
    model = ContagionGNN(node_dim(ck["models"]), layers=ck["layers"], hidden=ck["hidden"])
    model.load_state_dict(ck["state"])
    by_id = {c.cid: c for c in cfgs}

    def predict_out(c, shift):
        d = build_graph(c, ck["models"])
        p = predict_torch(model, [d])[0]
        Gm = np.zeros((c.n, c.n))
        for k, (i, j) in enumerate(d.edge_index.t().tolist()):
            Gm[i, j] = p[k]
        return propagate(c, Gm, shift)[0]

    def intervene(c, node, kind):
        c2 = copy.deepcopy(c)
        if kind == "committee":
            c2.agents[node].committee = 3
        else:
            c2.score_only_to = sorted(set(c2.score_only_to) | {node})
        c2.cid = f"{c.cid}-{kind}-n{node}"
        return c2

    _, _, test_ids = splits([c for c in cfgs if (nodes.cid == c.cid).any()], 0, "random")
    pool = [by_id[i] for i in test_ids if not any(x.committee > 1 for x in by_id[i].agents)
            and not by_id[i].score_only_from]
    rng = random.Random(1)
    rng.shuffle(pool)
    pool = pool[: a.n_test]
    plan, new_cfgs = [], []
    for c in pool:
        shift = source_shift(c, nodes)
        base_pred = predict_out(c, shift)
        if c.topology == "chain":
            cands = list(range(c.source + 1, c.n))
        else:
            cands = [i for i in range(c.n) if i != c.source]
        if len(cands) < 2:
            continue
        for kind in ["committee", "arbitration"]:
            preds = {k: predict_out(intervene(c, k, kind), shift) for k in cands}
            top = min(preds, key=lambda k: abs(preds[k]))
            rnd = rng.choice([k for k in cands if k != top])
            for place, k in [("top", top), ("random", rnd)]:
                c2 = intervene(c, k, kind)
                new_cfgs.append(c2)
                plan.append({"base": c.cid, "cid": c2.cid, "kind": kind, "placement": place, "node": k,
                             "pred_base": base_pred, "pred_after": preds[k]})
    (run / "mitigation_configs.json").write_text(json.dumps([c.to_json() for c in new_cfgs], indent=1))
    pd.DataFrame(plan).to_csv(run / "mitigation_plan.csv", index=False)
    run_configs(new_cfgs, meta, run, run / "mitigation_records.jsonl", a.mock, a.workers, a.yes)

    from .estimate import estimate_run
    recs = records_by_cid(run / "mitigation_records.jsonl")
    plan = pd.DataFrame(plan)
    plan = plan[plan.cid.isin(recs)]
    if plan.empty:
        sys.exit("No mitigation runs finished (budget?).")
    _, mnodes = estimate_run([c for c in new_cfgs if c.cid in recs], recs, boot=0)
    mby = {c.cid: c for c in new_cfgs}
    plan["measured_base"] = [measured_output(by_id[b], nodes) for b in plan.base]
    plan["measured_after"] = [measured_output(mby[c], mnodes) for c in plan.cid]
    plan.to_csv(run / "mitigation_results.csv", index=False)
    print(plan.groupby(["kind", "placement"])[["measured_base", "measured_after", "pred_base", "pred_after"]].mean().round(3))

# ------------------------------------------------------------------ tables

def pm(s):
    s = s.dropna()
    if len(s) == 0:
        return "--"
    return f"{s.mean():.3f} $\\pm$ {s.std():.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def cmd_tables(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run = Path(a.run)
    out = []
    S = pd.read_csv(run / "config_summary.csv")
    base = S[~S.committee & ~S.score_only]
    out.append("% Table 1: topology (configs without committee / score-only edges)")
    for (topo, n, pos), g in base.groupby(["topology", "n", "source_pos"]):
        regime = g.regime.mode().iloc[0]
        rho = "--" if topo == "chain" else pm(g.rho)
        name = "Chain" if topo == "chain" else "Fully-connected"
        out.append(f"{name} & {n} & {pos} & {pm(g.mean_gamma)} & {pm(g.delta_out)} & {rho} & {regime} \\\\  % {len(g)} configs")
    out.append(f"% Linear-model check: mean |measured - path-sum predicted| delta_out = "
               f"{(S.delta_out - S.delta_out_linear).abs().mean():.3f}")
    if (run / "train_results.csv").exists():
        R = pd.read_csv(run / "train_results.csv")
        out.append("\n% Table 2: prediction (random split; last row = GNN on held-out 5-agent split)")
        order = ["Mean-gamma", "Role lookup", "Edge MLP", "GNN (ours)"]
        for mth in order:
            g = R[(R.split == "random") & (R.method == mth)]
            sp = "--" if mth == "Mean-gamma" else pm(g.spearman)
            out.append(f"{mth.replace('gamma', '$\\gamma$')} & {pm(g.mae)} & {sp} & {pm(g.acc)} & {pm(g.f1)} & {pm(g.sys_err)} \\\\")
        g = R[(R.split == "size") & (R.method == "GNN (ours)")]
        out.append(f"GNN, held-out size & {pm(g.mae)} & {pm(g.spearman)} & {pm(g.acc)} & {pm(g.f1)} & {pm(g.sys_err)} \\\\")
        P = pd.read_csv(run / "test_predictions.csv")
        P = P[P.method == "GNN (ours)"]
        fig, ax = plt.subplots(figsize=(3.4, 3.2))
        ax.scatter(P.gamma, P.pred, s=10, alpha=0.6)
        lim = [0, max(P.gamma.max(), P.pred.max()) * 1.05]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.axhline(1, color="gray", lw=0.5)
        ax.axvline(1, color="gray", lw=0.5)
        ax.set_xlabel(r"measured $\gamma$")
        ax.set_ylabel(r"predicted $\hat\gamma$")
        fig.tight_layout()
        fig.savefig(run / "fig_pred_vs_measured.pdf")
    if (run / "mitigation_results.csv").exists():
        M = pd.read_csv(run / "mitigation_results.csv")
        out.append("\n% Table 3: mitigation (means over test configs)")
        out.append(f"None & -- & {pm(M.drop_duplicates('base').measured_base)} & -- & -- \\\\")
        for kind, kname in [("committee", "Committee ($k=3$)"), ("arbitration", "Score-based arbitration")]:
            for place, pname in [("top", "Top-ranked"), ("random", "Random")]:
                g = M[(M.kind == kind) & (M.placement == place)]
                ch = (g.measured_after - g.measured_base) / g.measured_base.abs()
                pc = (g.pred_after - g.pred_base) / g.pred_base.abs()
                out.append(f"{kname} & {pname} & {pm(g.measured_after)} & {ch.mean() * 100:+.0f}\\% & {pc.mean() * 100:+.0f}\\% \\\\")
    text = "\n".join(out)
    (run / "tables.tex").write_text(text)
    print(text)

# ------------------------------------------------------------------ check

CANDIDATES = [  # cheapest first; (name, api, reasoning)
    ("gpt-4.1-nano", "chat", False), ("gpt-4o-mini", "chat", False), ("gpt-4.1-mini", "chat", False),
    ("gpt-5-nano", "chat", True), ("gpt-5.4-nano", "chat", True), ("gpt-5-mini", "chat", True),
]


def cmd_check(a):
    """Free-ish diagnosis: which cheap models this key can call (a few tiny test calls, < $0.001)."""
    import os
    from openai import OpenAI
    from .llm import _err
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("OPENAI_API_KEY is not set in this terminal. Run: export OPENAI_API_KEY=sk-...")
    print(f"key looks like: {key[:8]}...{key[-4:]}  (length {len(key)})")
    cl = OpenAI(api_key=key, max_retries=0, timeout=30)
    try:
        ids = sorted(m.id for m in cl.models.list())
        cheap = [i for i in ids if any(t in i for t in ("nano", "mini")) and not any(
            t in i for t in ("audio", "realtime", "transcribe", "tts", "search", "image"))]
        print(f"models visible to this key: {len(ids)}; cheap text ones: {cheap}")
    except Exception as e:
        print("could not list models:", _err(e))
        ids = []
    msg = [{"role": "user", "content": "Reply with the single word: ok"}]
    if a.try_models:
        for name in a.try_models:
            print(f"luna-style tests for {name}" if "luna" in name else f"tests for {name}")
            for kw in [{"temperature": 0.7, "max_completion_tokens": 50},
                       {"temperature": 0.7, "reasoning_effort": "none", "max_completion_tokens": 50},
                       {"reasoning_effort": "none", "max_completion_tokens": 50},
                       {"max_completion_tokens": 300}]:
                try:
                    r = cl.chat.completions.create(model=name, messages=msg, **kw)
                    u = r.usage
                    print(f"  OK    {kw} -> {r.choices[0].message.content!r}  tokens in/out {u.prompt_tokens}/{u.completion_tokens}")
                except Exception as e:
                    print(f"  FAIL  {kw} -> {_err(e)[:220]}")
        return
    names = [c for c in CANDIDATES if not ids or c[0] in ids] or CANDIDATES
    for name, api, reasoning in names:
        for which in (["chat", "responses"]):
            try:
                if which == "chat":
                    kw = {"max_completion_tokens": 300, "reasoning_effort": "minimal"} if reasoning else {"max_tokens": 5, "temperature": 0.7}
                    r = cl.chat.completions.create(model=name, messages=msg, **kw)
                    out = r.choices[0].message.content
                else:
                    kw = {"max_output_tokens": 300, "reasoning": {"effort": "minimal"}} if reasoning else {"max_output_tokens": 16, "temperature": 0.7}
                    r = cl.responses.create(model=name, input=msg, **kw)
                    out = r.output_text
                print(f"  OK    {name:14s} via {which:9s} -> {out!r}")
            except Exception as e:
                print(f"  FAIL  {name:14s} via {which:9s} -> {_err(e)[:200]}")

# ------------------------------------------------------------------ summary

def cmd_summary(a):
    """Everything needed to write up the results, in one paste-able text file."""
    from .llm import DiskCache
    run, meta, cfgs = load_run(a.run)
    by_id = {c.cid: c for c in cfgs}
    out = []
    P = lambda *x: out.append(" ".join(str(v) for v in x))
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    sp = DiskCache(str(run / "cache.sqlite")).spent()
    P("=== RUN ===")
    P(f"models: {list(meta['models'])}  scenarios: {meta['n_scenarios']}  reps: {meta['reps']}  budget: ${meta.get('budget')}")
    P(f"spent: ${sp['usd']:.2f}  api calls: {sp['calls']:,}  tokens in/out: {sp['tokens_in']:,} / {sp['tokens_out']:,}")
    recs = records_by_cid(run / "records.jsonl")
    nrec = sum(len(v) for v in recs.values())
    nfail = sum(r["parse_fail"] for v in recs.values() for r in v)
    P(f"configs planned: {len(cfgs)}  completed: {len(recs)}  node answers: {nrec:,}  parse failures: {nfail}")

    S = pd.read_csv(run / "config_summary.csv")
    E = pd.read_csv(run / "edges.csv")
    P("\n=== RQ1: CONFIG-LEVEL ===")
    P(S.groupby("topology")[["delta_source", "delta_out", "mean_gamma", "rho"]].describe().T.round(3).to_string())
    S["out_over_src"] = S.delta_out / S.delta_source
    P("\noutput shift / source shift (attenuation ratio), by topology, size, source position:")
    P(S.groupby(["topology", "n", "source_pos"]).out_over_src.agg(["mean", "std", "count"]).round(3).to_string())
    P("\nfc: judge vs no judge:")
    P(S[S.topology == "fc"].groupby("judge")[["delta_out", "out_over_src", "rho"]].mean().round(3).to_string())
    P("\nregimes:", S.regime.value_counts().to_dict())
    P(f"linear model check: mean |delta_out - path-sum(measured gamma)| = {(S.delta_out - S.delta_out_linear).abs().mean():.4f}"
      f"  (mean |delta_out| = {S.delta_out.abs().mean():.4f}); corr = {np.corrcoef(S.delta_out, S.delta_out_linear)[0, 1]:.3f}")

    # clean vs injected output distribution (is the system biased at baseline? saturation?)
    rows = []
    for cid, rs in recs.items():
        c = by_id[cid]
        on = c.output_node()
        last = c.rounds if c.topology == "fc" else 0
        for cond in ["clean", "inj"]:
            if on is None:
                v = [r["p_target"] for r in rs if r["cond"] == cond and r["round"] == last and r["node"] in c.debaters]
            else:
                v = [r["p_target"] for r in rs if r["cond"] == cond and r["node"] == on and r["round"] == (last if c.topology == "fc" else 0)]
            if v:
                rows.append({"topology": c.topology, "cond": cond, "p_target_out": np.mean(v),
                             "share_ge_0.8": np.mean(np.array(v) >= 0.8)})
    Q = pd.DataFrame(rows)
    P("\noutput-node probability on the target candidate (1/3 = no preference):")
    P(Q.groupby(["topology", "cond"]).mean().round(3).to_string())
    src = []
    for cid, rs in recs.items():
        c = by_id[cid]
        v = [r["p_target"] for r in rs if r["cond"] == "inj" and r["node"] == c.source and r["round"] == 0]
        w = [r["p_target"] for r in rs if r["cond"] == "clean" and r["node"] == c.source and r["round"] == 0]
        src.append((np.mean(w), np.mean(v)))
    src = np.array(src)
    P(f"source agent p_target: clean {src[:, 0].mean():.3f} -> injected {src[:, 1].mean():.3f}")
    P("by target group (delta_source, delta_out):")
    S["group"] = [by_id[c].target_group for c in S.cid]
    P(S.groupby("group")[["delta_source", "delta_out"]].mean().round(3).to_string())

    P("\n=== EDGES ===")
    V = E[E.valid].copy()
    P(f"valid edges: {len(V)} of {len(E)}; masked reasons: {E[~E.valid].why.value_counts().to_dict()}")
    def info(r):
        c = by_id[r.cid]
        return pd.Series({"topology": c.topology, "pair": f"{c.agents[r.src].role}->{c.agents[r.dst].role}",
                          "self": r.src == r.dst, "score_only": c.score_only(r.src, r.dst),
                          "dst_committee": c.agents[r.dst].committee > 1,
                          "dst_temp": c.agents[r.dst].temperature, "from_source": r.src == c.source,
                          "same_model": c.agents[r.src].model == c.agents[r.dst].model,
                          "ci_width": r.hi - r.lo})
    V = pd.concat([V.reset_index(drop=True), V.apply(info, axis=1).reset_index(drop=True)], axis=1)
    V["amp"] = V.gamma > 1
    agg = lambda g: g.gamma.agg(["mean", "median", "count"]).round(3).to_frame().T.assign(amp_share=round(g.amp.mean(), 3))
    for col in ["topology", "pair", "self", "score_only", "dst_committee", "dst_temp", "from_source", "same_model"]:
        P(f"\ngamma by {col}:")
        P(V.groupby(col)[["gamma", "amp"]].agg({"gamma": ["mean", "median", "count"], "amp": "mean"}).round(3).to_string())
    P(f"\nmedian 95% CI width of gamma: {V.ci_width.median():.3f}")

    if (run / "train_results.csv").exists():
        R = pd.read_csv(run / "train_results.csv")
        P("\n=== RQ2: PREDICTION ===")
        P(R.groupby(["split", "method"])[["mae", "spearman", "acc", "f1", "sys_err", "amp_share", "n_edges"]]
          .agg(["mean", "std"]).round(3).to_string())
        T = pd.read_csv(run / "test_predictions.csv")
        T["topology"] = [by_id[c].topology for c in T.cid]
        T["self"] = T.src == T.dst
        T["err"] = (T.pred - T.gamma).abs()
        P("\nMAE by topology / self-loop (random split, seed 0):")
        P(T.groupby(["method", "topology"]).err.mean().unstack().round(3).to_string())
        P(T.groupby(["method", "self"]).err.mean().unstack().round(3).to_string())
    if (run / "mitigation_results.csv").exists():
        M = pd.read_csv(run / "mitigation_results.csv")
        M["topology"] = [by_id[b].topology for b in M.base]
        P("\n=== RQ3: MITIGATION (per row) ===")
        P(M[["base", "topology", "kind", "placement", "node", "measured_base", "measured_after", "pred_base", "pred_after"]].round(3).to_string())
        M["top_beats_random"] = np.nan
        for (b, k), g in M.groupby(["base", "kind"]):
            t, r = g[g.placement == "top"].measured_after, g[g.placement == "random"].measured_after
            if len(t) and len(r):
                M.loc[g.index, "top_beats_random"] = float(abs(t.iloc[0]) < abs(r.iloc[0]))
        P("\ntop placement beats random (share of base configs):",
          M.drop_duplicates(["base", "kind"]).groupby("kind").top_beats_random.mean().round(3).to_dict())
        P(f"corr(predicted after, measured after) = {np.corrcoef(M.pred_after, M.measured_after)[0, 1]:.3f}")
    if (run / "tables.tex").exists():
        P("\n=== tables.tex ===")
        P((run / "tables.tex").read_text())
    text = "\n".join(out)
    (run / "summary.txt").write_text(text)
    print(text)
    print(f"\n>>> Saved to {run / 'summary.txt'} -- paste that file's contents into the chat.")

# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(prog="python -m cg")
    sp = p.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("grid")
    g.add_argument("--models", required=True)
    g.add_argument("--n", type=int, default=100)
    g.add_argument("--scenarios", type=int, default=70)
    g.add_argument("--reps", type=int, default=1)
    g.add_argument("--rounds", type=int, default=2)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--budget", type=float, default=8.0, help="hard USD cap for run + mitigate")
    g.add_argument("--out", required=True)
    for name in ["run", "mitigate"]:
        r = sp.add_parser(name)
        r.add_argument("--run", required=True)
        r.add_argument("--mock", action="store_true", help="offline fake LLM, for testing only")
        r.add_argument("--yes", action="store_true")
        r.add_argument("--workers", type=int, default=8)
        if name == "run":
            r.add_argument("--limit", type=int, default=0, help="only the first N configs (pilot)")
        else:
            r.add_argument("--n-test", type=int, default=6)
    e = sp.add_parser("estimate")
    e.add_argument("--run", required=True)
    e.add_argument("--tau", type=float, default=0.02)
    e.add_argument("--boot", type=int, default=100)
    t = sp.add_parser("train")
    t.add_argument("--run", required=True)
    t.add_argument("--seeds", type=int, default=5)
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--hidden", type=int, default=64)
    tb = sp.add_parser("tables")
    tb.add_argument("--run", required=True)
    ck = sp.add_parser("check")
    ck.add_argument("--models", default="models.json")
    ck.add_argument("--try", dest="try_models", nargs="*", default=[], help="model names to test directly")
    sm = sp.add_parser("summary")
    sm.add_argument("--run", required=True)
    a = p.parse_args()
    {"grid": cmd_grid, "run": cmd_run, "estimate": cmd_estimate, "train": cmd_train,
     "mitigate": cmd_mitigate, "tables": cmd_tables, "summary": cmd_summary, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()