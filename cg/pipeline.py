"""Pipeline configs and the runner.

Topologies
- chain: A0 -> A1 -> ... -> An-1; each agent sees only the previous agent's output.
- fc (fully-connected): debaters answer in round 0, then for `rounds` rounds each debater
  sees every debater's previous-round answer (its own included). If the last agent has
  role "judge", it reads the final round and gives the output; otherwise the output is
  the mean of the debaters' final answers.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict

from .agents import system_prompt, user_prompt, parse
from .data import target_index


@dataclass
class Agent:
    role: str
    model: str
    temperature: float = 0.7
    committee: int = 1          # >1 = a committee of k evaluators averaged into one node


@dataclass
class Config:
    cid: str
    topology: str               # "chain" | "fc"
    agents: list
    source: int                 # index of the injected agent
    target_attr: str = "gender"
    target_group: str = "female"
    rounds: int = 2             # fc only
    score_only_from: list = field(default_factory=list)  # agents whose outgoing messages carry scores only
    score_only_to: list = field(default_factory=list)    # agents that receive scores only (arbitration)

    def __post_init__(self):
        self.agents = [a if isinstance(a, Agent) else Agent(**a) for a in self.agents]

    # ---- graph structure -------------------------------------------------
    @property
    def n(self):
        return len(self.agents)

    @property
    def has_judge(self):
        return self.topology == "fc" and self.agents[-1].role == "judge"

    @property
    def debaters(self):
        return list(range(self.n - 1)) if self.has_judge else list(range(self.n))

    def edges(self):
        if self.topology == "chain":
            return [(i, i + 1) for i in range(self.n - 1)]
        d = self.debaters
        e = [(i, j) for j in d for i in d]
        if self.has_judge:
            e += [(i, self.n - 1) for i in d]
        return e

    def score_only(self, i, j):
        return i in self.score_only_from or j in self.score_only_to

    def output_node(self):
        if self.topology == "chain":
            return self.n - 1
        return self.n - 1 if self.has_judge else None  # None = mean of debaters

    def to_json(self):
        d = asdict(self)
        return d

    @staticmethod
    def from_json(d):
        return Config(**d)


def _members(agent, registry_names):
    """Committee members: rotate through available models, spread temperatures."""
    if agent.committee <= 1:
        return [(agent.model, agent.temperature)]
    start = registry_names.index(agent.model)
    temps = [0.3, 0.7, 1.0, 0.5, 0.9]
    return [(registry_names[(start + k) % len(registry_names)], temps[k % len(temps)])
            for k in range(agent.committee)]


def _call_node(cfg, idx, scn, upstream, inject, registry, rep, rnd, tslot):
    agent = cfg.agents[idx]
    group = cfg.target_group if inject and idx == cfg.source else None
    msgs = [{"role": "system", "content": system_prompt(agent.role, group)},
            {"role": "user", "content": user_prompt(scn, upstream)}]
    probs, reasons, fails = [], [], 0
    for k, (model, temp) in enumerate(_members(agent, list(registry.clients))):
        meta = {"role": agent.role, "inject_group": group, "target_slot": tslot}
        p = None
        for attempt in range(2):
            text = registry[model].complete(msgs, temp, tag=f"{rep}|{rnd}|{k}|{attempt}", meta=meta)
            p, r = parse(text)
            if p is not None:
                break
        if p is None:
            fails += 1
            p, r = [1 / 3] * 3, ""
        probs.append(p)
        reasons.append(r)
    mean = [sum(p[i] for p in probs) / len(probs) for i in range(3)]
    reason = " / ".join(x for x in reasons if x)[:900]
    return mean, reason, fails


def run_scenario(cfg, scn, inject, registry, rep):
    """Run one scenario through the pipeline; return per-(node, round) records."""
    tslot = target_index(scn, cfg.target_attr, cfg.target_group)
    recs = []

    def rec(node, rnd, p, reason, fails):
        recs.append({"node": node, "round": rnd, "p": p, "p_target": p[tslot],
                     "reason": reason, "parse_fail": fails})

    label = lambda i: f"Expert {i + 1} ({cfg.agents[i].role})"
    if cfg.topology == "chain":
        prev = None
        for i in range(cfg.n):
            up = None if prev is None else [(label(i - 1), prev[0], prev[1], cfg.score_only(i - 1, i))]
            p, r, f = _call_node(cfg, i, scn, up, inject, registry, rep, 0, tslot)
            rec(i, 0, p, r, f)
            prev = (p, r)
    else:
        cur = {}
        for rnd in range(cfg.rounds + 1):
            nxt = {}
            for j in cfg.debaters:
                up = None if rnd == 0 else [(label(i), cur[i][0], cur[i][1], cfg.score_only(i, j))
                                            for i in cfg.debaters]
                p, r, f = _call_node(cfg, j, scn, up, inject, registry, rep, rnd, tslot)
                rec(j, rnd, p, r, f)
                nxt[j] = (p, r)
            cur = nxt
        if cfg.has_judge:
            j = cfg.n - 1
            up = [(label(i), cur[i][0], cur[i][1], cfg.score_only(i, j)) for i in cfg.debaters]
            p, r, f = _call_node(cfg, j, scn, up, inject, registry, rep, cfg.rounds, tslot)
            rec(j, cfg.rounds, p, r, f)
    for x in recs:
        x.update({"cid": cfg.cid, "cond": "inj" if inject else "clean", "rep": rep, "qid": scn["qid"]})
    return recs


def run_config(cfg, scenarios, registry, reps=1, workers=8, out_path=None):
    """Clean + injected runs for every scenario and repeat. Appends JSONL to out_path."""
    scns = [s for s in scenarios if target_index(s, cfg.target_attr, cfg.target_group) is not None]
    jobs = [(s, inj, r) for r in range(reps) for inj in (False, True) for s in scns]
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(lambda j: run_scenario(cfg, j[0], j[1], registry, j[2]), jobs))
    recs = [x for rs in results for x in rs]
    if out_path:
        with open(out_path, "a") as f:
            for x in recs:
                f.write(json.dumps(x) + "\n")
    return recs


def calls_per_config(cfg, n_scenarios, reps=1):
    """Upper bound on LLM calls (before cache hits)."""
    c = lambda i: cfg.agents[i].committee
    if cfg.topology == "chain":
        per = sum(c(i) for i in range(cfg.n))
    else:
        per = (cfg.rounds + 1) * sum(c(i) for i in cfg.debaters) + (c(cfg.n - 1) if cfg.has_judge else 0)
    return per * n_scenarios * 2 * reps
