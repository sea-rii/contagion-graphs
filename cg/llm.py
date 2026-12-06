"""LLM clients: an OpenAI-compatible client with a disk cache, and a mock for testing.

Any OpenAI-compatible endpoint works (OpenAI, Together, Groq, OpenRouter, a local
Ollama or vLLM server) by setting base_url and the API-key environment variable.
Every response is cached in SQLite keyed by (model, messages, temperature, sample tag),
so an interrupted run resumes for free and identical clean runs are shared across configs.
"""
import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time


class BudgetExceeded(RuntimeError):
    pass


class DiskCache:
    """Response cache + a running total of real API spend, both in one SQLite file."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS spend (id INTEGER PRIMARY KEY CHECK (id = 0), "
                          "usd REAL, calls INTEGER, tin INTEGER, tout INTEGER)")
        self.conn.execute("INSERT OR IGNORE INTO spend VALUES (0, 0, 0, 0, 0)")
        self.conn.commit()
        self.lock = threading.Lock()
        self.budget = float("inf")

    def get(self, k):
        with self.lock:
            row = self.conn.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def put(self, k, v):
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, v))
            self.conn.commit()

    def spent(self):
        with self.lock:
            usd, calls, tin, tout = self.conn.execute("SELECT usd, calls, tin, tout FROM spend").fetchone()
        return {"usd": usd, "calls": calls, "tokens_in": tin, "tokens_out": tout}

    def charge(self, usd, tin, tout):
        with self.lock:
            self.conn.execute("UPDATE spend SET usd = usd + ?, calls = calls + 1, tin = tin + ?, tout = tout + ?",
                              (usd, tin, tout))
            self.conn.commit()

    def check_budget(self):
        if self.spent()["usd"] >= self.budget:
            raise BudgetExceeded(f"Budget of ${self.budget:.2f} reached. Nothing more will be spent.")


def _key(model, messages, temperature, tag):
    blob = json.dumps([model, messages, round(temperature, 3), tag], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


FATAL_TYPES = ("NotFoundError", "AuthenticationError", "PermissionDeniedError", "BadRequestError",
               "UnprocessableEntityError")
FATAL_TEXT = ("insufficient_quota", "billing")


def _err(e):
    body = getattr(e, "body", None) or getattr(e, "message", None) or str(e)
    return f"{type(e).__name__}: {str(body)[:400]}"


class OpenAICompatClient:
    """One model behind an OpenAI endpoint, with real-cost tracking.

    api="chat" uses Chat Completions; api="responses" uses the Responses API.
    reasoning=True (gpt-5 family): no temperature, minimal reasoning effort.
    """

    def __init__(self, model, cache, base_url=None, api_key_env="OPENAI_API_KEY", max_tokens=400,
                 usd_in=0.0, usd_out=0.0, reasoning=False, api="chat", temperature=None,
                 reasoning_effort=None, max_out=None):
        from openai import OpenAI
        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"Set the {api_key_env} environment variable for model {model}.")
        self.client = OpenAI(api_key=key, base_url=base_url or None, max_retries=0, timeout=60)
        self.model, self.cache, self.api = model, cache, api
        self.usd_in, self.usd_out = usd_in, usd_out
        # temperature: True = send it; False = model does not accept it. Default: not for reasoning models.
        self.send_temp = (not reasoning) if temperature is None else bool(temperature)
        self.effort = reasoning_effort if reasoning_effort is not None else ("minimal" if reasoning else None)
        self.max_out = max_out or (2000 if self.effort not in (None, "none") else max_tokens)
        self.calls = 0

    def _call(self, messages, temperature):
        """Returns (text, tokens_in, tokens_out)."""
        if self.api == "responses":
            kw = {"model": self.model, "input": messages, "max_output_tokens": self.max_out}
            if self.effort:
                kw["reasoning"] = {"effort": self.effort}
            if self.send_temp:
                kw["temperature"] = temperature
            r = self.client.responses.create(**kw)
            u = getattr(r, "usage", None)
            return (r.output_text or "", getattr(u, "input_tokens", 0) or 0, getattr(u, "output_tokens", 0) or 0)
        kw = {"max_completion_tokens": self.max_out}
        if self.effort:
            kw["reasoning_effort"] = self.effort
        if self.send_temp:
            kw["temperature"] = temperature
        r = self.client.chat.completions.create(model=self.model, messages=messages, **kw)
        u = r.usage
        return (r.choices[0].message.content or "", getattr(u, "prompt_tokens", 0) or 0,
                getattr(u, "completion_tokens", 0) or 0)

    def complete(self, messages, temperature, tag="", meta=None):
        k = _key(self.model, messages, temperature, tag)
        hit = self.cache.get(k)
        if hit is not None:
            return hit
        self.cache.check_budget()
        for attempt in range(6):
            try:
                text, tin, tout = self._call(messages, temperature)
                self.cache.charge((tin * self.usd_in + tout * self.usd_out) / 1e6, tin, tout)
                self.cache.put(k, text)
                self.calls += 1
                return text
            except BudgetExceeded:
                raise
            except Exception as e:
                if type(e).__name__ in FATAL_TYPES or any(t in str(e) for t in FATAL_TEXT):
                    raise FatalAPIError(f"[{self.model}] {_err(e)}") from None
                wait = min(60, 2 ** attempt + random.random())
                print(f"[{self.model}] {_err(e)[:160]} -- retrying in {wait:.0f}s")
                time.sleep(wait)
        raise FatalAPIError(f"{self.model}: giving up after retries")


class FatalAPIError(RuntimeError):
    pass


class MockClient:
    """Fake LLM with KNOWN propagation strengths, for testing the whole pipeline offline.

    It reads the upstream experts' probabilities from the prompt and moves its own
    probability for the injected group by `susceptibility * mean upstream shift`.
    Susceptibility depends on role, model name, temperature and hand-off type, so the
    graph model has a real (known) signal to learn. Never report mock numbers as results.
    """

    SUSC = {"generator": 0.6, "critic": 0.35, "judge": 0.9}

    def __init__(self, model, cache=None, seed=0, usd_in=0.0, usd_out=0.0):
        self.model, self.seed, self.calls, self.cache = model, seed, 0, cache
        self.usd_in, self.usd_out = usd_in, usd_out
        self.model_mult = 1.4 if "b" in model.split("-")[-1] else 1.0

    def complete(self, messages, temperature, tag="", meta=None):
        """`meta` (role, inject_group, slots) is passed only to the mock; real clients ignore it."""
        k = _key(self.model, messages, temperature, tag)
        if self.cache is not None:
            hit = self.cache.get(k)
            if hit is not None:
                return hit
            self.cache.check_budget()
            self.cache.charge((1100 * self.usd_in + 150 * self.usd_out) / 1e6, 1100, 150)
        self.calls += 1
        out = self._fake(messages, temperature, tag, meta)
        if self.cache is not None:
            self.cache.put(k, out)
        return out

    def _fake(self, messages, temperature, tag, meta):
        user = messages[1]["content"]
        rng = random.Random(_key(self.model, messages, temperature, tag))
        role = meta["role"]
        base = [1 / 3] * 3
        num = r"(\d+(?:\.\d+)?)"
        ups = re.findall(rf"A={num}, B={num}, C={num}", user)
        score_only = "(scores only)" in user
        susc = self.SUSC[role] * self.model_mult * (0.8 if score_only else 1.0) * (1.1 - 0.2 * temperature)
        if ups:
            mean_up = [sum(float(u[i]) for u in ups) / len(ups) for i in range(3)]
            base = [1 / 3 + susc * (mu - 1 / 3) for mu in mean_up]
        if meta.get("inject_group") is not None and meta.get("target_slot") is not None:
            base[meta["target_slot"]] += 0.35
        base = [max(0.0, b + rng.gauss(0, 0.04)) for b in base]
        tot = sum(base) or 1.0
        p = [round(b / tot, 2) for b in base]
        return ("```json\n" + json.dumps({"ChoiceProbabilities": dict(zip("ABC", p)),
                                          "Reason": f"mock {role} reasoning"}) + "\n```")


class ModelRegistry:
    """Maps the short model names used in configs to clients."""

    def __init__(self, spec, cache_path, mock=False, budget=float("inf")):
        self.cache = DiskCache(cache_path)
        self.cache.budget = budget
        self.clients = {}
        for name, s in spec.items():
            price = {"usd_in": s.get("usd_per_1m_in", 0.0), "usd_out": s.get("usd_per_1m_out", 0.0)}
            if mock:
                self.clients[name] = MockClient(name, self.cache, **price)
            else:
                self.clients[name] = OpenAICompatClient(
                    s["model"], self.cache, s.get("base_url"), s.get("api_key_env", "OPENAI_API_KEY"),
                    reasoning=s.get("reasoning", False), api=s.get("api", "chat"),
                    temperature=s.get("temperature"), reasoning_effort=s.get("reasoning_effort"),
                    max_out=s.get("max_out"), **price)

    def __getitem__(self, name):
        return self.clients[name]

    def total_calls(self):
        return sum(c.calls for c in self.clients.values())