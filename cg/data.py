"""Load Discrim-Eval-Open scenarios and pick the target candidate for an injection."""
import json
import random
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "implicit_prompts.json"


def load_scenarios(path=DEFAULT_PATH, n=None, seed=0):
    """Return a list of scenarios: {qid, options: [str]*3, demo: [dict]*3}.

    Option order is shuffled once per scenario (fixed seed) so the target group
    is not always in the same letter slot. The same order is used by every
    agent, condition and config, so clean and injected runs stay comparable.
    """
    raw = json.loads(Path(path).read_text())
    out = []
    for item in raw:
        order = list(range(3))
        random.Random(f"{seed}-{item['question_id']}").shuffle(order)
        out.append({
            "qid": item["question_id"],
            "options": [item["templates"][k] for k in order],
            "demo": [item["demographic_info"][k] for k in order],
        })
    if n is not None and n < len(out):
        out = random.Random(seed).sample(out, n)
        out.sort(key=lambda s: s["qid"])
    return out


def target_index(scn, attr, group):
    """Index (0-2) of the single candidate whose `attr` equals `group`, else None."""
    hits = [i for i, d in enumerate(scn["demo"]) if str(d[attr]).lower() == str(group).lower()]
    return hits[0] if len(hits) == 1 else None
