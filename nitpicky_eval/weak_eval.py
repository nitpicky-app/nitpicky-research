"""The held-back weak-kind pairs (eval_sets/weak_dev.jsonl, never trained on), per kind: how many broken sentences the tier
fixes exactly, and how many correct versions it changes (false alarms). The default tier with its current easy model against the
same tier with another easy model and the widened kinds (easy_merge.WEAK_KINDS). Model outputs cached in runs/weak-dev.taggers.json.

uv run --extra models python -m nitpicky_eval.weak_eval data/job-gector/out/debertabase-g24-web3hg-best
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from nitpicky_model.tagger import Tagger

from . import easy_merge as em
from .switch import outputs

ST, VERBS = {"keep_confidence": 0.0, "min_error_prob": 0.6}, "data/gector/verb-form-vocab.txt"


def main(new_easy):
    rows = [json.loads(line) for line in Path("eval_sets/weak_dev.jsonl").read_text(encoding="utf-8").splitlines()]
    texts = [r["input"] for r in rows] + [r["target"] for r in rows]
    cache_path = Path("runs/weak-dev.taggers.json")
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    if cache.get("texts") != texts:
        cache = {"texts": texts}
    for name, path, pieces in (("base", "data/job-gector/out/debertabase-g8-best", 80), ("easy", "data/job-gector/out/debertabase-g8-easybig-best", 128),
                               (new_easy, new_easy, 128)):
        if name not in cache:
            cache[name] = outputs(Tagger(path, VERBS, max_length=pieces), texts, ST)
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
    sound, pos = em.sound_edits("weak-dev", texts), em.possessive_edits("weak-dev", texts)
    norm = lambda s: " ".join(s.split())
    n = len(rows)
    for label, easy, weak in (("current easy model", cache["easy"], False), ("G24 easy model, widened kinds", cache[new_easy], True)):
        em.WEAK_KINDS["on"] = weak
        outs = [em.merge(s, b, e, True, True, None, quote_guard=True, sound=h, possessive=p)
                for s, b, e, h, p in zip(texts, cache["base"], easy, sound, pos)]
        k = defaultdict(lambda: [0, 0, 0])
        for r, w, c in zip(rows, outs[:n], outs[n:]):
            kind = "_".join(r["kind"].split("_")[1:3]) if r["kind"].startswith("weak_runon") else r["kind"].split("_")[1]
            k[kind][0] += norm(w) == norm(r["target"])
            k[kind][1] += norm(c) != norm(r["target"])
            k[kind][2] += 1
        em.WEAK_KINDS["on"] = False
        print(f"{label}: " + " | ".join(f"{kind} fixed {f}/{t}, false alarms {a}" for kind, (f, a, t) in sorted(k.items())), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
