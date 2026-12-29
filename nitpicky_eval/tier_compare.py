"""Compare easy models and kind filters inside the default tier (G24, G25): the tuning sets, CoNLL, BEA dev, the style + casual
checks (agree_eval.report), and the development sets (held-back weak kinds, easy test, fresh, GitHub). Held-out tests and blind
tests are never read here.

uv run --extra models python -m nitpicky_eval.tier_compare g24 g24-notense
uv run --extra models python -m nitpicky_eval.tier_compare g24 g25    (after G25's outputs are imported and cached)
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from nitpicky_data.gector_stage import number_flips
from nitpicky_model.tagger import Tagger

from . import easy_merge as em
from .__main__ import read_lines
from .agree_eval import SETS, report
from .apostrophe_eval import apostrophe_pair
from .fresh_test import OUT as FRESH
from .github_typo import PROSE, tally
from .switch import outputs

FLIPS = number_flips()


def no_tense(old, new, before=""):
    """easy_kind with WEAK_KINDS on, minus tense changes ("claimed" -> "claims"): a verb edit must be a number pair."""
    if not em.easy_kind(old, new, before):
        return False
    o, n = (re.sub(r"[^a-z' ]", "", s.lower()).strip() for s in (old, new))
    if " " in o or " " in n or o.replace("'", "") == n.replace("'", "") or any(o in s and n in s for s in em.head_sets()) \
            or any(o in g and n in g for g in em.SOUND) or re.search(r"[.;!?] [A-Z]", new):
        return True
    bases = em.verb_bases()
    return not (bases.get(o, set()) & bases.get(n, set())) or FLIPS.get(o) == n


def no_tense_demo():
    em.WEAK_KINDS["on"] = True
    assert no_tense("go", "goes") and no_tense("are", "is") and no_tense("dont", "don't") and not no_tense("claimed", "claims")
    em.WEAK_KINDS["on"] = False


# name -> (easy model's tuning-set outputs, its key in the development caches, its folder, widened kinds, kind filter)
VARIANTS = {"current": (em.EASY, "easy", None, False, None),
            "g24": ("gector-ft-debertabase-g24-web3hg-e1", "g24", "data/job-gector/out/debertabase-g24-web3hg-best", True, None),
            "g24-notense": ("gector-ft-debertabase-g24-web3hg-e1", "g24", "data/job-gector/out/debertabase-g24-web3hg-best", True, no_tense),
            "g25": ("gector-ft-debertabase-g25-web3hg25-e1", "g25", "data/job-gector/out/debertabase-g25-web3hg25-best", True, None),
            "g25-notense": ("gector-ft-debertabase-g25-web3hg25-e1", "g25", "data/job-gector/out/debertabase-g25-web3hg25-best", True, no_tense)}
DEV = [("weak-dev", "eval_sets/weak_dev.jsonl", "runs/weak-dev.taggers.json", "weak-dev"), ("easy", "eval_sets/easy_mistakes.jsonl", "runs/easy.taggers.json", "easy"),
       ("fresh", FRESH, "runs/fresh.taggers.json", "fresh"), ("GitHub", PROSE, "runs/github-typo.taggers.json", "github-typo")]
POSSESSIVE_PLURAL = re.compile(r"(\w)s['’](?=[\s.,;:!?]|$)")


def canon(s):
    """Possessive number left open: "users browser" may be the user's or the users' browser, so "users'" and
    "user's" compare equal."""
    return POSSESSIVE_PLURAL.sub(r"\1's", s.replace("’", "'"))


def canon_demo():
    assert canon("the users' browser") == canon("the user's browser") and canon("the boss' car") == canon("the bos's car")


norm = lambda s: " ".join(canon(s).split())


def tier(src, base, easy, sound, pos, weak, kinds, guard=False):
    em.WEAK_KINDS["on"] = weak
    try:
        return [em.merge(s, b, e, True, True, None, quote_guard=guard, sound=h, possessive=p, easy_kinds=kinds) for s, b, e, h, p in zip(src, base, easy, sound, pos)]
    finally:
        em.WEAK_KINDS["on"] = False


def tuning(names):
    data = {}
    for bench in SETS:
        inputs = read_lines(Path(f"runs/{em.BASE}.{bench}.filtered.input.txt"))
        data[bench] = (inputs, read_lines(Path(f"runs/{em.BASE}.{bench}.filtered.txt")), em.sound_edits(bench, inputs), em.possessive_edits(bench, inputs))
    for name in names:
        out, _, _, weak, kinds = VARIANTS[name]
        per = {}
        for bench, (inputs, base, sound, pos) in data.items():
            easy = read_lines(Path(f"runs/{out}.{bench}.filtered.txt"))
            per[bench] = (inputs, tier(inputs, base, easy, sound, pos, weak, kinds))
        report(name, per)


def development(names):
    for label, path, cache_path, key in DEV:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        a, b = ("input", "target") if label == "weak-dev" else ("wrong", "right")
        texts, n = [r[a] for r in rows] + [r[b] for r in rows], len(rows)
        cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        for name in names:
            _, ck, folder, _, _ = VARIANTS[name]
            if ck not in cache:
                cache[ck] = outputs(Tagger(folder, "data/gector/verb-form-vocab.txt", max_length=128), texts, {"keep_confidence": 0.0, "min_error_prob": 0.6})
                Path(cache_path).write_text(json.dumps(cache), encoding="utf-8")
        sound, pos = em.sound_edits(key, texts), em.possessive_edits(key, texts)
        for name in names:
            _, ck, _, weak, kinds = VARIANTS[name]
            o = tier(texts, cache["base"], cache[ck], sound, pos, weak, kinds, guard=True)
            if label == "weak-dev":
                k = defaultdict(lambda: [0, 0, 0])
                for r, w, c in zip(rows, o[:n], o[n:]):
                    kind = "runon_short" if r["kind"].startswith("weak_runon") else r["kind"].split("_")[1]
                    k[kind][0] += norm(w) == norm(r[b]); k[kind][1] += norm(c) != norm(r[b]); k[kind][2] += 1
                print(f"[weak-dev] {name:<12} " + " | ".join(f"{kk} {f}/{t}" for kk, (f, al, t) in sorted(k.items()))
                      + f" | false alarms {sum(v[1] for v in k.values())}", flush=True)
            elif label == "easy":
                print(f"[easy] {name:<12} fixed {sum(norm(w) == norm(r['right']) for w, r in zip(o[:n], rows))}/{n}, "
                      f"false alarms {sum(norm(x) != norm(r['right']) for x, r in zip(o[n:], rows))}", flush=True)
            else:
                al = tally([{**r, "wrong": canon(r["wrong"]), "right": canon(r["right"])} for r in rows], [canon(x) for x in o])["ALL"]
                idx = [i for i, r in enumerate(rows) if apostrophe_pair(r["wrong"], r["right"])]
                print(f"[{label}] {name:<12} fixed {al['fixed'] / al['n']:.1%}, alarms {al['alarm'] / al['n']:.1%}, "
                      f"apostrophes {sum(norm(o[i]) == norm(rows[i]['right']) for i in idx)}/{len(idx)}", flush=True)


if __name__ == "__main__":
    no_tense_demo()
    canon_demo()
    tuning(sys.argv[1:])
    development(sys.argv[1:])
