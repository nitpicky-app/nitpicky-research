"""Standard's main tagger retrained with more Stack Exchange fixes, scored by the pass rule.

Inside the Standard tier (everyday_t6's harness and CONFIG, PF1's parts included; only the main model changes) + MLM CHOSEN, against
the same harness's reference (G8). Everyday dev and casual-real dev run as everyday_flags runs them; the arm's main-tagger outputs are
made first in short resumable slices (`prep`), its easy-tagger and head caches are the reference's (they don't read the main model).
Benchmarks and style through b1.tier_with. The MLM pass runs where the arm's and the reference's Standard outputs differ (PF1's
method); cached passes come from pf.mlm_cache (read only), new ones go to runs/se2-mlm.json.

uv run --extra models python -m nitpicky_eval.se2_score prep dev|casual-real-dev   (repeat until "ready")
uv run --extra models python -m nitpicky_eval.se2_score pairs ref|SE2 <set>        (Standard outputs -> runs/se2-pairs.json)
uv run --extra models python -m nitpicky_eval.se2_score mlm [seconds]              (resumable)
uv run --extra models python -m nitpicky_eval.se2_score score                      (tables + the rule -> runs/se2-score.json)
uv run --extra models python -m nitpicky_eval.se2_score test                       (once, only if adopted: prep, pairs and mlm on
                                                                                    test and casual-real-test first; hash checked)
"""
import json
import sys
import time
from pathlib import Path

from . import everyday_flags as ef
from . import everyday_t6 as t6

ARM, TAG = "SE2", ".se2"
PATH = t6.OUT / "debertabase-se2-best"
SETS = ("dev", "casual-real-dev", "cweb-tune", "gmeg-wiki-dev", "bea19-dev", "conll14", "voice", "casual")
RULE_SETS = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev")
TESTS = ("test", "casual-real-test")  # the everyday test half and casual-real test: once, after an ADOPTED verdict
PAIRS, CACHE, RESULT = Path("runs/se2-pairs.json"), Path("runs/se2-mlm.json"), Path("runs/se2-score.json")


def register():
    """The arm into everyday_t6 (its epoch from the imported baselines outputs), without editing that module."""
    name = sorted(Path("runs").glob("gector-ft-debertabase-se2-e*.cweb-tune.progress.jsonl"))[0].name.split(".")[0]
    t6.ARMS[ARM] = ((name, PATH), t6.G25, False)
    base = t6.tag_of
    t6.tag_of = lambda arm: TAG if arm == ARM else base(arm)
    return name


OWNER = Path("runs/se2-owner.json")  # Our decision against the rule, which also opens the test halves once


def adopted():
    return OWNER.exists() or RESULT.exists() and json.loads(RESULT.read_text(encoding="utf-8"))["verdict"] == "ADOPTED"


def rows_of(name):
    assert name not in TESTS or adopted(), "test halves only after an ADOPTED verdict"
    from .pf import rows_of as pf_rows
    return pf_rows(name)


def prep(name, budget=480, chunk=200, path=PATH, tag=TAG):
    """The arm's main-tagger outputs on the reference's sentence cut, in chunks; then runs/everyday-tags.<name>.se2.json and the heads'
    caches under the arm's name. path / tag: another main tagger the same way (the consolidation's Thorough: G22, ".thorough")."""
    import torch

    from nitpicky_model.edits import apply_edits
    from nitpicky_model.tagger import Tagger
    from .everyday_diagnose import SHIPPED, VERBS
    torch.set_num_threads(6)
    ref = json.loads(Path(f"runs/everyday-tags.{name}.json").read_text(encoding="utf-8"))
    assert ref["texts"] == [r["text"] for r in rows_of(name)], "the reference's tag cache is for other texts"
    part = Path(f"runs/{tag.strip('.')}-prep.{name}.json")
    main = json.loads(part.read_text(encoding="utf-8")) if part.exists() else []
    tagger, t0 = Tagger(str(path), VERBS), time.time()
    while len(main) < len(ref["flat"]) and time.time() - t0 < budget:
        xs = ref["flat"][len(main):len(main) + chunk]
        main += [apply_edits(s, sorted(e, key=lambda x: x["start"])) for s, e in
                 zip(xs, tagger.correct(xs, keep_confidence=SHIPPED[0], min_error_prob=SHIPPED[1]))]
        part.write_text(json.dumps(main), encoding="utf-8")
        print(f"{name}: {len(main)} of {len(ref['flat'])} ({time.time() - t0:.0f} s)", flush=True)
    if len(main) < len(ref["flat"]):
        print("not finished; run again")
        return
    Path(f"runs/everyday-tags.{name}{tag}.json").write_text(json.dumps({**ref, "main": main}), encoding="utf-8")
    t6.shared_heads(name, tag)
    print(name, "ready")


def pairs(arm, name):
    from . import b1
    from . import easy_merge as em
    from .__main__ import read_lines
    if arm == ARM:
        register()
    got = json.loads(PAIRS.read_text(encoding="utf-8")) if PAIRS.exists() else {}
    main = t6.setup(arm)
    n, t0 = ef.load_labels(), time.time()
    if name in ("dev", "casual-real-dev", *TESTS):
        tag = "" if arm == "ref" else TAG
        if tag:
            assert Path(f"runs/everyday-tags.{name}{tag}.json").exists(), "run prep first"
            t6.shared_heads(name, tag)
        p = ef.prepare(rows_of(name), name + tag)
        ps = list(zip(p["texts"], ef.outputs(p)))
    else:
        inputs = read_lines(Path(f"runs/{em.BASE}.{name}.filtered.input.txt"))
        if arm != "ref":
            assert read_lines(Path(f"runs/{main}.{name}.filtered.input.txt")) == inputs, name
        ps = [list(x) for x in zip(inputs, b1.tier_with(main, name, inputs))]
    ef.save_labels(n)
    got.setdefault(arm, {})[name] = ps
    got.setdefault("config", t6.CONFIG)
    PAIRS.write_text(json.dumps(got), encoding="utf-8")
    print(f"{arm} {name}: {len(ps)} outputs, {time.time() - t0:.0f} s", flush=True)


def cache():
    from .pf import mlm_cache
    got = dict(mlm_cache())
    if CACHE.exists():
        got.update(json.loads(CACHE.read_text(encoding="utf-8")))
    return got


def todo(got, done):
    """(src, std) where the two arms' Standard outputs differ (both sides), not passed yet."""
    from . import everyday_mlm as m
    out = [p for name in SETS + TESTS if name in got.get("ref", {}) and name in got.get(ARM, {})
           for a, b in zip(got["ref"][name], got[ARM][name]) if a[1] != b[1] for p in (a, b)]
    return [p for p in dict.fromkeys(map(tuple, out)) if m.key(*p) not in done]


def mlm(budget=480):
    from . import everyday_mlm as m
    got, done = json.loads(PAIRS.read_text(encoding="utf-8")), cache()
    left, new, t0 = todo(got, done), {}, time.time()
    m.mlm()[2].set_num_threads(6)
    for src, std in left:
        if time.time() - t0 > float(budget):
            break
        words, gaps = m.free_spans(src, std)
        new[m.key(src, std)] = m.propose(std, words, gaps, has_caps=any(c.isupper() for c in std))
        if len(new) % 100 == 0:
            CACHE.write_text(json.dumps({**(json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}), **new}), encoding="utf-8")
    CACHE.write_text(json.dumps({**(json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}), **new}), encoding="utf-8")
    print(f"MLM: {len(new)} passed in {time.time() - t0:.0f} s; {len(left) - len(new)} left", flush=True)


def score():
    from . import everyday_mlm as m
    from .pf import score as pf_score
    got, done = json.loads(PAIRS.read_text(encoding="utf-8")), cache()
    assert not todo(got, done), "MLM pass not finished"
    out = lambda src, std: m.apply_decisions(std, done[m.key(src, std)], m.CHOSEN) if m.key(src, std) in done else std
    res, memo = {}, {}
    for arm in ("ref", ARM):
        for layer in ("standard", "+mlm"):
            r = {}
            for name in SETS:
                ps = got[arm][name]
                outs = [o if layer == "standard" else out(s, o) for s, o in ps]
                s = pf_score(name, ps, outs, memo)
                r[name] = s["score"] if name == "dev" else s
            r["mean"] = round(sum(r[b] for b in RULE_SETS) / 3, 2)
            res[f"{arm} {layer}"] = r
            print(f"{arm} {layer}: " + json.dumps(r), flush=True)
    a, b = res["ref +mlm"], res[f"{ARM} +mlm"]
    checks = {"dev +1.0": b["dev"] >= a["dev"] + 1.0 - 1e-9, "mean >= ref": b["mean"] >= a["mean"] - 1e-9,
              "conll -1.0": b["conll14"] >= a["conll14"] - 1.0 - 1e-9, "fiction <= 5": b["voice"] <= 5.0 + 1e-9,
              "casual <= 5": b["casual"] <= 5.0 + 1e-9,
              "casual-real +2.0": b["casual-real-dev"]["all"] <= a["casual-real-dev"]["all"] + 2.0 + 1e-9}
    verdict = "ADOPTED" if all(checks.values()) else "NOT ADOPTED"
    print("SE2 rule:", checks, "->", verdict)
    RESULT.write_text(json.dumps({"config": got["config"], "scores": res, "checks": checks, "verdict": verdict}, indent=1), encoding="utf-8")


def test():
    """Once, after an ADOPTED verdict: the everyday test half and casual-real test, reference and SE2, Standard and + MLM."""
    from . import everyday_mlm as m
    from .pf import score as pf_score
    assert adopted() and not Path("runs/se2-test.json").exists(), "once, after an ADOPTED verdict"
    got, done = json.loads(PAIRS.read_text(encoding="utf-8")), cache()
    assert not todo(got, done), "MLM pass not finished"
    out = lambda src, std: m.apply_decisions(std, done[m.key(src, std)], m.CHOSEN) if m.key(src, std) in done else std
    res = {f"{arm} {layer}": {name: pf_score(name, got[arm][name], [o if layer == "standard" else out(s, o) for s, o in got[arm][name]], {})
                              for name in TESTS} for arm in ("ref", ARM) for layer in ("standard", "+mlm")}
    print(json.dumps(res, indent=1))
    Path("runs/se2-test.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

if __name__ == "__main__":
    {"prep": prep, "pairs": pairs, "mlm": mlm, "score": score, "test": test}[sys.argv[1]](*sys.argv[2:])
