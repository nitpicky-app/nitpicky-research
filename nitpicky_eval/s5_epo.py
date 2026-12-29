"""Preference pairs from S4's samples on the 12B's own training rows, and the score.

build: data/job-llm/s5.train.jsonl (pairs {input, chosen, rejected, kind}) and s5.dev.jsonl (unused by the DPO mode; launch_generate
       copies it), plus data/job-llm/inputs-s5.jsonl = inputs-s4.jsonl without its training rows (the six tuning sets and the
       1,748 uploadable everyday dev sentences).
score: the EPO model's greedy outputs (data/job-llm/out-s5/gemma-4-12B.outputs.jsonl) through the served 12B's voice filters,
       against the probe's, with S4's scorer (the same sets, the same everyday rows) -> runs/s5-epo.json and a table.

uv run --no-sync python -m nitpicky_eval.s5_epo build
uv run --extra models python -m nitpicky_eval.s5_epo score
"""
import json
import random
import sys
from pathlib import Path

LLM = Path("data/job-llm")
S4 = LLM / "out-s4"
OUTPUTS = LLM / "out-s5/gemma-4-12B.outputs.jsonl"
SERVED = {"cweb-tune": 55.60, "gmeg-wiki-dev": 63.93, "bea19-dev": 59.93, "conll14": 65.65, "voice": 1.40, "casual": 1.28,
          "everyday-dev": 42.65}


def norm(s):
    return " ".join(s.split())


def rejected_for(src, gold, outs):
    """S5's choice of rejected among the model's outputs (greedy + samples), or None. Candidates differ from gold (whitespace aside).
    Over-corrections first: the candidates with the most edits (span_edits, keyed start/end/replacement) that gold doesn't make; then,
    as EPO does, the largest edit distance from gold; then the earliest (greedy first). With no over-correcting candidate, the one
    that misses gold's edits is taken the same way. Returns (rejected, kind) with kind 'over' or 'under'."""
    from difflib import SequenceMatcher
    from nitpicky_model.edits import span_edits
    key = lambda o: {(e["start"], e["end"], e["replacement"]) for e in span_edits(src, o, keep_spacing=True)}
    want = key(gold)
    best = None
    for n, o in enumerate(outs):
        if not o or norm(o) == norm(gold):
            continue
        wrong = len(key(o) - want)
        dist = 1 - SequenceMatcher(None, o, gold, autojunk=False).ratio()
        rank = (wrong > 0, wrong, dist, -n)
        if best is None or rank > best[0]:
            best = (rank, o)
    if best is None:
        return None
    return best[1], "over" if best[0][0] else "under"


def build():
    rows = {json.loads(l)["i"]: json.loads(l) for l in (S4 / "train-rows.jsonl").read_text(encoding="utf-8").splitlines()}
    pairs, kinds = [], {}
    for line in (S4 / "gemma-4-12B-samples.outputs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["benchmark"] != "train":
            continue
        t = rows[r["i"]]
        got = rejected_for(t["input"], t["target"], [r["greedy"], *r["samples"]])
        if got is None:
            continue
        kind = got[1] + ("-unchanged" if t["input"] == t["target"] else "") + f"-{t['source']}"
        kinds[kind] = kinds.get(kind, 0) + 1
        pairs.append({"input": t["input"], "chosen": t["target"], "rejected": got[0], "kind": kind, "i": t["i"]})
    random.Random(5).shuffle(pairs)
    write = lambda p, rs: p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rs), encoding="utf-8", newline="\n")
    write(LLM / "s5.train.jsonl", pairs)
    write(LLM / "s5.dev.jsonl", pairs[:8])  # launch_generate copies <TRAIN>.dev.jsonl; the DPO mode never reads it
    inputs = [json.loads(l) for l in (LLM / "inputs-s4.jsonl").read_text(encoding="utf-8").splitlines()]
    write(LLM / "inputs-s5.jsonl", [r for r in inputs if r["benchmark"] != "train"])
    print(f"s5.train.jsonl: {len(pairs)} pairs from {len(rows)} rows;", dict(sorted(kinds.items())))
    for p in pairs[:4]:
        print(" ", p["kind"], "|", p["input"][:90], "\n    chosen:  ", p["chosen"][:90], "\n    rejected:", p["rejected"][:90])


def score_all():
    from .s4_vote import DECIDE, SETS, Scorer
    sc = Scorer()
    got = {}
    for line in OUTPUTS.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        got[r["benchmark"], r["i"]] = r["out"]
    for b in SETS:  # the EPO model's output takes the greedy's place; tau None = the greedy alone, filtered
        sc.data[b]["outs"] = [[got[b, k]] for k in range(len(sc.data[b]["raw"]))]
    sc.ev["outs"] = [[got["everyday-dev", k]] for k in range(len(sc.ev["outs"]))]
    res = {b: sc.score(b, sc.outputs(b, [None] * len(sc.data[b]["raw"]))) for b in SETS}
    res["everyday-dev"] = sc.everyday([None] * len(sc.ev["rows"]))
    raw = {b: sc.score(b, sc.outputs(b, [None] * len(sc.data[b]["raw"]), False)) for b in SETS}
    raw["everyday-dev"] = sc.everyday([None] * len(sc.ev["rows"]), False)
    p = SERVED
    checks = {"BEA dev >= 60.43": res["bea19-dev"] >= p["bea19-dev"] + 0.5 - 1e-9,
              "CWEB-tune >= 55.30": res["cweb-tune"] >= p["cweb-tune"] - 0.3 - 1e-9,
              "GMEG dev >= 63.63": res["gmeg-wiki-dev"] >= p["gmeg-wiki-dev"] - 0.3 - 1e-9,
              "CoNLL >= 64.35": res["conll14"] >= p["conll14"] - 1.30 - 1e-9,
              "fiction <= 1.40": res["voice"] <= p["voice"] + 1e-9, "casual <= 1.28": res["casual"] <= p["casual"] + 1e-9,
              "style sum < 2.68": res["voice"] + res["casual"] < p["voice"] + p["casual"] - 1e-9,
              "everyday >= 42.65": res["everyday-dev"] >= p["everyday-dev"] - 1e-9}
    mean = lambda d: sum(d[b] for b in DECIDE) / 3
    report = {"filters_on": res, "no_filters": raw, "probe": p, "mean": mean(res), "checks": checks, "adopted": all(checks.values())}
    Path("runs/s5-epo.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    table(report)


def table(r):
    cols = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev", "conll14", "voice", "casual", "everyday-dev")
    print("system | " + " | ".join(cols) + " | mean of 3")
    for name, d in (("probe (served 12B, filters on)", r["probe"]), ("EPO, filters on", r["filters_on"]), ("EPO, no filters", r["no_filters"])):
        print(f"{name} | " + " | ".join(f"{d[c]:.2f}" for c in cols) + f" | {(d['cweb-tune'] + d['gmeg-wiki-dev'] + d['bea19-dev']) / 3:.2f}")
    print("checks:", r["checks"], "ADOPTED" if r["adopted"] else "NOT ADOPTED")


def selftest():
    src = "She go to scool yesterday ."
    gold = "She went to school yesterday ."
    outs = ["She went to school yesterday .", "She goes to school yesterday .", "She go to school yesterday .",
            "Yesterday, she went to school ."]
    assert rejected_for(src, gold, outs) == ("Yesterday, she went to school .", "over")  # most wrong edits
    assert rejected_for(src, gold, [gold, "She go to school yesterday ."]) == ("She go to school yesterday .", "under")
    assert rejected_for(src, gold, [gold, " She went  to school yesterday ."]) is None  # spacing only
    assert rejected_for(src, src, [src, "She goes to scool yesterday ."]) == ("She goes to scool yesterday .", "over")
    print("selftest ok")


if __name__ == "__main__":
    {"build": build, "score": score_all, "selftest": selftest,
     "table": lambda: table(json.loads(Path("runs/s5-epo.json").read_text(encoding="utf-8")))}[sys.argv[1]]()
