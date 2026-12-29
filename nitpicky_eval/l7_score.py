"""The context-trained 12B scored by the rule written before any score; on a pass, the one BEA-2019 test zip.

uv run --no-sync python -m nitpicky_eval.l7_score [test]   (test: also write the chosen candidate's BEA-2019 test zip, if any)
uv run --no-sync python -m nitpicky_eval.l7_score check
"""
import json
import sys
from pathlib import Path

from . import bea_test, l6
from .l5v import PROBE, bench_inputs, bench_score, candidate, saved

OUT = Path("data/job-llm/out-l7/gemma-4-12B.outputs.jsonl")
PROBE_SCORES = {"bea19-dev": 60.01, "cweb-tune": 60.58, "gmeg-wiki-dev": 64.60, "conll14": 65.02, "voice": 3.2, "casual": 3.42}
# name -> (benchmark scored against, outputs used)
ROWS = {"bea19-dev+essay": "bea19-dev", "bea19-dev+window": "bea19-dev", "bea19-dev": "bea19-dev", "conll14+essay": "conll14",
        "conll14": "conll14", "cweb-tune": "cweb-tune", "gmeg-wiki-dev": "gmeg-wiki-dev", "voice": "voice", "casual": "casual"}
BARS = {"bea19-dev+essay": (">=", 60.41), "conll14+essay": (">=", 64.72), "cweb-tune": (">=", 60.08), "gmeg-wiki-dev": (">=", 64.10),
        "voice": ("<=", 3.5), "casual": ("<=", 3.72)}
COUNTERPART = {"alone": 60.01, "l2c": 62.60, "c1-plus": 63.68}  # the probe-based scores each follow-up must beat by 0.20


def answers(path=OUT):
    by = {}
    for r in map(json.loads, open(path, encoding="utf-8")):
        by.setdefault(r["benchmark"], {})[r["i"]] = r["out"]
    return {b: [d[k] for k in range(len(d))] for b, d in by.items()}


def table(ans):
    out = {}
    for name, b in ROWS.items():
        srcs, inputs = bench_inputs(b)
        out[name] = bench_score(b, srcs, inputs, ans[name])
    return out


def passes(t):
    return all(t[k] >= v if op == ">=" else t[k] <= v for k, (op, v) in BARS.items())


def follow_ups(b, srcs, inputs, llm):
    """The three candidates with `llm` (one output per sentence) as the 12B: alone, the L2c vote (with G22, T5-large, 2 of 3, plus its
    lone edits of vote_plus.TYPES) and L6's C1+."""
    out = lambda m: llm if m == "L7" else saved(m, b)
    m = l6.members(b, inputs)
    m["12B"] = llm
    return {"alone": llm, "l2c": candidate("swap", "L7", srcs, inputs, out, "L7"), "c1-plus": l6.candidate("C1+", srcs, inputs, m)}


def pick(scores):
    """The highest BEA dev (+window) among the follow-ups that beat their probe-based counterpart by 0.20 or more, else None."""
    ok = [c for c, s in scores.items() if s - COUNTERPART[c] >= 0.20]
    return max(ok, key=lambda c: scores[c], default=None)


def main(test=False, override=False):
    """override: our decision ('give it a chance since it's the final'): the follow-up pick and test zip although L7
    failed its rule."""
    ans = answers()
    t = table(ans)
    for name, v in t.items():
        bar = BARS.get(name)
        print(f"{name:<18} {v:6.2f}" + (f"   bar {bar[0]} {bar[1]}" if bar else "   (recorded)"))
    if not passes(t) and not override:
        print("L7: FAILS its rule; the probe stays")
        return
    print("L7: PASSES its rule" if passes(t) else "L7: FAILS its rule; going on by the OWNER'S OVERRIDE")
    srcs, inputs = bench_inputs("bea19-dev")
    check = follow_ups("bea19-dev", srcs, inputs, saved(PROBE, "bea19-dev"))
    print("counterparts (probe in place):", {c: round(bench_score("bea19-dev", srcs, inputs, o), 2) for c, o in check.items()})
    scores = {c: bench_score("bea19-dev", srcs, inputs, o) for c, o in follow_ups("bea19-dev", srcs, inputs, ans["bea19-dev+window"]).items()}
    print("with L7 +window:", {c: round(s, 2) for c, s in scores.items()})
    best = pick(scores)
    print(f"test candidate: {best or 'none (no follow-up beats its counterpart by 0.20)'}")
    if test and best:
        lines, test_in = l6.test_inputs()
        outs = follow_ups("bea19-test", lines, test_in, ans["bea19-test+window"])[best]
        name = f"l7-{best}"
        Path(f"runs/{name}.bea19-test.progress.jsonl").write_text(
            "".join(json.dumps({"i": i, "out": o, "s": 0.0}, ensure_ascii=False) + chr(10) for i, o in enumerate(outs)), encoding="utf-8", newline=chr(10))
        bea_test.main(["--model", name, "--raw"])


def check():
    good = {"bea19-dev+essay": 60.5, "conll14+essay": 64.8, "cweb-tune": 60.1, "gmeg-wiki-dev": 64.2, "voice": 3.5, "casual": 3.7}
    assert passes(good)
    for k, v in (("bea19-dev+essay", 60.40), ("conll14+essay", 64.71), ("cweb-tune", 60.07), ("gmeg-wiki-dev", 64.09), ("voice", 3.51), ("casual", 3.73)):
        assert not passes({**good, k: v}), k
    assert pick({"alone": 60.20, "l2c": 62.79, "c1-plus": 63.87}) is None  # each +0.19: none beats its counterpart by 0.20
    assert pick({"alone": 60.30, "l2c": 62.70, "c1-plus": 63.90}) == "c1-plus"  # alone and C1+ qualify; C1+ scores higher
    assert pick({"alone": 60.30, "l2c": 62.70, "c1-plus": 63.80}) == "alone"  # only alone qualifies
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main(test="test" in sys.argv, override="--override" in sys.argv)
