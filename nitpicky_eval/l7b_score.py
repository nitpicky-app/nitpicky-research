"""The context-done-right 12B by a rule fixed before scoring (bars from L10), plus the kinds context should move
(VERB:TENSE, PRON, DET on BEA dev, with and without context). On a pass, L7's follow-up step, and a BEA-2019 test zip only if the best
follow-up beats both its probe-based counterpart and L7's own by 0.30.

uv run --no-sync python -m nitpicky_eval.l7b_score [test]       (test: also write the zip, if one is earned)
uv run --no-sync python -m nitpicky_eval.l7b_score kinds l7     (only the per-kind table, for L7's outputs: the baseline)
uv run --no-sync python -m nitpicky_eval.l7b_score check
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from . import bea_test, g15b, l6, l7_score
from .baselines import BENCHMARKS
from .l5v import PROBE, bench_inputs, bench_score, saved
from .sweep import m2_block

OUTS = {"l7": Path("data/job-llm/out-l7/gemma-4-12B.outputs.jsonl"), "l7b": Path("data/job-llm/out-l7b/gemma-4-12B.outputs.jsonl")}
BARS = {"bea19-dev+essay": (">=", 60.31), "conll14+essay": (">=", 63.72), "gmeg-wiki-dev": (">=", 64.04), "cweb-tune": (">=", 60.28),
        "voice": ("<=", 3.60), "casual": ("<=", 5.13)}
L7_FOLLOW = {"alone": 60.68, "l2c": 63.46, "c1-plus": 63.96}  # L7's own follow-ups on BEA dev +window
KINDS = ("VERB:TENSE", "PRON", "DET")
EPS = 1e-9


def passes(t):
    return all(t[k] >= v - EPS if op == ">=" else t[k] <= v + EPS for k, (op, v) in BARS.items())


def pick(scores):
    """The best follow-up that beats both its probe-based counterpart and L7's own by 0.30, else None."""
    ok = [c for c, s in scores.items() if s - l7_score.COUNTERPART[c] >= 0.30 - EPS and s - L7_FOLLOW[c] >= 0.30 - EPS]
    return max(ok, key=lambda c: scores[c], default=None)


def kinds(outs):
    """{kind: F0.5 x100} on BEA dev for one set of outputs."""
    srcs, inputs = bench_inputs("bea19-dev")
    with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as fh:
        fh.write("\n\n".join(m2_block(s, r, h, g15b.MEMO) for s, r, h in zip(srcs, inputs, outs)) + "\n\n")
    text = subprocess.run([sys.executable, "-X", "utf8", "-m", "errant.commands.compare_m2", "-hyp", fh.name, "-ref",
                           BENCHMARKS["bea19-dev"], "-cs", "-cat", "2"], capture_output=True, encoding="utf-8", check=True).stdout
    Path(fh.name).unlink()
    rows = {p[0]: float(p[6]) * 100 for p in (line.split() for line in text.splitlines()) if len(p) == 7 and p[0] in KINDS}
    return rows


def kinds_table(name):
    ans = l7_score.answers(OUTS[name])
    for label, outs in (("probe", saved(PROBE, "bea19-dev")), (f"{name} plain", ans["bea19-dev"]), (f"{name} +essay", ans["bea19-dev+essay"])):
        print(f"  {label:<14}" + "".join(f"  {k} {v:.2f}" for k, v in kinds(outs).items()), flush=True)


def main(test=False):
    ans = l7_score.answers(OUTS["l7b"])
    t = l7_score.table(ans)
    for name, v in t.items():
        bar = BARS.get(name)
        print(f"{name:<18} {v:6.2f}" + (f"   bar {bar[0]} {bar[1]}" if bar else "   (recorded)"))
    print("BEA dev F0.5 by kind (context should move these):")
    kinds_table("l7b")
    if not passes(t):
        print("L7b: FAILS its rule; the probe stays, L7's 80.43 stays our best")
        return
    print("L7b: PASSES its rule")
    srcs, inputs = bench_inputs("bea19-dev")
    scores = {c: bench_score("bea19-dev", srcs, inputs, o) for c, o in l7_score.follow_ups("bea19-dev", srcs, inputs, ans["bea19-dev+window"]).items()}
    print("follow-ups with L7b +window:", {c: round(s, 2) for c, s in scores.items()}, " L7's:", L7_FOLLOW)
    best = pick(scores)
    print(f"test candidate: {best or 'none (no follow-up beats both the probe-based one and L7s own by 0.30): 80.43 stays'}")
    if test and best:
        lines, test_in = l6.test_inputs()
        outs = l7_score.follow_ups("bea19-test", lines, test_in, ans["bea19-test+window"])[best]
        name = f"l7b-{best}"
        Path(f"runs/{name}.bea19-test.progress.jsonl").write_text(
            "".join(json.dumps({"i": i, "out": o, "s": 0.0}, ensure_ascii=False) + chr(10) for i, o in enumerate(outs)), encoding="utf-8", newline=chr(10))
        bea_test.main(["--model", name, "--raw"])


def check():
    good = {"bea19-dev+essay": 60.31, "conll14+essay": 63.72, "gmeg-wiki-dev": 64.04, "cweb-tune": 60.28, "voice": 3.6, "casual": 5.13}
    assert passes(good)
    for k, v in (("bea19-dev+essay", 60.30), ("conll14+essay", 63.71), ("gmeg-wiki-dev", 64.03), ("cweb-tune", 60.27), ("voice", 3.61), ("casual", 5.14)):
        assert not passes({**good, k: v}), k
    assert pick({"alone": 61.0, "l2c": 63.70, "c1-plus": 64.26}) == "c1-plus"  # C1+ +0.30 over L7's 63.96; l2c only +0.24
    assert pick({"alone": 60.90, "l2c": 63.70, "c1-plus": 64.20}) is None
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    if sys.argv[1:2] == ["kinds"]:
        kinds_table(sys.argv[2])
    elif sys.argv[1:] == ["check"]:
        check()
    else:
        main(test="test" in sys.argv)
