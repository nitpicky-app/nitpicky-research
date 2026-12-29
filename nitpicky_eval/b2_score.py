"""The four small-LLM probes (Qwen3-0.6B / 1.7B x taught by the 12B / by the vote) through the voice filter, judged
by the rule written before any score.

uv run --no-sync python -m nitpicky_eval.b2_score
uv run --no-sync python -m nitpicky_eval.b2_score check
"""
import json
from pathlib import Path

from nitpicky_model.edits import apply_edits, suggestions

from .l5v import bench_inputs, bench_score

OUT = Path("data/job-llm/out-b2")
SIZES = {"0.6B": "Qwen3-0.6B-Base", "1.7B": "Qwen3-1.7B-Base"}
TEACHERS = {"12B": "b2-12b", "vote": "b2-vote"}
SETS = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev", "conll14", "voice", "casual")
MEAN = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev")
GO = {"mean": 53.12, "voice": 2.6, "casual": 3.35}  # G8 alone through the voice filter: 54.12 - 1.0, 1.6% + 1.0, 2.35% + 1.0
EPS = 1e-9


def outputs(size, teacher):
    by = {}
    for r in map(json.loads, open(OUT / f"{SIZES[size]}-{TEACHERS[teacher]}.outputs.jsonl", encoding="utf-8")):
        by.setdefault(r["benchmark"], {})[r["i"]] = r["out"]
    return {b: [d[k] for k in range(len(d))] for b, d in by.items()}


def mean(r):
    return sum(r[b] for b in MEAN) / len(MEAN)


def decide(t):
    """t[size][teacher] = scores -> (teacher, size, go)."""
    better = lambda s: mean(t[s]["12B"]) >= mean(t[s]["vote"]) + 0.3 - EPS and all(
        t[s]["12B"][b] <= t[s]["vote"][b] + 0.3 + EPS for b in ("voice", "casual"))
    teacher = "12B" if all(better(s) for s in SIZES) else "vote"
    size = "1.7B" if mean(t["1.7B"][teacher]) >= mean(t["0.6B"][teacher]) + 1.0 - EPS else "0.6B"
    r = t[size][teacher]
    go = mean(r) >= GO["mean"] - EPS and r["voice"] <= GO["voice"] + EPS and r["casual"] <= GO["casual"] + EPS
    return teacher, size, go


def main():
    t = {}
    for size in SIZES:
        for teacher in TEACHERS:
            outs, r = outputs(size, teacher), {}
            for b in SETS:
                srcs, inputs = bench_inputs(b)
                filtered = [apply_edits(s, suggestions(s, o)) for s, o in zip(inputs, outs[b])]
                r[b] = bench_score(b, srcs, inputs, filtered)
            t.setdefault(size, {})[teacher] = r
            print(f"{size} taught by {teacher:<5}" + "".join(f"  {b} {r[b]:.2f}" for b in SETS) + f"  mean {mean(r):.2f}", flush=True)
    teacher, size, go = decide(t)
    print(f"B2: teacher {teacher}, size {size}; " + ("GO to the full run" if go else "STOP: the taggers stay"))


def check():
    row = lambda m, v=2.0, c=3.0: {"cweb-tune": m, "gmeg-wiki-dev": m, "bea19-dev": m, "voice": v, "casual": c}
    t = {"0.6B": {"12B": row(54.0), "vote": row(53.6)}, "1.7B": {"12B": row(55.0), "vote": row(54.7)}}
    assert decide(t) == ("12B", "1.7B", True)  # 12B +0.4 and +0.3; 1.7B exactly +1.0 over 0.6B counts
    assert decide({**t, "1.7B": {"12B": row(54.9), "vote": row(54.5)}}) == ("12B", "0.6B", True)  # 1.7B only +0.9
    assert decide({**t, "1.7B": {"12B": row(55.0), "vote": row(54.8)}})[0] == "vote"  # 12B only +0.2 at 1.7B
    assert decide({"0.6B": {"12B": row(52.0), "vote": row(51.0)}, "1.7B": {"12B": row(52.5), "vote": row(51.5)}})[2] is False  # under 53.12
    # the 12B scores higher but changes 0.4 points more fiction at 0.6B: the vote teaches
    assert decide({"0.6B": {"12B": row(54.0, v=3.0), "vote": row(53.0, v=2.6)}, "1.7B": {"12B": row(54.5), "vote": row(53.5)}})[0] == "vote"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    import sys
    check() if sys.argv[1:] == ["check"] else main()
