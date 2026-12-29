"""The 1.7B on the full 100k recipe as an opt-in browser option ('More corrections'), by a rule fixed before scoring
(a second attempt after B2). Voice filter as the browser scores; both filters recorded.

uv run --no-sync python -m nitpicky_eval.b2b_score
uv run --no-sync python -m nitpicky_eval.b2b_score check
"""
import json
from pathlib import Path

from nitpicky_model.edits import apply_edits, suggestions, without_hyphen_joins

from .l5v import bench_inputs, bench_score

OUT = Path("data/job-llm/out-b2b/Qwen3-1.7B-Base.outputs.jsonl")
SETS = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev", "conll14", "voice", "casual")
MEAN = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev")
THOROUGH = 59.29  # Thorough's tier on the same sets (nitpicky_eval/b1.py): fiction 2.8%, casual 2.35%
STYLE_MAX = 4.0
EPS = 1e-9


def mean(r):
    return sum(r[b] for b in MEAN) / len(MEAN)


def passes(r):
    return mean(r) >= THOROUGH - EPS and r["voice"] <= STYLE_MAX + EPS and r["casual"] <= STYLE_MAX + EPS


def main():
    by = {}
    for row in map(json.loads, open(OUT, encoding="utf-8")):
        by.setdefault(row["benchmark"], {})[row["i"]] = row["out"]
    voice, both = {}, {}
    for b in SETS:
        srcs, inputs = bench_inputs(b)
        outs = [by[b][k] for k in range(len(inputs))]
        kept = [apply_edits(s, suggestions(s, o)) for s, o in zip(inputs, outs)]
        voice[b] = bench_score(b, srcs, inputs, kept)
        both[b] = bench_score(b, srcs, inputs, [without_hyphen_joins(s, k) for s, k in zip(inputs, kept)])
    for name, r in (("voice filter", voice), ("both filters (recorded)", both)):
        print(f"{name:<24}" + "".join(f"  {b} {r[b]:.2f}" for b in SETS) + f"  mean {mean(r):.2f}")
    print("B2b:", "PASSES: offered as the opt-in 'More corrections' option" if passes(voice) else "fails: stays a recorded candidate")


def check():
    row = lambda m, v=3.0, c=3.0: {"cweb-tune": m, "gmeg-wiki-dev": m, "bea19-dev": m, "voice": v, "casual": c}
    assert passes(row(59.29)) and not passes(row(59.28))
    assert passes(row(60.0, 4.0, 4.0)) and not passes(row(60.0, 4.01)) and not passes(row(60.0, 3.0, 4.01))
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    import sys
    check() if sys.argv[1:] == ["check"] else main()
