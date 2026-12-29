"""The run-to-run spread of the 12B (seed 1 vs the probe, seed 0), no filters, and the bars it sets for later 12B rules:
max(0.3, 2 x spread) on each set, as fixed before the run.

uv run --no-sync python -m nitpicky_eval.l10_score
"""
import json
from pathlib import Path

from .l5v import PROBE, bench_inputs, bench_score, saved

OUT = Path("data/job-llm/out-l10/gemma-4-12B.outputs.jsonl")
SETS = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev", "conll14", "voice", "casual")


def bar(spread):
    return max(0.3, 2 * spread)


def main():
    by = {}
    for r in map(json.loads, open(OUT, encoding="utf-8")):
        by.setdefault(r["benchmark"], {})[r["i"]] = r["out"]
    print(f"{'set':<15}{'seed 0':>8}{'seed 1':>8}{'spread':>8}{'bar':>7}")
    for b in SETS:
        srcs, inputs = bench_inputs(b)
        a = bench_score(b, srcs, inputs, saved(PROBE, b))
        c = bench_score(b, srcs, inputs, [by[b][k] for k in range(len(inputs))])
        print(f"{b:<15}{a:>8.2f}{c:>8.2f}{abs(c - a):>8.2f}{bar(abs(c - a)):>7.2f}")


if __name__ == "__main__":
    assert bar(0.1) == 0.3 and bar(0.4) == 0.8
    main()
