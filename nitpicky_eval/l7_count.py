"""100 misses and 100 false alarms of the 12B on BEA dev, of the kinds context could settle (verb tense, pronouns,
determiners), each with the sentence before and after, for a reader to judge. BEA dev's M2 keeps essay order.

uv run --no-sync python -m nitpicky_eval.l7_count          -> runs/l7-count.txt
uv run --no-sync python -m nitpicky_eval.l7_count others   -> runs/l7-count-others.txt (every other kind, a fresh sample)
uv run --no-sync python -m nitpicky_eval.l7_count correct  -> runs/l7-count-correct.txt (the 12B's correct edits, every kind: the downside)
"""
import random
import sys
from pathlib import Path

from .baselines import BENCHMARKS
from .g15b import m2_edits
from .l5v import PROBE, bench_inputs, saved
from .sweep import m2_block

KINDS = (":VERB:TENSE", ":PRON", ":DET")
B = "bea19-dev"


def mark(src, a, b, corr):
    t = src.split()
    return " ".join(t[:a] + [f"[{' '.join(t[a:b]) or '+'} -> {corr or '-'}]"] + t[b:])


def sampled(others=False, correct=False):
    """{kind: the 100 sampled (sentence index, (start, end, correction), ERRANT type), in the order numbered in the files}."""
    srcs, inputs = bench_inputs(B)
    outs = saved(PROBE, B)
    golds = [m2_edits(b) for b in Path(BENCHMARKS[B]).read_text(encoding="utf-8").strip().split(chr(10) * 2)]
    assert len(srcs) == len(inputs) == len(outs) == len(golds)
    memo, found = {}, {"CORRECT": []} if correct else {"MISS": [], "FALSE ALARM": []}
    for k, (src, raw, out, gold) in enumerate(zip(srcs, inputs, outs, golds)):
        hyp = m2_edits(m2_block(src, raw, out, memo))
        if correct:
            found["CORRECT"] += [(k, e, t) for e, t in hyp.items() if e in gold]
            continue
        for kind, edits, other in (("MISS", gold, hyp), ("FALSE ALARM", hyp, gold)):
            found[kind] += [(k, e, t) for e, t in edits.items() if t.endswith(KINDS) != others and e not in other]
    seed = 9 if correct else 8 if others else 7  # a fresh generator per kind, as the first files were drawn
    return {kind: (len(items), sorted(random.Random(seed).sample(items, 100))) for kind, items in found.items()}, srcs, inputs, outs


def main(others=False, correct=False):
    found, srcs, inputs, outs = sampled(others, correct)
    lines = []
    for kind, (total, items) in found.items():
        lines.append(f"##### {kind}: {total} on BEA dev, 100 sampled")
        for n, (k, (a, b, corr), t) in enumerate(items, 1):
            lines += [f"{kind[0]}{n} {t}", f"  before: {inputs[k - 1] if k else '-'}", f"  this:   {mark(srcs[k], a, b, corr)}",
                      f"  12B:    {' '.join(outs[k].split())}", f"  after:  {inputs[k + 1] if k + 1 < len(inputs) else '-'}"]
    out = Path(f"runs/l7-count{'-correct' if correct else '-others' if others else ''}.txt")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print({kind: v[0] for kind, v in found.items()}, "->", out)


if __name__ == "__main__":
    main(others=sys.argv[1:] == ["others"], correct=sys.argv[1:] == ["correct"])
