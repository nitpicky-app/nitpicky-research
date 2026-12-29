"""A new Standard main model (DeBERTa-base taught by the 12B) scored inside the shipped tier, against the shipped tier.

The tier as benchmarks score it (g15b.tier): main model + G25 easy model (weak kinds on), heads, spelling, run-ons; only the main
model's outputs change. Rule (written before any score): mean of cweb-tune, GMEG-wiki dev and BEA dev +0.5 or more, cweb-tune
-0.5 or less, fiction and casual style changes each +0.3 points or less.

uv run --no-sync python -m nitpicky_eval.b1 gector-ft-debertabase-b1-e1
"""
import sys
import tempfile
from pathlib import Path

from . import easy_merge as em
from . import g15b
from .__main__ import read_lines
from .baselines import BENCHMARKS
from .grammar import read_m2, score
from .sweep import m2_block
from .voice import only_added_commas

RULE = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev")


def tier_with(main, bench, inputs):
    old = em.BASE
    em.BASE = g15b.BASE = main
    try:
        return g15b.tier(bench, inputs)
    finally:
        em.BASE = g15b.BASE = old


def scores(main, benches=(*RULE, "conll14", "voice", "casual")):
    out, memo = {}, {}
    norm = lambda s: " ".join(s.split())
    for bench in benches:
        inputs = read_lines(Path(f"runs/{em.BASE}.{bench}.filtered.input.txt"))
        tiered = tier_with(main, bench, inputs)
        if bench in ("voice", "casual"):
            out[bench] = sum(norm(o) != norm(s) and not only_added_commas(s.split(), o.split()) for s, o in zip(inputs, tiered)) / len(inputs) * 100
            continue
        srcs, _ = read_m2(BENCHMARKS[bench])
        with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as fh:
            fh.write("\n\n".join(m2_block(s, r, h, memo) for s, r, h in zip(srcs, inputs, tiered)) + "\n\n")
        out[bench] = score(fh.name, BENCHMARKS[bench])["f0.5"] * 100
    if all(b in out for b in RULE):
        out["mean"] = sum(out[b] for b in RULE) / len(RULE)
    return out


def main(candidate):
    a, b = scores(em.BASE), scores(candidate)
    for name, s in (("shipped tier", a), (f"tier with {candidate}", b)):
        print(f"{name:<52} " + "  ".join(f"{k} {v:.2f}" for k, v in s.items()))
    ok = b["mean"] - a["mean"] >= 0.5 and b["cweb-tune"] - a["cweb-tune"] >= -0.5 and \
        b["voice"] - a["voice"] <= 0.3 and b["casual"] - a["casual"] <= 0.3
    print("B1 rule:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1])
