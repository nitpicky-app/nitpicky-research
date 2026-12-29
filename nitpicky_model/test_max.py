"""uv run --no-sync python -m nitpicky_model.test_max  (the pipeline's combining steps reproduce what was scored)"""
import json
from pathlib import Path

from nitpicky_eval import g15b
from nitpicky_eval.__main__ import read_lines
from nitpicky_eval.vote_plus import TYPES
from nitpicky_model.edits import apply_edits, suggestions, without_hyphen_joins

from .max import combine, voice

B = "bea19-dev"


def saved(model):
    return [r["out"] for r in sorted(map(json.loads, open(f"runs/{model}.{B}.progress.jsonl", encoding="utf-8")), key=lambda r: r["i"])]


def main():
    inputs = read_lines(Path(f"runs/llm-probe-gemma4-12b.{B}.input.txt"))[:300]
    llm, g22, t5 = (saved(m)[:300] for m in ("llm-probe-gemma4-12b", "gector-ft-debertalarge-g22-e1", "gec-t5-large-clang8"))
    # What L2c's scoring produced: the vote file, then the 12B's lone edits of TYPES on the benchmark's tokens.
    from nitpicky_eval.baselines import BENCHMARKS
    from nitpicky_eval.grammar import read_m2
    srcs = read_m2(BENCHMARKS[B])[0][:300]
    scored = g15b.with_types(srcs, inputs, read_lines(Path(f"runs/l2-3of3-n2.{B}.txt"))[:300], llm, TYPES)
    ours = [combine(t, a, b, c) for t, a, b, c in zip(inputs, llm, g22, t5)]
    same = sum(" ".join(x.split()) == " ".join(y.split()) for x, y in zip(ours, scored))
    assert same >= 294, f"{same}/300 the same as the scored L2c outputs"  # spaCy's tokens instead of the benchmark's can type an edit differently
    assert all(voice(t, a) == without_hyphen_joins(t, apply_edits(t, suggestions(t, a))) for t, a in zip(inputs, llm))
    assert combine("She go home.", "She goes home.", "She goes home.", "She go home.") == "She goes home."  # two of three agree
    assert combine("She go home.", "She go home.", "She goes home.", "She go home.") == "She go home."  # only one
    print(f"ALL CHECKS PASSED ({same}/300 the same as scored)")


if __name__ == "__main__":
    main()
