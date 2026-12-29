"""The vote (12B + G22 + T5-large, 2 of 3) plus the 12B's lone edits of the ERRANT types whose dropped edits were right at
least half the time on BEA dev. Writes the BEA-2019 test submission from saved outputs (no model run).

uv run --no-sync python -m nitpicky_eval.vote_plus
"""
import json
from pathlib import Path

from . import bea_test, g15b
from .baselines import detok

TYPES = {"M:PUNCT", "R:ADJ", "R:DET", "R:MORPH", "R:PREP", "R:SPELL", "R:VERB", "U:DET"}  # fixed before the test score
VOTE, LLM, NAME = "l2-3of3-n2", "llm-probe-gemma4-12b", "l2-3of3-n2-plus"


def main():
    lines = Path(bea_test.TEST).read_text(encoding="utf-8").split("\n")
    lines = lines[:-1] if lines and not lines[-1] else lines
    inputs = [detok(s) for s in lines]
    out = lambda m: [r["out"] for r in sorted(map(json.loads, open(f"runs/{m}.bea19-test.progress.jsonl", encoding="utf-8")), key=lambda r: r["i"])]
    vote, llm = out(VOTE), out(LLM)
    assert len(vote) == len(llm) == len(lines) == 4477
    plus = g15b.with_types(lines, inputs, [" ".join(v.split()) for v in vote], llm, TYPES)
    Path(f"runs/{NAME}.bea19-test.progress.jsonl").write_text(
        "".join(json.dumps({"i": i, "out": o, "s": 0.0}, ensure_ascii=False) + chr(10) for i, o in enumerate(plus)), encoding="utf-8", newline=chr(10))
    bea_test.main(["--model", NAME, "--raw"])


if __name__ == "__main__":
    main()
