"""CoNLL-2014 test scored with the official M2 scorer, as most published papers report it, next to our ERRANT scores.

The official NUS M2Scorer 3.2 (GPL v2; data/tools/m2scorer-master), converted to Python 3 with lib2to3 plus three text-handling fixes
(data/tools/m2scorer-py3; it reproduces the README's example exactly). Gold: official-2014.combined.m2 (both annotators, no alternatives).
A model's filtered output (runs/<model>.conll14.filtered.txt) is tokenized like the source; an unchanged sentence goes back exactly as
given. Defaults as published: beta 0.5, max unchanged words 2.

uv run --extra models python -m nitpicky_eval.m2_official gector-ft-debertabase-g8-e1 gector-roberta ...
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from .__main__ import read_lines
from .grammar import tokenize

SCORER = Path("data/tools/m2scorer-py3/m2scorer.py")
GOLD = Path("data/conll14/conll14st-test-data/noalt/official-2014.combined.m2")


def score(model):
    sources = [b.split("\n")[0][2:] for b in GOLD.read_text(encoding="utf-8").strip().split("\n\n")]
    raw = read_lines(Path(f"runs/{model}.conll14.filtered.input.txt"))
    outs = read_lines(Path(f"runs/{model}.conll14.filtered.txt"))
    assert len(sources) == len(raw) == len(outs), model
    hyp = [src if " ".join(o.split()) == " ".join(r.split()) else tokenize(o) for src, r, o in zip(sources, raw, outs)]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8", newline="\n") as f:
        f.write("\n".join(hyp) + "\n")
    done = subprocess.run([sys.executable, str(SCORER), f.name, str(GOLD)], capture_output=True, encoding="utf-8")
    Path(f.name).unlink()
    found = dict(line.split(":") for line in done.stdout.strip().splitlines() if ":" in line)
    return {k.strip(): float(v) for k, v in found.items()}


if __name__ == "__main__":
    for model in sys.argv[1:]:
        s = score(model)
        print(f"{model:<40} P {s.get('Precision', 0):.4f}  R {s.get('Recall', 0):.4f}  F0.5 {s.get('F_0.5', 0):.4f}", flush=True)
