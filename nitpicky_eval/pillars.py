"""Grammarly research's Pillars of GEC (Omelianchuk et al. 2024) outputs, scored with our own scripts, for a like-for-like gap
Their released system outputs (github.com/grammarly/pillars-of-gec, data/system_preds) are
tokenized exactly like our gold files (checked: 4,384/4,384 BEA dev and 1,312/1,312 CoNLL sources identical), so they are scored
as tokens, not re-tokenized. Evaluation only: never trained on (they are outputs on test sets).

BEA dev: ERRANT F0.5 against ABCN.dev.gold.bea19.m2 (our scorer). CoNLL-2014: ERRANT and the official M2 scorer (their paper's).
Ours are scored from our own filtered outputs the same way, detokenized text re-tokenized by spaCy as everywhere else.

uv run --extra models python -m nitpicky_eval.pillars
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from .baselines import BENCHMARKS
from .grammar import annotator, score

ROOT = Path("data/pillars")
SYSTEMS = ["GECToR-2024", "CTC-Copy", "EditScorer", "Chat-LLaMa-2-7B-FT", "Chat-LLaMa-2-13B-FT", "T5-11B", "UL2-20B"]
ENSEMBLES = {"ens_m3": "3-model vote", "ens_m7": "7-model vote", "ens_greco_on_m7": "GRECO on 7"}


def errant_tokens(srcs, hyps, ref):
    """ERRANT F0.5 of tokenized hypotheses (no re-tokenizing)."""
    a = annotator()
    blocks = []
    for s, h in zip(srcs, hyps):
        h = " ".join(h.split())
        if h == s:
            blocks.append(f"S {s}\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0")
            continue
        edits = a.annotate(a.parse(s), a.parse(h))
        blocks.append("\n".join([f"S {s}", *[e.to_m2() for e in edits]] or [f"S {s}"]))
    with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(blocks) + "\n\n")
    out = score(f.name, ref)
    Path(f.name).unlink()
    return out


def official(hyps):
    gold = Path(BENCHMARKS["conll14"])
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8", newline="\n") as f:
        f.write("\n".join(" ".join(h.split()) for h in hyps) + "\n")
    done = subprocess.run([sys.executable, "data/tools/m2scorer-py3/m2scorer.py", f.name, str(gold)], capture_output=True, encoding="utf-8")
    Path(f.name).unlink()
    found = {k.strip(): v for k, v in (line.split(":", 1) for line in done.stdout.strip().splitlines() if ":" in line)}
    return float(found.get("F_0.5", 0))


def main():
    bea_src = (ROOT / "eval/bea-dev.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")
    conll_src = (ROOT / "eval/nucle14-2a.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")
    rows = [(n, f"single/{n}") for n in SYSTEMS] + [(label, f"ensemble/{e}") for e, label in ENSEMBLES.items()]
    print(f"{'system':<24} {'BEA dev':>8} {'CoNLL ERRANT':>13} {'CoNLL M2':>9}")
    for name, stem in rows:
        bea = (ROOT / f"{stem}___bea-dev.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")
        conll = (ROOT / f"{stem}___nucle14_2a.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")
        assert len(bea) == len(bea_src) and len(conll) == len(conll_src), name
        b = errant_tokens(bea_src, bea, BENCHMARKS["bea19-dev"])["f0.5"]
        c = errant_tokens(conll_src, conll, BENCHMARKS["conll14"])["f0.5"]
        print(f"{name:<24} {b:>8.4f} {c:>13.4f} {official(conll):>9.4f}", flush=True)


if __name__ == "__main__":
    main()
