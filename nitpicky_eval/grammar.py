"""ERRANT precision, recall and F0.5 of system output against a gold M2 file."""
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import errant

NOOP = "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0"


@lru_cache(maxsize=1)
def annotator():
    return errant.load("en")


def read_m2(path):
    """Return tokenized source sentences and whether each has no gold edits from any annotator."""
    srcs, clean = [], []
    for block in Path(path).read_text(encoding="utf-8").strip().split("\n\n"):
        s_line, *edits = block.split("\n")
        srcs.append(" ".join(s_line[2:].split()))
        clean.append(all(e.split("|||")[1] == "noop" for e in edits))
    return srcs, clean


def tokenize(text):
    """The tokenizer alone, for comparing two raw texts without running the full spaCy pipeline."""
    return " ".join(t.text for t in annotator().nlp.tokenizer(" ".join(text.split())))


def annotate(srcs, hyps, m2_path, tokenized=False, inputs=None):
    """Write hypothesis edits to M2 and return the tokenized hypotheses.

    Follows errant_parallel, except that errant_parallel -tok also re-tokenizes the
    source, which would shift its offsets away from the gold M2. Only the hypothesis
    is tokenized here.

    inputs holds the raw text the model actually received, if it wasn't the gold tokens.
    """
    a = annotator()
    tokens = []
    inputs = inputs or srcs
    with open(m2_path, "w", encoding="utf-8", newline="\n") as out:
        for src, raw, hyp in zip(srcs, inputs, hyps):
            hyp = " ".join(hyp.split())
            # Unchanged output must score as no edit, not as tokenizer differences.
            unchanged = hyp == " ".join(raw.split())
            cor = a.parse(src if unchanged else hyp, not (tokenized or unchanged))
            text = " ".join(t.text for t in cor)
            tokens.append(text)
            edits = [NOOP] if text == src else [e.to_m2() for e in a.annotate(a.parse(src), cor)]
            out.write("\n".join([f"S {src}", *edits]) + "\n\n")
    return tokens


def score(hyp_m2, ref_m2, mode="-cs"):
    """Run ERRANT's own scorer. -cs is span correction, -ds is span detection."""
    # ERRANT opens files with the platform default encoding, which is cp1252 on Windows.
    cmd = [sys.executable, "-X", "utf8", "-m", "errant.commands.compare_m2",
           "-hyp", str(hyp_m2), "-ref", str(ref_m2), mode]
    out = subprocess.run(cmd, capture_output=True, encoding="utf-8", check=True).stdout
    tp, fp, fn, p, r, f = out.strip().split("\n")[-2].split("\t")
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn),
            "precision": float(p), "recall": float(r), "f0.5": float(f)}
