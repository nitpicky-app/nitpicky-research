"""A BEA-2019 test submission file: a model's filtered corrections of the official test sentences, tokenized like the input.

The gold corrections are withheld, so this only writes the file. Submissions now go through Codabench (CodaLab stopped taking
them after 2025). Use it for milestone checks only, never for tuning. Taggers and votes work too; run each vote
member first, since the vote reads their saved test outputs.

uv run --extra models python -m nitpicky_eval.bea_test --model nitpicky-full
"""
import argparse
import json
import zipfile
from pathlib import Path

from nitpicky_model.edits import apply_edits, decode, suggestions

from .baselines import MODELS, detok, ensemble_outputs, gector_outputs, gguf_outputs, t5_outputs, tagger_outputs
from .grammar import tokenize

TEST = "data/wi_locness/wi+locness/test/ABCN.test.bea19.orig"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--raw", action="store_true", help="the model's own corrections, voice filters off, mapped onto BEA's tokens with "
                    "tier_bea_test.transplant (for a plain checkpoint's number)")
    args = ap.parse_args(argv)
    lines = Path(TEST).read_text(encoding="utf-8").split("\n")
    if lines and not lines[-1]:
        lines.pop()
    inputs = [detok(s) for s in lines]
    runs = Path("runs")
    progress = runs / f"{args.model}.bea19-test.progress.jsonl"
    done = {}
    if progress.exists():
        done = {r["i"]: r["out"] for r in map(json.loads, progress.open(encoding="utf-8"))}
    pending = [(i, s) for i, s in enumerate(inputs) if i not in done]
    if pending:
        with progress.open("a", encoding="utf-8", newline="\n") as f:
            cfg = MODELS[args.model]
            stream = {"gguf": lambda: gguf_outputs(cfg, pending), "tagger": lambda: tagger_outputs(cfg, pending), "t5": lambda: t5_outputs(cfg, pending),
                      "ensemble": lambda: ensemble_outputs(cfg, "bea19-test", pending),
                      "gector": lambda: gector_outputs(cfg, None, pending, tokens=[lines[i] for i, _ in pending])}[cfg["kind"]]()
            for i, out, seconds in stream:
                done[i] = out
                f.write(json.dumps({"i": i, "out": out, "s": seconds}, ensure_ascii=False) + "\n")
                f.flush()
    fmt = MODELS[args.model].get("format", "rewrite")
    # An unchanged sentence goes back exactly as given, so tokenizing can't add differences the model didn't make.
    from .tier_bea_test import transplant
    final = []
    for i, (line, src) in enumerate(zip(lines, inputs)):
        corrected = decode(src, done[i], fmt)  # the corrected sentence; suggestions() keeps the edits that pass the voice filters
        hyp = " ".join((corrected if args.raw else apply_edits(src, suggestions(src, corrected))).split())
        if hyp == " ".join(src.split()):
            final.append(line)
        else:
            final.append(transplant(line, hyp) if args.raw else tokenize(hyp))
    out = runs / f"{args.model}{'.raw' if args.raw else ''}.bea19-test.txt"
    out.write_text("\n".join(final) + "\n", encoding="utf-8", newline="\n")
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out, arcname=out.name)
    changed = sum(a != b for a, b in zip(final, lines))
    print(f"Wrote {out} and its zip: {len(final)} sentences, {changed} changed ({changed / len(final):.1%})")


if __name__ == "__main__":
    main()
