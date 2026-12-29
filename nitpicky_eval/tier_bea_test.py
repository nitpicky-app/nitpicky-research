"""A BEA-2019 test submission for a browser tier: the tier's merge (easy_merge.merge, as scored on BEA dev) of each
model's filtered outputs, plus the sound-alike and possessive heads, spelling, contractions and run-on marks; tokenized like the
input, an unchanged sentence returned exactly as given. Run each model first with nitpicky_eval.bea_test (it saves their test
outputs). Milestone checks only, never tuning; the zip is uploaded by hand to Codabench, once per tier.

--dev: the same conversion on BEA dev, scored both ways: our internal ERRANT pipeline on the raw
output, and the official path (the tokenized lines through ERRANT's parallel_to_m2 and compare_m2, as Codabench scores). If the
official score is lower, the conversion costs points: fix that before uploading.

uv run --extra models python -m nitpicky_eval.tier_bea_test --base gector-ft-debertabase-g8-e1 --easy gector-easybig --name browser-tier
uv run --extra models python -m nitpicky_eval.tier_bea_test --base gector-ft-debertabase-g8-e1 --easy gector-easybig --name browser-tier --dev
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from nitpicky_model.edits import apply_edits, decode, suggestions

from . import easy_merge as em
from .baselines import BENCHMARKS, MODELS, detok
from .bea_test import TEST
from .grammar import read_m2, score, tokenize
from .sweep import m2_block

DEV_M2 = BENCHMARKS["bea19-dev"]


def filtered(model, inputs, bench):
    path = Path(f"runs/{model}.{bench}.progress.jsonl")
    rows = {r["i"]: r["out"] for r in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}
    if len(rows) < len(inputs):
        raise SystemExit(f"Run {model} on {bench} first ({len(rows)}/{len(inputs)} sentences saved).")
    fmt = MODELS[model].get("format", "rewrite")
    return [" ".join(apply_edits(s, suggestions(s, decode(s, rows[i], fmt))).split()) for i, s in enumerate(inputs)]


def transplant(line, output):
    """The output's edits put back into the original tokenized line: diff the round-tripped source (detok, then our tokenizer) against
    the tokenized output, and map each edit onto the original's own tokens. Words our tokenizer splits differently ("hasn't",
    "planes.some") then stay as given unless an edit touches them; retokenizing them cost 0.2 F0.5 on BEA dev."""
    from difflib import SequenceMatcher
    orig, src, out = line.split(), tokenize(detok(line)).split(), tokenize(output).split()
    block = {}  # src index -> the orig span it came from
    for op, i1, i2, j1, j2 in SequenceMatcher(None, orig, src, autojunk=False).get_opcodes():
        for j in range(j1, j2):
            block[j] = (i1 + (j - j1), i1 + (j - j1) + 1) if op == "equal" else (i1, i2)
    at = lambda j: block[j][0] if j in block else len(orig)
    edits = []
    for op, s1, s2, t1, t2 in SequenceMatcher(None, src, out, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        start = min([block[j][0] for j in range(s1, s2)] or [at(s1)])
        end = max([block[j][1] for j in range(s1, s2)] or [start])
        if edits and start < edits[-1][1]:  # two edits on one differently-split word: one edit over it
            start, prev = edits[-1][0], edits.pop()
            new = prev[2] + out[t1:t2]
            end = max(end, prev[1])
        else:
            new = out[t1:t2]
        edits.append((start, end, new))
    result, cursor = [], 0
    for start, end, new in edits:
        result += orig[cursor:start] + new
        cursor = end
    return " ".join(result + orig[cursor:])


def transplant_demo():
    line = "I have n't seen planes.some days ."
    assert transplant(line, "I haven't saw planes.some days.") == "I have n't saw planes.some days ."
    assert transplant("He hasn't went .", "He hasn't gone.") == "He hasn't gone ."
    assert transplant("we go home", "We go home.") == "We go home ."


def official(lines, final):
    """F0.5 as Codabench computes it: ERRANT on the tokenized source and output lines against the gold dev M2."""
    with tempfile.TemporaryDirectory() as d:
        src, hyp, m2 = Path(d) / "src.txt", Path(d) / "hyp.txt", Path(d) / "hyp.m2"
        src.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        hyp.write_text("\n".join(final) + "\n", encoding="utf-8", newline="\n")
        # parallel_to_m2 has no __main__ block (errant_parallel is its console script), so its main() is called directly.
        utf8 = {**os.environ, "PYTHONUTF8": "1"}  # ERRANT opens its files with the system code page (cp1252 here) otherwise
        subprocess.run([sys.executable, "-c", "import sys; from errant.commands.parallel_to_m2 import main; sys.argv[0] = 'errant_parallel'; main()",
                        "-orig", str(src), "-cor", str(hyp), "-out", str(m2)], check=True, capture_output=True, env=utf8)
        run = subprocess.run([sys.executable, "-m", "errant.commands.compare_m2", "-hyp", str(m2), "-ref", DEV_M2],
                             capture_output=True, encoding="utf-8", env=utf8)
        if run.returncode:
            raise SystemExit(run.stderr[-1500:])
        out = run.stdout
    return float(out.strip().split("\n")[-2].split("\t")[-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, choices=MODELS)
    ap.add_argument("--easy", choices=MODELS)
    ap.add_argument("--comma", choices=MODELS, help="the comma boost's model, if the tier keeps it")
    ap.add_argument("--voice-guard", action="store_true", help="the thorough tier's voice guard (easy_merge.voice_held)")
    ap.add_argument("--dev", action="store_true", help="BEA dev, scored internally and the official way (no zip)")
    ap.add_argument("--name", required=True)
    args = ap.parse_args(argv)
    bench = "bea19-dev" if args.dev else "bea19-test"
    if args.dev:
        lines = [b.split("\n")[0][2:] for b in Path(DEV_M2).read_text(encoding="utf-8").strip().split("\n\n")]
    else:
        lines = Path(TEST).read_text(encoding="utf-8").split("\n")
        if lines and not lines[-1]:
            lines.pop()
    inputs = [detok(s) for s in lines]
    base = filtered(args.base, inputs, bench)
    easy = filtered(args.easy, inputs, bench) if args.easy else [None] * len(inputs)
    comma = filtered(args.comma, inputs, bench) if args.comma else [None] * len(inputs)
    sound, pos = em.sound_edits(bench, inputs), em.possessive_edits(bench, inputs)
    merged = [em.merge(s, b, e, True, True, c, sound=h, possessive=p, voice_guard=args.voice_guard)
              for s, b, e, c, h, p in zip(inputs, base, easy, comma, sound, pos)]
    final = [line if m == " ".join(s.split()) else transplant(line, m) for line, s, m in zip(lines, inputs, merged)]
    changed = sum(a != b for a, b in zip(final, lines))
    if args.dev:
        srcs, _ = read_m2(DEV_M2)
        with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
            f.write("\n\n".join(m2_block(s, r, h, {}) for s, r, h in zip(srcs, inputs, merged)) + "\n\n")
        print(f"{args.name} on BEA dev: internal {score(f.name, DEV_M2)['f0.5']:.4f}, official path {official(lines, final):.4f} "
              f"({changed} of {len(final)} changed)")
        return
    out = Path("runs") / f"{args.name}.bea19-test.txt"
    out.write_text("\n".join(final) + "\n", encoding="utf-8", newline="\n")
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out, arcname=out.name)
    print(f"Wrote {out} and {out.with_suffix('.zip').name}: {len(final)} sentences, {changed} changed ({changed / len(final):.1%})")


if __name__ == "__main__":
    main()
