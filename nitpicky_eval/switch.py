"""Automatic "catch more": pick the careful or the catch-more setting per document, from how error-dense the model thinks
it is, and score the result on both tuning sets.

A document here is a run of N consecutive sentences of a benchmark (CWEB and GMEG keep their documents' sentence order). Its density
is the mean over its sentences of the tagger's sentence-level error probability on the original text. Above a threshold, the
catch-more setting is used for the whole document. Tuning sets only: cweb-tune (low error density) and gmeg-wiki-dev (high).

uv run --extra models python -m nitpicky_eval.switch
"""
import argparse
import json
import tempfile
from pathlib import Path

from nitpicky_model.edits import apply_edits, decode, suggestions
from nitpicky_model.tagger import Tagger

from .__main__ import read_lines
from .baselines import BENCHMARKS, MODELS
from .grammar import read_m2, score
from .sweep import m2_block

TUNE = ("cweb-tune", "gmeg-wiki-dev")


def outputs(tagger, inputs, cfg):
    edits = tagger.correct(inputs, keep_confidence=cfg["keep_confidence"], min_error_prob=cfg["min_error_prob"])
    outs = [decode(text, apply_edits(text, sorted(e, key=lambda x: x["start"])), "rewrite") for text, e in zip(inputs, edits)]
    return [" ".join(apply_edits(text, suggestions(text, out)).split()) for text, out in zip(inputs, outs)]


def scored(srcs, inputs, clean, outs, memo, ref):
    with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(m2_block(s, r, h, memo) for s, r, h in zip(srcs, inputs, outs)) + "\n\n")
    result = score(f.name, ref)
    Path(f.name).unlink()
    touched = sum(c and o != " ".join(r.split()) for c, o, r in zip(clean, outs, inputs)) / max(sum(clean), 1)
    return result["f0.5"], touched


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--careful", default="gector-ft-debertabase-distill-e2")
    ap.add_argument("--catch", default="gector-student-catchmore")
    ap.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    args = ap.parse_args()
    careful, catch = MODELS[args.careful], MODELS[args.catch]
    assert careful["path"] == catch["path"], "one model, two settings"
    tagger = Tagger(careful["path"], careful["verbs"])
    tagger.cache, memo, data = {}, {}, {}
    for bench in TUNE:
        ref = BENCHMARKS[bench]
        srcs, clean = read_m2(ref)
        inputs = read_lines(Path(ref).with_suffix(".raw.txt"))
        density = [e for e, _ in tagger.scores([["$START"] + [w[0] for w in tagger.words(t)] for t in inputs])]
        data[bench] = (ref, srcs, clean, inputs, density, outputs(tagger, inputs, careful), outputs(tagger, inputs, catch))
        print(f"{bench}: mean sentence error probability {sum(density) / len(density):.3f}", flush=True)

    rows = []
    for name, col in [("careful everywhere", 5), ("catch more everywhere", 6)]:
        rows.append({"rule": name, **{b: scored(data[b][1], data[b][3], data[b][2], data[b][col], memo, data[b][0]) for b in TUNE}})
    for size in args.sizes:
        for t in args.thresholds:
            row = {"rule": f"{size} sentences, switch above {t:.2f}"}
            for bench in TUNE:
                ref, srcs, clean, inputs, density, a, c = data[bench]
                outs, switched = [], 0
                for start in range(0, len(inputs), size):
                    doc = slice(start, start + size)
                    on = sum(density[doc]) / len(density[doc]) > t
                    switched += on
                    outs += c[doc] if on else a[doc]
                row[bench] = (*scored(srcs, inputs, clean, outs, memo, ref), switched / -(-len(inputs) // size))
            rows.append(row)
    for r in rows:
        cells = "  ".join(f"{b} F0.5 {r[b][0]:.4f}, correct changed {r[b][1]:.1%}" + (f", switched {r[b][2]:.0%}" if len(r[b]) > 2 else "")
                          for b in TUNE)
        print(f"{r['rule']:<36} {cells}", flush=True)
    Path("runs/switch.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
