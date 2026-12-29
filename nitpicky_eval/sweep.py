"""Sweep a GECToR tagger's two thresholds and its number of passes on a tuning set, with the voice filter on, as the product runs.

The model runs once per distinct sentence state (Tagger.cache), and each output's ERRANT annotation is cached too, so a grid of
settings costs little more than one run. Results: runs/sweep.<model>.<benchmark>.json, plus a table sorted by F0.5.
Tune on cweb-tune only; check the chosen settings on CoNLL afterwards, and never sweep on a final test set.

uv run --extra models python -m nitpicky_eval.sweep --model gector-ft-deberta-restraint-e2
"""
import argparse
import itertools
import json
import tempfile
import time
from pathlib import Path

from nitpicky_model.edits import apply_edits, decode, suggestions

from .__main__ import read_lines
from .baselines import BENCHMARKS, MODELS
from .grammar import NOOP, annotator, read_m2, score

FINAL_SETS = {"cweb-test", "gmeg-wiki", "conll14", "bea19-dev"}


def m2_block(src, raw, hyp, memo):
    """One sentence's hypothesis M2 block, as nitpicky_eval.grammar.annotate writes it."""
    hyp = " ".join(hyp.split())
    if (src, hyp) not in memo:
        a = annotator()
        unchanged = hyp == " ".join(raw.split())
        cor = a.parse(src if unchanged else hyp, not unchanged)
        text = " ".join(t.text for t in cor)
        edits = [NOOP] if text == src else [e.to_m2() for e in a.annotate(a.parse(src), cor)]
        memo[(src, hyp)] = "\n".join([f"S {src}", *edits])
    return memo[(src, hyp)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="a tagger in nitpicky_eval.baselines MODELS")
    ap.add_argument("--benchmark", default="cweb-tune")
    ap.add_argument("--keep", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.4])
    ap.add_argument("--min", type=float, nargs="+", default=[0.4, 0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--passes", type=int, nargs="+", default=[5])
    args = ap.parse_args()
    if args.benchmark in FINAL_SETS:
        raise SystemExit(f"{args.benchmark} is a final or check set; sweep on cweb-tune.")
    from nitpicky_model.tagger import Tagger

    cfg, ref = MODELS[args.model], BENCHMARKS[args.benchmark]
    assert cfg["kind"] == "tagger", "only taggers have these dials"
    srcs, clean = read_m2(ref)
    inputs = read_lines(Path(ref).with_suffix(".raw.txt"))
    tagger = Tagger(cfg["path"], cfg["verbs"], onnx=cfg.get("onnx"), padding=cfg.get("padding", "longest"))
    tagger.cache, memo, results = {}, {}, []
    for passes, keep, need in itertools.product(args.passes, args.keep, args.min):
        began = time.perf_counter()
        edits = tagger.correct(inputs, keep_confidence=keep, min_error_prob=need, iterations=passes)
        outs = [decode(text, apply_edits(text, sorted(e, key=lambda x: x["start"])), "rewrite") for text, e in zip(inputs, edits)]
        outs = [" ".join(apply_edits(text, suggestions(text, out)).split()) for text, out in zip(inputs, outs)]
        with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
            f.write("\n\n".join(m2_block(s, r, h, memo) for s, r, h in zip(srcs, inputs, outs)) + "\n\n")
        scored = score(f.name, ref)
        Path(f.name).unlink()
        touched = sum(c and o != " ".join(r.split()) for c, o, r in zip(clean, outs, inputs)) / max(sum(clean), 1)
        results.append({"passes": passes, "keep_confidence": keep, "min_error_prob": need, **scored, "correct_changed": touched})
        print(f"passes {passes} keep {keep:.2f} min {need:.2f}: F0.5 {scored['f0.5']:.4f} P {scored['precision']:.3f} R {scored['recall']:.3f} "
              f"correct changed {touched:.1%} ({time.perf_counter() - began:.0f}s, {len(tagger.cache)} states cached)", flush=True)
    out = Path("runs") / f"sweep.{args.model}.{args.benchmark}.json"
    out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    print(f"\nBest by F0.5 ({out}):")
    for r in sorted(results, key=lambda r: -r["f0.5"])[:8]:
        print(f"  passes {r['passes']} keep {r['keep_confidence']:.2f} min {r['min_error_prob']:.2f}: F0.5 {r['f0.5']:.4f} "
              f"P {r['precision']:.3f} R {r['recall']:.3f} correct changed {r['correct_changed']:.1%}")


if __name__ == "__main__":
    main()
