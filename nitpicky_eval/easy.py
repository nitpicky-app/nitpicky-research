"""Easy mistakes (eval_sets/easy_mistakes.jsonl): does a tagger catch the obvious slips, and does it leave the correct twin alone?

82 pairs written by hand, independently of any training data: long and short run-ons, sound-alikes (its/it's,
your/you're, their/there/they're, then/than, would of...), capitals, apostrophes, agreement, verb forms, repeats, commas, articles,
spelling. Each mistake has a correct twin. Run as the product runs it, voice filter on.
  fixed:   the output is exactly the right sentence (spacing aside)
  partly:  changed, closer to the right sentence than before, but not all of it
  missed:  unchanged, or changed but no closer
  false alarm: the correct twin was changed

uv run --extra models python -m nitpicky_eval.easy --model gector-ft-debertabase-g8-e1 [--max-length 128] [--keep 0 --min 0.6]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from nitpicky_model.tagger import Tagger

from .baselines import MODELS
from .switch import outputs

SET = Path("eval_sets/easy_mistakes.jsonl")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--max-length", type=int, default=80)
    ap.add_argument("--keep", type=float)
    ap.add_argument("--min", type=float)
    ap.add_argument("--show", action="store_true", help="print every output")
    args = ap.parse_args(argv)
    cfg = MODELS[args.model]
    settings = {"keep_confidence": cfg.get("keep_confidence", 0.0) if args.keep is None else args.keep,
                "min_error_prob": cfg.get("min_error_prob", 0.6) if args.min is None else args.min}
    rows = [json.loads(line) for line in SET.read_text(encoding="utf-8").splitlines()]
    if cfg["kind"] == "tagger":
        tagger = Tagger(cfg["path"], cfg["verbs"], max_length=args.max_length)
        wrong = outputs(tagger, [r["wrong"] for r in rows], settings)
        right = outputs(tagger, [r["right"] for r in rows], settings)
    else:  # another system (lfm25-spellchecker): its own output, through the same voice filter
        from nitpicky_model.edits import apply_edits, suggestions

        from .baselines import lfm_outputs
        texts = [r["wrong"] for r in rows] + [r["right"] for r in rows]
        raw = dict((i, out) for i, out, _ in lfm_outputs(cfg, list(enumerate(texts))))
        filtered = [" ".join(apply_edits(t, suggestions(t, raw[i])).split()) for i, t in enumerate(texts)]
        wrong, right = filtered[:len(rows)], filtered[len(rows):]
    norm = lambda s: " ".join(s.split())
    by_kind, result = defaultdict(lambda: defaultdict(int)), defaultdict(int)
    for r, w, c in zip(rows, wrong, right):
        target, before = norm(r["right"]), norm(r["wrong"])
        verdict = ("fixed" if norm(w) == target else
                   "partly" if Levenshtein.distance(norm(w), target) < Levenshtein.distance(before, target) else "missed")
        alarm = norm(c) != target
        for bucket in (by_kind[r["kind"].split("_")[0]], result):
            bucket[verdict] += 1
            bucket["false alarm"] += alarm
            bucket["n"] += 1
        if args.show:
            print(f"[{verdict}{', FALSE ALARM' if alarm else ''}] {r['wrong']}\n    -> {w}" + (f"\n    twin -> {c}" if alarm else ""))
    print(f"{args.model} (max length {args.max_length}, keep {settings['keep_confidence']}, min {settings['min_error_prob']}):")
    for kind, b in sorted(by_kind.items()) + [("ALL", result)]:
        print(f"  {kind:<11} {b['n']:>3}: fixed {b['fixed']:>2}, partly {b['partly']:>2}, missed {b['missed']:>2}, false alarms {b['false alarm']}")


if __name__ == "__main__":
    main()
