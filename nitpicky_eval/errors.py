"""What a model misses and gets wrong, by ERRANT error type, with examples to read. For deciding what training data to add.

Reads a scored run (runs/<model>.<benchmark>.filtered.m2, from nitpicky_eval.baselines --filter). Counts come from ERRANT's own
per-type scoring; examples match each hypothesis edit against the annotator whose edits overlap it most, so they're for reading.
Writes runs/errors.<model>.<benchmark>.md.

uv run --extra models python -m nitpicky_eval.errors --model gector-ft-deberta-restraint-e2
"""
import argparse
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from .baselines import BENCHMARKS


def blocks(path):
    out = []
    for block in Path(path).read_text(encoding="utf-8").strip().split("\n\n"):
        s, *edits = block.split("\n")
        found = defaultdict(set)
        for e in edits:
            span, kind, cor, *_, who = e[2:].split("|||")
            found[int(who)]  # an annotator who left the sentence alone is a valid answer too
            if kind != "noop":
                start, end = map(int, span.split())
                found[int(who)].add((start, end, cor, kind))
        out.append((s[2:].split(), found))
    return out


def by_type(hyp, ref):
    cmd = [sys.executable, "-X", "utf8", "-m", "errant.commands.compare_m2", "-hyp", hyp, "-ref", ref, "-cs", "-cat", "3"]
    rows = {}
    for line in subprocess.run(cmd, capture_output=True, encoding="utf-8", check=True).stdout.splitlines():
        parts = line.split()
        if len(parts) == 7 and parts[0] != "Category":
            rows[parts[0]] = tuple(map(int, parts[1:4]))
    return rows


def show(tokens, edits):
    return " | ".join(f"{' '.join(tokens[s:e]) or '∅'} → {c or '∅'} ({k})" for s, e, c, k in sorted(edits))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--benchmark", default="cweb-tune")
    ap.add_argument("--examples", type=int, default=50)
    args = ap.parse_args()
    ref_path = BENCHMARKS[args.benchmark]
    hyp_path = f"runs/{args.model}.{args.benchmark}.filtered.m2"
    table = by_type(hyp_path, ref_path)
    # Types merge across operations (M:DET, R:DET, U:DET -> DET) for a shorter view.
    merged = defaultdict(lambda: [0, 0, 0])
    for kind, (tp, fp, fn) in table.items():
        for k, v in enumerate((tp, fp, fn)):
            merged[kind.split(":", 1)[1] if ":" in kind else kind][k] += v

    wrong, missed = [], []
    for (tokens, hyp), (_, ref) in zip(blocks(hyp_path), blocks(ref_path)):
        h = {x[:3] for x in hyp[0]}
        # ERRANT keeps the annotator that suits the hypothesis best; on a tie, the one with fewer edits to miss.
        best = max(ref.values(), key=lambda r: (len(h & {x[:3] for x in r}), -len(r)), default=set())
        gold = {x[:3] for x in best}
        if extra := [x for x in hyp[0] if x[:3] not in gold]:
            wrong.append(f"- {' '.join(tokens)}\n  - model: {show(tokens, extra)}\n  - annotator: {show(tokens, best) or 'no change'}")
        if lost := [x for x in best if x[:3] not in h]:
            missed.append(f"- {' '.join(tokens)}\n  - missed: {show(tokens, lost)}")

    total = [sum(v[k] for v in merged.values()) for k in range(3)]
    lines = [f"# Errors: {args.model} on {args.benchmark}", "",
             f"Totals: {total[0]} right, {total[1]} wrong, {total[2]} missed. Sentences with a wrong edit: {len(wrong)}; with a missed edit: {len(missed)}.", "",
             "| Type | Right | Wrong (added) | Missed | Precision | Recall | Share of all misses |", "|---|---:|---:|---:|---:|---:|---:|"]
    for kind, (tp, fp, fn) in sorted(merged.items(), key=lambda kv: -kv[1][2]):
        lines.append(f"| {kind} | {tp} | {fp} | {fn} | {tp / max(tp + fp, 1):.2f} | {tp / max(tp + fn, 1):.2f} | {fn / max(total[2], 1):.1%} |")
    rng = random.Random(13)
    for title, items in (("Wrong edits", wrong), ("Missed edits", missed)):
        lines += ["", f"## {title} ({args.examples} of {len(items)}, random)", ""] + rng.sample(items, min(args.examples, len(items)))
    out = Path("runs") / f"errors.{args.model}.{args.benchmark}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4 + 2 + 16]))
    print(f"... written to {out}")


if __name__ == "__main__":
    main()
