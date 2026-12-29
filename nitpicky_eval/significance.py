"""Is one model really ahead of another? A paired bootstrap over sentences, using ERRANT's own span scoring.

uv run python -m nitpicky_eval.significance --ref data/.../gold.m2 --a runs/a.m2 --b runs/b.m2
Without --ref, it compares the share of sentences each model changed, for the style test.
"""
import argparse
import sys
from collections import Counter

import numpy as np
from errant.commands import compare_m2 as errant

from .grammar import read_m2


def counts(hyp, ref):
    """[tp, fp, fn] for each sentence, as `compare_m2 -cs` counts them."""
    argv, sys.argv = sys.argv, ["compare_m2", "-hyp", hyp, "-ref", ref, "-cs"]
    options = errant.parse_args()
    sys.argv = argv
    hyps = open(hyp, encoding="utf-8").read().strip().split("\n\n")
    refs = open(ref, encoding="utf-8").read().strip().split("\n\n")
    assert len(hyps) == len(refs), (hyp, ref)
    best, rows = Counter({"tp": 0, "fp": 0, "fn": 0}), []
    for number, (h, r) in enumerate(zip(hyps, refs)):
        found, _ = errant.evaluate_edits(errant.process_edits(errant.simplify_edits(h), options),
                                         errant.process_edits(errant.simplify_edits(r), options),
                                         best, number, h[2:].split("\nA")[0], options)
        best += Counter(found)
        rows.append([found["tp"], found["fp"], found["fn"]])
    return np.array(rows)


def f05(totals):
    """F0.5 from tp, fp and fn in the last axis."""
    tp, fp, fn = np.moveaxis(totals, -1, 0)
    return np.divide(1.25 * tp, 1.25 * tp + 0.25 * fn + fp, out=np.zeros(tp.shape), where=tp + fp + fn > 0)


def compare(a, b, rounds=10000, seed=13):
    """F0.5 of a, of b, and their difference with a 95% interval, resampling the same sentences for both."""
    picks = np.random.default_rng(seed).integers(len(a), size=(rounds, len(a)))
    gaps = f05(a[picks].sum(axis=1)) - f05(b[picks].sum(axis=1))
    low, high = np.percentile(gaps, [2.5, 97.5])
    return float(f05(a.sum(axis=0))), float(f05(b.sum(axis=0))), float(low), float(high)


def changed(hyp):
    """For each sentence, whether a model's M2 file has an edit in it."""
    blocks = open(hyp, encoding="utf-8").read().strip().split("\n\n")
    return np.array([any("|||noop|||" not in line for line in block.split("\n")[1:]) for block in blocks])


def compare_shares(a, b, rounds=10000, seed=13):
    """Share of sentences changed by a, by b, and their difference with a 95% interval."""
    assert len(a) == len(b)
    picks = np.random.default_rng(seed).integers(len(a), size=(rounds, len(a)))
    low, high = np.percentile(a[picks].mean(axis=1) - b[picks].mean(axis=1), [2.5, 97.5])
    return float(a.mean()), float(b.mean()), float(low), float(high)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--correct-in", help="a gold M2 file: compare the share changed among only the sentences it says are correct")
    args = ap.parse_args()
    if args.ref:
        fa, fb, low, high = compare(counts(args.a, args.ref), counts(args.b, args.ref))
    else:
        keep = np.array(read_m2(args.correct_in)[1]) if args.correct_in else slice(None)
        fa, fb, low, high = compare_shares(changed(args.a)[keep], changed(args.b)[keep])
    print(f"A {fa:.4f}  B {fb:.4f}  A-B {fa - fb:+.4f}  95% interval [{low:+.4f}, {high:+.4f}]")


if __name__ == "__main__":
    main()
