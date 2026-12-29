"""CWEB test scored the published way: CWEB-G and CWEB-S separately, each with both annotators (our way), each annotator
alone, and the mean of the two single-annotator scores (the CWEB paper's way). Re-scores outputs that already exist; nothing is run.

cweb-test.m2 holds CWEB-G's 3,981 sentences, then CWEB-S's 2,864 (nitpicky_eval/cweb.py).

uv run --extra models python -m nitpicky_eval.cweb_halves gector-ft-debertabase-distill-e2 gector-roberta ...
"""
import sys
import tempfile
from pathlib import Path

from .baselines import BENCHMARKS
from .grammar import score

G_SIZE = 3_981


def blocks(path):
    return Path(path).read_text(encoding="utf-8").strip().split("\n\n")


def only(block, who):
    """A reference block with one annotator's edits, renumbered as annotator 0."""
    s, *edits = block.split("\n")
    return "\n".join([s] + [e.rsplit("|||", 1)[0] + "|||0" for e in edits if e.endswith(f"|||{who}")])


def f05(hyp, ref):
    files = []
    for part in (hyp, ref):
        with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
            f.write("\n\n".join(part) + "\n\n")
        files.append(f.name)
    result = score(*files)
    for name in files:
        Path(name).unlink()
    return result


def main(models):
    ref = blocks(BENCHMARKS["cweb-test"])
    halves = {"CWEB-G": slice(0, G_SIZE), "CWEB-S": slice(G_SIZE, None)}
    print(f"{'model':<34} {'half':<7} {'both':>6} {'ann1':>6} {'ann2':>6} {'mean':>6}   (F0.5, filter on; P/R are for 'both')")
    for model in models:
        hyp = blocks(f"runs/{model}.cweb-test.filtered.m2")
        assert len(hyp) == len(ref), model
        for half, part in halves.items():
            both = f05(hyp[part], ref[part])
            one = [f05(hyp[part], [only(b, who) for b in ref[part]])["f0.5"] for who in (0, 1)]
            print(f"{model:<34} {half:<7} {both['f0.5']:>6.3f} {one[0]:>6.3f} {one[1]:>6.3f} {sum(one) / 2:>6.3f}   "
                  f"P {both['precision']:.3f} R {both['recall']:.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
