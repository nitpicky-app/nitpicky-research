"""The L1 probe's filtered outputs with hyphen joins dropped, scored from saved outputs (no model run).

A hyphen join is an edit whose only change turns the spaces inside the original span into hyphens ("wood pigeon" -> "wood-pigeon").
uv run --no-sync python -m nitpicky_eval.l1b
"""
import tempfile
from pathlib import Path

from nitpicky_model.edits import without_hyphen_joins as without_joins

from .__main__ import read_lines
from .baselines import BENCHMARKS
from .grammar import read_m2, score
from .sweep import m2_block
from .voice import only_added_commas

MODEL = "llm-probe-gemma4-12b"
SETS = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev", "conll14", "voice", "casual")


def main(model=MODEL):
    memo, f = {}, {}
    norm = lambda s: " ".join(s.split())
    changed = lambda s, o: norm(o) != norm(s) and not only_added_commas(s.split(), o.split())
    for bench in SETS:
        inputs = read_lines(Path(f"runs/{model}.{bench}.filtered.input.txt"))
        outs = [without_joins(s, o) for s, o in zip(inputs, read_lines(Path(f"runs/{model}.{bench}.filtered.txt")))]
        if bench in ("voice", "casual"):
            f[bench] = sum(changed(s, o) for s, o in zip(inputs, outs)) / len(inputs) * 100
            continue
        srcs, _ = read_m2(BENCHMARKS[bench])
        with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as fh:
            fh.write("\n\n".join(m2_block(s, r, h, memo) for s, r, h in zip(srcs, inputs, outs)) + "\n\n")
        f[bench] = score(fh.name, BENCHMARKS[bench])["f0.5"] * 100
        Path(fh.name).unlink()
    mean = (f["cweb-tune"] + f["gmeg-wiki-dev"] + f["bea19-dev"]) / 3
    print(f"{model} + hyphen filter: " + ", ".join(f"{b} {f[b]:.2f}" for b in SETS[:4]) + f"; mean {mean:.2f}; fiction {f['voice']:.1f}%, casual {f['casual']:.1f}%")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])  # optional: another model's saved outputs, e.g. G22 with the same filter
