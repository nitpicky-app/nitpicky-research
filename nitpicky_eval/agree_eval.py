"""G21: two-model agreement in the browser. The main and easy models both run at a looser setting; an edit beyond the main
model's careful one is kept only when both models propose exactly it (same span, same replacement) and it touches no careful edit.
The result replaces the main model's output in the full tier (easy_merge.merge, comma model off, as shipped), so everything else
stays as it is. Tuning sets, CoNLL, BEA dev and the style + casual checks only; held-out tests wait for G20.

uv run --extra models python -m nitpicky_eval.agree_eval
"""
import json
import tempfile
from pathlib import Path

from nitpicky_model.edits import apply_edits
from nitpicky_model.tagger import Tagger

from . import easy_merge as em
from .__main__ import read_lines
from .baselines import BENCHMARKS
from .e0_eval import beyond
from .grammar import read_m2, score
from .sweep import m2_block
from .switch import outputs

SETS = ("cweb-tune", "gmeg-wiki-dev", "conll14", "bea19-dev", "voice", "casual")
MODELS = {"main": ("data/job-gector/out/debertabase-g8-best", 80), "easy": ("data/job-gector/out/debertabase-g8-easybig-best", 128)}
LOOSE = (0.2, 0.3, 0.4)  # minimum error probability at keep 0.0 (the browser model's catch-more setting is 0.2)


def loose_outputs(model, need, bench, texts):
    """The model's filtered outputs at keep 0.0, minimum `need`; cached in runs/g21.<model>.<need>.<bench>.json."""
    path = Path(f"runs/g21.{model}.{need}.{bench}.json")
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached["texts"] == texts:
            return cached["outs"]
    folder, pieces = MODELS[model]
    if model not in TAGGERS:
        TAGGERS[model] = Tagger(folder, "data/gector/verb-form-vocab.txt", max_length=pieces)
    outs = outputs(TAGGERS[model], texts, {"keep_confidence": 0.0, "min_error_prob": need})
    path.write_text(json.dumps({"texts": texts, "outs": outs}), encoding="utf-8")
    return outs


TAGGERS = {}


def agreed(src, careful, a, b):
    """The careful output plus every edit that both looser outputs make and that touches no careful edit."""
    kept = em.span_edits(src, careful)
    key = lambda e: (e["start"], e["end"], e["replacement"])
    other = {key(e) for e in em.span_edits(src, b)}
    for e in em.span_edits(src, a):
        if key(e) in other and not any(e["start"] < k["end"] and k["start"] < e["end"] or e["start"] == k["start"] for k in kept):
            kept.append(e)
    return " ".join(apply_edits(src, sorted(kept, key=lambda e: e["start"])).split())


def report(name, per_set):
    """per_set: bench -> (inputs, tier outputs)."""
    parts = []
    for bench in SETS:
        inputs, outs = per_set[bench]
        if bench in ("voice", "casual"):
            parts.append(f"{bench} {sum(beyond(s, o) for s, o in zip(inputs, outs)) / len(inputs):.1%}")
            continue
        srcs, clean = read_m2(BENCHMARKS[bench])
        with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
            f.write("\n\n".join(m2_block(s, r, h, {}) for s, r, h in zip(srcs, inputs, outs)) + "\n\n")
        touched = sum(c and beyond(r, o) for c, o, r in zip(clean, outs, inputs)) / max(sum(clean), 1)
        parts.append(f"{bench} {score(f.name, BENCHMARKS[bench])['f0.5']:.4f} ({touched:.1%})")
    print(f"{name:<34} " + " | ".join(parts), flush=True)


def main():
    data = {}
    for bench in SETS:
        inputs = read_lines(Path(f"runs/{em.BASE}.{bench}.filtered.input.txt"))
        careful, easy = (read_lines(Path(f"runs/{m}.{bench}.filtered.txt")) for m in (em.BASE, em.EASY))
        sound, pos = em.sound_edits(bench, inputs), em.possessive_edits(bench, inputs)
        data[bench] = (inputs, careful, easy, sound, pos)
        for model in MODELS:
            for need in LOOSE:
                loose_outputs(model, need, bench, inputs)
        print(f"{bench}: outputs ready", flush=True)
    tier = lambda bench, base: [em.merge(s, b, e, True, True, None, sound=h, possessive=p)
                                for s, b, e, h, p in zip(data[bench][0], base, data[bench][2], data[bench][3], data[bench][4])]
    report("tier as shipped", {b: (data[b][0], tier(b, data[b][1])) for b in SETS})
    for need in LOOSE:
        report(f"main alone at {need}", {b: (data[b][0], tier(b, loose_outputs("main", need, b, data[b][0]))) for b in SETS})
        for other in LOOSE:
            per = {}
            for b in SETS:
                inputs, careful = data[b][0], data[b][1]
                a, c = loose_outputs("main", need, b, inputs), loose_outputs("easy", other, b, inputs)
                per[b] = (inputs, tier(b, [agreed(s, k, x, y) for s, k, x, y in zip(inputs, careful, a, c)]))
            report(f"agree: main {need}, easy {other}", per)


if __name__ == "__main__":
    main()
