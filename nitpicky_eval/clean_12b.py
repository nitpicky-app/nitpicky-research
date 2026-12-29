"""Today's 12B and the clean one through the same shipped 12B path (careful filters, spelling layer, MLM, CAP1:
nitpicky_eval.ship's "12b" tier), from saved answers. Nothing of the shipped records is overwritten: results go to runs/clean-12b.*.json.

    PYTHONUTF8=1 uv run --no-sync --extra models python -m nitpicky_eval.clean_12b today|clean|clean-rp0.95|clean-rp1.02 dev,casual-real-dev,voice,casual
"""
import json
import sys
from pathlib import Path

LLM = Path("data/job-llm")
FILES = {"today": "out-v2a/gemma-4-12B-export.outputs.jsonl", "clean": "out-clean12b/gemma-4-12B.outputs.jsonl",
         "clean-rp0.95": "out-clean12b/gemma-4-12B.rp0.95.outputs.jsonl", "clean-rp1.02": "out-clean12b/gemma-4-12B.rp1.02.outputs.jsonl",
         "clean2": "out-clean12b2/gemma-4-12B.outputs.jsonl", "clean2-rp0.95": "out-clean12b2/gemma-4-12B.rp0.95.outputs.jsonl",
         "clean2-rp1.02": "out-clean12b2/gemma-4-12B.rp1.02.outputs.jsonl",
         "c3": "out-clean12b3/gemma-4-12B.outputs.jsonl", "mix50": "out-clean12b3/gemma-4-12B.mix50.outputs.jsonl",  # the third stage, and half of it
         "c2": "out-clean12b2-conf/gemma-4-12B-export.outputs.jsonl", "b50": "out-clean12b2-conf/gemma-4-12B-blend50.outputs.jsonl",
         "b75": "out-clean12b2-conf/gemma-4-12B-blend75.outputs.jsonl"}  # with each word's probability: "b75@-1.0" drops edits under that log probability
INPUT_SET = {"dev": "everyday-12b"}  # everyday dev's sentences are in the inputs file under this name


def gate(text, out, lp, floor):
    """The answer without the edits the model was unsure of: an edit's log probability is the sum over the pieces that write its replacement (words
    left out: the less sure of the next two pieces too). lp: remote_llm.answer_logprobs's [[piece, log probability], ...] of " " + out."""
    if not lp or out == text:
        return out
    from nitpicky_model.edits import apply_edits, span_edits
    spans, at = [], -1  # the pieces spell " " + out
    for piece, v in lp:
        spans.append((at, at + len(piece), v))
        at += len(piece)
    kept, shift = [], 0
    for e in sorted(span_edits(text, out), key=lambda e: e["start"]):
        a, size = e["start"] + shift, len(e["replacement"])
        b = a + size
        shift += size - (e["end"] - e["start"])
        sure = sum(v for s, t, v in spans if s < b and t > a)
        if len(e["replacement"].split()) < len(text[e["start"]:e["end"]].split()):  # words left out: what the model wrote next shows how sure it was
            sure += min([v for s, t, v in spans if s >= b - 1 and t > b][:2], default=0.0)  # two: of a doubled word, either may be the one left out
        if sure >= floor:
            kept.append(e)
    return apply_edits(text, kept)


def answers(arm, name):
    """{sentence: the arm's raw answer} for one set."""
    from . import everyday_layers as el
    arm, _, floor = arm.partition("@")
    if arm == "today" and name == "dev":
        return el.answers_of("everyday-12b.*-*.json")
    bench = INPUT_SET.get(name, name)
    texts = {(r["benchmark"], r["i"]): r["text"] for r in map(json.loads, open(LLM / "inputs-clean.jsonl", encoding="utf-8"))}
    rows = [r for r in map(json.loads, open(LLM / FILES[arm], encoding="utf-8")) if r["benchmark"] == bench]
    floor = float(floor) if floor else None
    return {texts[bench, r["i"]]: r["out"] if floor is None else gate(texts[bench, r["i"]], r["out"], r.get("lp"), floor) for r in rows}


def pairs(arm, name):
    from . import consolidate as c
    from . import everyday_12b as x
    from . import everyday_layers as el
    from .__main__ import read_lines
    from .easy_merge import BASE
    from .everyday_diagnose import sentences
    from .pf import rows_of
    if name in ("dev", "casual-real-dev"):
        texts, got = [r["text"] for r in rows_of(name)], answers(arm, name)
        asked = [s for parts in sentences(texts) for _, s in parts]
        print(f"{arm} {name}: {sum(s not in got for s in asked)} of {len(asked)} sentences have no answer", flush=True)
        return [(r[0], r[2]) for r in el.twelve_texts(texts, got)]
    if arm == "today":
        return [tuple(p) for p in c.twelve(name)]
    inputs, got = read_lines(Path(f"runs/{BASE}.{name}.filtered.input.txt")), answers(arm, name)
    norm = {" ".join(k.split()): v for k, v in got.items()}
    out = [norm[" ".join(s.split())] for s in inputs]  # KeyError: a sentence the run never saw
    return [(s, el.spelled(s, x.filtered(s, x.first_line(a) or s))) for s, a in zip(inputs, out)]


def main(arm, sets):
    from . import ship
    ship.twelve_pairs = lambda name: pairs(arm, name)
    ship.ref_path = lambda tier, name, kind="": Path(f"runs/clean-12b.{arm}.{name}{kind}.json")
    ship.SCORES, ship.LAYERS = Path(f"runs/clean-12b.{arm}.scores.json"), Path(f"runs/clean-12b.{arm}.layers.json")
    ship.build("12b", sets, secs=100_000)


if __name__ == "__main__":
    main(sys.argv[1], tuple(sys.argv[2].split(",")))
