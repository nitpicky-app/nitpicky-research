"""The native MC8 gap detector (desktop/engine/src/mc8.rs, `Gap`, run by `Grammar::text_stage` AFTER the MLM and CAP1) must give what the Python ship
pipeline gives for the "+mlm+mc8" layer (nitpicky_eval/mc8.py: gaps with the detector's p >= 0.8 at the left word, the MLM's closed-list fill with
p_fill 0.4 and d 6, never a copy of a neighbour), CS2 off (desktop tier only; the browser has no MC8).

References (dev sets only: dev, casual-real-dev, kinds-dev):
  runs/ship.desk.<set>.mlm.json  the "+mlm" layer (the MLM's decisions, then CAP1): the texts MC8 reads
  runs/ship.desk.<set>.json      the full desktop reference, "+mlm+mc8" (`ship build desk <sets>`)
  runs/mc8-cache.json (+ runs/ek1-, rt1-, ship-mc8-cache.json, ship.MC8_FROM / OWN)   [pos, word, gap p, MLM log-probability, neighbours' rise] per text
The Rust side gets the "+mlm" texts; its proposals are held to the cache's (those with gap p >= 0.8: the layer's own cut), its final texts to the ship
reference. With --e2e N the Rust `check` (the whole stage: sentence answers, MLM, CAP1, MC8) also runs on N seeded writer texts plus every text MC8
changes in Python, and its final text (the suggestions applied) is held to runs/ship.desk.<set>.json.

Arms (the folder's graphs): fp32 = data/onnx/mlm/model.onnx + data/onnx/bm1/detector.onnx + data/onnx/mc8/gap.onnx (nitpicky_model.export_gap) with
SE2's fp32 tagger; fp16 = data/onnx/se2-heads/{mlm,detector,gap}.f16.onnx with SE2's fp16 tagger. The bar: on fp32 at most 1 in 100 final texts
differ from the ship reference (per set), AND every text's decision must equal the cache's with no wrong or missing proposal (the layer fires on only 6-33 texts a set); fp16 is reported (its gap probabilities near the 0.8 line and the fill's thresholds move a little).

uv run --extra models python -m nitpicky_model.test_mc8_parity --rust [--arm fp32|fp16] [--n N] [--e2e N] [set ...]   (default sets: dev casual-real-dev kinds-dev)
"""
import json
import math
import random
import sys
import tempfile
from pathlib import Path

from . import rust_engine
from . import test_mlm_parity as mp
from .test_correct_parity import DATA, SE2, link

SETS = mp.SETS
G, P, D = 0.8, 0.4, 6.0  # mc8.ADOPTED_KW
ARMS = {"fp32": {**mp.ARMS["fp32"], "gap.onnx": DATA / "data/onnx/mc8/gap.onnx"},
        "fp16": {**mp.ARMS["fp16"], "gap.f16.onnx": SE2 / "gap.f16.onnx"}}
TOL = {"fp32": 0.05, "fp16": 0.5}


def cache():
    """Every MC8 proposal cache, keyed by text (the same text always has the same proposals)."""
    from nitpicky_eval import ship
    got = {}
    for f in (*ship.MC8_FROM, ship.OWN["mc8"]):
        got.update(mp.read(f))
    return got


def apply(text, props):
    """mc8.apply with the adopted setting."""
    for pos, w, pg, lp, delta in sorted(props, reverse=True):
        if pg >= G and lp >= math.log(P) and delta >= D:
            text = text[:pos] + w + " " + text[pos:]
    return text


def layout(tmp, arm):
    folder = tmp / arm
    folder.mkdir(parents=True)
    for name in mp.SHARED:
        link(SE2 / name, folder / name)
    for name, src in ARMS[arm].items():
        link(src, folder / name)
    return folder


def compare(texts, got, cached, tol):
    """(proposals Rust made, the ones that differ from the cache's (same position, word; log-probability and rise within tolerance), cache's that Rust lacks, examples)."""
    n = bad = lacks = 0
    shown = []
    for text, g in zip(texts, got):
        want = {(p[0], p[1]): p for p in cached.get(text, []) if p[2] >= G}
        mine = {(p[0], p[1]): p for p in g["props"]}
        n += len(mine)
        for k, p in mine.items():
            w = want.get(k)
            off = w is None or abs(w[3] - p[3]) > tol or abs(w[4] - p[4]) > 5 * tol or abs(w[2] - p[2]) > (0.01 if tol < 0.1 else 0.1)
            bad += off
            if off and len(shown) < 10:
                shown.append(f"  proposal {k} in {text[:100]!r}\n     Python {w}\n     Rust   {p}")
        # a Python proposal Rust lacks only matters when it would have fired
        miss = [k for k, w in want.items() if k not in mine and apply("", [[0, w[1], *w[2:]]]) != ""]
        lacks += len(miss)
        if miss and len(shown) < 10:
            shown.append(f"  Rust lacks {miss} in {text[:100]!r}: {[want[k] for k in miss]}")
    return n, bad, lacks, shown


def end_to_end(tmp, folder, arm, name, final, pick):
    """check() on the writer's texts `pick`, from the sentence model on: the suggestions applied against the ship "+mlm+mc8" layer."""
    from nitpicky_model.edits import apply_edits
    texts = mp.read(f"runs/everyday-tags.{name}.se2.json")["texts"]
    (tmp / "steps.json").write_text(json.dumps([{"op": "check", "text": texts[k], "breaks": []} for k in pick]), encoding="utf-8")
    out = tmp / f"{arm}.{name}.check.json"
    rust_engine.run("check", str(folder), str(tmp / "steps.json"), str(out), "desk")
    got = json.loads(out.read_text(encoding="utf-8"))
    off = [k for k, r in zip(pick, got) if apply_edits(texts[k], sorted(r["suggestions"], key=lambda e: e["start"])) != final[k]]
    print(f"{arm} {name}: end to end (check on {len(pick)} texts, against the +mlm+mc8 layer): differ {len(off)} of {len(pick)}")
    for k in off[:10]:
        r = got[pick.index(k)]
        print(f"  [{k}] {texts[k][:200]!r}\n     Python {final[k][:200]!r}\n     Rust   {apply_edits(texts[k], sorted(r['suggestions'], key=lambda e: e['start']))[:200]!r}")
    return [f"{arm} {name}: end to end differs on {len(off)} of {len(pick)} texts"] if arm == "fp32" and len(off) > 0.01 * len(pick) else []


def main():
    args = sys.argv[1:]
    assert "--rust" in args, "name the engine: --rust"
    opt = lambda name, default: args[args.index(name) + 1] if name in args else default  # noqa: E731
    arm, n, e2e = opt("--arm", None), int(opt("--n", 0)), int(opt("--e2e", 0))
    arms = [arm] if arm else list(ARMS)
    skip = {opt(f, None) for f in ("--arm", "--n", "--e2e")}
    sets = [a for a in args if not a.startswith("--") and a not in skip] or list(SETS)
    assert set(sets) <= set(SETS), sets
    cached, failures = cache(), []
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        for a in arms:
            folder = layout(tmp, a)
            for name in sets:
                layer, final = mp.read(f"runs/ship.desk.{name}.mlm.json"), mp.read(f"runs/ship.desk.{name}.json")
                assert len(layer) == len(final), name
                pick = sorted(random.Random(7).sample(range(len(layer)), n)) if n else list(range(len(layer)))
                todo = [layer[k] for k in pick]
                (tmp / "texts.json").write_text(json.dumps(todo), encoding="utf-8")
                out = tmp / f"{a}.{name}.json"
                rust_engine.run("mc8", str(folder), str(tmp / "texts.json"), str(out))
                got = json.loads(out.read_text(encoding="utf-8"))
                assert len(got) == len(todo)
                differ = [k for k, g in zip(pick, got) if g["text"] != final[k]]
                vs_cache = [k for k, g in zip(pick, got) if g["text"] != apply(layer[k], cached.get(layer[k], []))]
                seconds = sum(g["seconds"] for g in got) / len(got)
                print(f"{a} {name}: final texts differ {len(differ)} of {len(pick)} from the ship reference ({len(vs_cache)} from the cache's decisions); "
                      f"{sum(g['text'] != t for g, t in zip(got, todo))} changed by MC8 in Rust, {sum(layer[k] != final[k] for k in pick)} in Python; "
                      f"{seconds:.3f} s a text")
                for k in (differ or vs_cache)[:15]:
                    g = got[pick.index(k)]
                    print(f"  [{k}] {layer[k][:200]!r}\n     Python {final[k][:200]!r}\n     Rust   {g['text'][:200]!r}")
                words, bad, lacks, shown = compare(todo, got, cached, TOL[a])
                print(f"{a} {name}: proposals (gap p >= {G}): {bad} of {words} differ from the cache, Rust lacks {lacks} that would fire")
                print("\n".join(shown))
                if a == "fp32" and (vs_cache or bad or lacks):  # the decision gate: Python fires on only a few texts, all inside the 1% bar below, so MC8 must match the cache's decisions exactly
                    failures.append(f"{a} {name}: MC8 decisions differ from the cache: {len(vs_cache)} texts, {bad} proposals wrong, {lacks} missing")
                if a == "fp32" and len(differ) > 0.01 * len(pick):
                    failures.append(f"{a} {name}: {len(differ)} of {len(pick)} final texts differ from the ship reference (the bar is 1 in 100)")
                if e2e:
                    chosen = sorted(set(random.Random(11).sample(range(len(layer)), min(e2e, len(layer)))) | {k for k in range(len(layer)) if layer[k] != final[k]})
                    failures += end_to_end(tmp, folder, a, name, final, chosen)
    assert not failures, "\n".join(failures)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
