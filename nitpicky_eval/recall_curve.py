"""How much recall Standard gains when its main tagger needs less certainty. A measurement, not an
experiment: no setting is picked here. Dev sets only. No training, no shipped file read for writing.

Only the main tagger's minimum probability moves (today 0.6, $KEEP bias 0). Its answers then go through Standard's sentence stage unchanged: voice
filters, easy tagger, heads, spelling layer, rules of the merge. The text stage (real-words check, capital start, missing-word check) is left out: it
would need thousands of new model passes, and it adds nearly the same fixes at every setting.

python -m nitpicky_eval.recall_curve tag     (the tagger's answers -> runs/recall-tags.json; resumable)
python -m nitpicky_eval.recall_curve score   (-> runs/recall-curve.json and a table)
"""
import json
import sys
import time
from pathlib import Path

NEED = (0.6, 0.5, 0.4, 0.3, 0.2)
BENCH = ("conll14", "cweb-tune", "gmeg-wiki-dev", "voice", "casual", "bea19-dev")
EVERYDAY = ("dev",)
SE2 = "gector-ft-debertabase-se2-e1"
TAGS, OUT = Path("runs/recall-tags.json"), Path("runs/recall-curve.json")


def sentences(name):
    if name in EVERYDAY:
        return json.loads(Path(f"runs/everyday-tags.{name}.se2.json").read_text(encoding="utf-8"))["flat"]
    return Path(f"runs/{SE2}.{name}.filtered.input.txt").read_text(encoding="utf-8").splitlines()


def tag():
    from nitpicky_model.edits import apply_edits, suggestions
    from nitpicky_model.tagger import Tagger

    from .baselines import MODELS
    cfg = MODELS[SE2]
    tagger = Tagger(cfg["path"], cfg["verbs"], onnx="data/onnx/se2-heads/model.onnx")
    got, t0 = json.loads(TAGS.read_text(encoding="utf-8")) if TAGS.exists() else {}, time.time()
    for name in (*EVERYDAY, *BENCH):
        if name in got:
            continue
        texts, tagger.cache = sentences(name), {}
        got[name] = {str(need): [" ".join(apply_edits(t, suggestions(t, apply_edits(t, sorted(e, key=lambda x: x["start"])))).split()) if name in BENCH
                                 else apply_edits(t, sorted(e, key=lambda x: x["start"]))
                                 for t, e in zip(texts, tagger.correct(texts, 0.0, need))] for need in NEED}
        TAGS.write_text(json.dumps(got), encoding="utf-8")
        print(name, len(texts), {n: sum(a != b for a, b in zip(v, got[name]["0.6"])) for n, v in got[name].items()}, f"{time.time() - t0:.0f} s", flush=True)
    stored = {n: (json.loads(Path(f"runs/everyday-tags.{n}.se2.json").read_text(encoding="utf-8"))["main"] if n in EVERYDAY
                  else Path(f"runs/{SE2}.{n}.filtered.txt").read_text(encoding="utf-8").splitlines()) for n in got}
    print("differ from the stored runs at 0.6:", {n: sum(" ".join(a.split()) != " ".join(b.split()) for a, b in zip(got[n]["0.6"], stored[n])) for n in got})


def score(sets=None):
    from . import consolidate as c
    from . import easy_merge as em
    from . import everyday_flags as ef
    from . import g15b, ship
    from .all_models import changed_share
    from .baselines import BENCHMARKS
    from .grammar import read_m2, score as errant
    from .pf import rows_of, score as pf_score
    from .sweep import m2_block
    ship.configure("desk")
    c.LABELS_OUT = Path("runs/recall-labels.json")  # its own copy: the shared one is only read
    if not c.LABELS_OUT.exists():
        c.LABELS_OUT.write_bytes(Path(ship.OWN["labels"]).read_bytes())
    c.setup("std")
    from nitpicky_model import spell
    tags, res, memo, t0 = json.loads(TAGS.read_text(encoding="utf-8")), json.loads(OUT.read_text()) if OUT.exists() else {}, {}, time.time()
    for name in sets or (*EVERYDAY, *BENCH):
        for need, main in tags[name].items():
            if need in res.get(name, {}):
                continue
            n = len(spell.LABEL_CACHE)
            if name in EVERYDAY:
                p = ef.prepare(rows_of(name), name + ".se2")
                outs = ef.outputs({**p, "main": main})
                line = pf_score(name, list(zip(p["texts"], outs)), outs, memo)
            else:
                src, em.WEAK_KINDS["on"] = sentences(name), True
                outs = [em.merge(s, b, e, True, True, sound=h, possessive=q) for s, b, e, h, q in
                        zip(src, main, g15b.outputs(g15b.EASY, name), em.sound_edits(name, src), em.possessive_edits(name, src))]
                line = {"changed": changed_share(src, outs)}
                if name not in ("voice", "casual"):
                    tok, gold = read_m2(BENCHMARKS[name])
                    path = Path(f"runs/recall-curve.{name}.{need}.m2")
                    path.write_text("\n\n".join(m2_block(s, r, h, memo) for s, r, h in zip(tok, src, outs)) + "\n\n", encoding="utf-8", newline="\n")
                    k = errant(str(path), BENCHMARKS[name])
                    blocks = Path(BENCHMARKS[name]).read_text(encoding="utf-8").strip().split("\n\n")
                    clean = [all("|||noop|||" in e for e in b.split("\n")[1:]) for b in blocks]
                    line |= {"f": 100 * k["f0.5"], "p": 100 * k["precision"], "r": 100 * k["recall"],
                             "clean_changed": 100 * sum(q and a != " ".join(b.split()) for q, a, b in zip(clean, outs, src)) / sum(clean)}
            ef.save_labels(n)
            res.setdefault(name, {})[need] = line
            OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
            print(name, need, json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in line.items()}), f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    {"tag": tag, "score": lambda: score(sys.argv[2].split(",") if len(sys.argv) > 2 else None)}[sys.argv[1]]()
