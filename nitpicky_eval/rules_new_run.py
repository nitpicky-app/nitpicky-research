"""Score each new rule of nitpicky_model/rules_new.py ALONE on the desk tier, rule on against off. DEV SETS ONLY.

  off     the rule-free desk pipeline re-run (sentence stage + MLM + CAP1 + MC8): must equal runs/ship.desk.<set>.json (sanity)
  text arms (bracket, title, overreg, or "bracket+title"): the stored desk finals runs/ship.desk.<set>.json with the text rules over them
          (they are the last step after MC8, so this equals a full run; no models)
  edit / gate arms (gate_cap, gate_an, gate_repeat, gate_comma, semi, split, too, capitals = spell flag 9): the sentence stage is re-run with the
          switch on (cached tagger outputs), then MLM (cached passes; new pairs get a pass here), CAP1 and MC8. Never touches runs/ship.* or ship-scores.json:
          every cache is a copy under runs/rules-new-*.

uv run --extra models python -m nitpicky_eval.rules_new_run run <tag> <arm,arm,...> [sets,...]   -> runs/rules-new.<arm>.json
uv run --no-sync python -m nitpicky_eval.rules_new_run table <arm,arm,...>
Per set it records: the score (ship.score_set), n, fires (texts whose final differs from off), new (texts the writer left correct that the rule
changes: off == source and on != source), changed (share of texts differing from the source, normalized spaces), examples.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

from . import ship
from nitpicky_model import rules_new, spell

REQUIRED = ("dev", "casual-real-dev", "kinds-dev", "bea19-dev", "conll14", "voice", "casual")
TEXT_SETS = REQUIRED + ("cweb-tune", "gmeg-wiki-dev", "easy")
TEXT_ARMS = {"bracket", "title", "overreg"}
norm = ship.norm


def out_path(arm):
    return Path(f"runs/rules-new{os.environ.get('RULES_NEW_SUFFIX', '')}.{arm}.json")  # dup and than score to runs/rules-new2.* (RULES_NEW_SUFFIX=2)


def switches(arm):
    return [] if arm in ("off", "capitals") else arm.split("+")


def is_text(arm):
    return arm != "off" and set(switches(arm)) <= TEXT_ARMS


def stored(name):
    return json.loads(ship.ref_path("desk", name).read_text(encoding="utf-8"))


def setup(tag):
    """The desk stack, with every cache this job writes redirected to its own copy runs/rules-new-*.<tag>.json."""
    from . import consolidate as c
    from . import mc8
    ship.configure("desk")
    c.LABELS_OUT = Path(f"runs/rules-new-labels.{tag}.json")  # new label probabilities only; ship's 650 MB file is read, never written
    main = c.setup("std")
    c.load_labels(Path(ship.OWN["labels"]))
    for k, name in (("mlm", "mlm"), ("rw", "rw"), ("mc8", "mc8")):
        dst = Path(f"runs/rules-new-{name}.{tag}.json")
        if not dst.exists():
            src = Path(ship.OWN[k])
            if src.exists():
                shutil.copy(src, dst)
        ship.OWN[k] = str(dst)
    ship.own_caches()  # the CS2 pair is skipped (COMMAS off); the mc8 copy already exists
    mc8.CACHE = Path(ship.OWN["mc8"])
    ship.MLM_FROM += ("runs/ship-mlm.json",)
    ship.RW_FROM += ("runs/ship-rw.json",)
    ship.easy_patch()
    return main


def final_texts(arm, name, main, props, rw, deadline):
    """(pairs, finals) for one set under the arm."""
    from . import consolidate as c
    from . import mc8
    if is_text(arm):
        pairs = ship.sentence_pairs("desk", name, main)
        ref = stored(name)
        with rules_new.only(*switches(arm)):
            return pairs, [rules_new.apply_text(s, o) for (s, _), o in zip(pairs, ref)]
    flag9 = arm == "capitals"
    with rules_new.only(*switches(arm)):
        saved = spell.FLAGS["capitals"]
        spell.FLAGS["capitals"] = flag9
        try:
            pairs = ship.sentence_pairs("browser", name, main)  # the sentence stage re-run under the desk stack (SP1): see ship.sentence_pairs
            ship.fill_passes(pairs, props, rw, deadline)
            fin = c.final("desk", pairs, c.with_mlm(pairs, props, rw))
            return pairs, mc8.stack(fin)
        finally:
            spell.FLAGS["capitals"] = saved


def run(tag, arms, sets=None):
    main = setup(tag)
    props, rw = ship.pass_caches()
    deadline = time.time() + 5400
    memo = {}
    for arm in arms:
        res = ship.read(out_path(arm))
        for name in sets or (TEXT_SETS if is_text(arm) else REQUIRED):
            t0 = time.time()
            pairs, outs = final_texts(arm, name, main, props, rw, deadline)
            ref = stored(name)
            assert len(ref) == len(outs) == len(pairs), (arm, name)
            src = [s for s, _ in pairs]
            fires = [i for i, (a, b) in enumerate(zip(ref, outs)) if a != b]
            res[name] = {"score": ship.score_set(name, pairs, outs, memo.setdefault(name, {})), "n": len(outs), "fires": len(fires),
                         "new": sum(ref[i] == src[i] and outs[i] != src[i] for i in fires),
                         "changed": sum(norm(a) != norm(b) for a, b in zip(src, outs)),
                         "examples": [[src[i], ref[i], outs[i]] for i in fires[:8]]}
            if arm == "off":
                res[name]["ref_score"] = ship.score_set(name, pairs, ref, memo[name])
            out_path(arm).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
            print(arm, name, json.dumps({k: v for k, v in res[name].items() if k != "examples"}), f"({time.time() - t0:.0f} s)", flush=True)


def desk_pipeline(texts, tag="demo"):
    """The desk Standard texts for new writer's texts (sentence stage with the taggers and heads, MLM, CAP1, MC8, then rules_new.apply_text), under
    the switches as they are set. Slow (loads the models); used by nitpicky_model/test_harper_demo.py. Caches are the job's own (tag)."""
    import os
    from . import consolidate as c
    from . import everyday_flags as ef
    from . import mc8
    os.environ["EVERYDAY_NO_SAVE"] = "1"  # label probabilities for the new sentences stay in memory
    with ship.saved_globals():
        setup(tag)
        p = ef.prepare([{"text": t} for t in texts], f"{tag}.se2")
        pairs = list(zip(p["texts"], ef.outputs(p)))
        props, rw = ship.pass_caches()
        ship.fill_passes(pairs, props, rw, time.time() + 3600)
        final = mc8.stack(c.final("desk", pairs, c.with_mlm(pairs, props, rw)))
        return [rules_new.apply_text(s, o) for (s, _), o in zip(pairs, final)]


def num(v):
    """The one number of a score: everyday dev and kinds-dev: score; casual-real: % of texts changed; easy: fixed; the others: the float."""
    if isinstance(v, dict):
        return v["score"] if "score" in v else v["all"] if "all" in v else v["fixed"]
    return v


def table(arms):
    """One line per set: off (the stored reference, or the off run) against each arm: score, fires, new changes per 1,000 texts."""
    off = {n: num(v["ref_score"]) for n, v in ship.read(out_path("off")).items() if "ref_score" in v}
    for arm in arms:
        print(arm)
        for name, v in ship.read(out_path(arm)).items():
            base = off.get(name)
            print(f"  {name:16s} score {num(v['score'])!s:>7} (off {base!s:>6})  fires {v['fires']:3d}/{v['n']}  = {1000 * v['fires'] / v['n']:.2f} per 1000, new {v['new']}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2], sys.argv[3].split(","), sys.argv[4].split(",") if len(sys.argv) > 4 else None)
    else:
        table(sys.argv[2].split(","))
