"""The recent grammar candidates on the real-situation tests (information only; no rule, no adoption claim).

Sets: v6 (blind, scored by real-examples/score2.py --summary only: items, answers and per-item outputs are never printed), v6-probe (the readable 75, same way),
easy (eval_sets/easy_mistakes.jsonl: 82 wrong + 82 correct twins, scored as easy.py scores). Everything else comes from the earlier runs' JSON.

A system = a main tagger (+ its context model) + the Standard stack as scored in its own section: SE2/G25 taggers, HD1 heads, SP1, MLM, CS2 commas, CAP1 + CAP2, MC8.
Each run is one system in its own process (spell's context model is global); every cache it writes is runs/rt1-*, never another worker's file.

uv run --extra models python -m nitpicky_eval.rt1 prep_base <set>                    (G8 reference tags, SE2 tags, HD1 heads for a set the others lack: easy)
uv run --extra models python -m nitpicky_eval.rt1 run <system> <set,set,...> [secs]   (-> runs/rt1-out/<set>.<system>.<layer>.jsonl, resumable by set)
uv run --no-sync python -m nitpicky_eval.rt1 score <set>                              (v6 / v6-probe / easy: -> runs/rt1-scores.<set>.json)
uv run --no-sync python -m nitpicky_eval.rt1 table                                    (the final table's numbers -> runs/rt1-table.json)
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# system: (MC2_NAME the stack's context model comes from, main tagger path, how the main outputs are made, SPLIT_STOPS)
SYSTEMS = {
    "std": ("ref", None, "se2", False),
    "e0": ("ref", None, "se2", True),
    "se3-s": ("se3-s", "data/job-gector/out/se3-s-best", "tagger", False),
    "se3-w": ("se3-w", "data/job-gector/out/se3-w-best", "tagger", False),
    "se3-c": ("se3-c", "data/job-gector/out/se3-c-best", "tagger", False),
    "se3-sw": ("se3-sw", "data/job-gector/out/se3-sw-best", "tagger", False),
    "lg1": ("lg1", "data/job-gector/out/lg1-best", "tagger", False),
    "lg1bt": ("lg1bt", None, "graft", False),  # LG1 + SE2's split edits
    "e1": ("lg1", "data/job-gector/out/lg1-best", "tagger", True),
    "lg1bt-split": ("lg1bt", None, "graft", True),
}
OUT = Path("runs/rt1-out")
EASY = Path("eval_sets/easy_mistakes.jsonl")
NEW_SETS = ("v6", "v6-probe", "easy")
norm = lambda s: " ".join(s.split())


def easy_rows():
    rs = [json.loads(l) for l in EASY.read_text(encoding="utf-8").splitlines()]
    return rs, [{"id": f"w{i:03d}", "text": r["wrong"]} for i, r in enumerate(rs)] + [{"id": f"r{i:03d}", "text": r["right"]} for i, r in enumerate(rs)]


def patch_rows():
    """pf.rows_of knows the 'easy' set (wrong texts then correct twins), hd1 treats it as an everyday set."""
    from . import hd1, pf
    old = pf.rows_of
    pf.rows_of = lambda name: easy_rows()[1] if name == "easy" else old(name)
    hd1.EVERYDAY = (*hd1.EVERYDAY, "easy")


def own_caches():
    """This job's own copies of the caches other workers also write; the MLM / detector files are read from the shared ones as well."""
    from . import cs2, mc8
    from . import consolidate as c
    for dst, src in (("runs/rt1-mlm.json", "runs/mc2-mlm.json"), ("runs/rt1-rw.json", "runs/mc2-rw.json"), ("runs/rt1-cs2-props.json", "runs/cs2-props.json"),
                     ("runs/rt1-cs2-judge.json", "runs/cs2-judge.json"), ("runs/rt1-mc8-cache.json", "runs/mc8-cache.json")):
        if not Path(dst).exists():
            shutil.copy(src, dst)
    cs2.PROPS, cs2.JUDGED, mc8.CACHE = Path("runs/rt1-cs2-props.json"), Path("runs/rt1-cs2-judge.json"), Path("runs/rt1-mc8-cache.json")
    return Path("runs/rt1-mlm.json"), Path("runs/rt1-rw.json"), c


def prep_base(name):
    """Resumable (call again until 'ready'): G8's tags and heads, SE2's tags, HD1's heads for one set."""
    patch_rows()
    from . import hd1, pf
    from . import se2_score as s2
    if not Path(f"runs/everyday-tags.{name}.json").exists():
        return pf.prep_slices(name, 480)
    if not Path(f"runs/everyday-tags.{name}.se2.json").exists():
        return s2.prep(name, 480)
    if not Path(f"runs/soundalike-cands.everyday-{name}.se2.hd1.json").exists():
        return hd1.prep(name, 480)
    print(name, "ready")


def tags_for(system, name):
    """runs/everyday-tags.<set>.<tag>.json for the system's main tagger (made once, resumable); returns the tag. Heads are HD1's, copied under the tag."""
    from . import se2_score as s2
    ctx, path, how, _ = SYSTEMS[system]
    tag = {"se2": ".se2", "tagger": f".rt1-{ctx}", "graft": ".rt1-lg1bt"}[how]
    f = Path(f"runs/everyday-tags.{name}{tag}.json")
    if not f.exists():
        if how == "tagger":
            s2.prep(name, 1700, path=Path(path), tag=tag)
        elif how == "graft":
            from .lg1b import graft
            tags_for("lg1", name)
            se2 = json.loads(Path(f"runs/everyday-tags.{name}.se2.json").read_text(encoding="utf-8"))
            lg = json.loads(Path(f"runs/everyday-tags.{name}.rt1-lg1.json").read_text(encoding="utf-8"))
            assert se2["flat"] == lg["flat"]
            f.write_text(json.dumps({**lg, "main": [graft(s, a, b)[0] for s, a, b in zip(lg["flat"], lg["main"], se2["main"])]}), encoding="utf-8")
    for kind in ("soundalike", "possessive"):
        src, dst = (Path(f"runs/{kind}-cands.everyday-{name}{t}.hd1.json") for t in (".se2", tag))
        if not dst.exists():
            shutil.copy(src, dst)
    return tag


def run(system, sets, secs=9000):
    ctx, path, how, split = SYSTEMS[system]
    os.environ["MC2_NAME"] = ctx if ctx != "ref" else "mc2"
    patch_rows()
    from nitpicky_model import spell
    from . import consolidate as c
    from . import easy_merge as em
    from . import everyday_flags as ef
    from . import everyday_mlm as m
    from . import mc2_score as m2
    from . import mc8
    from .cs2 import apply as commas
    from .pf import rows_of
    em.SPLIT_STOPS["on"] = split
    mlm_p, rw_p, _ = own_caches()
    tags = {s: tags_for(system, s) for s in sets.split(",")}  # before setup: the taggers' own processes are this one, models freed by setup's cache_clear
    if ctx != "ref":
        c.load_labels = lambda p: None  # the old label file (650 MB) holds none of the new sets' sentences for another context model
    m2.setup("ref" if ctx == "ref" else m2.ARM)
    own_labels = Path(f"runs/rt1-labels.{ctx}.json")
    base_keys = set(spell.LABEL_CACHE)
    if own_labels.exists():
        spell.LABEL_CACHE.update({s: (w, {int(k): {int(i): p for i, p in d.items()} for k, d in f.items()}) for s, (w, f) in json.loads(own_labels.read_text(encoding="utf-8")).items()})
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sets.split(","):
        rows = rows_of(name)
        pf_ = Path(f"runs/rt1-std.{system}.{name}.json")
        if pf_.exists():
            pairs = [tuple(x) for x in json.loads(pf_.read_text(encoding="utf-8"))]
        else:
            p = ef.prepare(rows, name + tags[name])
            pairs = list(zip(p["texts"], ef.outputs(p)))
            pf_.write_text(json.dumps(pairs), encoding="utf-8")
        print(f"{system} {name}: {len(pairs)} std outputs, {sum(a != b for a, b in pairs)} changed ({time.time() - t0:.0f} s)", flush=True)
        # the MLM pass and the detector on pairs the caches lack (own files)
        props, rw = c.read(c.MLM_CACHE), c.read(c.RW_CACHE)
        mp, mr = c.read(mlm_p), c.read(rw_p)
        props.update(mp), rw.update(mr)
        left = [(s, o) for s, o in pairs if m.key(s, o) not in props]
        if left:
            m.mlm()[2].set_num_threads(6)
        for i, (s, o) in enumerate(left):
            props[m.key(s, o)] = mp[m.key(s, o)] = m.propose(o, *m.free_spans(s, o), has_caps=any(ch.isupper() for ch in o))
        todo = [(s, o) for s, o in pairs if m.key(s, o) not in rw]
        if todo:
            m.rw_head()[2].set_num_threads(6)
        for s, o in todo:
            spans = [(it["s"], it["e"]) for it in props[m.key(s, o)]["real"] if it["cls"] == "real" and it["cands"]]
            rw[m.key(s, o)] = mr[m.key(s, o)] = {f"{a},{b}": q for (a, b), q in m.rw_probs(o, spans).items()} if spans else {}
        mlm_p.write_text(json.dumps(mp), encoding="utf-8")
        rw_p.write_text(json.dumps(mr), encoding="utf-8")
        print(f"{name}: {len(left)} MLM passes, {len(todo)} detector passes made ({time.time() - t0:.0f} s)", flush=True)
        outs = c.with_mlm(pairs, props, rw)
        outs = c.final("std", pairs, commas(outs))
        layers = {"mlm-commas": outs, "mc8": mc8.stack(outs)}
        for layer, o in layers.items():
            (OUT / f"{name}.{system}.{layer}.jsonl").write_text("".join(json.dumps({"id": r["id"], "output": x}, ensure_ascii=False) + "\n" for r, x in zip(rows, o)), encoding="utf-8")
        print(f"{system} {name}: layers written ({time.time() - t0:.0f} s)", flush=True)
        if time.time() - t0 > float(secs):
            print("time limit; run again for the rest")
            break
    new = {k: v for k, v in spell.LABEL_CACHE.items() if k not in base_keys}
    if new:
        own_labels.write_text(json.dumps({**(json.loads(own_labels.read_text(encoding="utf-8")) if own_labels.exists() else {}), **new}), encoding="utf-8")
        print(len(new), "new label entries saved")


def score_v6(name):
    """score2.py --summary on every rt1 output of a v6 set (totals and categories only), as v6.score."""
    from . import v6
    test = v6.DATA[name] if name == "v6" else OUT / "v6-probe.items.json"
    if name != "v6":
        test.write_text(json.dumps({"items": v6.items(name)}, ensure_ascii=False), encoding="utf-8")
    n_err = sum(it["type"] == "error" for it in v6.items(name))
    n_ok = len(v6.items(name)) - n_err
    res = {}
    for f in sorted(OUT.glob(f"{name}.*.jsonl")):
        rep = subprocess.run([sys.executable, "real-examples/score2.py", str(test), str(f), "--summary"], capture_output=True, text=True, encoding="utf-8", check=True).stdout
        oc = dict((k, int(v)) for k, v in re.findall(r"(\w+) (\d+)", rep.split("outcomes:")[1].split("\n")[0]))
        res[f.name[len(name) + 1:-6]] = {"perfect": float(re.search(r"\((-?[\d.]+)% of perfect\)", rep).group(1)), "fixed": round(100 * oc.get("fixed", 0) / n_err, 1),
                                         "partial": oc.get("partial", 0), "wrong": oc.get("wrong_change", 0), "correct_changed": round(100 * oc.get("changed", 0) / max(1, n_ok), 1),
                                         "n_err": n_err, "n_ok": n_ok}
    return res


def easy_score(rs, o):
    """Easy-set score of the outputs o (the wrong texts, then the correct twins) against the rows rs; ship.score_set calls this too."""
    from rapidfuzz.distance import Levenshtein
    wrong, right = o[:len(rs)], o[len(rs):]
    fixed = partly = alarm = 0
    for r, w, c in zip(rs, wrong, right):
        t = norm(r["right"])
        fixed += norm(w) == t
        partly += norm(w) != t and Levenshtein.distance(norm(w), t) < Levenshtein.distance(norm(r["wrong"]), t)
        alarm += norm(c) != t
    return {"fixed": fixed, "partly": partly, "false_alarms": alarm, "n": len(rs)}


def score_easy():
    rs, _ = easy_rows()
    return {f.name[5:-6]: easy_score(rs, [json.loads(l)["output"] for l in f.read_text(encoding="utf-8").splitlines()])
            for f in sorted(OUT.glob("easy.*.jsonl"))}


def score(name):
    res = score_easy() if name == "easy" else score_v6(name)
    Path(f"runs/rt1-scores.{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(f"{name} {k:32s} {v}")


KNOWN = {  # system: (the run JSON its own section wrote, the key inside it, the final-text arm on everyday dev)
    "std": ("runs/lg1b-T.json", "scores_ref", "MC8"), "e0": ("runs/ek1-E0.json", "scores_arm", "EK1E0T"),
    "se3-s": ("runs/se3-s-t-score.json", "scores_arm", "SE3-ST"), "se3-w": ("runs/se3-w-t-score.json", "scores_arm", "SE3-WT"),
    "se3-c": ("runs/se3-c-t-score.json", "scores_arm", "SE3-CT"), "se3-sw": ("runs/se3-sw-t-score.json", "scores_arm", "SE3-SWT"),
    "lg1": ("runs/lg1-score.json", "scores_arm", "LG1T"), "lg1bt": ("runs/lg1b-T.json", "scores_arm", "LG1BTT"), "e1": ("runs/ek1-E1.json", "scores_arm", "EK1E1T"),
    "lg1bt-split": ("runs/rt1-X.json", "scores_arm", "RT1XT")}


def known(system):
    """Already-scored columns from the run JSONs: everyday dev score, our sentences fixed (k, n), casual-real dev changed share, fiction, casual."""
    from .everyday_others import owner_fixed
    from .pf import rows_of
    f, key, arm = KNOWN[system]
    if not Path(f).exists():
        return None
    a = json.loads(Path(f).read_text(encoding="utf-8"))[key]
    rs = rows_of("dev")
    outs = json.loads(Path(f"runs/mc2-final.{arm}.dev.json").read_text(encoding="utf-8"))
    twins = [(r, o) for r, o in zip(rs, outs) if r["source"] == "owner" and r["text"] == r["fixed"]]
    return {"dev": a["dev"]["score"], "dev_fixed": a["dev"]["fixed"], "dev_fa": a["dev"]["fa"], "owner": owner_fixed({r["id"]: o for r, o in zip(rs, outs)}, rs),
            "owner_twins_changed": [sum(norm(o) != norm(r["text"]) for r, o in twins), len(twins)], "casual_real": a["casual-real-dev"]["all"],
            "fiction": a["voice"], "casual": a["casual"], "runon_kinds_dev": a["kinds-dev"]["kinds"].get("runon")}


def table():
    out = {sy: {"known": known(sy), **{n: json.loads(Path(f"runs/rt1-scores.{n}.json").read_text(encoding="utf-8")).get(f"{sy}.mc8") for n in NEW_SETS}} for sy in SYSTEMS}
    Path("runs/rt1-table.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for sy, v in out.items():
        print(sy, json.dumps(v))


if __name__ == "__main__":
    {"table": table, "prep_base": prep_base, "run": run, "score": score}[sys.argv[1]](*sys.argv[2:])
