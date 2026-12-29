"""The Python Standard tier (everyday_t6 'ref': the flags and knobs) with
spell.FLAGS' precision parts on or off, + the masked-LM check (CHOSEN) on top, on the dev halves only: everyday dev, casual-real dev,
kinds-dev, BEA dev, CoNLL-2014, fiction and casual style. The reference is the same harness with every part off.

Sets: everyday dev, casual-real dev and kinds-dev run as everyday_flags runs everyday dev (the extension's sentence cut, document
counts, tags cached in runs/everyday-tags.<set>.json); benchmarks and style through b1.tier_with. MLM passes are reused from
everyday_mlm's caches by (source, Standard output), new ones go to runs/pf-mlm.json (torch fp32, as CHOSEN was scored).

uv run --extra models python -m nitpicky_eval.pf prep casual-real-dev        (taggers + heads once per set; then kinds-dev)
uv run --no-sync python -m nitpicky_eval.easy_merge pf                              (no_new_end self-check)
uv run --extra models python -m nitpicky_eval.pf run '["final_stop"]' [sets]   (one arm; results to runs/pf.jsonl)
uv run --extra models python -m nitpicky_eval.pf mlm                        (the pending MLM passes alone, ~3 minutes a call)
uv run --extra models python -m nitpicky_eval.pf std '["risky"]' dev RISKY_GAP=3.0   (Standard alone, for tuning a knob on dev)
"""
import json
import sys
import time
from pathlib import Path

from . import easy_merge as em
from . import everyday_flags as ef
from . import everyday_t6 as t6

PARTS = ("final_stop", "affix", "risky", "foreign")  # spell.FLAGS added by PF1
SETS = ("dev", "casual-real-dev", "kinds-dev", "bea19-dev", "conll14", "voice", "casual")
OWN = ("dev", "casual-real-dev", "kinds-dev", "test", "casual-real-test")  # test halves: once, after the decision (hash checked)
CACHE = Path("runs/pf-mlm.json")
LOG = Path("runs/pf.jsonl")
_PREP, _MLM = {}, {}


def rows_of(name):
    if name in ("v6", "v6-probe"):  # "Fresh test v6"
        from .v6 import rows
        return rows(name)
    if name == "dev":
        return [json.loads(l) for l in Path("data/everyday/dev.jsonl").read_text(encoding="utf-8").splitlines()]
    if name.startswith("casual-real-"):
        from .casual_real import rows_of as cr
        return cr(name.removeprefix("casual-real-"))
    from .everyday_kinds import rows_of as kr
    return kr(name)  # kinds-dev, or "test": the everyday test half


LABELS = Path("runs/pf-labels.json")  # new label probabilities go here, not into everyday_flags' shared file


def configure(parts):
    if "main" not in _PREP:
        _PREP["main"] = t6.setup("ref")  # clears spell's label cache: once, before the labels are loaded
        from nitpicky_model import spell
        ef.load_labels()
        if LABELS.exists():
            spell.LABEL_CACHE.update({s: (w, {int(k): {int(i): p for i, p in d.items()} for k, d in f.items()})
                                      for s, (w, f) in json.loads(LABELS.read_text(encoding="utf-8")).items()})
        ef.LABELS = LABELS
    main = _PREP["main"]
    ef.configure([f for f in t6.CONFIG["flags"] if f not in PARTS] + list(parts), t6.CONFIG["knobs"])  # the reference: none of PARTS
    return main


def prep_slices(name, budget=150, chunk=200):
    """ef.prepare's model passes (main and easy taggers, sound-alike and possessive heads) in chunks with a time budget, resumable
    (runs/pf-prep.<name>.json), so no call holds the shared laptop long; the finished caches go where prepare and the heads read them."""
    import torch

    from nitpicky_model.edits import apply_edits
    from nitpicky_model.soundalike import CACHE_TAG
    from .everyday_diagnose import EASY, MAIN, SHIPPED, VERBS, sentences
    torch.set_num_threads(6)
    texts, path = [r["text"] for r in rows_of(name)], Path(f"runs/pf-prep.{name}.json")
    got = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if got.get("texts") != texts:
        cut = sentences(texts)
        got = {"texts": texts, "cut": cut, "flat": [s for t in cut for _, s in t], "main": [], "easy": [], "sound": [], "poss": []}
    flat, t0, models = got["flat"], time.time(), {}

    def model(kind):
        if kind not in models:
            from nitpicky_model.possessive import Possessive
            from nitpicky_model.soundalike import SoundAlike
            from nitpicky_model.tagger import Tagger
            models[kind] = {"main": lambda: Tagger(MAIN, VERBS), "easy": lambda: Tagger(EASY, VERBS, max_length=128),
                            "sound": SoundAlike, "poss": Possessive}[kind]()
        m = models[kind]
        if kind in ("main", "easy"):
            return lambda xs: [apply_edits(s, sorted(e, key=lambda x: x["start"])) for s, e in
                               zip(xs, m.correct(xs, keep_confidence=SHIPPED[0], min_error_prob=SHIPPED[1]))]
        return m.candidates
    for kind in ("main", "easy", "sound", "poss"):
        while len(got[kind]) < len(flat) and time.time() - t0 < budget:
            lo = len(got[kind])
            got[kind] += model(kind)(flat[lo:lo + chunk])
            path.write_text(json.dumps(got), encoding="utf-8")
            print(f"{name} {kind}: {len(got[kind])} of {len(flat)} ({time.time() - t0:.0f} s)", flush=True)
    if any(len(got[k]) < len(flat) for k in ("main", "easy", "sound", "poss")):
        print("not finished; run again")
        return
    Path(f"runs/everyday-tags.{name}.json").write_text(json.dumps({k: got[k] for k in ("flat", "main", "easy", "texts", "cut")}), encoding="utf-8")
    Path(f"runs/soundalike-cands{CACHE_TAG}.everyday-{name}.json").write_text(json.dumps({"texts": flat, "cands": got["sound"]}), encoding="utf-8")
    Path(f"runs/possessive-cands.everyday-{name}.json").write_text(json.dumps({"texts": flat, "cands": got["poss"]}), encoding="utf-8")
    print(name, "ready")


def prep(name):
    if name not in _PREP:
        _PREP[name] = ef.prepare(rows_of(name), name)  # "dev" reuses everyday_flags' own cache
    return _PREP[name]


def standard(name, parts):
    """[(source, Standard's output)] for one of OWN."""
    configure(parts)
    return list(zip(prep(name)["texts"], ef.outputs(prep(name))))


def bench_pairs(name, parts):
    from . import b1
    from .__main__ import read_lines
    main = configure(parts)
    inputs = read_lines(Path(f"runs/{main}.{name}.filtered.input.txt"))
    return list(zip(inputs, b1.tier_with(main, name, inputs)))


def mlm_cache():
    if not _MLM:
        for f in [*Path("runs").glob("everyday-mlm.*.json")]:
            if f.name.count(".") == 2 and not any(x in f.name for x in ("12b-", "thorough-", "tier", "tune", "speed", "test")):
                got = json.loads(f.read_text(encoding="utf-8"))
                if got.get("header", {}).get("version") == 2 and got["header"]["backend"].endswith("torch fp32"):
                    _MLM.update(got["entries"])
        if CACHE.exists():
            _MLM.update(json.loads(CACHE.read_text(encoding="utf-8")))
    return _MLM


DEADLINE = [time.time() + 150]  # each call stays short (the shared laptop; a foreground call is cut at ~3 minutes)


def propose_all(todo):
    """everyday_mlm's pass on the [(src, std)] not cached yet, until DEADLINE (saved); returns those still left."""
    from . import everyday_mlm as m
    cache, new = mlm_cache(), {}
    m.mlm()[2].set_num_threads(6)
    for src, std in todo:
        k = m.key(src, std)
        if k not in cache:
            if time.time() > DEADLINE[0]:
                break
            words, gaps = m.free_spans(src, std)
            cache[k] = new[k] = m.propose(std, words, gaps, has_caps=any(c.isupper() for c in std))
    if new:
        old = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
        CACHE.write_text(json.dumps({**old, **new}), encoding="utf-8")
    left = [p for p in todo if m.key(*p) not in cache]
    Path("runs/pf-pending.json").write_text(json.dumps(left), encoding="utf-8")  # `pf mlm` works through them alone
    return left


def with_mlm(pairs, ref):
    """Standard + MLM (CHOSEN) for the arm's [(src, std)] and the reference's, as (arm, ref) outputs; None when the deadline passed
    first (run again, or `pf mlm`). The MLM is run where the two Standard outputs differ; where they agree, both get the same output
    (the cached MLM result, or Standard's when none is cached), so arm - ref is exact and the absolute '+ MLM' numbers are a floor."""
    from . import everyday_mlm as m
    left = propose_all([p for a, b in zip(pairs, ref) if a[1] != b[1] for p in (a, b)])
    if left:
        print(f"MLM: {len(left)} texts left (runs/pf-pending.json)", flush=True)
        return None
    cache = mlm_cache()
    out = lambda src, std: m.apply_decisions(std, cache[m.key(src, std)], m.CHOSEN) if m.key(src, std) in cache else std
    return [out(*p) for p in pairs], [out(*p) for p in ref]


def score(name, pairs, outs, memo):
    from .casual_real import score as cr_score
    from .everyday import score as ev_score
    from .everyday_12b import bench_score
    if name in ("dev", "kinds-dev", "test"):
        rs = rows_of(name)
        got = ev_score({r["id"]: o for r, o in zip(rs, outs)}, rs)
        return {"score": round(got["score"], 2), "fixed": round(got["fixed"], 2), "fa": round(got["false_alarm"], 2),
                "kinds": {k: round(v["fixed"] - v["false_alarm"], 2) for k, v in got["kinds"].items()}}
    if name.startswith("casual-real-"):
        rs = rows_of(name)
        got = cr_score({r["id"]: o for r, o in zip(rs, outs)}, rs)
        return {s: round(v["changed"], 2) for s, v in got.items()}
    return round(bench_score(name, [s for s, _ in pairs], outs, memo), 2)


def run(parts, sets=None):
    parts = json.loads(parts) if isinstance(parts, str) else parts
    sets = sets.split(",") if isinstance(sets, str) else sets or SETS
    configure(parts)
    n = ef.load_labels()
    memo, line = {}, {"parts": parts}
    get = lambda name, ps: standard(name, ps) if name in OWN else bench_pairs(name, ps)
    for name in sets:
        ref, pairs = get(name, []), get(name, parts)
        n = ef.save_labels(n) or ef.load_labels()
        got = with_mlm(pairs, ref)
        if got is None:
            print(f"{name}: MLM pass not finished; run again", flush=True)
            return
        arms = (("ref", [o for _, o in ref]), ("ref+mlm", got[1]), ("arm", [o for _, o in pairs]), ("arm+mlm", got[0]))
        # BEA dev's ERRANT passes are slow: only the two scores the rule reads there (a call stays under ~3 minutes)
        line[name] = {k: score(name, pairs, outs, memo) for k, outs in arms if name != "bea19-dev" or k.endswith("mlm")}
        line[name]["differ"] = sum(a[1] != b[1] for a, b in zip(pairs, ref))
        Path(f"runs/pf-out.{'+'.join(parts) or 'ref'}.{name}.json").write_text(json.dumps(
            {"ref": [o for _, o in ref], "ref+mlm": got[1], "arm": [o for _, o in pairs], "arm+mlm": got[0]}), encoding="utf-8")
        print(name, json.dumps(line[name]), flush=True)
    ef.save_labels(n)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "prep":
        prep_slices(args[0])
    elif cmd == "mlm":  # the pending MLM passes alone, until the deadline
        pending = json.loads(Path("runs/pf-pending.json").read_text(encoding="utf-8"))
        DEADLINE[0] = time.time() + 160
        print(f"MLM: {len(propose_all([tuple(p) for p in pending]))} of {len(pending)} left", flush=True)
    elif cmd == "std":  # Standard alone on one of OWN, for tuning a knob on dev: std '<parts>' dev [KNOB=value ...]
        from nitpicky_model import spell
        for kv in args[2:]:
            k, v = kv.split("=")
            setattr(spell, k, float(v))
        configure(json.loads(args[0]))
        n = ef.load_labels()
        ps = standard(args[1], json.loads(args[0]))
        ef.save_labels(n)
        print(args, json.dumps(score(args[1], ps, [o for _, o in ps], {})))
    else:
        run(*args)
