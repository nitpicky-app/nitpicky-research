"""Masked-LM check: precision on real chat: precision knobs inside everyday_mlm.apply_decisions (all off in CHOSEN),
scored on top of the adopted Python Standard tier (PF1 parts on, everyday_t6.CONFIG). Only the MLM's decisions change, so Standard's
outputs are fixed: runs/mp-pairs.json is a copy of SE2's reference pairs (se2_score.pairs ref, made by the current code with
everyday_t6.CONFIG; equal to PF1's bundle outputs on every shared set). Every text gets its MLM pass (not only where arms differ), so
absolute numbers are exact. Cached passes come from pf.mlm_cache (read only); new ones go to runs/mp-mlm.json (torch fp32).

uv run --extra models python -m nitpicky_eval.mp mlm [seconds]           (the missing passes, resumable; 6 threads)
uv run --extra models python -m nitpicky_eval.mp score '<knobs json>'    (vs CHOSEN on every set -> runs/mp.jsonl; diffs to judge)
uv run --extra models python -m nitpicky_eval.mp bundle                  (the pass rule: bundle vs CHOSEN, then each part ablated)
uv run --extra models python -m nitpicky_eval.mp test                    (ONCE, after adoption: casual-real-test + everyday test)
"""
import difflib
import json
import sys
import time
from pathlib import Path

from . import everyday_mlm as m

PAIRS, CACHE, LOG = Path("runs/mp-pairs.json"), Path("runs/mp-mlm.json"), Path("runs/mp.jsonl")
SETS = ("dev", "casual-real-dev", "bea19-dev", "conll14", "voice", "casual")
TESTS = ("casual-real-test", "test")
BUNDLE = "final_stop+affix+risky+foreign"  # PF1's adopted Standard outputs on the test halves (pf-out, read at the one scoring)
_C = {}


def pairs(name):
    if name in TESTS:
        from .pf import rows_of
        rows_of(name)  # hash checked
        o = json.loads(Path(f"runs/pf-out.{BUNDLE}.{name}.json").read_text(encoding="utf-8"))["arm"]
        return [(r["text"], s) for r, s in zip(rows_of(name), o)]
    return [tuple(p) for p in json.loads(PAIRS.read_text(encoding="utf-8"))["ref"][name]]


def cache(tests=False):
    if not _C:
        from .pf import mlm_cache
        _C.update(mlm_cache())
        if CACHE.exists():
            _C.update(json.loads(CACHE.read_text(encoding="utf-8")))
    if tests and "test" not in _C.get("_loaded", ""):  # the everyday test half's own cache (CLI Standard), only at the one scoring
        got = json.loads(Path("runs/everyday-mlm.test.json").read_text(encoding="utf-8"))
        if got["header"]["version"] == m.VERSION and got["header"]["backend"].endswith("torch fp32"):
            _C.update(got["entries"])
        _C["_loaded"] = "test"
    return _C


def mlm(budget=150, sets=None):
    sets = sets.split(",") if isinstance(sets, str) else sets or SETS
    got, new, t0 = cache(any(n in TESTS for n in sets)), {}, time.time()
    left = [p for name in sets for p in dict.fromkeys(pairs(name)) if m.key(*p) not in got]
    m.mlm()[2].set_num_threads(6)
    for src, std in left:
        if time.time() - t0 > float(budget):
            break
        got[m.key(src, std)] = new[m.key(src, std)] = m.propose(std, *m.free_spans(src, std), has_caps=any(c.isupper() for c in std))
    if new:
        CACHE.write_text(json.dumps({**(json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}), **new}), encoding="utf-8")
    print(f"MLM: {len(new)} passed in {time.time() - t0:.0f} s; {len(left) - len(new)} left", flush=True)


def outs(name, knobs):
    c = cache(name in TESTS)
    return [m.apply_decisions(std, c[m.key(src, std)], knobs) for src, std in pairs(name)]


def changes(a, b):
    aw, bw = a.split(), b.split()
    return "; ".join(f"{' '.join(aw[i1:i2])} -> {' '.join(bw[j1:j2])}" for op, i1, i2, j1, j2 in
                     difflib.SequenceMatcher(None, aw, bw, autojunk=False).get_opcodes() if op != "equal")


BUNDLE_KNOBS = {x: v for x, v in m.MP1.items() if m.CHOSEN.get(x) != v}  


def bundle(sets=None):
    """The pass rule's runs in one process (one ERRANT memo): bundle vs CHOSEN, then bundle vs bundle minus each part."""
    memo = {}
    score(BUNDLE_KNOBS, sets, memo=memo)
    for part in BUNDLE_KNOBS:
        score(BUNDLE_KNOBS, sets, ref={x: v for x, v in BUNDLE_KNOBS.items() if x != part}, memo=memo)


def score(knobs, sets=None, ref=None, memo=None):
    """Knobs (json, on top of CHOSEN) vs CHOSEN (or ref) on each set; casual-real-dev messages whose output differs are written
    to runs/mp-diff.<arm>.vs.<ref>.tsv (the MLM's edits on Standard's output: ref's, arm's) for judging."""
    from .pf import score as pf_score
    k = {**m.CHOSEN, **(json.loads(knobs) if isinstance(knobs, str) else knobs)}
    r = {**m.CHOSEN, **(json.loads(ref) if isinstance(ref, str) else ref or {})}
    sets = sets.split(",") if isinstance(sets, str) else sets or SETS
    assert not [p for name in sets for p in pairs(name) if m.key(*p) not in cache(any(n in TESTS for n in sets))], "MLM pass not finished: run mp mlm"
    line = {"knobs": {x: v for x, v in k.items() if m.CHOSEN.get(x) != v}, "ref": {x: v for x, v in r.items() if m.CHOSEN.get(x) != v}}
    memo = {} if memo is None else memo
    for name in sets:
        ps = pairs(name)
        a, b = outs(name, r), outs(name, k)
        line[name] = {"ref": pf_score(name, ps, a, memo), "arm": pf_score(name, ps, b, memo), "differ": sum(x != y for x, y in zip(a, b))}
        if name == "casual-real-dev":
            from .pf import rows_of
            label = ("+".join(sorted(line["knobs"])) or "chosen") + ".vs." + ("+".join(sorted(line["ref"])) or "chosen")
            rows = ["id\tstd -> ref\tstd -> arm\ttext"] + [
                f"{row['id']}\t{changes(s, x)}\t{changes(s, y)}\t{s}" for row, (_, s), x, y in zip(rows_of(name), ps, a, b) if x != y]
            Path(f"runs/mp-diff.{label}.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(name, json.dumps(line[name]), flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")
    return line


def test():
    """ONCE, after adoption: casual-real-test and the everyday test half (hashes checked by pf.rows_of), CHOSEN vs MP1."""
    out = Path("runs/mp-test.json")
    assert not out.exists(), "scored once already"
    line = score(BUNDLE_KNOBS, TESTS)
    out.write_text(json.dumps(line, indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"mlm": mlm, "score": score, "bundle": bundle, "test": test}[cmd](*args)
