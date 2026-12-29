"""The detector (data/realword/head, training/job_realword.py) gating the masked-LM check's
real-word path, in the current Python Standard tier: SE2 main, everyday_t6.CONFIG (PF1), MLM MP1, spell.SP = SP1 (inside this
process only). Standard's outputs and MLM passes come through sp.py (its caches read; new MLM passes -> runs/rwd-mlm.json, new label
probabilities -> runs/rwd-labels.json). Detector probabilities per set -> runs/rwd-probs.<set>.json. Dev halves only, until the
one test scoring after an adoption.

uv run --extra models python -m nitpicky_eval.rwd prep <set>                 (Standard outputs, MLM and detector passes; resumable)
uv run --extra models python -m nitpicky_eval.rwd tune                       (everyday dev only -> runs/rwd-tune.json)
uv run --extra models python -m nitpicky_eval.rwd run '<knobs json>' [sets]  (reference MP1 vs MP1 + knobs -> runs/rwd.jsonl)
uv run --extra models python -m nitpicky_eval.rwd twelve '<knobs json>'      (informational: everyday_layers' 12B bundle on dev)
uv run --extra models python -m nitpicky_eval.rwd test                       (ONCE, after adoption: everyday test + casual-real-test)
"""
import itertools
import json
import sys
import time
from pathlib import Path

from . import everyday_flags as ef
from . import everyday_mlm as m
from . import sp

SETS = ("dev", "casual-real-dev", "bea19-dev", "conll14", "voice", "casual")
TESTS = ("test", "casual-real-test")
MLM, LOG = Path("runs/rwd-mlm.json"), Path("runs/rwd.jsonl")
_STD = {}


def standard(name):
    """[(source, Standard output)] with spell.SP = SP1, cached in runs/rwd-std.<set>.json."""
    from nitpicky_model import spell
    path = Path(f"runs/rwd-std.{name}.json")
    if path.exists():
        return [tuple(x) for x in json.loads(path.read_text(encoding="utf-8"))]
    if not _STD:
        sp.setup()
        ef.LABELS = Path("runs/rwd-labels.json")
        _STD[1] = 1
    got = sp.standard(name, sorted(spell.SP1))
    path.write_text(json.dumps(got), encoding="utf-8")
    return got


def props(name, budget=400):
    """{key: MLM pass} for the set's pairs (sp's caches + ours); None while some are left (run again)."""
    pairs = standard(name)
    c = sp.mlm_cache(tests=name in TESTS)
    if MLM.exists() and not c.get("_rwd"):
        c.update(json.loads(MLM.read_text(encoding="utf-8")))
        c["_rwd"] = 1
    left = [p for p in dict.fromkeys(pairs) if m.key(*p) not in c]
    new, t0 = {}, time.time()
    if left:
        m.mlm()[2].set_num_threads(6)
    for src, std in left:
        if time.time() - t0 > budget:
            break
        c[m.key(src, std)] = new[m.key(src, std)] = m.propose(std, *m.free_spans(src, std), has_caps=any(ch.isupper() for ch in std))
    if new:
        MLM.write_text(json.dumps({**(json.loads(MLM.read_text(encoding="utf-8")) if MLM.exists() else {}), **new}), encoding="utf-8")
    if len(new) < len(left):
        print(f"{name}: {len(left) - len(new)} MLM passes left; run again", flush=True)
        return None
    return {m.key(*p): c[m.key(*p)] for p in pairs}


def probs(name, budget=400):
    """{key: {"s,e": slip probability}} at every real-word item that has a candidate; None while some are left."""
    path = Path(f"runs/rwd-probs.{name}.json")
    head = {"head": m.sha(m.RW_HEAD / "model.safetensors"), "version": 2}
    got = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"header": head, "entries": {}}
    assert got["header"] == head, f"{path}: made by another detector; move it away"
    done, ps = got["entries"], props(name)
    if ps is None:
        return None
    t0 = time.time()
    m.rw_head()[2].set_num_threads(6)
    for src, std in standard(name):  # by pair, not zip with ps: ps is keyed, so twin pairs collapse and a zip would misalign
        k = m.key(src, std)
        prop = ps[k]
        if k in done:
            continue
        if time.time() - t0 > budget:
            break
        spans = [(it["s"], it["e"]) for it in prop["real"] if it["cls"] == "real" and it["cands"]]
        done[k] = {f"{s},{e}": p for (s, e), p in m.rw_probs(std, spans).items()} if spans else {}
    path.write_text(json.dumps(got), encoding="utf-8")
    left = sum(k not in done for k in ps)
    if left:
        print(f"{name}: {left} detector passes left; run again", flush=True)
        return None
    return done


def prep(name):
    print(name, "ready" if probs(name) is not None else "not ready", flush=True)


def outputs(name, knobs):
    ps, pr = props(name), probs(name)
    return [m.apply_decisions(std, m.rw_props(ps[m.key(src, std)], pr[m.key(src, std)]), {**m.DEFAULT, **knobs})
            for src, std in standard(name)]


def score(name, outs, memo):
    from .everyday import score as ev
    from .pf import rows_of, score as pf_score
    got = pf_score(name, standard(name), outs, memo)
    if name in ("dev", "test"):
        rs = rows_of(name)
        full = ev({r["id"]: o for r, o in zip(rs, outs)}, rs)
        got["realword_fixed"] = round(full["kinds"]["realword"]["fixed"], 2)
        got["realword_fa"] = round(full["kinds"]["realword"]["false_alarm"], 2)
    return got


def tune():
    """Everyday dev only: rw_gate alone, then rw_hi / rw_t on the best gates."""
    ref = score("dev", outputs("dev", m.MP1), {})
    print("ref", json.dumps(ref))
    out = []
    for gate, hi, t in itertools.product((0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5), (None, 0.3, 0.5, 0.7, 0.9), (0, 1, 2, 3, 4, 6)):
        if hi is None and t or hi is not None and hi <= gate:
            continue
        k = {**m.MP1, "rw_gate": gate, **({"rw_hi": hi, "rw_t": t} if hi is not None else {})}
        s = score("dev", outputs("dev", k), {})
        out.append((s["score"], s["realword_fixed"], {x: k[x] for x in ("rw_gate", "rw_hi", "rw_t") if x in k}, s))
    out.sort(key=lambda x: (-x[0], -x[1]))
    for sc, rf, k, s in out[:15]:
        print(f"{sc:.2f} realword {rf:.1f} FA {s['fa']:.2f}", json.dumps(k))
    Path("runs/rwd-tune.json").write_text(json.dumps({"ref": ref, "grid": out}), encoding="utf-8")


def run(knobs, sets=None):
    knobs = {**m.MP1, **(json.loads(knobs) if isinstance(knobs, str) else knobs)}
    sets = sets.split(",") if isinstance(sets, str) else sets or SETS
    line, memo = {"knobs": {x: knobs[x] for x in ("rw_gate", "rw_hi", "rw_t") if x in knobs}}, {}
    for name in sets:
        a, b = outputs(name, m.MP1), outputs(name, knobs)
        line[name] = {"ref": score(name, a, memo), "arm": score(name, b, memo), "differ": sum(x != y for x, y in zip(a, b))}
        if name == "casual-real-dev":
            from .pf import rows_of
            ch = lambda s, t: "; ".join(f"{o} -> {n}" for o, n in sp.word_edits(s, t)) or "(other)"
            rows = ["id\tref\tarm\ttext"] + [f"{r['id']}\t{ch(s, x)}\t{ch(s, y)}\t{s}" for r, (s, _), x, y in
                                             zip(rows_of(name), standard(name), a, b) if x != y]
            Path("runs/rwd-diff.casual-real-dev.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(name, json.dumps(line[name]), flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")
    return line


def twelve(knobs):
    """Informational: everyday_layers' 12B + spelling layer + MLM (CHOSEN, as S1 scored it, and MP1), with and without the knobs,
    on everyday dev. Reads the 12B bundle's MLM cache (set "12b-dev"); detector passes -> runs/rwd-probs.12b-dev.json."""
    from . import everyday_layers as el
    from .everyday import score as ev
    from .pf import rows_of
    knobs = json.loads(knobs) if isinstance(knobs, str) else knobs
    pairs = el.pairs("12b-dev")
    cache = json.loads(m.cache("12b-dev").read_text(encoding="utf-8"))["entries"]  # S1's pass, read only
    path = Path("runs/rwd-probs.12b-dev.json")
    pr = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    m.rw_head()[2].set_num_threads(6)
    for src, std in pairs:
        k = m.key(src, std)
        if k not in pr:
            spans = [(it["s"], it["e"]) for it in cache[k]["real"] if it["cls"] == "real" and it["cands"]]
            pr[k] = {f"{s},{e}": p for (s, e), p in m.rw_probs(std, spans).items()} if spans else {}
    path.write_text(json.dumps(pr), encoding="utf-8")
    rs = rows_of("dev")
    line = {"knobs": knobs}
    for base in ("CHOSEN", "MP1"):
        for arm, k in ((base, getattr(m, base)), (base + "+det", {**getattr(m, base), **knobs})):
            outs = [m.apply_decisions(std, m.rw_props(cache[m.key(src, std)], pr[m.key(src, std)]), {**m.DEFAULT, **k}) for src, std in pairs]
            got = ev({r["id"]: o for r, o in zip(rs, outs)}, rs)
            line[arm] = {"score": round(got["score"], 2), "fa": round(got["false_alarm"], 2), "realword_fixed": round(got["kinds"]["realword"]["fixed"], 2)}
            print(arm, json.dumps(line[arm]), flush=True)
    Path("runs/rwd-12b.json").write_text(json.dumps(line, indent=1), encoding="utf-8")


def test():
    """ONCE, after adoption: the everyday test half and casual-real-test (hashes checked by pf.rows_of), reference vs RWD1."""
    out = Path("runs/rwd-test.json")
    assert not out.exists(), "scored once already"
    assert hasattr(m, "RWD1"), "no adopted setting"
    for name in TESTS:
        if probs(name) is None:
            return
    line = run({k: m.RWD1[k] for k in ("rw_gate", "rw_hi", "rw_t") if k in m.RWD1}, TESTS)
    out.write_text(json.dumps(line, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"prep": prep, "tune": tune, "run": run, "twelve": twelve, "test": test}[sys.argv[1]](*sys.argv[2:])
