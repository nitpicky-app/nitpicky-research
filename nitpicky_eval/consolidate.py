"""Every adopted piece on at once (Python only), each tier scored once on the same sets.
A REPORT, not a decision: each piece already had its one adoption test, so nothing here is chosen or tuned. The test halves
(everyday test, casual-real test; hashes checked by pf.rows_of) are scored once for the report; kinds-test is spent (not read).

Tiers:
  ext       the shipped extension, in Python: everyday_t6 'ref' (G8 main + G25 easy, + PF1), G8's heads, SP0
  std       Standard: everyday_t6.adopted() (SE2 main, PF1, HD1's heads, SP1). Alone = Standard-browser; + the masked-LM check
            everyday_mlm.ADOPTED (RWD1) = Standard + MLM (desktop)
  thorough  G22 main with the voice guard on std's stack (HD1's heads, SP1, PF1), + the MLM (ADOPTED)
  12b       the 12B careful (saved answers; no 12B run) + std's spelling layer (SP1, PF1, SE2's context model) + the MLM (ADOPTED)
  browser   Standard-browser: std's stack with the browser's spelling precision spell.SP_BROWSER, no MLM (column a)

uv run --extra models python -m nitpicky_eval.consolidate prep std|thorough <set> [seconds]   (tags / heads a tier lacks; resumable)
uv run --extra models python -m nitpicky_eval.consolidate std <tier> <set>     (outputs -> runs/consolidate-std.<tier>.<set>.json)
uv run --extra models python -m nitpicky_eval.consolidate seed                 (copy cached MLM / detector passes for every pair)
uv run --extra models python -m nitpicky_eval.consolidate mlm [seconds]        (the passes left; resumable)
uv run --extra models python -m nitpicky_eval.consolidate score <tier> [sets]  (-> runs/consolidate.json)
uv run --no-sync python -m nitpicky_eval.consolidate table
uv run --extra models python -m nitpicky_eval.consolidate spot <out.tsv> <rows.json | text> ...   (every tier on chosen dev rows)
"""
import json
import shutil
import sys
import time
from pathlib import Path

EVERYDAY = ("dev", "test", "casual-real-dev", "casual-real-test", "kinds-dev")
BENCH = ("bea19-dev", "conll14", "cweb-tune", "gmeg-wiki-dev", "voice", "casual")
SETS = EVERYDAY + BENCH
FRESH = ("v6", "v6-probe")  # Run through the everyday path, scored by nitpicky_eval/v6.py only
TIERS = ("ext", "std", "thorough", "12b", "browser")
MLM_TIERS = ("std", "thorough", "12b")
TAG = {"ext": "", "std": ".se2", "thorough": ".thorough", "browser": ".se2"}
G22, LARGE = "data/job-gector/out/debertalarge-g22-best", "gector-ft-debertalarge-g22-e1"
MLM_CACHE, RW_CACHE, RESULT = Path("runs/consolidate-mlm.json"), Path("runs/consolidate-rw.json"), Path("runs/consolidate.json")
# Arms on this harness (nitpicky_eval/bf1.py): ARM names their output files, OVERRIDE sets spell attributes after setup (e.g.
# {"BF": {...}, "SP": {...}}), KNOBS go on top of everyday_mlm.ADOPTED, LABELS_OUT takes new label probabilities. Empty = as recorded.
ARM, OVERRIDE, KNOBS, LABELS_OUT = "", {}, {}, None
# CS2: the comma-splice pass everyday_commas.CS2 runs after the MLM in every tier
# but ext, scored as the layer "+mlm+commas" ("+mlm" stays as recorded, so earlier comparisons reproduce). False = off.
COMMAS = True
# MC8: the missing-word gap detector (nitpicky_eval/mc8.py) runs after CAP1 on the
# Standard + MLM tier only (the tier it was confirmed on), scored as the layer "+mlm+commas+mc8". False = off.
MC8 = True


def final(tier, pairs, outs):
    """easy_merge.cap_starts with the adopted parts spell.CAP1 (what everyday_t6.adopted() puts in spell.CAP; an arm's
    OVERRIDE "CAP" pins other parts, empty = as recorded before CAP1) as the last step on a tier's whole-text outputs; the extension
    tier (ext) as shipped has none."""
    from nitpicky_model import spell
    from .easy_merge import cap_starts
    parts = set() if tier == "ext" else set(OVERRIDE.get("CAP", spell.CAP1 | spell.CAP2))  # Empty until adopted
    return [cap_starts(s, o, parts) for (s, _), o in zip(pairs, outs)]


def std_path(tier, name):
    return Path(f"runs/consolidate-std.{tier}.{name}{ARM}.json")


def load_labels(path):
    from nitpicky_model import spell
    if path.exists():
        spell.LABEL_CACHE.update({s: (w, {int(k): {int(i): p for i, p in d.items()} for k, d in f.items()})
                                  for s, (w, f) in json.loads(path.read_text(encoding="utf-8")).items()})


def setup(tier):
    """The tier's stack; label probabilities: the context model's shared file read only, new ones in runs/consolidate-labels.*.json."""
    from . import easy_merge as em
    from . import everyday_flags as ef
    from . import everyday_t6 as t6
    main = t6.setup("ref") if tier == "ext" else t6.adopted(browser=tier == "browser")
    ef.load_labels()
    ef.LABELS = Path(f"runs/consolidate-labels.{'g8' if tier == 'ext' else 'se2'}.json")
    load_labels(ef.LABELS)
    if LABELS_OUT:
        load_labels(LABELS_OUT)
        ef.LABELS = LABELS_OUT
    from nitpicky_model import spell
    for name, value in OVERRIDE.items():
        setattr(spell, name, set(value))
    if tier == "thorough":  # everyday_others.thorough / everyday_layers.bases: G22 main, the voice guard on
        ef.MAIN, main = G22, LARGE
        orig = em.merge
        em.merge = lambda *a, **k: orig(*a, voice_guard=True, **k)
    return main


def heads_for_thorough(name):
    """Heads read the input sentences: Thorough's caches are std's (HD1, same sentence cut) under Thorough's name."""
    for kind in ("soundalike", "possessive"):
        src, dst = (Path(f"runs/{kind}-cands.everyday-{name}{t}.hd1.json") for t in (".se2", ".thorough"))
        if not dst.exists():
            shutil.copy(src, dst)


def prep(tier, name, budget=480):
    from . import hd1
    from . import se2_score as s2
    if tier in ("std", "browser"):
        if not Path(f"runs/everyday-tags.{name}.se2.json").exists():
            return s2.prep(name, float(budget))
        if not Path(f"runs/soundalike-cands.everyday-{name}.se2.hd1.json").exists():
            return hd1.prep(name, float(budget))
    elif tier == "thorough" and not Path(f"runs/everyday-tags.{name}.thorough.json").exists():
        return s2.prep(name, float(budget), path=G22, tag=".thorough")
    print(tier, name, "ready")


def twelve(name):
    """[(source, 12B careful + spelling layer)] from the saved answers, as S1 built them; None where no saved answers cover the set."""
    from . import everyday_12b as x
    from . import everyday_layers as el
    from .__main__ import read_lines
    from .easy_merge import BASE
    from .pf import rows_of
    if name in ("dev", "test"):
        globs = ("everyday-12b.*-*.json",) if name == "dev" else ("kinds-12b.test.*-*.json", "everyday-layers-12b-test.*.json")
        return [(r[0], r[2]) for r in el.twelve_texts([r["text"] for r in rows_of(name)], el.answers_of(*globs))]
    if name in FRESH:  # the 12B run on the test machine by nitpicky_eval/v6.py run12
        return [(r[0], r[2]) for r in el.twelve_texts([r["text"] for r in rows_of(name)], el.answers_of(f"{name}-12b.*-*.json"))]
    if name in EVERYDAY:
        return None
    inputs, probe = (read_lines(Path(f"runs/{m}.{name}{x}.txt")) for m, x in ((BASE, ".filtered.input"), ("llm-probe-gemma4-12b", "")))
    assert len(inputs) == len(probe), name
    return [(s, el.spelled(s, x.filtered(s, x.first_line(p) or s))) for s, p in zip(inputs, probe)]


def std(tier, name):
    from nitpicky_model import spell
    from . import b1
    from . import everyday_flags as ef
    from .__main__ import read_lines
    from .easy_merge import BASE
    from .pf import rows_of
    t0, main = time.time(), setup(tier)
    n = len(spell.LABEL_CACHE)
    if tier == "12b":
        pairs = twelve(name)
        if pairs is None:
            print(f"12b {name}: no saved 12B answers cover it (n/a)")
            return
    elif name in EVERYDAY + FRESH:
        if tier == "thorough":
            heads_for_thorough(name)
        p = ef.prepare(rows_of(name), name + TAG[tier])
        pairs = list(zip(p["texts"], ef.outputs(p)))
    else:
        inputs = read_lines(Path(f"runs/{BASE}.{name}.filtered.input.txt"))
        assert read_lines(Path(f"runs/{main}.{name}.filtered.input.txt")) == inputs, name
        pairs = list(zip(inputs, b1.tier_with(main, name, inputs)))
    ef.save_labels(n)
    std_path(tier, name).write_text(json.dumps(pairs), encoding="utf-8")
    print(f"{tier} {name}: {len(pairs)} outputs, {sum(a != b for a, b in pairs)} changed, {time.time() - t0:.0f} s, SP {sorted(spell.SP)}")


def pairs_of(tier, name):
    p = std_path(tier, name)
    return [tuple(x) for x in json.loads(p.read_text(encoding="utf-8"))] if p.exists() else None


def needed():
    """Every (source, output) the MLM reads: std, thorough and 12b on every set they have."""
    from . import everyday_mlm as m
    return {m.key(*p): p for t in MLM_TIERS for s in SETS + FRESH for p in pairs_of(t, s) or ()}


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def seed():
    """Cached passes copied by exact (source, output) key: everyday_mlm's caches (version 2, torch fp32; not kinds-test, spent) and the
    harnesses' flat files; detector probabilities from rwd's files (same head, version 2)."""
    from . import everyday_mlm as m
    want = needed()
    props, rw = read(MLM_CACHE), read(RW_CACHE)
    for f in sorted(Path("runs").glob("everyday-mlm.*.json")) + [Path(f"runs/{h}-mlm.json") for h in ("pf", "mp", "se2", "hd1", "sp", "rwd")]:
        if any(x in f.name for x in (".gaps.", ".head.", "kinds-test", "speed", "tune", ".result.", "test-standard")) or not f.exists():
            continue
        got = read(f)
        if "header" in got:
            h = got["header"]
            if h.get("version") != m.VERSION or not h.get("backend", "").endswith("torch fp32"):
                continue
            got = got["entries"]
        props.update({k: got[k] for k in want.keys() - props.keys() if k in got})
    head = {"head": m.sha(m.RW_HEAD / "model.safetensors"), "version": 2}
    for f in sorted(Path("runs").glob("rwd-probs.*.json")):
        got = read(f)
        if "header" in got:
            if got["header"] != head:
                continue
            got = got["entries"]
        rw.update({k: got[k] for k in want.keys() - rw.keys() if k in got})
    MLM_CACHE.write_text(json.dumps(props), encoding="utf-8")
    RW_CACHE.write_text(json.dumps(rw), encoding="utf-8")
    print(f"{len(want)} pairs: MLM {len(want.keys() & props.keys())} cached, detector {len(want.keys() & rw.keys())} cached")


def mlm(budget=480):
    """The MLM pass, then the detector, on every needed pair not cached yet, until the budget is spent (saved)."""
    from . import everyday_mlm as m
    want, props, rw, t0 = needed(), read(MLM_CACHE), read(RW_CACHE), time.time()
    left = [k for k in want if k not in props]
    if left:
        m.mlm()[2].set_num_threads(6)
    for i, k in enumerate(left):
        if time.time() - t0 > float(budget):
            break
        src, out = want[k]
        props[k] = m.propose(out, *m.free_spans(src, out), has_caps=any(c.isupper() for c in out))
        if i % 200 == 199:
            MLM_CACHE.write_text(json.dumps(props), encoding="utf-8")
    MLM_CACHE.write_text(json.dumps(props), encoding="utf-8")
    todo = [k for k in want if k in props and k not in rw]
    if todo and time.time() - t0 < float(budget):
        m.rw_head()[2].set_num_threads(6)
    for k in todo:
        if time.time() - t0 > float(budget):
            break
        spans = [(it["s"], it["e"]) for it in props[k]["real"] if it["cls"] == "real" and it["cands"]]
        rw[k] = {f"{s},{e}": p for (s, e), p in m.rw_probs(want[k][1], spans).items()} if spans else {}
    RW_CACHE.write_text(json.dumps(rw), encoding="utf-8")
    print(f"MLM {sum(k not in props for k in want)} left, detector {sum(k not in rw for k in want)} left of {len(want)} ({time.time() - t0:.0f} s)")


def with_mlm(pairs, props, rw):
    from . import everyday_mlm as m
    k = {**m.DEFAULT, **m.ADOPTED, **KNOBS}
    return [m.apply_decisions(o, m.rw_props(props[m.key(s, o)], rw[m.key(s, o)]), k) for s, o in pairs]


def score(tier, sets=None):
    from .everyday_others import owner_fixed
    from .pf import rows_of, score as pf_score
    sets = sets.split(",") if isinstance(sets, str) else sets or SETS
    props, rw = (read(MLM_CACHE), read(RW_CACHE)) if tier in MLM_TIERS else ({}, {})
    if tier in MLM_TIERS:  # the MLM's "keep" knob (BF1) reads Standard's main model
        from . import everyday_t6 as t6
        t6.adopted()
    got = read(RESULT)
    for name in sets:
        pairs = pairs_of(tier, name)
        if pairs is None:
            print(f"{tier} {name}: no outputs (n/a)")
            continue
        layers, memo, line = {"standard": [o for _, o in pairs]}, {}, {}
        if tier in MLM_TIERS:
            layers["+mlm"] = with_mlm(pairs, props, rw)
            if COMMAS:
                from .cs2 import apply
                layers["+mlm+commas"] = apply(layers["+mlm"])
        layers = {k: final(tier, pairs, v) for k, v in layers.items()}
        if MC8 and tier == "std":  # on the commas layer when CS2 is on, else (CS2 left out of the apps) on "+mlm"
            from .mc8 import stack
            layers["+mlm+commas+mc8" if COMMAS else "+mlm+mc8"] = stack(layers["+mlm+commas" if COMMAS else "+mlm"])
        for layer, outs in layers.items():
            line[layer] = pf_score(name, pairs, outs, memo)
            if name == "dev":
                rs = rows_of("dev")
                line[layer]["owner"] = owner_fixed({r["id"]: o for r, o in zip(rs, outs)}, rs)
        got.setdefault(tier, {})[name] = line
        print(tier, name, json.dumps(line), flush=True)
    RESULT.write_text(json.dumps(got, indent=1), encoding="utf-8")


def spot(out, *sources):
    """Every tier on chosen everyday-dev rows (sources: JSON lists of rows with "text", or a text per argument) -> a TSV, one line per
    row and tier plus the gold "fixed". MLM / detector passes the cache lacks are made here."""
    from . import everyday_mlm as m
    from .pf import rows_of
    by = {r["text"]: r for r in rows_of("dev")}
    texts = [x["text"] for s in sources if s.endswith(".json") for x in json.loads(Path(s).read_text(encoding="utf-8"))]
    texts += [s for s in sources if not s.endswith(".json")]
    props, rw = read(MLM_CACHE), read(RW_CACHE)
    cols = [("ext", False, "e extension today"), ("browser", False, "a Standard-browser"), ("std", True, "b Standard + MLM"),
            ("thorough", True, "c Thorough + MLM"), ("12b", True, "d 12B + spelling + MLM")]
    got = {t: dict(pairs_of(t, "dev")) for t in TIERS}
    for t, mlm_on, _ in cols:
        for x in texts if mlm_on else ():
            k, o = m.key(x, got[t][x]), got[t][x]
            if k not in props:
                props[k] = m.propose(o, *m.free_spans(x, o), has_caps=any(c.isupper() for c in o))
            if k not in rw:
                spans = [(it["s"], it["e"]) for it in props[k]["real"] if it["cls"] == "real" and it["cands"]]
                rw[k] = {f"{s},{e}": p for (s, e), p in m.rw_probs(o, spans).items()} if spans else {}
    MLM_CACHE.write_text(json.dumps(props), encoding="utf-8")
    RW_CACHE.write_text(json.dumps(rw), encoding="utf-8")
    lines = ["id\ttier\tsame as gold\ttext"]
    for x in texts:
        r = by[x]
        lines += [f"{r['id']}\tsource\t\t{x}", f"{r['id']}\tgold fixed\t\t{r['fixed']}"]
        for t, mlm_on, label in cols:
            o = final(t, [(x, None)], [with_mlm([(x, got[t][x])], props, rw)[0] if mlm_on else got[t][x]])[0]
            lines.append(f"{r['id']}\t{label}\t{'yes' if o == r['fixed'] else 'no'}\t{o}")
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(texts)} rows x {len(cols)} tiers -> {out}")


def cell(v, name):
    if v is None:
        return "n/a"
    if name in ("dev", "test"):
        return f"{v['score']:.2f}" + (f" ({v['owner'][0]}/{v['owner'][1]})" if "owner" in v else "")
    if name.startswith("casual-real"):
        return f"{v['all']:.2f}%"
    if name == "kinds-dev":
        return f"{v['kinds']['runon']:.1f} / {v['kinds']['missing']:.1f}"
    return f"{v:.2f}%" if name in ("voice", "casual") else f"{v:.2f}"


def table():
    got = read(RESULT)
    cols = [("ext", "standard", "Extension today"), ("browser", "standard", "Standard-browser"), ("std", "+mlm", "Standard + MLM"),
            ("thorough", "+mlm", "Thorough + MLM"), ("12b", "+mlm", "12B + spelling + MLM")]
    print("| Set | " + " | ".join(c[2] for c in cols) + " |\n|---|" + "---|" * len(cols))
    for name in SETS:
        print(f"| {name} | " + " | ".join(cell(got.get(t, {}).get(name, {}).get(layer), name) for t, layer, _ in cols) + " |")


def selftest():
    assert cell({"score": 52.4, "owner": [7, 11]}, "dev") == "52.40 (7/11)" and cell({"all": 22.5}, "casual-real-test") == "22.50%"
    assert cell({"kinds": {"runon": 10.04, "missing": -1.0}}, "kinds-dev") == "10.0 / -1.0" and cell(None, "voice") == "n/a"
    assert cell(3.2, "voice") == "3.20%" and cell(55.851, "bea19-dev") == "55.85"
    print("ok")


if __name__ == "__main__":
    {"prep": prep, "std": std, "seed": seed, "mlm": mlm, "score": score, "table": table, "spot": spot, "selftest": selftest}[sys.argv[1]](*sys.argv[2:])
