"""The frozen Python outputs every port task (extension JS, desktop Rust) is checked against.
CS2 (comma splices) is OFF in both tiers; SPLIT_STOPS is on (its default). DEV SETS ONLY.

  desk     desktop Standard: SE2 + G25 + HD1 heads + SP1 + BF1, MLM (everyday_mlm.ADOPTED), CAP1, MC8 stacked on "+mlm"
  browser  browser Standard: the same with spell.SP_BROWSER, MLM with everyday_mlm.BROWSER (no insert pass), CAP1, no MC8
           (the MLM passes are the torch fp32 ones, as v6.py: the apps run fp16 graphs, BM2 measured dev 56.79 vs 56.89)
  thorough desktop Thorough: consolidate.setup("thorough") = G22 main + the voice guard on Standard's stack (HD1 heads,
           SP1, BF1, SPLIT_STOPS), MLM (everyday_mlm.ADOPTED, with inserts), CAP1; no MC8 (consolidate stacks it on "std" only), no CS2.
           Everyday dev sets only (dev, casual-real-dev, kinds-dev): the G22 tags exist for those.
  12b      the 12B careful path: the cached 12B answers (runs/everyday-12b.*) through max.voice, then Standard's spelling layer
           (everyday_layers.spelled, as consolidate.setup("12b") has it), MLM (ADOPTED), CAP1, no MC8. dev only (the only everyday set with saved
           12B answers). Never runs the 12B. 

Provenance of the sentence stage (sentence_pairs): the desk tier RE-RUNS the sentence stage (cached tagger outputs), like the
browser tier (b1.tier_with for the benchmark sets), so every merge-level rule adopted since (dup, than, the sentence cut) is in it. The
older EK1 / RT1 pairs (runs/mc2-std.EK1E0.<set>.json, runs/rt1-std.e0.easy.json) are only compared against (the count that differs is printed).

uv run --extra models python -m nitpicky_eval.ship build desk|browser|thorough|12b [sets,...] [--commas] [--secs N]   (resumable; writes runs/ship*.json)
uv run --extra models python -m nitpicky_eval.ship build desk dev,casual-real-dev --sentence-only --sp0
                                                                                                         (the sentence stage with spell.SP = SP0 and BF = {}: what the apps do
                                                                                                         until SP1 / BF1 are ported; writes runs/ship.desk.<set>.sp0.sentence.json)
uv run --no-sync python -m nitpicky_eval.ship build desk dev,casual-real-dev --cap
                                                                                                         (the sentence stage + CAP1, no MLM / MC8: what the apps do until the MLM is ported;
                                                                                                         reads runs/ship.<tier>.<set>.sentence.json, writes runs/ship.<tier>.<set>.cap.json)
uv run --extra models python -m nitpicky_eval.ship build desk dev,casual-real-dev --mlm
                                                                                                         (the sentence stage + MLM + CAP1, no MC8: the "+mlm" layer; 
                                                                                                         reads the cached passes, writes runs/ship.desk.<set>.mlm.json and
                                                                                                         runs/ship.desk.<set>.mlm-only.json, the MLM's decisions before CAP1)
uv run --no-sync python -m nitpicky_eval.ship check desk|browser <set> <file.json|file.jsonl>           (prints "differ N of M")
uv run --no-sync python -m nitpicky_eval.ship table
uv run --no-sync python -m nitpicky_eval.ship selftest

runs/ship.<tier>.<set>.json           final texts (the last layer + CAP1), in the set's row order (easy: wrong texts then correct twins)
runs/ship.<tier>.<set>.sentence.json  the merged per-sentence outputs, before the MLM / CAP1 / MC8 text layers
runs/ship-scores.json                 {tier: {set: pf.score of the final texts}} (easy: fixed / partly / false_alarms)
runs/ship-layers.json                 {tier: {set: {layer: score}}}
--commas is the sanity run (CS2 on, desk): it writes only runs/ship-sanity.*.json and compares with runs/mc2-final.EK1E0T.<set>.json.
Every cache this writes is runs/ship-*; the shared ones are only read (or copied once).
"""
import copy
import hashlib
import json
import shutil
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

SETS = ("dev", "casual-real-dev", "kinds-dev", "bea19-dev", "conll14", "cweb-tune", "gmeg-wiki-dev", "voice", "casual", "easy")
EVERYDAY = ("dev", "casual-real-dev", "kinds-dev", "easy")  # sets with sentence-cut rows (tags / heads under runs/everyday-*)
SCORES, LAYERS, SANITY = Path("runs/ship-scores.json"), Path("runs/ship-layers.json"), Path("runs/ship-sanity.json")
MLM_FROM = ("runs/consolidate-mlm.json", "runs/mc2-mlm.json", "runs/ek1-mlm.json", "runs/rt1-mlm.json")  # fp32 torch passes, keyed by (source, output)
RW_FROM = ("runs/consolidate-rw.json", "runs/mc2-rw.json", "runs/ek1-rw.json", "runs/rt1-rw.json")
OWN = {"mlm": "runs/ship-mlm.json", "rw": "runs/ship-rw.json", "mc8": "runs/ship-mc8-cache.json", "cs2p": "runs/ship-cs2-props.json", "cs2j": "runs/ship-cs2-judge.json",
       "labels": "runs/ship-labels.se2.json"}
MC8_FROM = ("runs/mc8-cache.json", "runs/ek1-mc8-cache.json", "runs/rt1-mc8-cache.json")
norm = lambda s: " ".join(s.split())


TIERS = ("desk", "browser", "thorough", "12b")
TEXT_TIERS = ("thorough", "12b")  # Everyday dev sets only (see sentence_pairs)


SETUP = {"desk": "std", "browser": "browser", "thorough": "thorough", "12b": "12b"}  # consolidate.setup's tier


def ref_path(tier, name, kind=""):
    return Path(f"runs/ship.{tier}.{name}{kind}.json")


def configure(tier, commas=False):
    """The tier's switches on consolidate; returns {"layers": the layer names (the last is the shipped text), "knobs", "browser"}."""
    from . import consolidate as c
    from . import everyday_mlm as m
    from nitpicky_model import rules_new, spell
    assert tier in TIERS, tier
    rules_new.for_scoring()  # scores are made with the spelling-dialect fix off (the app default is on); saved_globals puts it back
    assert not commas or tier == "desk", "the CS2 sanity run is desk only"
    c.COMMAS, c.MC8 = commas, tier == "desk"  # consolidate stacks MC8 on "std" only: thorough and 12b have none
    c.KNOBS = dict(m.BROWSER) if tier == "browser" else {}
    layers = ["standard", "+mlm"] + (["+mlm+commas"] if commas else []) + (["+mlm+commas+mc8" if commas else "+mlm+mc8"] if tier == "desk" else [])
    return {"layers": layers, "knobs": c.KNOBS, "browser": tier == "browser", "sp": spell.SP_BROWSER if tier == "browser" else spell.SP1}


def build(tier, sets=SETS, commas=False, secs=500):
    """Reference texts for each set (resumable: caches are saved and the call stops after `secs`; run again). The tier's stack comes from consolidate.setup."""
    from nitpicky_model import spell
    from . import consolidate as c
    from . import easy_merge as em
    from . import mc8
    assert em.SPLIT_STOPS["on"], "SPLIT_STOPS is on by default"
    cfg = configure(tier, commas)
    assert c.COMMAS is commas
    t0 = time.time()
    easy_patch()
    c.LABELS_OUT = Path(OWN["labels"])  # new label probabilities go here, never into the shared consolidate-labels file
    main = c.setup(SETUP[tier])
    assert sp_matches(spell.SP, cfg["sp"]), (sorted(spell.SP), sorted(cfg["sp"]))
    own_caches()
    mc8.CACHE = Path(OWN["mc8"])
    props, rw = pass_caches()
    scores, layer_scores = read(SANITY if commas else SCORES), read(LAYERS) if not commas else {}
    for name in sets:
        pairs = sentence_pairs(tier, name, main, fresh=True)
        fill_passes(pairs, props, rw, t0 + secs)
        layers = {"standard": [o for _, o in pairs], "+mlm": c.with_mlm(pairs, props, rw)}
        if commas:
            from .cs2 import apply
            layers["+mlm+commas"] = apply(layers["+mlm"])
        layers = {k: c.final(tier, pairs, v) for k, v in layers.items()}
        if tier == "desk":
            layers[cfg["layers"][-1]] = mc8.stack(layers[cfg["layers"][-2]])
        from nitpicky_model import rules_new  # The adopted text rules are the very last step (after MC8); all off = no change
        layers = {k: [rules_new.apply_text(src, o) for (src, _), o in zip(pairs, v)] for k, v in layers.items()}
        assert list(layers) == cfg["layers"], (list(layers), cfg["layers"])
        memo = {}
        line = {k: score_set(name, pairs, v, memo) for k, v in layers.items()}
        final = layers[cfg["layers"][-1]]
        if commas:
            ref = json.loads(Path(f"runs/mc2-final.EK1E0T.{name}.json").read_text(encoding="utf-8")) if name != "easy" else easy_e0()
            line["differ_from_E0T"] = [sum(a != b for a, b in zip(ref, final)), len(final)]
        else:
            ref_path(tier, name).write_text(json.dumps(final, ensure_ascii=False), encoding="utf-8")
            ref_path(tier, name, ".sentence").write_text(json.dumps([o for _, o in pairs], ensure_ascii=False), encoding="utf-8")
            layer_scores.setdefault(tier, {})[name] = line
            LAYERS.write_text(json.dumps(layer_scores, indent=1), encoding="utf-8")
        scores.setdefault(tier, {})[name] = line if commas else line[cfg["layers"][-1]]
        (SANITY if commas else SCORES).write_text(json.dumps(scores, indent=1), encoding="utf-8")
        print(tier, name, json.dumps(scores[tier][name]), f"({time.time() - t0:.0f} s)", flush=True)


def build_sp0(tier, sets):
    """The sentence stage of the everyday sets with spell.SP = SP0 and spell.BF = {} (for apps without
    SP1 / BF1), in runs/ship.<tier>.<set>.sp0.sentence.json, the same texts as ship.<tier>.<set>.sentence.json otherwise. No text layers.
    The stamp beside it (sp0_stamp: the input texts' sha256 and row count) is what test_correct_parity checks. The globals it changes are put back."""
    from nitpicky_model import spell
    from . import consolidate as c
    from . import easy_merge as em
    from . import everyday_flags as ef
    from .pf import rows_of
    assert em.SPLIT_STOPS["on"] and tier == "desk" and set(sets) <= set(EVERYDAY) - {"easy"}, (tier, sets)
    with saved_globals():
        configure(tier)
        c.LABELS_OUT = Path(OWN["labels"])
        c.setup("std")
        spell.SP, spell.BF = set(spell.SP0), set()
        for name in sets:
            n = len(spell.LABEL_CACHE)
            p = ef.prepare(rows_of(name), name + ".se2")
            outs = ef.outputs(p)
            ef.save_labels(n)
            ref_path(tier, name, ".sp0.sentence").write_text(json.dumps(outs, ensure_ascii=False), encoding="utf-8")
            ref_path(tier, name, ".sp0.sentence.stamp").write_text(json.dumps(sp0_stamp(p["texts"])), encoding="utf-8")
            print(tier, name, "sp0 sentence stage:", len(outs), "texts,", sum(a != b for a, b in zip(p["texts"], outs)), "changed", flush=True)


def sp0_stamp(texts):
    """What an sp0 reference was built from: the row count and the sha256 of the input texts (their JSON, UTF-8)."""
    return {"rows": len(texts), "sha256": hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode("utf-8")).hexdigest()}


STALE_SP0 = "stale sp0 reference, rebuild with ship.py build desk --sentence-only --sp0"


def sp0_stale(outs_path, stamp_path, texts):
    """None when the sp0 reference at outs_path was built from these input texts (the stamp beside it, and its row count), else STALE_SP0."""
    ok = read(stamp_path) == sp0_stamp(texts) and len(read(outs_path)) == len(texts)
    return None if ok else STALE_SP0


@contextmanager
def saved_globals():
    """Puts back what configure / setup change: consolidate's module globals, everyday_flags' and easy_merge's, and spell.SP / BF, also on an error."""
    from nitpicky_model import rules_new, spell
    from . import consolidate as c
    from . import easy_merge as em
    from . import everyday_flags as ef
    mods = (c, em, ef)
    # copies, deep for dict and set globals: an in-place change (even inside a dict) must not survive the restore
    saved = [{k: copy.deepcopy(v) if isinstance(v, (dict, set)) else v for k, v in vars(m).items()} for m in mods]
    sp, bf = set(spell.SP), set(spell.BF)
    rules = dict(rules_new.RULES)
    try:
        yield
    finally:
        for m, s in zip(mods, saved):
            vars(m).update(s)
        spell.SP, spell.BF = sp, bf
        rules_new.RULES.update(rules)


def sp_matches(got, want):
    """The spelling layer's parts, both ways: SP is a set of part names, so equal sets are the same parts."""
    return set(got) == set(want)


def build_cap(tier, sets):
    """The CAP layer of the everyday sets: the frozen sentence stage with consolidate.final (CAP1) over it, and no MLM or MC8 (the apps have the text stage with CAP1 only), in runs/ship.<tier>.<set>.cap.json. The writer's texts are the tags' texts."""
    from . import consolidate as c
    from nitpicky_model import rules_new
    assert tier in ("desk", "browser") and set(sets) <= set(EVERYDAY) - {"easy"}, (tier, sets)
    configure(tier)
    for name in sets:
        texts = read(f"runs/everyday-tags.{name}.se2.json")["texts"]
        outs = read(ref_path(tier, name, ".sentence"))
        assert len(texts) == len(outs), (name, len(texts), len(outs))
        final = c.final(tier, [(t, o) for t, o in zip(texts, outs)], outs)
        final = [rules_new.apply_text(t, o) for t, o in zip(texts, final)]  # the apps' text stage ends with the text rules
        ref_path(tier, name, ".cap").write_text(json.dumps(final, ensure_ascii=False), encoding="utf-8")
        print(tier, name, "CAP layer:", len(final), "texts,", sum(a != b for a, b in zip(outs, final)), "changed by CAP1", flush=True)


def build_mlm(tier, sets):
    """The "+mlm" layer of the everyday sets from the cached MLM / detector passes (the ones `build` filled): the sentence stage's pairs with
    consolidate.with_mlm (everyday_mlm.ADOPTED; BROWSER for the browser tier) and then consolidate.final (CAP1), no MC8,
    in runs/ship.<tier>.<set>.mlm.json; the decisions alone (before CAP1) in runs/ship.<tier>.<set>.mlm-only.json. Never runs the MLM."""
    from . import consolidate as c
    from . import everyday_mlm as m
    from nitpicky_model import rules_new
    assert tier in ("desk", "browser") and set(sets) <= set(EVERYDAY) - {"easy"}, (tier, sets)
    configure(tier)
    c.LABELS_OUT = Path(OWN["labels"])
    main = c.setup("std" if tier == "desk" else "browser")
    props, rw = pass_caches()
    for name in sets:
        pairs = sentence_pairs(tier, name, main)
        assert [o for _, o in pairs] == read(ref_path(tier, name, ".sentence")), name
        left = [p for p in pairs if m.key(*p) not in props or m.key(*p) not in rw]
        assert not left, f"{name}: {len(left)} pairs have no cached MLM / detector pass (run `ship build {tier} {name}` first)"
        decided = c.with_mlm(pairs, props, rw)
        ref_path(tier, name, ".mlm-only").write_text(json.dumps(decided, ensure_ascii=False), encoding="utf-8")
        final = c.final(tier, pairs, decided)
        final = [rules_new.apply_text(s, o) for (s, _), o in zip(pairs, final)]  # the apps' text stage ends with the text rules
        ref_path(tier, name, ".mlm").write_text(json.dumps(final, ensure_ascii=False), encoding="utf-8")
        print(tier, name, "MLM layer:", len(final), "texts,", sum(a != b for (_, a), b in zip(pairs, decided)), "changed by the MLM,",
              sum(a != b for a, b in zip(decided, final)), "by CAP1", flush=True)


def read(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def easy_patch():
    from . import rt1
    rt1.patch_rows()


def easy_e0():
    return [json.loads(l)["output"] for l in Path("runs/rt1-out/easy.e0.mc8.jsonl").read_text(encoding="utf-8").splitlines()]


def own_caches():
    """The CS2 and MC8 caches this job writes: its own copies of the shared ones, made once. The CS2 pair only when CS2 is on (consolidate.COMMAS)."""
    from . import consolidate as c
    from . import cs2
    cs2_pairs = ((OWN["cs2p"], ("runs/ek1-cs2-props.json",)), (OWN["cs2j"], ("runs/ek1-cs2-judge.json",))) if c.COMMAS else ()
    for dst, srcs in (*cs2_pairs, (OWN["mc8"], None)):
        if Path(dst).exists():
            continue
        if srcs:
            shutil.copy(srcs[0], dst)
        else:  # the union of the MC8 proposal caches (keyed by text: the same text always has the same proposals)
            got = {}
            for f in MC8_FROM:
                got.update(read(f))
            Path(dst).write_text(json.dumps(got), encoding="utf-8")
    if c.COMMAS:
        cs2.PROPS, cs2.JUDGED = Path(OWN["cs2p"]), Path(OWN["cs2j"])


def pass_caches():
    """(MLM proposals, detector probabilities) read from every earlier cache (all torch fp32, version-checked on the keys) + this job's own."""
    props, rw = {}, {}
    for srcs, got in ((MLM_FROM + (OWN["mlm"],), props), (RW_FROM + (OWN["rw"],), rw)):
        for f in srcs:
            got.update(read(f))
    return props, rw


def fill_passes(pairs, props, rw, deadline):
    """The MLM pass and the detector for pairs no cache holds; saved in runs/ship-mlm.json / ship-rw.json; stops (exit 3) at the deadline."""
    from . import everyday_mlm as m
    mine_p, mine_r = read(OWN["mlm"]), read(OWN["rw"])
    left = [(s, o) for s, o in dict.fromkeys(pairs) if m.key(s, o) not in props or m.key(s, o) not in rw]
    if left:
        print(f"{len(left)} pairs need passes", flush=True)
        m.mlm()[2].set_num_threads(8)
        m.rw_head()[2].set_num_threads(8)
    for i, (s, o) in enumerate(left):
        k = m.key(s, o)
        if time.time() > deadline:
            Path(OWN["mlm"]).write_text(json.dumps(mine_p), encoding="utf-8")
            Path(OWN["rw"]).write_text(json.dumps(mine_r), encoding="utf-8")
            print(f"time limit: {len(left) - i} passes left; run again", flush=True)
            sys.exit(3)
        if k not in props:
            props[k] = mine_p[k] = m.propose(o, *m.free_spans(s, o), has_caps=any(ch.isupper() for ch in o))
        if k not in rw:
            spans = [(it["s"], it["e"]) for it in props[k]["real"] if it["cls"] == "real" and it["cands"]]
            rw[k] = mine_r[k] = {f"{a},{b}": q for (a, b), q in m.rw_probs(o, spans).items()} if spans else {}
    if left:
        Path(OWN["mlm"]).write_text(json.dumps(mine_p), encoding="utf-8")
        Path(OWN["rw"]).write_text(json.dumps(mine_r), encoding="utf-8")


STORED_DIFF = {}


def sentence_pairs(tier, name, main, fresh=False):
    """[(source, merged sentence-stage output)]. browser: made here (SP_BROWSER). desk: with fresh=True (`ship build desk`)
    made here too, from the cached tagger outputs under the desk stack (SP1), so every merge-level rule adopted since is in it (dup,
    than, the sentence cut); the older pairs are only compared against (the count that differs is printed). Without fresh, desk is the
    reader the other tools use (port_compare, test_mlm_parity, no models): E0's stored sources (runs/mc2-std.EK1E0.<set>.json,
    runs/rt1-std.e0.easy.json) with the outputs of the current runs/ship.desk.<set>.sentence.json (the stored outputs before it is first built)."""
    if tier == "desk" and not fresh:
        f = Path("runs/rt1-std.e0.easy.json" if name == "easy" else f"runs/mc2-std.EK1E0.{name}.json")
        old = [tuple(x) for x in json.loads(f.read_text(encoding="utf-8"))]
        built = read(ref_path(tier, name, ".sentence"))
        return [(a, b) for (a, _), b in zip(old, built)] if len(built) == len(old) else old
    if tier == "thorough":  # G22 + the voice guard (consolidate.setup), as consolidate.std makes them; the tags are cached by `consolidate prep thorough`
        from . import consolidate as c
        from . import everyday_flags as ef
        from .pf import rows_of
        assert name in EVERYDAY and name != "easy", f"thorough: dev sets with G22 tags only, not {name}"
        c.heads_for_thorough(name)
        from nitpicky_model import spell
        n = len(spell.LABEL_CACHE)
        p = ef.prepare(rows_of(name), name + ".thorough")
        pairs = list(zip(p["texts"], ef.outputs(p)))
        ef.save_labels(n)
        return pairs
    if tier == "12b":  # the cached 12B answers through the voice filters (max.voice): no spelling layer, as the desktop's careful path has none
        return twelve_pairs(name)
    from nitpicky_model import spell
    from . import b1
    from . import everyday_flags as ef
    from .__main__ import read_lines
    from .easy_merge import BASE
    from .pf import rows_of
    n = len(spell.LABEL_CACHE)
    if name in EVERYDAY:
        p = ef.prepare(rows_of(name), name + ".se2")
        pairs = list(zip(p["texts"], ef.outputs(p)))
    else:
        inputs = read_lines(Path(f"runs/{BASE}.{name}.filtered.input.txt"))
        assert read_lines(Path(f"runs/{main}.{name}.filtered.input.txt")) == inputs, name
        pairs = list(zip(inputs, b1.tier_with(main, name, inputs)))
    ef.save_labels(n)  # ef.LABELS is runs/ship-labels.se2.json (consolidate.LABELS_OUT)
    if tier == "desk":
        f = Path("runs/rt1-std.e0.easy.json" if name == "easy" else f"runs/mc2-std.EK1E0.{name}.json")
        old = [tuple(x) for x in json.loads(f.read_text(encoding="utf-8"))]
        assert [a for a, _ in old] == [a for a, _ in pairs], f"{name}: the re-run desk pairs have other source texts than the stored ones"
        STORED_DIFF[name] = sum(a != b for (_, a), (_, b) in zip(old, pairs))
        print(f"desk {name}: sentence stage re-run, {STORED_DIFF[name]} of {len(pairs)} outputs differ from the stored E0 pairs", flush=True)
    return pairs


def twelve_pairs(name):
    """[(writer's text, the 12B's careful sentences + Standard's spelling layer)] from the saved answers (runs/everyday-12b.*-*.json) sentence by
    sentence: consolidate.twelve = everyday_layers.twelve_texts' "careful + spelling layer" column (max.voice's filters, then easy_merge.merge with the
    spelling layer: SP1, BF1, SE2's context model). A sentence with no saved answer is left as it is, then spelled. Never runs the 12B."""
    from . import consolidate as c
    assert name == "dev", f"12b: only everyday dev has saved 12B answers, not {name}"
    return [tuple(x) for x in c.twelve(name)]


def score_set(name, pairs, outs, memo):
    if name != "easy":
        from .pf import score as pf_score
        return pf_score(name, pairs, outs, memo)
    from . import rt1
    return rt1.easy_score(rt1.easy_rows()[0], outs)


def differ(ref, got):
    assert len(ref) == len(got), f"{len(got)} texts, the reference has {len(ref)}"
    return sum(a != b for a, b in zip(ref, got)), len(ref)


def load_outputs(path):
    """A JSON list of texts, or a .jsonl with {"output": text} (or a plain string) per line."""
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith(".jsonl"):
        return [x["output"] if isinstance(x, dict) else x for x in map(json.loads, text.splitlines())]
    return json.loads(text)


def gate_failed(n, m, gate):
    """The parity bar: with --gate, more than 1 in 100 texts differing fails (at most 1 in 100 on fp32)."""
    return bool(gate) and n * 100 > m


def check(tier, name, path, gate=False):
    """Prints "differ N of M" for the file's texts against the reference runs/ship.<tier>.<name>.json (name may carry a layer, e.g. dev.sp0.sentence).
    Returns the exit status: 1 when --gate and gate_failed, else 0."""
    n, m = differ(json.loads(ref_path(tier, name).read_text(encoding="utf-8")), load_outputs(path))
    print(f"differ {n} of {m}" + ("  FAIL (the gate is 1 in 100)" if gate_failed(n, m, gate) else ""))
    return int(gate_failed(n, m, gate))


def table():
    got = read(SCORES)
    for tier, sets in got.items():
        print(tier)
        for name, v in sets.items():
            print(f"  {name:16s} {json.dumps(v)}")


def selftest():
    from . import consolidate as c
    from . import everyday_mlm as m
    from nitpicky_model import spell
    from nitpicky_model import rules_new
    assert rules_new.RULES["spelling_dialect"], "the app default is on"
    with saved_globals():
        configure("desk")
        assert rules_new.RULES["spelling_dialect"] is False, "benchmark scores are made with the spelling-dialect fix off (the build's configuration)"
    assert rules_new.RULES["spelling_dialect"], "saved_globals puts it back"
    cfg = configure("desk")
    assert c.COMMAS is False and c.MC8 and cfg["layers"] == ["standard", "+mlm", "+mlm+mc8"] and cfg["knobs"] == {} and cfg["sp"] == spell.SP1, cfg
    cfg = configure("browser")
    assert c.COMMAS is False and not c.MC8 and cfg["layers"] == ["standard", "+mlm"] and cfg["knobs"] == m.BROWSER and cfg["browser"], cfg
    assert cfg["sp"] == spell.SP_BROWSER and m.BROWSER["ins"] is False and {**m.DEFAULT, **m.ADOPTED, **c.KNOBS}["ins"] is False
    assert configure("desk", commas=True)["layers"] == ["standard", "+mlm", "+mlm+commas", "+mlm+commas+mc8"]  # the sanity run keeps consolidate's names
    for tier in TEXT_TIERS:  # Consolidate stacks MC8 on "std" only, CS2 is off
        cfg = configure(tier)
        assert c.COMMAS is False and not c.MC8 and cfg["layers"] == ["standard", "+mlm"] and cfg["knobs"] == {} and cfg["sp"] == spell.SP1, (tier, cfg)
    assert differ(["a", "b", "c"], ["a", "x", "y"]) == (2, 3) and differ([], []) == (0, 0)
    # check takes the layer name too: dev.sp0.sentence is runs/ship.desk.dev.sp0.sentence.json
    assert ref_path("desk", "dev.sp0.sentence") == Path("runs/ship.desk.dev.sp0.sentence.json")
    # --gate: exit 1 only when more than 1 in 100 texts differ
    assert not gate_failed(1, 100, True) and gate_failed(2, 100, True) and not gate_failed(2, 100, False)
    # the easy scorer is rt1's function, and gives rt1's numbers on the cached easy outputs
    from . import rt1
    real_easy, rt1.easy_score = rt1.easy_score, lambda rs, o: {"sentinel": 1}
    try:
        assert score_set("easy", [], [], {}) == {"sentinel": 1}, "score_set('easy') must call rt1.easy_score"
    finally:
        rt1.easy_score = real_easy
    assert score_set("easy", [], easy_e0(), {}) == rt1.score_easy()["e0.mc8"], "easy scorer differs from rt1's on the cached outputs"
    # own_caches copies the CS2 caches only when CS2 is on
    import tempfile
    from . import cs2
    saved_own, saved_cs2, saved_commas = dict(OWN), (cs2.PROPS, cs2.JUDGED), c.COMMAS
    with tempfile.TemporaryDirectory() as d:
        for k in ("cs2p", "cs2j", "mc8"):
            OWN[k] = str(Path(d) / Path(OWN[k]).name)
        try:
            c.COMMAS = False
            own_caches()
            assert not Path(OWN["cs2p"]).exists() and not Path(OWN["cs2j"]).exists() and Path(OWN["mc8"]).exists(), "CS2 caches copied with CS2 off"
            assert (cs2.PROPS, cs2.JUDGED) == saved_cs2, "own_caches repointed cs2 with CS2 off"
        finally:
            OWN.update(saved_own)
            cs2.PROPS, cs2.JUDGED = saved_cs2
            c.COMMAS = saved_commas
    # the SP check compares the contents of the sets
    assert sp_matches({"common", "vowelless"}, {"vowelless", "common"}) and not sp_matches({"common"}, {"vowelless"})
    # configure's switches are put back by saved_globals (the CLI and build_sp0 run under it)
    from nitpicky_model import spell
    spell.SP, spell.BF, c.MC8 = set(spell.SP1), set(), False
    before = globals_of(spell, c)
    with saved_globals():
        configure("browser")
        configure("desk", commas=True)
    assert globals_of(spell, c) == before, "configure's switches were not put back"
    # saved_globals puts spell.SP / BF back even when they are changed in place (it must save copies, not references)
    sp_before, bf_before = set(spell.SP), set(spell.BF)
    with saved_globals():
        spell.SP.clear()
        spell.BF.add("x")
    assert spell.SP == sp_before and spell.BF == bf_before, "saved_globals kept references to spell.SP / BF, not copies"
    # and the same for a dict (or set) global of the three modules, changed in place
    knobs_before = copy.deepcopy(c.KNOBS)
    with saved_globals():
        c.KNOBS["__selftest__"] = 1
        c.KNOBS.update({k: "changed" for k in list(c.KNOBS)})
    assert c.KNOBS == knobs_before and "__selftest__" not in c.KNOBS, "saved_globals kept a reference to consolidate.KNOBS, not a copy"
    # build_sp0 puts back every global it changes (c.setup is stubbed: no models are loaded here)
    before = globals_of(spell, c)
    real_setup = c.setup
    c.setup = lambda tier: None
    try:
        build_sp0("desk", ())
    finally:
        c.setup = real_setup
    assert globals_of(spell, c) == before, "build_sp0 left module globals changed"
    # the sp0 reference is stale unless its stamp matches the input texts and the row count
    with tempfile.TemporaryDirectory() as d:
        outs, stamp = Path(d) / "outs.json", Path(d) / "stamp.json"
        texts = ["a b", "c"]
        outs.write_text(json.dumps(["a b", "c"]), encoding="utf-8")
        stamp.write_text(json.dumps(sp0_stamp(texts)), encoding="utf-8")
        assert sp0_stale(outs, stamp, texts) is None
        assert sp0_stale(outs, stamp, ["a b", "d"]) and sp0_stale(outs, stamp, texts + ["e"]), "a changed input must be stale"
        outs.write_text(json.dumps(["a b", "c", "x"]), encoding="utf-8")
        assert sp0_stale(outs, stamp, texts), "a wrong row count must be stale"
        assert sp0_stale(Path(d) / "none.json", Path(d) / "none-stamp.json", texts), "a missing reference must be stale"
    # the check command stays light: a fresh process runs the CLI's check and torch is never imported (temp cwd: no real runs/ files)
    import os
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        Path(d, "runs").mkdir()
        Path(d, "runs", "ship.desk.dev.json").write_text(json.dumps(["a"]), encoding="utf-8")
        Path(d, "out.json").write_text(json.dumps(["a"]), encoding="utf-8")
        probe = ("import runpy, sys\n"
                 "sys.argv = ['ship', 'check', 'desk', 'dev', 'out.json']\n"
                 "try:\n    runpy.run_module('nitpicky_eval.ship', run_name='__main__')\n"
                 "except SystemExit:\n    pass\n"
                 "print('torch' in sys.modules)\n")
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
        run = subprocess.run([sys.executable, "-c", probe], cwd=d, env=env, capture_output=True, text=True)
    assert run.returncode == 0 and run.stdout.splitlines()[-2:] == ["differ 0 of 1", "False"], (run.returncode, run.stdout, run.stderr)
    print("ok")


def globals_of(spell, c):
    """The module globals that configure / build_sp0 / setup change, as values (for the restore check)."""
    return (set(spell.SP), set(spell.BF), c.COMMAS, c.MC8, dict(c.KNOBS), c.LABELS_OUT)


if __name__ == "__main__":
    cmd = sys.argv[1]
    # configure() sets consolidate's switches for a build; they are put back after it. Only build is wrapped: saved_globals imports torch
    # (via consolidate), and check / table must stay light.
    with saved_globals() if cmd == "build" else nullcontext():
        args = [a for a in sys.argv[2:] if not a.startswith("--")]
        opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], True) for a in sys.argv[2:] if a.startswith("--"))
        if cmd == "build" and opts.get("mlm"):
            build_mlm(args[0], tuple(args[1].split(",")) if len(args) > 1 else ("dev", "casual-real-dev"))
        elif cmd == "build" and opts.get("cap"):
            build_cap(args[0], tuple(args[1].split(",")) if len(args) > 1 else ("dev", "casual-real-dev"))
        elif cmd == "build" and opts.get("sentence-only"):
            assert opts.get("sp0"), "--sentence-only needs --sp0"
            build_sp0(args[0], tuple(args[1].split(",")) if len(args) > 1 else ("dev", "casual-real-dev"))
        elif cmd == "build":
            default = {"thorough": ("dev", "casual-real-dev", "kinds-dev"), "12b": ("dev",)}.get(args[0], SETS)
            build(args[0], tuple(args[1].split(",")) if len(args) > 1 else default, commas=bool(opts.get("commas")), secs=float(opts.get("secs", 500)))
        elif cmd == "check":
            sys.exit(check(*args, gate=bool(opts.get("gate"))))
        else:
            {"table": table, "selftest": selftest}[cmd]()
