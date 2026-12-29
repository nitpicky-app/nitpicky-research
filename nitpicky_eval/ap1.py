"""The head (nitpicky_model/ap_head.py) in the current tiers, scored by the pass rule.

Tiers (reference = BF1's bundle files with CAP1, as nitpicky_eval/cap1.py and bf1's cap1 / cap1-b arms read them):
  a  Standard-browser            bf1 cap1-b, std, "standard"
  b  Standard + MLM + commas     bf1 cap1, std, "+mlm+commas"
  c  Thorough + MLM + commas     bf1 cap1, thorough (its heads read SE2's encoder: consolidate.setup -> everyday_t6.adopted)
  d  12B + spelling + MLM + commas  bf1 cap1, 12b (the head's edits go into its merge as the sound-alike edits would)
An arm's outputs are the reference file's, with every text where the head has an edit re-run through the tier (the head only
adds edits, so nothing else can change); files: runs/consolidate-std.<tier>.<set><suffix>.ap1-<arm>.json.

uv run --extra models python -m nitpicky_eval.ap1 calibrate [seconds]      (thresholds per arm from data/ap1/calib.jsonl; resumable)
uv run --extra models python -m nitpicky_eval.ap1 prep <set> <tier> [seconds]  (the head's candidates on the texts; resumable)
uv run --extra models python -m nitpicky_eval.ap1 std <arm|ref> <a|b|c|d> <set>
uv run --extra models python -m nitpicky_eval.ap1 mlm <arm> [seconds]
uv run --extra models python -m nitpicky_eval.ap1 score <arm|ref> <a|b|c|d> <sets>     (-> runs/ap1.json)
uv run --no-sync python -m nitpicky_eval.ap1 check
"""
import json
import sys
import time
from pathlib import Path

from nitpicky_model import ap_head

from . import bf1
from . import consolidate as c

ADOPTED = None  # AP1 switch: None = off (default until adopted), "AP" or "FW" = that arm in the tiers
HEAD = Path(ap_head.HEAD_DIR)
CANDS, CALIB, RESULT = Path("runs/ap1-cands.json"), Path("runs/ap1-calib.json"), Path("runs/ap1.json")
MLM, RW = Path("runs/ap1-mlm.json"), Path("runs/ap1-rw.json")
RATE, FLOOR = 1 / 5000, 0.5
TIERS = {"a": ("cap1-b", "std", "standard"), "b": ("cap1", "std", "+mlm+commas"), "c": ("cap1", "thorough", "+mlm+commas"),
         "d": ("cap1", "12b", "+mlm+commas")}
RULE_SETS = ("dev", "casual-real-dev", "bea19-dev", "conll14", "cweb-tune", "voice", "casual")
_head, _cands = [], {}


def head():
    if not _head:
        import torch
        torch.set_num_threads(6)
        _head.append(ap_head.APHead(head=str(HEAD)))
    return _head[0]


def cands_for(texts, budget=None, chunk=256):
    """The head's candidates (p >= FLOOR) per text, cached by text in runs/ap1-cands.json; None if the budget ran out first."""
    if not _cands and CANDS.exists():
        _cands.update(json.loads(CANDS.read_text(encoding="utf-8")))
    todo, t0 = list(dict.fromkeys(t for t in texts if t not in _cands)), time.time()
    for s in range(0, len(todo), chunk):
        if budget is not None and time.time() - t0 > float(budget):
            CANDS.write_text(json.dumps(_cands), encoding="utf-8")
            print(f"candidates: {s} of {len(todo)} new texts done; run again", flush=True)
            return None
        part = todo[s:s + chunk]
        _cands.update({t: [x for x in cs if x["p"] >= FLOOR] for t, cs in zip(part, head().candidates(part))})
    if todo:
        CANDS.write_text(json.dumps(_cands), encoding="utf-8")
    return [_cands[t] for t in texts]


def thresholds(arm):
    return json.loads((HEAD / "head.json").read_text(encoding="utf-8"))["thresholds"][arm]


def edits_for(texts, arm):
    th = thresholds(arm)
    return [ap_head.edits(cs, th, arm) for cs in cands_for(texts)]


def classes(arm):
    return [f"gap:{w}" for w in ap_head.GAP_CLASSES[1:] if ap_head.allowed(arm, "gap", w)] + [f"slot:{w}" for w in ap_head.SLOT_CLASSES]


def pick(fa, slots, arm):
    """Per class: the lowest threshold (>= FLOOR) that keeps its false alarms on the clean set within an even share of RATE x slots."""
    names = classes(arm)
    share = int(RATE * slots / len(names))
    by = {k: sorted((p for kk, p in fa if kk == k), reverse=True) for k in names}
    return {k: round(max(FLOOR, ps[share] + 1e-6) if len(ps) > share else FLOOR, 6) for k, ps in by.items()}, share


def calibrate(budget=150):
    """The head on held-out clean native sentences: every candidate there is a false alarm. Resumable; then thresholds per arm."""
    rows = [json.loads(l) for l in Path("data/ap1/calib.jsonl").read_text(encoding="utf-8").splitlines()]
    got = json.loads(CALIB.read_text(encoding="utf-8")) if CALIB.exists() else {"done": 0, "counts": {}, "fa": []}
    t0 = time.time()
    while got["done"] < len(rows) and time.time() - t0 < float(budget):
        part = rows[got["done"]:got["done"] + 256]
        for r, cs in zip(part, head().candidates([r["text"] for r in part], counts=got["counts"])):
            got["fa"] += [[f"{x['kind']}:{x['word']}", x["p"], r["source"]] for x in cs if x["p"] >= FLOOR]
        got["done"] += len(part)
        CALIB.write_text(json.dumps(got), encoding="utf-8")
    print(f"calibration: {got['done']} of {len(rows)} sentences ({time.time() - t0:.0f} s)", flush=True)
    if got["done"] < len(rows):
        return
    slots = got["counts"]["gap"] + got["counts"]["slot"]
    meta = json.loads((HEAD / "head.json").read_text(encoding="utf-8"))
    meta["thresholds"], meta["calibration"] = {}, {"sentences": len(rows), "slots": got["counts"], "rate": RATE, "floor": FLOOR}
    for arm in ("AP", "FW"):
        th, share = pick([(k, p) for k, p, _ in got["fa"]], slots, arm)
        meta["thresholds"][arm] = th
        fired = sum(1 for k, p, _ in got["fa"] if k in th and p >= th[k])
        meta["calibration"][arm] = {"classes": len(th), "false alarms allowed per class": share, "false alarms": fired,
                                    "at floor": sum(v == FLOOR for v in th.values())}
        print(arm, meta["calibration"][arm], flush=True)
    (HEAD / "head.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")


def respan():
    """Once, after the span fix (ap_head.span_edit: insertions and deletions claim the word before): the cached candidates' spans
    made again from their position (the tagger's words); kind, word and probability unchanged."""
    from .grammar import annotator
    tok = annotator().nlp.tokenizer
    got, n = json.loads(CANDS.read_text(encoding="utf-8")), 0
    for text, cs in got.items():
        if not cs:
            continue
        words = [(x.text, x.idx, x.idx + len(x.text)) for x in tok(text) if not x.is_space]
        for c_ in cs:
            if "j" not in c_:
                if c_["kind"] == "gap":
                    c_["j"] = next(j for j, w in enumerate(words) if w[1] == c_["start"])
                elif c_["word"] == "":
                    c_["j"] = next(j for j, w in enumerate(words) if w[2] == c_["end"])
                else:
                    c_["j"] = next(j for j, w in enumerate(words) if w[1] == c_["start"])
            c_.update(ap_head.span_edit(text, words, c_["kind"], c_["j"], c_["word"]))
            n += 1
    CANDS.write_text(json.dumps(got), encoding="utf-8")
    print(n, "candidates re-spanned")


def install(arm):
    """The head's edits for arm appended to the sound-alike head's in every merge that reads em.sound_edits (once per process)."""
    from . import easy_merge as em
    if getattr(em.sound_edits, "ap1", None) == arm:
        return
    orig = getattr(em.sound_edits, "ap1_orig", em.sound_edits)

    def sound(name, texts):
        return [list(g) + e for g, e in zip(orig(name, texts), edits_for(texts, arm))]
    sound.ap1, sound.ap1_orig = arm, orig
    em.sound_edits = sound


def arm_suffix(arm, tier):
    bf1.use(TIERS[tier][0])
    if arm != "ref":
        c.ARM += f".ap1-{arm}"
    return c.ARM


def texts_of(tier, name):
    """The sentences the tier hands its heads (everyday: the tier's sentence cut; benchmarks: the filtered inputs)."""
    from .__main__ import read_lines
    from .easy_merge import BASE
    if name in c.EVERYDAY:
        tag = ".thorough" if TIERS[tier][1] == "thorough" else ".se2"
        if TIERS[tier][1] == "12b":
            from .everyday_diagnose import sentences
            from .pf import rows_of
            return [s for parts in sentences([r["text"] for r in rows_of(name)]) for _, s in parts]
        return json.loads(Path(f"runs/everyday-tags.{name}{tag}.json").read_text(encoding="utf-8"))["flat"]
    return read_lines(Path(f"runs/{BASE}.{name}.filtered.input.txt"))


def prep(name, tier="b", budget=150):
    got = cands_for(texts_of(tier, name), budget)
    if got is not None:
        print(name, tier, "ready:", sum(map(bool, got)), "of", len(got), "sentences have a candidate", flush=True)


def std(arm, tier, name):
    """The arm's outputs: the reference's, with every text where the head has an edit re-run through the tier."""
    from nitpicky_model import spell
    from . import easy_merge as em
    from . import everyday_flags as ef
    _, t, _ = TIERS[tier]
    ref_suffix = arm_suffix("ref", tier)
    ref = c.pairs_of(t, name)
    if arm == "ref":
        assert ref is None, "the reference exists; never rewritten"
        return c.std(t, name)
    assert ref is not None, f"no reference outputs for {t} {name}{ref_suffix}"
    arm_suffix(arm, tier)
    if c.std_path(t, name).exists():
        print(arm, tier, name, "done")
        return
    t0, main = time.time(), c.setup(t)
    install(arm)
    n = len(spell.LABEL_CACHE)
    out = [list(p) for p in ref]
    if t == "12b":
        redo = twelve(arm, name, out)
    elif name in c.EVERYDAY:
        from .pf import rows_of
        if t == "thorough":
            c.heads_for_thorough(name)
        p = ef.prepare(rows_of(name), name + c.TAG[t])
        assert [s for s, _ in ref] == p["texts"], name
        ap = edits_for(p["flat"], arm)
        k, need, spans = 0, [], []
        for i, cut in enumerate(p["cut"]):
            spans.append((k, k + len(cut)))
            if any(ap[j] for j in range(k, k + len(cut))):
                need.append(i)
            k += len(cut)
        poss = em.possessive_edits(p["name"], p["flat"])
        pick_ = lambda key: [x for i in need for x in p[key][spans[i][0]:spans[i][1]]]
        sub = {"texts": [p["texts"][i] for i in need], "cut": [p["cut"][i] for i in need], "flat": pick_("flat"), "main": pick_("main"),
               "easy": pick_("easy"), "sound": pick_("sound"), "name": p["name"]}
        sub_poss = [x for i in need for x in poss[spans[i][0]:spans[i][1]]]
        old = em.possessive_edits
        em.possessive_edits = lambda _n, _f: sub_poss
        try:
            for i, o in zip(need, ef.outputs(sub)):
                out[i][1] = o
        finally:
            em.possessive_edits = old
        redo = len(need)
    else:
        from . import g15b
        inputs = [s for s, _ in ref]
        ap = edits_for(inputs, arm)
        need = [i for i, e in enumerate(ap) if e]
        old = em.BASE
        em.BASE = g15b.BASE = main
        em.WEAK_KINDS["on"] = True
        try:
            sound, poss = em.sound_edits(name, inputs), em.possessive_edits(name, inputs)
            base, easy = g15b.outputs(main, name), g15b.outputs(g15b.EASY, name)
            for i in need:  # g15b.tier's merge, for these sentences only
                out[i][1] = em.merge(inputs[i], base[i], easy[i], True, True, sound=sound[i], possessive=poss[i])
        finally:
            em.BASE = g15b.BASE = old
            em.WEAK_KINDS["on"] = False
        redo = len(need)
    ef.save_labels(n)
    c.std_path(t, name).write_text(json.dumps(out), encoding="utf-8")
    print(f"{arm} {tier} {name}: {redo} texts re-run, {sum(a[1] != b[1] for a, b in zip(ref, out))} outputs differ from the reference, "
          f"{time.time() - t0:.0f} s", flush=True)


def twelve(arm, name, out):
    """consolidate.twelve's pairs for the texts where the head has an edit, its edits put into the spelling layer's merge."""
    from . import easy_merge as em
    from . import everyday_12b as x
    from . import everyday_layers as el
    from .__main__ import read_lines
    from .easy_merge import BASE
    orig = em.merge
    em.merge = lambda src, base, easy, *a, **k: orig(src, base, easy, *a, **{**k, "sound": edits_for([src], arm)[0]})
    try:
        if name in ("dev", "test"):
            from .everyday_diagnose import sentences
            texts = [s for s, _ in out]
            ap = [any(edits_for([s for _, s in parts], arm)) for parts in sentences(texts)]
            need = [i for i, a in enumerate(ap) if a]
            globs = ("everyday-12b.*-*.json",) if name == "dev" else ("kinds-12b.test.*-*.json", "everyday-layers-12b-test.*.json")
            for i, r in zip(need, el.twelve_texts([texts[i] for i in need], el.answers_of(*globs))):
                out[i][1] = r[2]
        else:
            inputs, probe = (read_lines(Path(f"runs/{m}.{name}{s}.txt")) for m, s in ((BASE, ".filtered.input"), ("llm-probe-gemma4-12b", "")))
            need = [i for i, e in enumerate(edits_for(inputs, arm)) if e]
            for i in need:
                out[i][1] = el.spelled(inputs[i], x.filtered(inputs[i], x.first_line(probe[i]) or inputs[i]))
    finally:
        em.merge = orig
    return len(need)


def caches():
    """MLM / detector passes: consolidate's and MW2's (read only; MW2 made kinds-dev's), and this run's own."""
    return ({**c.read(c.MLM_CACHE), **c.read(Path("runs/mw2-mlm.json")), **c.read(MLM)},
            {**c.read(c.RW_CACHE), **c.read(Path("runs/mw2-rw.json")), **c.read(RW)})


def mlm(arm, budget=150):
    """consolidate.mlm's passes for the arm's (b)-(d) outputs (and the reference's) the caches lack, into runs/ap1-{mlm,rw}.json."""
    from . import everyday_mlm as m
    want = {}
    for a in ("ref", arm):
        for tier in "bcd":
            arm_suffix(a, tier)
            want.update({m.key(*p): p for s in c.SETS + ("test", "casual-real-test") for p in c.pairs_of(TIERS[tier][1], s) or ()})
    props, rw = caches()
    mine_p, mine_r, t0 = c.read(MLM), c.read(RW), time.time()
    left = [k for k in want if k not in props]
    if left:
        m.mlm()[2].set_num_threads(6)
    for i, k in enumerate(left):
        if time.time() - t0 > float(budget):
            break
        src, out = want[k]
        props[k] = mine_p[k] = m.propose(out, *m.free_spans(src, out), has_caps=any(ch.isupper() for ch in out))
        if i % 100 == 99:
            MLM.write_text(json.dumps(mine_p), encoding="utf-8")
    MLM.write_text(json.dumps(mine_p), encoding="utf-8")
    todo = [k for k in want if k in props and k not in rw]
    if todo and time.time() - t0 < float(budget):
        m.rw_head()[2].set_num_threads(6)
    for k in todo:
        if time.time() - t0 > float(budget):
            break
        spans = [(it["s"], it["e"]) for it in props[k]["real"] if it["cls"] == "real" and it["cands"]]
        rw[k] = mine_r[k] = {f"{s},{e}": p for (s, e), p in m.rw_probs(want[k][1], spans).items()} if spans else {}
    RW.write_text(json.dumps(mine_r), encoding="utf-8")
    print(f"MLM {sum(k not in props for k in want)} left, detector {sum(k not in rw for k in want)} left of {len(want)} ({time.time() - t0:.0f} s)")


def score(arm, tier, sets):
    """The tier's judged layer for the arm (or the reference) on sets, CAP1 as the last step (bf1.score's layers)."""
    from nitpicky_model import spell
    from . import everyday_t6 as t6
    from .everyday_others import owner_fixed
    from .pf import rows_of, score as pf_score
    _, t, layer = TIERS[tier]
    arm_suffix(arm, tier)
    t6.adopted()
    arm_suffix(arm, tier)  # adopted() leaves bf1's overrides alone; set again for clarity
    c.load_labels(bf1.LABELS)
    n = len(spell.LABEL_CACHE)
    props, rw = caches()
    got = c.read(RESULT)
    for name in sets.split(","):
        pairs = c.pairs_of(t, name)
        if pairs is None:
            print(f"{arm} {tier} {name}: no outputs")
            continue
        outs = [o for _, o in pairs]
        if layer != "standard":
            from .cs2 import apply
            outs = apply(c.with_mlm(pairs, props, rw))
        outs = c.final(t, pairs, outs)
        line = pf_score(name, pairs, outs, {})
        if name == "dev":
            rs = rows_of("dev")
            line["owner"] = owner_fixed({r["id"]: o for r, o in zip(rs, outs)}, rs)
        got.setdefault(arm, {}).setdefault(tier, {})[name] = line
        print(arm, tier, name, json.dumps(line)[:400], flush=True)
        RESULT.write_text(json.dumps(got, indent=1), encoding="utf-8")
    if len(spell.LABEL_CACHE) > n:
        bf1.LABELS.write_text(json.dumps(spell.LABEL_CACHE), encoding="utf-8")


def value(cell, name):
    return bf1.value(cell, name)


def check():
    """The pass rule in (a) and (b)."""
    got, passing = c.read(RESULT), {}
    for arm in ("AP", "FW"):
        fails = []
        for tier in "ab":
            v = {n: (value(got["ref"][tier][n], n), value(got[arm][tier][n], n)) for n in RULE_SETS
                 if n in got.get("ref", {}).get(tier, {}) and n in got.get(arm, {}).get(tier, {})}
            missing = [n for n in RULE_SETS if n not in v]
            if missing:
                fails.append(f"{tier} missing {missing}")
                continue
            d = {n: b - a for n, (a, b) in v.items()}
            gain = d["dev"] >= 0.5 - 1e-9 or (d["bea19-dev"] >= 0.5 - 1e-9 and d["dev"] >= -1e-9)
            bad = {"gain": not gain, "bea19-dev": d["bea19-dev"] < -0.5 - 1e-9, "conll14": d["conll14"] < -0.5 - 1e-9,
                   "cweb-tune": d["cweb-tune"] < -0.5 - 1e-9, "casual-real-dev": d["casual-real-dev"] > 1.0 + 1e-9,
                   "voice": v["voice"][1] > 5.0 + 1e-9, "casual": v["casual"][1] > 5.0 + 1e-9}
            print(arm, tier, {n: f"{a:.2f} -> {b:.2f}" for n, (a, b) in v.items()}, "FAIL " + str([k for k, x in bad.items() if x]) if any(bad.values()) else "ok")
            fails += [f"{tier}/{k}" for k, x in bad.items() if x]
        print(arm, "PASS" if not fails else f"FAIL {fails}")
        if not fails:
            passing[arm] = value(got[arm]["b"]["dev"], "dev") + got[arm]["b"]["bea19-dev"]
    best = max(passing, key=passing.get) if passing else None
    print("ADOPT:", best)
    return best


def test(arm):
    """ONCE, after an ADOPTED verdict, for the adopted arm: everyday test and casual-real test in (a) and (b) (pf.rows_of checks the
    SHAs)."""
    from .pf import rows_of
    assert check() == arm, "test halves only for the adopted arm"
    for name in ("test", "casual-real-test"):
        rows_of(name)
        for tier in "ab":
            std(arm, tier, name)
    mlm(arm, 10 ** 6)
    for tier in "ab":
        score("ref", tier, "test,casual-real-test")
        score(arm, tier, "test,casual-real-test")


def spot(arm, out, rows):
    """bf1.spot with the arm's outputs: (a) from the arm's browser files, (b)-(d) from its cap1 files."""
    old = bf1.arm
    bf1.arm = lambda name: (lambda s, o, k: (s + f".ap1-{arm}", o, k))(*old(name[:-len(f"+ap1-{arm}")])) if name.endswith(f"+ap1-{arm}") else old(name)
    try:
        bf1.spot(f"cap1+ap1-{arm}", out, f"cap1-b+ap1-{arm}", rows)
    finally:
        bf1.arm = old


if __name__ == "__main__":
    {"calibrate": calibrate, "respan": respan, "prep": prep, "std": std, "mlm": mlm, "score": score, "check": check, "test": test,
     "spot": spot}[sys.argv[1]](*sys.argv[2:])
