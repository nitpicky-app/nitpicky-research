"""MC0 (miss anatomy) and MC1 (free gates), laptop CPU, dev sets only, no model is trained.

Reference = the consolidated Python Standard tier (consolidate tier std: SE2 + heads + SP1 + MLM (RWD1) + commas + CAP1), rebuilt from the
saved caches. Test halves are never read here (pf.rows_of is called with dev names only; `dev_only` asserts it).

uv run --extra models python -m nitpicky_eval.mc selftest
uv run --extra models python -m nitpicky_eval.mc mc0            -> runs/mc0.json (+ runs/mc0-judge.json)
uv run --extra models python -m nitpicky_eval.mc mc1 [arm]      -> runs/mc1.json
"""
import hashlib
import json
import sys
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

DEV_SETS = ("dev", "kinds-dev", "casual-real-dev", "bea19-dev", "conll14", "voice", "casual")
CLOSED = ("the a an to of in on for be is are was were have has had and that it not ,".split())
SE2 = "data/job-gector/out/debertabase-se2-best"
EASY = "data/job-gector/out/debertabase-g25-web3hg25-best"  # Standard's second tagger (G25, "easy" kinds); the frozen MC0 text names SE2 only
VERBS = "data/gector/verb-form-vocab.txt"
CONFUSION = ("their/there/they're, your/you're, its/it's, then/than, to/too/two, loose/lose, affect/effect, of/off, were/where/we're, whose/who's, accept/except, advice/advise, breath/breathe, buy/by/bye, hear/here, know/no/now, new/knew, passed/past, principal/principle, quiet/quite, right/write, sight/site, weather/whether, which/witch, would/wood, brake/break, capital/capitol, complement/compliment, desert/dessert, lead/led, peace/piece, plain/plane, threw/through, waist/waste, weak/week, wear/where, whole/hole, dairy/diary, fair/fare, flour/flower, for/four, hour/our, idle/idol, mail/male, meat/meet, sea/see, sun/son, tail/tale, die/dye, aloud/allowed, lay/lie, raise/rise, choose/chose, formerly/formally, later/latter, loan/lone, prey/pray, stationary/stationery, then/them, form/from, an/and, in/is, on/one, or/our, he/the, was/saw, as/at, of/or, if/is")  # "Confusion sets", frozen 4c0f6e1
TOP, P_MIN = 3, 0.05  # MC0 class 1: the gold word among the top-3 $APPEND labels at probability >= 0.05


def confusion_sets():
    """The frozen confusion list as [[word, ...], ...] (apostrophes kept)."""
    return [g.strip().lower().split("/") for g in CONFUSION.split(",")]


def confusion_pairs():
    return {tuple(sorted((a, b))) for g in confusion_sets() for a in g for b in g if a != b}


def dev_only(name):
    assert name in DEV_SETS, f"{name}: dev sets only"
    return name


def fold_of(row):
    """0 / 1 by sha1 of the document (doc, else repo, else the item id without '-ok'): an item and its twin share a fold."""
    key = row.get("doc") or row.get("repo") or row["id"].removesuffix("-ok")
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 2


def gap_of(a, b):
    """(index in a of the word before the gap (-1 = at the start), the inserted word) when b is a with exactly one word inserted."""
    ops = [op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
    if len(ops) == 1 and ops[0][0] == "insert" and ops[0][4] - ops[0][3] == 1:
        return ops[0][1] - 1, b[ops[0][3]]
    return None


def append_class(probs, gold):
    """probs {word: P($APPEND_word)} at the word before the gap -> (class, rank, p): top3 (rank <= 3 and p >= 0.05), low (has an
    $APPEND tag, outside the top-3 or under 0.05), outside (no $APPEND tag for the gold word)."""
    g = gold.lower()
    if g not in probs:
        return "outside", None, 0.0
    order = sorted(probs, key=lambda w: -probs[w])
    rank = order.index(g) + 1
    return ("top3" if rank <= TOP and probs[g] >= P_MIN else "low"), rank, probs[g]


def by_word(pr, names, floor=0.0):
    """{word: probability} from a row of label probabilities, names {label id: word}; labels that differ only in case ($APPEND_a,
    $APPEND_A) share a key and keep the larger probability (a plain dict comprehension kept the last, tiny one)."""
    out = {}
    for q, w in names.items():
        v = float(pr[q])
        if v >= floor and v > out.get(w, 0.0):
            out[w] = v
    return out


def mcnemar(b, c):
    from .rv import mcnemar_p
    return mcnemar_p(b, c)


# --- the reference tier's outputs, rebuilt from the saved caches --------------------------------------------------------------

def ensure_mlm(pairs):
    """MLM + detector passes for (source, Standard output) pairs the consolidated caches lack (16 on kinds-dev's .bf1 files), made as
    consolidate.mlm makes them and saved into the same caches."""
    from . import consolidate as c
    from . import everyday_mlm as m
    props, rw = c.read(c.MLM_CACHE), c.read(c.RW_CACHE)
    todo = {m.key(s, o): (s, o) for s, o in pairs if m.key(s, o) not in props or m.key(s, o) not in rw}
    if not todo:
        return
    for k, (src, out) in todo.items():
        if k not in props:
            props[k] = m.propose(out, *m.free_spans(src, out), has_caps=any(ch.isupper() for ch in out))
        spans = [(it["s"], it["e"]) for it in props[k]["real"] if it["cls"] == "real" and it["cands"]]
        rw[k] = {f"{a},{b}": q for (a, b), q in m.rw_probs(out, spans).items()} if spans else {}
    c.MLM_CACHE.write_text(json.dumps(props), encoding="utf-8")
    c.RW_CACHE.write_text(json.dumps(rw), encoding="utf-8")
    print(f"ensure_mlm: {len(todo)} passes added", flush=True)


def tier_outputs(tier, name):
    """(rows, pairs (source, Standard-layer output), final outputs) of a consolidated tier on a dev set (None if never saved)."""
    from . import consolidate as c
    from . import everyday_t6 as t6
    from .cs2 import apply
    from .pf import rows_of
    dev_only(name)
    from . import bf1
    bf1.use("cap1")  # the reference that scores everyday dev 57.08 (BF1 fixes + keep 0.98 + CAP1, files ".bf1"): the pre-BF1 files score 53.30
    pairs = c.pairs_of(tier, name)
    if pairs is None and tier != "std":  # thorough / 12b have .bf1 files on some sets only: the saved pre-BF1 outputs stand in (anatomy only)
        bf1.use("ref")
        pairs = c.pairs_of(tier, name)
    if pairs is None:
        return None
    if tier == "std":
        ensure_mlm(pairs)
    props, rw = c.read(c.MLM_CACHE), c.read(c.RW_CACHE)
    t6.adopted()  # the MLM's keep knob (BF1) reads Standard's main model; also sets spell.SP / CAP
    outs = [o for _, o in pairs]
    if tier in c.MLM_TIERS:
        outs = c.with_mlm(pairs, props, rw)
        if c.COMMAS:
            outs = apply(outs)
    return rows_of(name), pairs, c.final(tier, pairs, outs)


def verdicts(rows, outs, kind):
    from .github_typo import verdict
    return {r["id"]: verdict(o, r["text"], r["fixed"]) for r, o in zip(rows, outs) if r["kind"] == kind and r["text"] != r["fixed"]}


# --- MC0 ----------------------------------------------------------------------------------------------------------------------

_TAGGER = {}


def tagger(path=SE2):
    if path not in _TAGGER:
        from nitpicky_model.tagger import Tagger
        _TAGGER[path] = Tagger(path, VERBS, max_length=128 if path == EASY else 80)
    return _TAGGER[path]


def append_probs(texts, batch=32, path=SE2):
    """For each text: (words, [ {word: P($APPEND_word)} at $START, word 1, ... ]) from a tagger's full softmax (default SE2)."""
    t = tagger(path)
    cfg, torch = t.config, t.torch
    app = {i: l[len("$APPEND_"):].lower() for i, l in cfg.id2label.items() if l.startswith("$APPEND_")}
    out = []
    for s in range(0, len(texts), batch):
        chunk = texts[s:s + batch]
        words = [[w[0] for w in t.words(x)] for x in chunk]
        enc = t.tok([["$START"] + w for w in words], return_tensors="pt", max_length=cfg.max_length, padding="longest", truncation=True,
                    is_split_into_words=True, add_special_tokens=not cfg.is_official_model)
        with torch.no_grad():
            labels, _ = t.logits(enc["input_ids"], enc["attention_mask"])
            probs = torch.softmax(labels, dim=-1).cpu()
        for i, w in enumerate(words):
            ids, first = enc.word_ids(i), {}
            for j, k in enumerate(ids):
                if k is not None and k not in first:
                    first[k] = j
            out.append((w, [by_word(probs[i, first[k]], app) if k in first else {} for k in range(len(w) + 1)]))
    return out


def anatomy(rows, probs_of, path=SE2):
    """Per missing item: the tagger class of the gold word and flags. probs_of(text) -> (words, per-position probs)."""
    got = {}
    items = [r for r in rows if r["kind"] == "missing" and r["text"] != r["fixed"]]
    a_all = probs_of([r["text"] for r in items])
    t = tagger(path)
    for r, (words, pos) in zip(items, a_all):
        fixed_words = [w[0] for w in t.words(r["fixed"])]
        g = gap_of(words, fixed_words)
        if g is None:  # not a plain one-word insert (a case change plus an insert, two words): no single $APPEND tag
            got[r["id"]] = {"class": "outside", "why": "not a plain one-word insert", "gold": None, "rank": None, "p": 0.0, "closed": False}
            continue
        i, gold = g
        cls, rank, p = append_class(pos[i + 1], gold)
        got[r["id"]] = {"class": cls, "gold": gold, "rank": rank, "p": round(p, 4), "closed": gold.lower() in CLOSED, "why": ""}
    return got


def other_fix(r, out):
    """The word a system put at the item's slot when it is not the gold word (None otherwise)."""
    a, o = r["text"].split(), out.split()
    g = gap_of(a, o)
    gold = gap_of(a, r["fixed"].split())
    return g[1] if g and gold and g[1].lower().strip(".,;") != gold[1].lower().strip(".,;") and g[0] == gold[0] else None


def real_word_stage(rows, pairs, outs, props, rw):
    """Why each real-word item of everyday dev was not fixed, from the saved MLM / detector caches (everyday_mlm.apply_decisions's
    order). Returns {id: stage}."""
    from . import everyday_mlm as m
    from .github_typo import verdict
    k = m.ADOPTED
    stages = {}
    swaps = confusion_pairs()
    for r, (src, std), o in zip(rows, pairs, outs):
        if r["kind"] != "realword" or r["text"] == r["fixed"]:
            continue
        v = verdict(o, r["text"], r["fixed"])
        if v == "fixed":
            continue
        a, b = r["text"].split(), r["fixed"].split()
        ops = [op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
        slip, gold = (" ".join(a[ops[0][1]:ops[0][2]]), " ".join(b[ops[0][3]:ops[0][4]])) if len(ops) == 1 else ("", "")
        core = lambda s: "".join(ch for ch in s if ch.isalnum() or ch == "'").lower()
        sw, gw = core(slip), core(gold)
        why = ""
        if std != src:
            why = "standard changed the sentence before the MLM"
        else:
            prop = props.get(m.key(src, std))
            item = next((x for x in (prop or {"real": []})["real"] if x["w"].lower() == sw), None)
            if prop is None:
                why = "no MLM pass saved"
            elif item is None:
                why = "never looked at (not a dictionary word, skipped, or too short)"
            elif gw not in (c[0].lower() for c in item["cands"]):
                why = "gold not generated" if gw not in {c.lower() for c in m.candidates(sw)} else "gold generated, MLM prefers the written word"
            else:
                need = k["t_real"]
                p = rw.get(m.key(src, std), {}).get(f"{item['s']},{item['e']}", 0.0)
                if p < k["rw_gate"]:
                    why = "detector below 0.02"
                elif p >= k["rw_hi"]:
                    need = k["rw_t"]
                if not why:
                    ok = [(mm + k["w_ch"] * ch - item["orig"], c, d) for c, mm, d, ch, f in item["cands"]
                          if f >= k["cand_min"] and d <= k["max_d"] and len(item["w"]) >= k["min_len"] and not m.dialect_swap(item["w"], c)]
                    best = max(ok) if ok else None
                    why = ("gold cut by the candidate filters" if best is None else
                           "another candidate wins" if best[1].lower() != gw and best[0] >= need else
                           "margin below the threshold" if best[0] < need else "blocked by a precision rule (MP1 / keep)")
        stages[r["id"]] = {"stage": why, "slip": sw, "gold": gw, "in_confusion_list": tuple(sorted((sw, gw))) in swaps, "verdict": v}
    return stages


def mc0():
    from .everyday_kinds import rows_of as kinds_rows  # noqa: F401  (rows come from pf.rows_of)
    t0 = time.time()
    res = {"rule": "MC0 decision rule", "sets": {}}
    judge = []
    anat = {}
    for name in ("kinds-dev", "dev"):
        got = tier_outputs("std", name)
        rows = got[0]
        anat[name] = anatomy(rows, append_probs)
        print(name, "tagger classes", Counter(a["class"] for a in anat[name].values()), f"{time.time() - t0:.0f} s", flush=True)
    from . import consolidate as c
    props, rw = c.read(c.MLM_CACHE), c.read(c.RW_CACHE)
    for tier in ("std", "thorough", "12b"):
        for name in ("kinds-dev", "dev"):
            got = tier_outputs(tier, name)
            if got is None:
                res["sets"][f"{tier} {name}"] = "no saved outputs (not run: the 12B is never run on the test machine)"
                continue
            rows, pairs, outs = got
            v = verdicts(rows, outs, "missing")
            missed = [i for i, x in v.items() if x != "fixed"]
            by_id = {r["id"]: (r, o) for r, o in zip(rows, outs)}
            classes = Counter(anat[name][i]["class"] for i in missed)
            alt = []
            for i in missed:
                r, o = by_id[i]
                w = other_fix(r, o)
                if w:
                    alt.append(i)
                    judge.append({"id": i, "tier": tier, "set": name, "text": r["text"], "gold": r["fixed"], "proposed": o, "other_word": w})
            n = len(missed)
            res["sets"][f"{tier} {name}"] = {
                "items": len(v), "fixed": sum(x == "fixed" for x in v.values()), "missed": n,
                "verdicts": dict(Counter(v.values())),
                "class_counts": dict(classes), "class_share": {k: round(x / n, 4) for k, x in classes.items()} if n else {},
                "top3_in_closed": sum(anat[name][i]["class"] == "top3" and anat[name][i]["closed"] for i in missed),
                "gold_closed_class": sum(anat[name][i]["closed"] for i in missed),
                "changed_slot_other_word": len(alt), "changed_slot_share": round(len(alt) / n, 4) if n else 0}
            if name == "dev":
                res["sets"][f"{tier} dev real-word stages"] = (lambda st: {
                    "missed": len(st), "stages": dict(Counter(x["stage"] for x in st.values())),
                    "in_confusion_list": sum(x["in_confusion_list"] for x in st.values())})(real_word_stage(rows, pairs, outs, props, rw))
            print(tier, name, json.dumps(res["sets"][f"{tier} {name}"])[:400], flush=True)
    s = res["sets"]["std kinds-dev"]["class_share"].get("top3", 0.0)
    res["decision"] = {"s_top3_share_of_missed": s, "branch": "G arm first (s >= 25%)" if s >= 0.25 else
                       "MC1 as listed, no priority (15% <= s < 25%)" if s >= 0.15 else "G arm NOT RUN, go to MC2 (s < 15%); T and C still run"}
    res["tagger_by_item"] = anat
    Path("runs/mc0.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    Path("runs/mc0-judge.json").write_text(json.dumps(judge, indent=1), encoding="utf-8")
    print("decision:", res["decision"], f"{time.time() - t0:.0f} s")


def mc0_easy():
    """Supplementary, labelled as such: the frozen MC0 text names the SE2 tagger only, but Standard also runs G25
    ("easy"). Class of each item under G25 and under either tagger; the saved runs/mc0.json is read, not changed."""
    res, base = json.loads(Path("runs/mc0.json").read_text(encoding="utf-8")), {}
    order = {"top3": 0, "low": 1, "outside": 2}
    for name in ("kinds-dev", "dev"):
        got = tier_outputs("std", name)
        rows = got[0]
        easy = anatomy(rows, lambda texts: append_probs(texts, path=EASY), path=EASY)
        main = res["tagger_by_item"][name]
        union = {i: min((main[i], easy[i]), key=lambda x: order[x["class"]]) for i in main}
        for tier in ("std", "thorough", "12b"):
            g = tier_outputs(tier, name)
            if g is None:
                continue
            v = verdicts(g[0], g[2], "missing")
            missed = [i for i, x in v.items() if x != "fixed"]
            fixed = [i for i, x in v.items() if x == "fixed"]
            cnt = lambda src, ids: dict(Counter(src[i]["class"] for i in ids))
            base[f"{tier} {name}"] = {"missed": len(missed), "easy_only": cnt(easy, missed), "union": cnt(union, missed),
                                      "union_share_top3": round(sum(union[i]["class"] == "top3" for i in missed) / len(missed), 4),
                                      "main_on_fixed": cnt(main, fixed), "union_on_fixed": cnt(union, fixed)}
            print(tier, name, json.dumps(base[f"{tier} {name}"]), flush=True)
    Path("runs/mc0-easy.json").write_text(json.dumps(base, indent=1), encoding="utf-8")


def selftest():
    assert gap_of("I went school".split(), "I went to school".split()) == (1, "to")
    assert gap_of("went home".split(), "I went home".split()) == (-1, "I")
    assert gap_of("a b".split(), "a x y b".split()) is None and gap_of("a b".split(), "a c".split()) is None
    probs = {"the": 0.5, "a": 0.2, "to": 0.04, "of": 0.001, "in": 0.0005}
    assert append_class(probs, "The") == ("top3", 1, 0.5)
    assert append_class(probs, "to")[0] == "low" and append_class(probs, "of")[0] == "low"  # rank 3 but p < 0.05 / rank 4
    assert append_class(probs, "want") == ("outside", None, 0.0)
    assert by_word([0.1, 0.6, 0.0004, 0.3], {0: "a", 1: "a", 2: "the", 3: "to"}) == {"a": 0.6, "the": 0.0004, "to": 0.3}  # $APPEND_a / $APPEND_A
    r = {"id": "x-1", "doc": "d"}
    assert fold_of(r) == fold_of({"id": "x-1-ok", "doc": "d"}) == fold_of({"id": "z", "doc": "d"})
    assert fold_of({"id": "a-1"}) == fold_of({"id": "a-1-ok"})
    assert {fold_of({"id": str(i)}) for i in range(40)} == {0, 1}
    assert other_fix({"text": "I went school", "fixed": "I went to school"}, "I went in school") == "in"
    assert other_fix({"text": "I went school", "fixed": "I went to school"}, "I went to school") is None
    assert other_fix({"text": "I went school", "fixed": "I went to school"}, "I went school") is None
    try:
        dev_only("test")
        raise SystemExit("test half allowed")
    except AssertionError:
        pass
    print("mc selftest ok")


if __name__ == "__main__":
    {"selftest": selftest, "mc0": mc0, "mc0_easy": mc0_easy}[sys.argv[1]](*sys.argv[2:])
