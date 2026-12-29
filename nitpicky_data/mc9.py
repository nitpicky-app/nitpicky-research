""""MC9: real human missing-word and real-word fixes" .

Real Wikipedia copyedits from the WikEd Error Corpus (CC BY-SA, cite Grundkiewicz and Junczys-Dowmunt 2014) in which
the human edit inserted a closed-class word (the, to, is, and, a comma ...) or swapped a word of MC1's frozen confusion sets. Every step is resumable
(a time budget in seconds per call) and the test machine calls stay under the 3-hour rule.

uv run --extra models python -m nitpicky_data.mc9 selftest
uv run --extra models python -m nitpicky_data.mc9 scan [seconds]      -> data/mc9/cands.jsonl   (token prefilter over the 28.6 M pairs)
uv run --extra models python -m nitpicky_data.mc9 pool                -> data/mc9/{sample,extras}.jsonl  (cleaning, filters (2) and (6), the sample cap)
uv run --extra models python -m nitpicky_data.mc9 typed [seconds]     -> data/mc9/typed.jsonl   (ERRANT types, filter (3))
uv run --extra models python -m nitpicky_data.mc9 lm [seconds]        -> data/mc9/lm.jsonl      (filter (4), SmolLM2-135M margins)
uv run --extra models python -m nitpicky_data.mc9 hidden [seconds]    -> data/mc9/{final,extras.clean}.jsonl (filter (5), SE2 tagger on the after side)
uv run --extra models python -m nitpicky_data.mc9 build               -> rows, tagged files, jobs.json, the gap detector's rows, report.json
"""
import hashlib
import html
import itertools
import json
import multiprocessing as mp
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

OUT = Path("data/mc9")
SRC = Path("data/wiked/extracted/wiked.tok")
SEED = 2013
SAMPLE_CAP, POSITIVE_CAP, COMMA_CAP, MARGIN = 150_000, 40_000, 0.15, 1.0
CLOSED = set("the a an to of in on for at with by from about into i you he she it we they is are was were be been am have has had do does did "
             "will would can could and that but or ,".split())
MTYPES = {"M:DET", "M:PREP", "M:PRON", "M:VERB", "M:VERB:TENSE", "M:VERB:FORM", "M:CONJ", "M:PART", "M:PUNCT"}
SENTENCE = re.compile(r'^["(]?[A-Z].*[.?!][")]?$')
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


# --- 1. scan: the token prefilter -----------------------------------------------------------------------------------------------

def mem():
    from nitpicky_eval.mc1 import confusion_members
    return {k: set(v) for k, v in confusion_members().items()}


def toks(line):
    """Moses tokens with the clitics re-joined (it 's -> it's, do n't -> don't); HTML entities undone."""
    if "&" in line:
        line = html.unescape(line)
    out = []
    for t in line.split():
        if out and (t == "n't" or (len(t) > 1 and t[0] == "'" and t[1:].isalpha())):
            out[-1] += t
        else:
            out.append(t)
    return out


def edits_of(a, b, members):
    """[(tag, old, new)] if token lists a -> b differ by 1-2 separate edits, each one inserted closed-class word or one confusion-set swap; else None."""
    from rapidfuzz.distance import Levenshtein
    if a == b or abs(len(a) - len(b)) > 2 or Levenshtein.distance(a, b, score_cutoff=2) > 2:
        return None
    got = []
    for op in Levenshtein.opcodes(a, b):
        if op.tag == "equal":
            continue
        if op.tag == "insert" and op.dest_end - op.dest_start == 1 and b[op.dest_start].lower() in CLOSED:
            got.append(("insert", "", b[op.dest_start]))
        elif op.tag == "replace" and op.src_end - op.src_start == 1 and op.dest_end - op.dest_start == 1:
            old, new = a[op.src_start], b[op.dest_start]
            if new.lower() in members.get(old.lower(), ()):
                got.append(("swap", old, new))
            else:
                return None
        else:
            return None
    return got if 1 <= len(got) <= 2 else None


_M = None


def check(pair):
    """Worker: (n, err bytes, cor bytes) -> a candidate dict or None."""
    global _M
    if _M is None:
        _M = mem()
    n, x, y = pair
    if x == y or abs(len(x) - len(y)) > 14:
        return None
    x, y = x.decode("utf-8", "replace"), y.decode("utf-8", "replace")
    a, b = toks(x), toks(y)
    if not (6 <= len(a) <= 60 and a[0][:1].isupper() and b[0][:1].isupper()):
        return None
    e = edits_of(a, b, _M)
    return {"n": n, "a": " ".join(a), "b": " ".join(b), "e": e} if e else None


def scan(budget="420", batch=100_000, workers=8):
    OUT.mkdir(parents=True, exist_ok=True)
    state_path = OUT / "scan.state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"line": 0, "err": 0, "cor": 0, "cands": 0, "done": False}
    if state["done"]:
        return print("scan finished:", state)
    t0 = time.time()
    with open(f"{SRC}.err", "rb") as fe, open(f"{SRC}.cor", "rb") as fc, open(OUT / "cands.jsonl", "a", encoding="utf-8") as out, mp.Pool(workers) as pool:
        fe.seek(state["err"])
        fc.seek(state["cor"])
        while time.time() - t0 < float(budget):
            xs, ys = list(itertools.islice(fe, batch)), list(itertools.islice(fc, batch))
            if not xs:
                state["done"] = True
                break
            assert len(xs) == len(ys)
            hits = [h for h in pool.imap(check, ((state["line"] + i, x, y) for i, (x, y) in enumerate(zip(xs, ys))), chunksize=2000) if h]
            out.writelines(json.dumps(h, ensure_ascii=False) + "\n" for h in hits)
            out.flush()
            state.update(line=state["line"] + len(xs), err=state["err"] + sum(map(len, xs)), cor=state["cor"] + sum(map(len, ys)), cands=state["cands"] + len(hits))
            state_path.write_text(json.dumps(state))
            print(f"{state['line']:,} lines, {state['cands']:,} candidates ({time.time() - t0:.0f} s)", flush=True)
    state_path.write_text(json.dumps(state))
    print(state)


# --- 2. pool: cleaning, filters (2) and (6) -------------------------------------------------------------------------------------

def vocab():
    return set(Path("eval_sets/rewrite_vocab.txt").read_text(encoding="utf-8").split())


def sentence_ok(t, v):
    words = t.split()
    if not (6 <= len(words) <= 50 and SENTENCE.match(t)) or sum(c.isascii() for c in t) < 0.98 * len(t):
        return False
    alpha = [w for w in WORD.findall(t)]
    if not alpha or sum(w.lower() in v or w[0].isupper() for w in alpha) < 0.7 * len(alpha):
        return False
    if re.search(r"(.)\1{3,}", t) or re.search(r"\b(?:[A-Z][a-z]+ ){4,}", t) or "http" in t or "|" in t:
        return False
    return True


def pool():
    from nitpicky_eval.everyday import key
    from nitpicky_eval.mc import tagger  # noqa: F401  (imported early so a missing model fails here, not hours later)

    from .mc2 import blocker
    from .se2 import h
    from .wiked import clean
    guard, blocked, test_site = blocker()
    v, rows, drops = vocab(), [], Counter()
    for line in open(OUT / "cands.jsonl", encoding="utf-8"):
        c = json.loads(line)
        a, b = clean(c["a"]), clean(c["b"])
        if a == b or not sentence_ok(a, v) or not sentence_ok(b, v):
            drops["sentence filter (2)"] += 1
            continue
        ka, kb = key(a), key(b)
        if not ka or not kb or ka in blocked or kb in blocked or guard.clash(a) or guard.clash(b) or h(ka) in test_site or h(kb) in test_site:
            drops["protected (6)"] += 1
            continue
        rows.append({"n": c["n"], "a": a, "b": b, "e": c["e"], "ka": ka, "kb": kb})
    pairs = {(r["a"], r["b"]) for r in rows}  # exact text: `key` drops punctuation, so a comma edit would look like its own revert
    seen, kept = set(), []
    for r in rows:
        if (r["b"], r["a"]) in pairs:
            drops["revert"] += 1
        elif r["b"] in seen:
            drops["after sentence repeated"] += 1
        else:
            seen.add(r["b"])
            kept.append(r)
    rng = random.Random(SEED)
    rng.shuffle(kept)
    # The scan found 1.25 M candidates, 57% commas and 13% swaps (62 k of them it's / its),
    # so "all swaps first" would leave no insertions. The 150,000-row sample is 20% comma insertions, 30% swaps (at most 3,000 per swap pair) and the rest other insertions.
    is_swap = lambda r: any(e[0] == "swap" for e in r["e"])
    is_comma = lambda r: not is_swap(r) and any(e[2] == "," for e in r["e"])
    swaps, per_pair = [], Counter()
    for r in (r for r in kept if is_swap(r)):
        k = next((e[1].lower(), e[2].lower()) for e in r["e"] if e[0] == "swap")
        if per_pair[k] < 3000 and len(swaps) < int(0.30 * SAMPLE_CAP):
            per_pair[k] += 1
            swaps.append(r)
    commas = [r for r in kept if is_comma(r)]
    other = [r for r in kept if not is_swap(r) and not is_comma(r)]
    sample = swaps + commas[:int(0.20 * SAMPLE_CAP)] + other[:SAMPLE_CAP - len(swaps) - min(len(commas), int(0.20 * SAMPLE_CAP))]
    rng.shuffle(sample)
    extras = other[SAMPLE_CAP - len(swaps) - min(len(commas), int(0.20 * SAMPLE_CAP)):][:30_000]  # after sides for the no-change rows only (filter (5) later): disjoint from the sample
    ins = [r for r in kept if not is_swap(r)]
    for name, rs in (("sample", sample), ("extras", extras)):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
    info = {"candidates": len(rows) + sum(drops[k] for k in ("sentence filter (2)", "protected (6)")), "after (2) and (6)": len(rows), "after revert and repeat": len(kept),
            "swap candidates": len(swaps), "insert candidates": len(ins), "sample": len(sample), "extras": len(extras), "drops": dict(drops)}
    (OUT / "pool.report.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


# --- 3. typed, lm, hidden: resumable passes --------------------------------------------------------------------------------------

def resumable(src, dst, step, budget, chunk):
    """Apply step(list of rows) -> list of rows kept to `src` in chunks, appending to `dst`; progress in dst + '.pos'."""
    rows = [json.loads(l) for l in open(OUT / src, encoding="utf-8")]
    pos_file = OUT / f"{dst}.pos"
    pos = int(pos_file.read_text()) if pos_file.exists() else 0
    t0 = time.time()
    with open(OUT / dst, "a", encoding="utf-8") as out:
        while pos < len(rows) and time.time() - t0 < float(budget):
            kept = step(rows[pos:pos + chunk])
            out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
            out.flush()
            pos = min(pos + chunk, len(rows))
            pos_file.write_text(str(pos))
            print(f"{dst}: {pos}/{len(rows)} read, {sum(1 for _ in open(OUT / dst, encoding='utf-8'))} kept ({time.time() - t0:.0f} s)", flush=True)
    print("done" if pos >= len(rows) else "more to do")


def typed_step(rows):
    """Filter (3): ERRANT's edits on (before -> after) are exactly the intended ones: one M:* edit per inserted closed-class word, one R:* edit per
    confusion-set swap."""
    from nitpicky_eval.grammar import annotator
    a, members = annotator(), MEMBERS()
    docs = list(a.nlp.pipe([x for r in rows for x in (r["a"], r["b"])], batch_size=64))
    out = []
    for r, d1, d2 in zip(rows, docs[::2], docs[1::2]):
        eds = [(e.type, e.o_str, e.c_str) for e in a.annotate(d1, d2)]
        n_ins, n_swap = sum(e[0] == "insert" for e in r["e"]), sum(e[0] == "swap" for e in r["e"])
        ms, rs = [e for e in eds if e[0].startswith("M:")], [e for e in eds if e[0].startswith("R:")]
        if (len(eds) == len(r["e"]) == len(ms) + len(rs) and len(ms) == n_ins and len(rs) == n_swap
                and all(t in MTYPES and o == "" and c.lower() in CLOSED and (t == "M:PUNCT") == (c == ",") for t, o, c in ms)
                and all(c.lower().replace("’", "'") in members.get(o.lower().replace("’", "'"), ()) for _, o, c in rs)):
            out.append(dict(r, eds=eds, types=[e[0] for e in eds]))
    return out


_MEMBERS = []


def MEMBERS():
    if not _MEMBERS:
        _MEMBERS.append(mem())
    return _MEMBERS[0]


def typed(budget="480"):
    resumable("sample.jsonl", "typed.jsonl", typed_step, budget, 640)


def lm_step(rows):
    from nitpicky_eval import mc1
    mc1.CACHE = OUT / "cache"
    mc1.CACHE.mkdir(exist_ok=True)
    lp = mc1.lm_logp([r["a"] for r in rows] + [r["b"] for r in rows], batch=32)
    n = len(rows)
    return [dict(r, margin=round(lp[n + i] - lp[i], 2)) for i, r in enumerate(rows) if lp[n + i] - lp[i] >= MARGIN]


def lm(budget="480"):
    resumable("typed.jsonl", "lm.jsonl", lm_step, budget, 4000)


def clean_after(rows, tag):
    """Filter (5): the SE2 tagger proposes nothing on the after side except case-only edits (error probability 0.5, no keep bias)."""
    from nitpicky_eval.mc import tagger
    found = tagger().correct([r["b"] for r in rows], keep_confidence=0.0, min_error_prob=0.5, batch_size=64)
    return [r for r, fixes in zip(rows, found) if all(r["b"][f["start"]:f["end"]].lower() == f["replacement"].lower() for f in fixes)]


def hidden(budget="480"):
    """Positives first (lm.jsonl -> final.raw.jsonl), then the extras' after sides (extras.jsonl -> extras.clean.jsonl)."""
    t0 = time.time()
    if not (OUT / "final.raw.jsonl.pos").exists() or int((OUT / "final.raw.jsonl.pos").read_text()) < sum(1 for _ in open(OUT / "lm.jsonl", encoding="utf-8")):
        resumable("lm.jsonl", "final.raw.jsonl", lambda rs: clean_after(rs, "p"), budget, 640)
    left = float(budget) - (time.time() - t0)
    if left > 30:
        resumable("extras.jsonl", "extras.clean.jsonl", lambda rs: clean_after(rs, "e"), left, 640)


# --- 4. build ---------------------------------------------------------------------------------------------------------------------

def half(text):
    return "dev" if int(hashlib.sha1(text.encode()).hexdigest(), 16) % 10 == 0 else "train"


def classes(r):
    """MC2-style class of each ERRANT edit of a row: DET / PREP / PRON / VERB / CONJ / COMMA by the inserted word, SWAP for a replacement."""
    from .mc2 import CLASSES
    out = []
    for t, o, c in r["eds"]:
        if t.startswith("R:"):
            out.append("SWAP")
        else:
            out.append(next((k for k, (words, _) in CLASSES.items() if c.lower() in words.split()), "OTHER"))
    return out


def mc2_row(r):
    ops = [{"op": "swap" if k == "SWAP" else "delete", "class": k, "word": c} for k, (_, _, c) in zip(classes(r), r["eds"])]
    return {"input": r["a"], "target": r["b"], "ops": ops, "source": "wiked", "types": r["types"], "margin": r["margin"]}


def final_rows():
    """final.raw.jsonl with the comma cap (<= 15% of the insertion positives) and the positive cap applied by seeded draws."""
    rows = [json.loads(l) for l in open(OUT / "final.raw.jsonl", encoding="utf-8")]
    rng = random.Random(SEED)
    rng.shuffle(rows)
    comma = [r for r in rows if "COMMA" in classes(r)]
    other = [r for r in rows if "COMMA" not in classes(r)]
    ins_n = sum(1 for r in other if any(c not in ("SWAP",) for c in classes(r)))
    comma = comma[:int(COMMA_CAP / (1 - COMMA_CAP) * ins_n)]
    rows = comma + other
    rng.shuffle(rows)
    return rows[:POSITIVE_CAP]


def build():
    import shutil

    from nitpicky_eval.grammar import annotator
    from . import mc2, mc8
    from .mc2 import TOKEN, TOKEN_LOWER
    pos = final_rows()
    mm = mem()
    rows = {"train": [], "dev": []}
    for r in pos:
        rows[half(r["b"])].append(mc2_row(r))
    ex = [json.loads(l) for l in open(OUT / "extras.clean.jsonl", encoding="utf-8")]
    used = {r["b"] for r in pos}
    pool_nc = [r["b"] for r in pos] + [r["b"] for r in ex if r["b"] not in used]  # positives' after sides first (the minimal pair), then the extras
    mc2_nc = [json.loads(l) for f in ("rows.s1.jsonl", "rows.s1.casual.jsonl") for l in open(Path("data/mc2") / f, encoding="utf-8")]
    mc2_nc = [r for r in mc2_nc if not r["ops"]]
    rng = random.Random(SEED)
    rng.shuffle(mc2_nc)
    has = lambda t: any(TOKEN_LOWER(m_) in mm for m_ in TOKEN.findall(t))
    report = {"positives": len(pos), "by_half": {k: len(v) for k, v in rows.items()}}
    for name in ("train", "dev"):
        p = rows[name]
        n_nc = round(len(p) * 0.72 / 0.28)
        wk = [{"input": t, "target": t, "ops": [], "source": "wiked-after"} for t in pool_nc if half(t) == name]
        # at least 20% of the WikEd no-change rows hold a confusion-set word (MC2's negatives)
        wk.sort(key=lambda r: not has(r["input"]))
        n_w = n_nc if name == "dev" else n_nc // 2
        take_w = wk[:n_w]
        rng.shuffle(take_w)
        # MC2's rows are casual / other hosts: for dev only the MC2 dev rows' own no-change rows are read later by the tuner; here train only
        take_c = mc2_nc[:n_nc - len(take_w)] if name == "train" else []
        allr = rows[name] + take_w + take_c
        rng.shuffle(allr)
        rows[name] = allr
        ch = [r for r in allr if r["ops"]]
        report[name] = {"rows": len(allr), "corrupted": len(ch), "no_change": len(allr) - len(ch), "no_change_share": round(1 - len(ch) / len(allr), 4),
                        "wiked_no_change": len(take_w), "mc2_no_change": len(take_c), "no_change_with_confusion_word": sum(has(r["input"]) for r in allr if not r["ops"]),
                        "by_op": dict(Counter(o["op"] for r in ch for o in r["ops"])), "by_class": dict(Counter(o["class"] for r in ch for o in r["ops"])),
                        "by_errant_type": dict(Counter(t for r in ch for t in r["types"])), "mean_margin": round(sum(r["margin"] for r in ch) / max(len(ch), 1), 2),
                        "two_edit_rows": sum(len(r["ops"]) == 2 for r in ch)}
        (OUT / f"rows.{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in allr), encoding="utf-8")
    # the tagger's stage-1 file
    nlp = annotator().nlp
    launch = Path("data/job-mc9")
    shutil.rmtree(launch, ignore_errors=True)
    launch.mkdir(parents=True)
    mc2.OUT = OUT
    lines = mc2.tag_parallel(rows["train"], "mc9-s1", nlp)
    random.Random(SEED).shuffle(lines)
    (launch / "mc9.s1.tagged").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report["tagged"] = {"rows": len(lines), "all_keep": sum(all(t.endswith("SEPL|||SEPR$KEEP") for t in l.split()) for l in lines)}
    jobs = [{"name": "mc9-s1", "base": "gotutiyan/gector-deberta-base-5k", "train": "mc9.s1.tagged", "seed": 10, "epochs": 2, "intermediate": True},
            {"name": "mc9", "base": "mc9-s1-best", "train": "s2.mixed.tagged", "seed": 10, "epochs": 2}]
    (launch / "jobs.json").write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    # arm D's rows: MC8's own rows + MC9's, in MC8's format
    gap = OUT / "gap"
    gap.mkdir(exist_ok=True)
    meta = {}
    for name in ("train", "dev"):
        mine, dropped = [], Counter()
        for r in rows[name]:
            slips, ignore, why = mc8.label_row(r)
            if slips is None:
                dropped[why] += 1
                continue
            mine.append({"text": r["input"], "slips": slips, "ignore": ignore, "source": r["source"]})
        old = [json.loads(l) for l in open(Path("data/mc8") / f"{name}.jsonl", encoding="utf-8")]
        allg = old + mine
        random.Random(SEED + 1).shuffle(allg)
        (gap / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in allg), encoding="utf-8")
        meta[name] = {"rows": len(allg), "mc8_rows": len(old), "mc9_rows": len(mine), "mc9_dropped": dict(dropped), "mc9_positive_words": sum(len(r["slips"]) for r in mine),
                      "mc9_ignored_words": sum(len(r["ignore"]) for r in mine)}
    (gap / "meta.json").write_text(json.dumps(meta, indent=1))
    report["gap"] = meta
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def selftest():
    m = {"their": {"there", "they're"}, "there": {"their", "they're"}}
    t = lambda s: toks(s)
    assert t("It &apos;s fine , do n't go .") == ["It's", "fine", ",", "don't", "go", "."]
    assert edits_of(t("He went to store ."), t("He went to the store ."), m) == [("insert", "", "the")]
    assert edits_of(t("He went to the store ."), t("He went to store ."), m) is None  # a deletion is not a missing word
    assert edits_of(t("Their is a dog ."), t("There is a dog ."), m) == [("swap", "Their", "There")]
    assert edits_of(t("He went to store ."), t("He went to the shop ."), m) is None
    assert edits_of(t("He went to store and sat down ."), t("He went to the store and then sat down ."), m) is None  # 'then' is not closed-class
    assert len(edits_of(t("He went to store and sat in car ."), t("He went to the store and sat in the car ."), m)) == 2
    assert edits_of(t("Go home now ."), t("go home now ."), m) is None  # a case change is another edit
    assert edits_of(t("I like cats dogs ."), t("I like cats , dogs ."), m) == [("insert", "", ",")]
    v = vocab()
    assert sentence_ok("He went to the old store on Monday.", v) and not sentence_ok("he went to the store", v) and not sentence_ok("Aaaaaaa went to the store.", v)
    assert half("x") == half("x") and {half(str(i)) for i in range(100)} == {"train", "dev"}
    print("mc9 selftest ok")


if __name__ == "__main__":
    {"selftest": selftest, "scan": scan, "pool": pool, "typed": typed, "lm": lm, "hidden": hidden, "build": build}[sys.argv[1]](*sys.argv[2:])
