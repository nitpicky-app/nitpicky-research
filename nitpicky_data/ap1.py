"""Training and calibration data for the article/preposition slot head (nitpicky_model/ap_head.py).

measure  single-word V_FW edits on FCE train (minus everyday's 318 held-out essays) and W&I train M2: per-word error rates and
         confusions (corruption weights), and the real rows (each sentence's other edits applied)  -> data/ap1/measure.json, real.jsonl
hosts    clean native text: EG1's 100,000 hosts (already deduped against every evaluated set), C4_200M clean web targets and
         Wikinews train-split sentences, deduped (everyday_data.Guard + EG1's protected())  -> data/ap1/hosts.jsonl
calib    held-out clean native sentences for the thresholds: Wikinews (not hosts), Tatoeba (not hosts, not the casual test),
         Gutenberg fiction (not the fiction test)  -> data/ap1/calib.jsonl
gen      hosts tokenized as the tagger does, ~20% corrupted (one op, sometimes two) by the measured weights, + real rows; 2% dev
         -> data/ap1/{train,dev}.jsonl, meta.json (the dataset your-name/nitpicky-ap-data)

Rows: {"tokens": [...], "gap": {j: word missing before token j}, "slot": {j: the V_AP word that belongs at token j ("" = delete)}};
unlisted gaps are "", unlisted V_AP tokens are right as they are.

uv run --extra models python -m nitpicky_data.ap1 measure|hosts|calib|gen|selftest
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from nitpicky_model.ap_head import AP, AP_SET, FW_EXTRA, GAP_CLASSES, SLOT_CLASSES

OUT = Path("data/ap1")
FW_SET = AP_SET | set(FW_EXTRA)
HOSTS = {"c4": 100_000, "wikinews": 50_000}  # + EG1's 100,000
CALIB = {"wikinews": 10_000, "tatoeba": 10_000, "fiction": 10_000}
CORRUPT = 0.20  # share of host sentences corrupted (design: most rows untouched)
TWO = 0.2  # of those, the share with two ops


def scope(orig, fix):
    """(kind, position-relative label) for a single-word edit the head can express, else None: M: missing V_FW word -> ("gap", c);
    U: extra V_AP word -> ("slot", ""); R: V_AP -> V_AP -> ("slot", c)."""
    if len(orig) > 1 or len(fix) > 1 or not (orig or fix):
        return None
    o, c = (orig[0].lower() if orig else ""), (fix[0].lower() if fix else "")
    if o == c:
        return None
    if not o and c in FW_SET:
        return ("gap", c)
    if o in AP_SET and (c == "" or c in AP_SET):
        return ("slot", c)
    return None


def m2_blocks(path, held=None):
    from nitpicky_eval.everyday import fce_essay_ids
    blocks = path.read_text(encoding="utf-8").strip().split("\n\n")
    essays = fce_essay_ids(path) if held is not None else [None] * len(blocks)
    for essay, block in zip(essays, blocks):
        if held is not None and (essay is None or f"fce:{essay}" in held):
            continue
        lines = block.split("\n")
        toks = lines[0][2:].split()
        edits = []
        for a in lines[1:]:
            span, kind, fix, *_, who = a[2:].split("|||")
            s, e = map(int, span.split())
            if who == "0" and kind != "noop" and s >= 0:
                edits.append((s, e, fix.split()))
        yield toks, sorted(edits, key=lambda x: (x[0], x[1]))


def real_row(toks, edits):
    """The sentence with every out-of-scope edit applied and the in-scope ones left as errors, with their labels; None if none or
    two labels clash."""
    out, gap, slot, cursor = [], {}, {}, 0
    for s, e, fix in edits:
        if s < cursor:
            return None
        out += toks[cursor:s]
        sc = scope(toks[s:e], fix)
        if sc is None:
            out += fix
        elif sc[0] == "gap":
            if len(out) in gap:
                return None
            gap[len(out)] = sc[1]
        else:
            if len(out) in slot:
                return None
            slot[len(out)] = sc[1]
            out.append(toks[s])
        cursor = e
    out += toks[cursor:]
    gap = {j: w for j, w in gap.items() if j < len(out)}  # a word missing at the very end has no word after it
    if not (gap or slot) or any(j in gap for j in slot):
        return None
    return {"tokens": out, "gap": gap, "slot": slot}


def measure():
    from nitpicky_eval.everyday_mlm import FCE_TRAIN, WI_TRAIN
    from .everyday_data import Guard
    guard = Guard()
    held = set(json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))["fce_essays"])
    pairs, freq, gaps, real, n = Counter(), Counter(), 0, [], Counter()
    for name, blocks in (("fce", m2_blocks(FCE_TRAIN, held)), ("wi", m2_blocks(WI_TRAIN))):
        for toks, edits in blocks:
            tgt, cursor = [], 0
            for s, e, fix in edits:
                if s >= cursor:
                    tgt += toks[cursor:s] + fix
                    cursor = e
            tgt += toks[cursor:]
            if not 3 <= len(tgt) <= 60 or guard.clash(" ".join(tgt)):
                continue
            n[name + " sentences"] += 1
            freq.update(t.lower() for t in tgt)
            gaps += len(tgt)
            for s, e, fix in edits:
                sc = scope(toks[s:e], fix)
                if sc:
                    pairs[((toks[s].lower() if e > s else ""), sc[1])] += 1
            row = real_row(toks, edits)
            if row:
                real.append({**row, "source": name})
                n[name + " real rows"] += 1
    # Corruption weights on clean text (per occurrence / per gap): deleting c (a missing c), c -> o (R: o -> c), inserting o (U: o).
    dele = {c: pairs[("", c)] / freq[c] for c in FW_SET if freq[c] and pairs[("", c)]}
    sub = {c: {o: pairs[(o, c)] / freq[c] for o in AP if o != c and pairs[(o, c)]} for c in AP if freq[c]}
    ins = {o: pairs[(o, "")] / gaps for o in AP if pairs[(o, "")]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "real.jsonl").write_text("".join(json.dumps(r) + "\n" for r in real), encoding="utf-8")
    top = Counter({f"{o or '∅'}->{c or '∅'}": k for (o, c), k in pairs.items()}).most_common(40)
    (OUT / "measure.json").write_text(json.dumps({"counts": n, "del": dele, "sub": {c: v for c, v in sub.items() if v}, "ins": ins,
                                                  "top": top, "edits": sum(pairs.values())}, indent=1), encoding="utf-8")
    print(dict(n), "in-scope edits", sum(pairs.values()), "top", top[:15])


def blocked():
    from nitpicky_eval.everyday import key
    from .eg1 import protected
    from .everyday_data import Guard
    guard = Guard()
    keys = set().union(*protected().values())
    eg1 = {key(json.loads(l)["text"]) for l in Path("data/eg1/hosts.jsonl").read_text(encoding="utf-8").splitlines()}
    return guard, keys, eg1, key


def hosts():
    from .gector_stage import web_sentences
    from .open_set import test_sentences
    from .rewrite_set import SENTENCE_BREAK, split_of
    from .sources import wikinews
    rng = random.Random(1130)
    guard, keys, eg1, key = blocked()
    seen = set(eg1)
    out = [{"source": "eg1-" + r["source"], "text": r["text"]} for r in map(json.loads, Path("data/eg1/hosts.jsonl").read_text(encoding="utf-8").splitlines())]
    pools = {"c4": web_sentences(test_sentences(), 1_500_000)}
    news = [s for doc, paras in wikinews() if split_of(doc) == "train" for p in paras for s in SENTENCE_BREAK.split(p)]
    pools["wikinews"] = [s for s in news if 5 <= len(s.split()) <= 50 and s.isascii()]
    dropped = Counter()
    for src, texts in pools.items():
        rng.shuffle(texts)
        got = 0
        for t in texts:
            if got >= HOSTS[src]:
                break
            k = key(t)
            if not k or k in seen:
                continue
            if k in keys or guard.clash(t):
                dropped[src] += 1
                continue
            seen.add(k)
            out.append({"source": src, "text": t})
            got += 1
        print(src, len(texts), "in pool,", got, "kept,", dropped[src], "protected", flush=True)
    rng.shuffle(out)
    (OUT / "hosts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    (OUT / "news-unused.json").write_text(json.dumps([s for s in pools["wikinews"] if key(s) not in seen][:200_000]), encoding="utf-8")
    print("hosts", len(out), dict(Counter(r["source"] for r in out)))


def calib():
    from nitpicky_data.gutenberg import paragraphs, usable
    from .sources import tatoeba
    rng = random.Random(1131)
    guard, keys, _, key = blocked()
    taken = {key(json.loads(l)["text"]) for l in (OUT / "hosts.jsonl").read_text(encoding="utf-8").splitlines()}
    held = set(Path("eval_sets/voice_nochange.raw.txt").read_text(encoding="utf-8").split("\n"))
    held |= set(Path("data/style_sources/casual_nochange.raw.txt").read_text(encoding="utf-8").split("\n"))
    fiction = []
    for book in sorted(Path("data/gutenberg/books").glob("*.txt")):
        try:
            paras = paragraphs(book.read_text(encoding="utf-8", errors="replace"))
        except ValueError:
            continue
        fiction += [s for p in paras for s in re.split(r"(?<=[.?!])\s+(?=[A-Z\"])", p) if usable(s)]
    pools = {"wikinews": json.loads((OUT / "news-unused.json").read_text(encoding="utf-8")),
             "tatoeba": [t for _, t in tatoeba() if t.isascii() and 3 <= len(t.split()) <= 30], "fiction": fiction}
    out, seen = [], set(taken)
    for src, texts in pools.items():
        rng.shuffle(texts)
        got = 0
        for t in texts:
            k = key(t)
            if got >= CALIB[src]:
                break
            if not k or k in seen or k in keys or t in held or guard.clash(t):
                continue
            seen.add(k)
            out.append({"source": src, "text": t})
            got += 1
        print(src, len(texts), "in pool,", got, "kept", flush=True)
    (OUT / "calib.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")


def corrupt(tokens, weights, rng):
    """A row from a clean token list: unchanged, or one / two ops drawn by the measured weights (never at the first token for a
    deletion or insertion, never two ops on the same or neighbouring tokens)."""
    row = {"tokens": tokens, "gap": {}, "slot": {}}
    if rng.random() >= CORRUPT:
        return row
    ops = []  # (weight, kind, j, word)
    for j, t in enumerate(tokens):
        low = t.lower()
        if j and low in weights["del"]:
            ops.append((weights["del"][low], "del", j, low))
        for o, w in weights["sub"].get(low, {}).items():
            ops.append((w, "sub", j, o))
        if j and t[:1].isalpha():
            ops += [(w, "ins", j, o) for o, w in weights["ins"].items() if o not in (low, tokens[j - 1].lower())]
    if not ops:
        return row
    picked = []
    for _ in range(2 if rng.random() < TWO else 1):
        free = [op for op in ops if all(abs(op[2] - p[2]) > 1 for p in picked)]
        if free:
            picked.append(rng.choices(free, [op[0] for op in free])[0])
    out, gap, slot = [], {}, {}
    by = {op[2]: op for op in picked}
    for j, t in enumerate(tokens):
        op = by.get(j)
        if op is None:
            out.append(t)
        elif op[1] == "del":
            gap[len(out)] = t.lower()
        elif op[1] == "sub":
            slot[len(out)] = t.lower()
            out.append(op[3][0].upper() + op[3][1:] if t[:1].isupper() else op[3])
        else:
            slot[len(out)] = ""
            out += [op[3], t]
    return {"tokens": out, "gap": gap, "slot": slot}


def gen():
    from nitpicky_eval.grammar import annotator
    rng = random.Random(1132)
    m = json.loads((OUT / "measure.json").read_text(encoding="utf-8"))
    tok = annotator().nlp.tokenizer
    texts = [json.loads(l) for l in (OUT / "hosts.jsonl").read_text(encoding="utf-8").splitlines()]
    rows, n = [], Counter()
    for r, doc in zip(texts, tok.pipe(t["text"] for t in texts)):
        tokens = [t.text for t in doc if not t.is_space]
        if not 3 <= len(tokens) <= 60:
            continue
        row = {**corrupt(tokens, m, rng), "source": r["source"]}
        rows.append(row)
        n[r["source"]] += 1
        n["corrupted"] += bool(row["gap"] or row["slot"])
        n["gap labels"] += len(row["gap"])
        n["slot labels"] += len(row["slot"])
    real = [json.loads(l) for l in (OUT / "real.jsonl").read_text(encoding="utf-8").splitlines()]
    rows += real
    n["real rows"] = len(real)
    rng.shuffle(rows)
    k = len(rows) // 50
    for name, part in (("dev", rows[:k]), ("train", rows[k:])):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    labels = Counter(f"gap:{w}" for r in rows for w in r["gap"].values()) + Counter(f"slot:{w or '∅'}" for r in rows for w in r["slot"].values())
    (OUT / "meta.json").write_text(json.dumps({"gap_classes": GAP_CLASSES, "slot_classes": SLOT_CLASSES, "counts": n, "rows": len(rows),
                                               "labels": dict(labels.most_common())}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(dict(n), len(rows), "rows; top labels", labels.most_common(20))


def selftest():
    assert scope([], ["the"]) == ("gap", "the") and scope(["the"], []) == ("slot", "") and scope(["in"], ["on"]) == ("slot", "on")
    assert scope(["is"], []) is None and scope(["The"], ["the"]) is None and scope([], ["very"]) is None and scope([], ["is"]) == ("gap", "is")
    row = real_row("I discussed about it in the school .".split(), [(2, 3, []), (4, 5, ["at"])])
    assert row["tokens"] == "I discussed about it in the school .".split() and row["slot"] == {2: "", 4: "at"} and row["gap"] == {}
    row = real_row("I went store and bought milk .".split(), [(2, 2, ["to"]), (2, 2, ["the"])])
    assert row is None  # two labels at one gap
    row = real_row("I went store and bought milk .".split(), [(2, 2, ["to", "the"]), (4, 5, ["buy"])])
    assert row is None  # out of scope only
    row = real_row("He go to store .".split(), [(1, 2, ["goes"]), (3, 3, ["the"])])
    assert row == {"tokens": "He goes to store .".split(), "gap": {3: "the"}, "slot": {}}
    w = {"del": {"the": 1.0}, "sub": {}, "ins": {}}
    global CORRUPT
    old, CORRUPT = CORRUPT, 1.0
    r = corrupt("I saw the cat .".split(), w, random.Random(0))
    CORRUPT = old
    assert r == {"tokens": "I saw cat .".split(), "gap": {2: "the"}, "slot": {}}, r
    print("ok")


if __name__ == "__main__":
    {"measure": measure, "hosts": hosts, "calib": calib, "gen": gen, "selftest": selftest}[sys.argv[1]]()
