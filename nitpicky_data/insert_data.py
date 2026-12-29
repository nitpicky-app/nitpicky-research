"""Training rows for the insert head (which small word, if any, is missing before each word).

Each row is {"text", "ins": [[char offset, word], ...]}: the word `word` belongs right before the word starting at `offset`; every
other word start is a "none" gap. Sources (never everyday dev/test text, the GitHub Typo Corpus or any commercial tool's output):
- FCE train (minus heldout.json's 318 essays) and W&I train, annotator 0: every edit applied, except the one-word M: inserts of a
  class word, which are left out and labelled (real learner omissions, in otherwise corrected text);
- cLang-8 train: its target, minus the one-word inserts (class words) a word diff finds against the learner's input;
- casual human text (Tatoeba 2010-2021, Stack Exchange edited sentences): 35% get one class word dropped, picked in
  proportion to how often learners omit it per use (prior inserts / pool count), so "of" in "all of the" is rarely dropped;
  the rest are no-insert negatives.
Rows near a dev/test item or a benchmark sentence (the Guard) are dropped. Output: data/insert/{train,dev}.jsonl, meta.json.

uv run --extra models python -m nitpicky_data.insert_data selftest
uv run --extra models python -m nitpicky_data.insert_data build
"""
import difflib
import json
import random
import sys
from collections import Counter
from pathlib import Path

OUT = Path("data/insert")
DROP_SHARE = 0.35
POOL_MAX = 200_000


def gap_row(src, tgt, classes):
    """tgt minus the one-word inserts (class words, between two words) that tgt has over src: {"text", "ins"}."""
    from nitpicky_eval.everyday_mlm import TOKS, WORD
    a = [m.group().lower() for m in TOKS.finditer(src)]
    bm = list(TOKS.finditer(tgt))
    b = [m.group().lower() for m in bm]
    drop = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "insert" and j2 - j1 == 1 and b[j1] in classes and 0 < j1 < len(b) - 1 and WORD.fullmatch(b[j1 - 1]) and WORD.fullmatch(b[j1 + 1]):
            drop.append(j1)
    return cut(tgt, bm, drop)


def cut(text, ms, drop):
    """text without the tokens ms[j] for j in drop (and the space after each), with their [offset, word] labels."""
    out, ins, cursor = [], [], 0
    for j in sorted(drop):
        m, nxt = ms[j], ms[j + 1]
        if text[m.end():nxt.start()] != " " or (out and text[cursor:m.start()] == ""):
            continue  # only a plain "left word right" gap
        out.append(text[cursor:m.start()])
        cursor = nxt.start()
        ins.append([sum(map(len, out)), m.group().lower()])
    out.append(text[cursor:])
    return {"text": "".join(out), "ins": ins}


def m2_rows(path, classes, held=None):
    """(input, target) per M2 sentence: target = every annotator-0 edit; input = the same minus one-word M: inserts of class words."""
    from nitpicky_eval.everyday import detok, fce_essay_ids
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
                edits.append((s, e, fix, kind.startswith("M:") and s == e and len(fix.split()) == 1 and fix.lower() in classes))
        tgt, src = list(toks), list(toks)
        for s, e, fix, skip in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
            tgt[s:e] = fix.split()
            if not skip:
                src[s:e] = fix.split()
        yield detok(" ".join(src)), detok(" ".join(tgt))


def dropped(text, classes, weights, rng):
    """One class word dropped from text (picked by weights), or the text unchanged: a row."""
    from nitpicky_eval.everyday_mlm import TOKS, WORD
    ms = list(TOKS.finditer(text))
    cands = [j for j in range(1, len(ms) - 1) if ms[j].group().lower() in classes and WORD.fullmatch(ms[j - 1].group())
             and WORD.fullmatch(ms[j + 1].group()) and ms[j].group().lower() not in (ms[j - 1].group().lower(), ms[j + 1].group().lower())]
    if cands and rng.random() < DROP_SHARE:
        j = rng.choices(cands, [weights.get(ms[j].group().lower(), 0) + 1e-9 for j in cands])[0]
        return cut(text, ms, [j])
    return {"text": text, "ins": []}


def build():
    from nitpicky_eval.everyday_mlm import CLANG8, FCE_TRAIN, TOKS, WI_TRAIN, ext_words, prior
    from .everyday_data import Guard, pool
    rng = random.Random(1127)
    classes = list(ext_words())
    cls = set(classes)
    guard = Guard()
    held = set(json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))["fce_essays"])
    rows, n = [], Counter()
    for name, pairs in (("fce", m2_rows(FCE_TRAIN, cls, held)), ("wi", m2_rows(WI_TRAIN, cls)),
                        ("clang8", ((r["input"], r["target"]) for r in map(json.loads, CLANG8.read_text(encoding="utf-8").splitlines())))):
        for src, tgt in pairs:
            if guard.clash(tgt) or not 3 <= len(tgt.split()) <= 60:
                continue
            row = gap_row(src, tgt, cls)
            rows.append({**row, "source": name})
            n[name] += 1
            n[name + " inserts"] += len(row["ins"])
    hosts = pool(guard, rng)[:POOL_MAX]
    counts = Counter(m.group().lower() for _, t in hosts for m in TOKS.finditer(t))
    pw = prior()["words"]
    weights = {w: pw.get(w, 0) / counts[w] for w in cls if counts[w]}
    for src, text in hosts:
        row = dropped(text, cls, weights, rng)
        rows.append({**row, "source": src})
        n["casual"] += 1
        n["casual inserts"] += len(row["ins"])
    rng.shuffle(rows)
    k = len(rows) // 50
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in (("dev", rows[:k]), ("train", rows[k:])):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part), encoding="utf-8")
    words = Counter(w for r in rows for _, w in r["ins"])
    (OUT / "meta.json").write_text(json.dumps({"classes": classes, "counts": n, "inserted": dict(words.most_common())}, indent=1), encoding="utf-8")
    print(dict(n), f"{len(rows)} rows, {sum(len(r['ins']) for r in rows)} inserts; top:", words.most_common(15))


def selftest():
    cls = {"to", "the", "have"}
    got = gap_row("In answer your questions.", "In answer to your questions.", cls)
    assert got == {"text": "In answer your questions.", "ins": [[10, "to"]]}, got
    assert gap_row("I go home.", "I went home.", cls) == {"text": "I went home.", "ins": []}  # only one-word inserts
    assert gap_row("To be.", "To be.", cls)["ins"] == []
    assert gap_row("go there.", "go to there.", cls)["ins"] == [[3, "to"]]
    rng = random.Random(0)
    rows = [dropped("I want to go to the camp.", cls, {"to": 1.0, "the": 1.0}, rng) for _ in range(200)]
    assert all(r["text"] == "I want to go to the camp." or len(r["ins"]) == 1 for r in rows)
    r = next(r for r in rows if r["ins"])
    w = r["ins"][0][1]
    assert r["text"][:r["ins"][0][0]] + w + " " + r["text"][r["ins"][0][0]:] == "I want to go to the camp.", r
    assert 0.2 < sum(bool(r["ins"]) for r in rows) / 200 < 0.5
    print("insert_data selftest ok")


if __name__ == "__main__":
    {"build": build, "selftest": selftest}[sys.argv[1]]()
