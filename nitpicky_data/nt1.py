"""The native-text pool the 12B corrects. MW2's 12B fixes came from learner and synthetic text and
failed on everyday dev; NT1's pool is native casual writing: sentences of Stack Exchange posts with ONE body version (never edited)
from the non-reserved sites (data/stackexchange, data/stackexchange-more; the 8 reserved test sites are never read). Every scored
set is excluded by key (open_set.test_sentences + the everyday, casual-real and kinds rows). Lowercase starts are kept (casual text).

uv run --no-sync python -m nitpicky_data.nt1 pool      -> data/nt1/pool.jsonl (~60,000 sentences, at most 3 per post)

The 12B probe's corrections (data/nt1/labels.jsonl, rows {benchmark, i, out}) become rows in SE2's recipe the MW2 way (mw2.py's
functions): every span edit typed by ERRANT; kept types = MW2's TYPES + R:SPELL, R:NOUN:NUM, R:MORPH, R:VERB:INFL, R:ORTH (case only).
uv run --extra models python -m nitpicky_data.nt1 edits I N   shard I of N of the changed sentences -> data/nt1/edits.I.jsonl
uv run --extra models python -m nitpicky_data.nt1 build N     select, tag, insert into SE2's human file -> data/job-nt1
uv run --extra models python -m nitpicky_data.nt1 test_rows   (and `test`: the pool filter, no models)
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from . import mw2

OUT = Path("data/nt1")
JOB = Path("data/job-nt1")
TYPES = mw2.TYPES | {"R:SPELL", "R:NOUN:NUM", "R:MORPH", "R:VERB:INFL", "R:ORTH"}
SIZE, PER_SITE, PER_POST = 60_000, 1_500, 3
RESERVED = {p.name.split(".")[0] for p in Path("data/stackexchange-test").glob("*.PostHistory.xml")}


def histories():
    yield from sorted(Path("data/stackexchange").glob("*.PostHistory.xml"))
    yield from sorted(Path("data/stackexchange-more").glob("*/*.PostHistory.xml"))


def usable(s):
    """A plain prose sentence: ASCII, 4-35 words, no link, code or markup left, ends like a sentence or a chat line."""
    return (s.isascii() and 4 <= len(s.split()) <= 35 and "http" not in s and not re.search(r"[`{}<>|\\$=_]|\.\w+\(", s)
            and re.match(r"[A-Za-z\"'(]", s) is not None and re.search(r"[A-Za-z0-9.?!)\"']$", s) is not None)


def site_sentences(path, rng):
    import xml.etree.ElementTree as ET

    from .rewrite_set import SENTENCE_BREAK
    from .stackedits import prose
    bodies = {}
    for _, row in ET.iterparse(path):
        if row.tag == "row" and row.get("PostHistoryTypeId") in ("2", "5", "8") and row.get("Text"):
            bodies.setdefault(row.get("PostId"), []).append(row.get("Text"))
        row.clear()
    out = []
    for post, texts in bodies.items():
        if len(texts) != 1:
            continue
        sents = [s for para in prose(texts[0]) for s in SENTENCE_BREAK.split(para) if usable(s)]
        rng.shuffle(sents)
        out += [(post, s) for s in sents[:PER_POST]]
    rng.shuffle(out)
    return out[:PER_SITE]


def excluded():
    from nitpicky_eval.pf import rows_of

    from .open_set import key, test_sentences
    keys = test_sentences()
    for name in ("dev", "test", "casual-real-dev", "casual-real-test", "kinds-dev"):
        keys |= {key(r["text"]) for r in rows_of(name)}
    return keys


def pool():
    from .open_set import key
    rng, skip, rows, seen = random.Random(30), excluded(), [], set()
    for path in histories():
        site = path.name.split(".")[0]
        assert site not in RESERVED, site
        got = [(p, s) for p, s in site_sentences(path, rng) if key(s) not in skip and key(s) not in seen]
        seen |= {key(s) for _, s in got}
        rows += [{"doc": f"se-{site}-{p}", "source": f"stackexchange-{site}", "text": s} for p, s in got]
        print(f"{site}: {len(got)} sentences ({len(rows)} so far)", flush=True)
    rng.shuffle(rows)
    rows = rows[:SIZE]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pool.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} sentences from {len({r['source'] for r in rows})} sites -> {OUT / 'pool.jsonl'}")


def orth(was, now, first):
    """R:ORTH is kept only as a capital added inside the sentence ('i' -> 'I', 'french' -> 'French'); the NT1 narrowing ruling
    (before training) types the rest apart: spacing ('every one' -> 'everyone'), the sentence's first word (pool
    sentences that start lowercase are mostly split-off fragments, and the tiers leave a text's first word to CAP1), and a capital
    taken away ('Wearing' after a colon: a style choice)."""
    if was.lower() != now.lower():
        return "R:ORTH:SPACE"
    if first:
        return "R:ORTH:START"
    return "R:ORTH" if all(x == y or x.islower() and y.isupper() for x, y in zip(was, now)) else "R:ORTH:LOWER"


def retyped(src, edits):
    """ERRANT edits {(a, b, correction): type} on the token string src, R:ORTH split by orth()."""
    toks = src.split()
    return {k: orth(" ".join(toks[k[0]:k[1]]), k[2], k[0] == 0) if t == "R:ORTH" else t for k, t in edits.items()}


def edits(shard, nshards):
    from nitpicky_eval.grammar import annotator
    shard, nshards = int(shard), int(nshards)
    dest = OUT / f"edits.{shard}.jsonl"
    if dest.exists():
        print(f"{dest}: done already")
        return
    pool = [json.loads(l) for l in open(OUT / "pool.jsonl", encoding="utf-8")]
    outs = {r["i"]: r["out"] for r in map(json.loads, open(OUT / "labels.jsonl", encoding="utf-8")) if r["benchmark"] == "pool"}
    changed = [i for i in sorted(outs) if " ".join(outs[i].split()) not in ("", " ".join(pool[i]["text"].split()))]
    rows = []
    for i in changed[shard::nshards]:
        raw = pool[i]["text"]
        src = " ".join(t.text for t in annotator().parse(raw, True))
        rows.append({"i": i, "source": pool[i]["source"], "input": raw, "out": outs[i],
                     "edits": [[e, [[list(k), t] for k, t in retyped(src, ed).items()]] for e, ed in mw2.typed(raw, outs[i])]})
    tmp = dest.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(dest)
    print(f"{dest}: {len(rows)} changed sentences")


def select(row):
    """(target, kept types) for one typed row, or (None, why it was dropped). Coordinator ruling: this pool has no G7 vote target,
    so the base is the sentence itself, and a row is kept only if EVERY span edit the 12B made is allowed (mw2.allowed on TYPES);
    MW2's word-move guard (mw2.select) still applies."""
    mw2.TYPES = TYPES  # ponytail: mw2.allowed / mw2.select read mw2's module-level set; one process builds either MW2 or NT1
    ed = [{tuple(k): t for k, t in x} for _, x in row["edits"]]
    if not ed:
        return None, "no typed edit"
    if not all(mw2.allowed(x) for x in ed):
        return None, "an edit of another type"
    target, types, _ = mw2.select(row, row["input"])
    if target is None or len(types) != sum(map(len, ed)):
        return None, "word-move guard"
    return target, types


def build(nshards):
    from nitpicky_eval.grammar import annotator

    from . import eg1
    rows = [json.loads(l) for i in range(int(nshards)) for l in (OUT / f"edits.{i}.jsonl").read_text(encoding="utf-8").splitlines()]
    picked, dropped = [], Counter()
    for r in rows:
        target, got = select(r)
        if target:
            picked.append({"i": r["i"], "source": r["source"], "input": r["input"], "target": target, "types": got})
        else:
            dropped[got] += 1
    picked.sort(key=lambda r: r["i"])
    kinds = Counter(t for r in picked for t in r["types"])
    report = {"pool": sum(1 for _ in open(OUT / "pool.jsonl", encoding="utf-8")), "changed_sentences_typed": len(rows),
              "kept_rows": len(picked), "dropped": dict(dropped.most_common()), "types_kept": dict(kinds.most_common()),
              "rows_case_only": sum(set(r["types"]) == {"R:ORTH"} for r in picked),
              "by_source": dict(Counter(r["source"] for r in picked).most_common()),
              "all_12b_types_top": dict(Counter(t for r in rows for _, ed in r["edits"] for _, t in ed).most_common(30))}
    (OUT / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked), encoding="utf-8")
    eg1.OUT = OUT  # eg1.tag_parallel writes its parts under eg1.OUT
    mw2.into_se2(eg1.tag_parallel(picked, annotator().nlp), OUT, JOB, "nt1", report)


def test_rows():
    from nitpicky_eval.grammar import annotator
    assert retyped("so i saw every one in french : Wearing", {(0, 1, "So"): "R:ORTH", (1, 2, "I"): "R:ORTH", (3, 5, "everyone"): "R:ORTH",
                   (6, 7, "French"): "R:ORTH", (8, 9, "wearing"): "R:ORTH", (2, 3, "seen"): "R:VERB:FORM"}) == {
        (0, 1, "So"): "R:ORTH:START", (1, 2, "I"): "R:ORTH", (3, 5, "everyone"): "R:ORTH:SPACE", (6, 7, "French"): "R:ORTH",
        (8, 9, "wearing"): "R:ORTH:LOWER", (2, 3, "seen"): "R:VERB:FORM"}
    typed = lambda raw, out: {"input": raw, "edits": [[e, [[list(k), t] for k, t in retyped(
        " ".join(t.text for t in annotator().parse(raw, True)), ed).items()]] for e, ed in mw2.typed(raw, out)]}
    row = typed("so i think he have went home", "so I think he has gone home.")
    assert select(row)[0] is None, select(row)  # the 12B's added full stop (M:PUNCT) is not kept -> the whole row goes
    row = typed("so i think he have went home", "so I think he has gone home")
    assert select(row) == ("so I think he has gone home", ["R:ORTH", "R:VERB:SVA", "R:VERB:FORM"]), select(row)
    assert select(typed("so i think he has gone home", "So I think he has gone home"))[0] is None  # a first-word capital: row goes
    raw = "He recieved three book yesterday."
    row = {"input": raw, "edits": [[e, [[list(k), t] for k, t in ed.items()]] for e, ed in mw2.typed(raw, "He received three books yesterday.")]}
    assert select(row) == ("He received three books yesterday.", ["R:SPELL", "R:NOUN:NUM"]), select(row)
    print("rows ok")


def test():
    assert usable("i think this is the wrong way to do it")
    assert usable("Does anyone know where I can buy one?")
    assert not usable("Use `foo()` here.") and not usable("See https://example.com for more.") and not usable("Too short.")
    assert not usable("Set x = 5 and run it again please.") and not usable("Café is fine here today.")
    assert not usable("- a list item that goes on and on")
    assert "bicycles" in RESERVED and len(RESERVED) == 8
    print("ok")


if __name__ == "__main__":
    {"pool": pool, "test": test, "test_rows": test_rows, "edits": edits, "build": build}[sys.argv[1]](*sys.argv[2:])
