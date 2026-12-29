"""Training rows for the corrector: text with a wrong dictionary word in it, and the word it should be.

Each row is {"text", "fixes": [[start, end, right word], ...], "source"}; every other word is right as it stands. A fix is realword_data.slip(): a lowercase dictionary word
written for another, two letters apart at most or a sound-alike, no US/UK pair. Any other mistake of the source sentence is corrected first. Sources:
- se-tune: the edits of the Stack Exchange posts in the `tune` half (scripts/mine_mistakes.half), with up to two untouched sentences of the same post before them;
- se2, fce, wi: the rows RWD1 learned from, in the same way, without context;
- clean text (untouched sentences of `tune` posts, 1 to 3 together; RWD1's Tatoeba, Stack Exchange, Reddit and Discord pool): SWAP_SHARE of it gets one swap, drawn from the swaps
  editors fixed in the `tune` half where the word has any, else from the channel model.
Kept out: every `test` post and its sentences, the everyday sets, casual-real dev, the style sets and the held-out FCE essays (Guard, as RWD1).

uv run --extra models python -m nitpicky_data.reword_rows selftest
uv run --extra models python -m nitpicky_data.reword_rows build      (-> data/corrector/{train,dev}.jsonl, meta.json)
uv run --extra models python -m nitpicky_data.reword_rows tense      (-> data/corrector/tense-{train,dev}.jsonl)
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from .realword_data import inject, slip

sys.path[:0] = ["."]
OUT = Path("data/corrector")
SWAP_SHARE = 0.25
UNTOUCHED = 200_000
TOK = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")
MESSY = re.compile(r"[`$\\<>{}|]|https?:")


PRONOUNS = set("i you he she it we they me him her us them my your his its our their mine yours hers ours theirs this that these those who whom".split())
HELPERS = [set(x.split()) for x in ("am is are was were", "do does did", "has have had", "can could", "will would", "may might", "shall should")]


@lru_cache(maxsize=1)
def tenses():
    """{(form, form)}: two forms of one verb in different tenses."""
    out = set()
    for line in Path("data/gector/verb-form-vocab.txt").read_text(encoding="utf-8").splitlines():
        words, _, tags = line.partition(":")
        (a, _, b), (x, _, y) = words.partition("_"), tags.partition("_")
        if (x in ("VBD", "VBN")) != (y in ("VBD", "VBN")):
            out |= {(a, b), (b, a)}
    return out


@lru_cache(maxsize=1)
def tense_pairs():
    """tenses() with the helpers that change tense alone (is / was); "will" / "would" and "can" / "could" are often politeness, not time."""
    helpers = (("is", "was"), ("am", "was"), ("are", "were"), ("has", "had"), ("have", "had"), ("do", "did"), ("does", "did"))
    return tenses() | {p for a, b in helpers for p in ((a, b), (b, a))}


def guess(wrong, right):
    """Either word can be meant, so text with the swap in it doesn't show a mistake: two pronouns ("we", "he") or two tenses of a verb ("do", "did"). Never made up."""
    if {wrong, right} <= PRONOUNS:
        return {wrong, right} not in ({"you", "your"}, {"they", "them"}, {"they", "their"}, {"this", "these"}, {"that", "those"}, {"it", "its"})
    past = {"was", "were", "did", "had", "could", "would", "might", "should"}
    return (wrong, right) in tenses() or any({wrong, right} <= h for h in HELPERS) and (wrong in past) != (right in past)


def row(src, tgt, guard):
    """tgt with src's real-word slips put back: {"text", "fixes"}."""
    a, b = [m.group() for m in TOK.finditer(src)], list(TOK.finditer(tgt))
    put = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, [m.group() for m in b], autojunk=False).get_opcodes():
        if op == "replace" and i2 - i1 == j2 - j1:
            put += [(b[j1 + k], a[i1 + k]) for k in range(i2 - i1) if slip(a[i1 + k], b[j1 + k].group(), guard)]
    text, fixes, at = "", [], 0
    for m, wrong in put:
        text += tgt[at:m.start()]
        fixes.append([len(text), len(text) + len(wrong), m.group()])
        text += wrong
        at = m.end()
    return {"text": text + tgt[at:], "fixes": fixes}


def before(r, sentences):
    """r with sentences in front of it."""
    if not sentences:
        return r
    lead = " ".join(sentences) + " "
    return {"text": lead + r["text"], "fixes": [[s + len(lead), e + len(lead), w] for s, e, w in r["fixes"]]}


def swapped(text, rng, guard, seen):
    """One swap on a random word: what editors had to correct to it (seen: {right: {wrong: n}}), else the channel model's; None without one."""
    spots = [m for m in re.finditer(r"(?<![\w'’-])[a-z]{2,}(?![\w'’-])", text) if m.group() in seen]
    if spots and rng.random() < 0.7:
        m = rng.choice(spots)
        wrongs = {w: n for w, n in seen[m.group()].items() if not guess(w, m.group())}
        if not wrongs:
            return None
        w = rng.choices(list(wrongs), list(wrongs.values()))[0]
        return {"text": text[:m.start()] + w + text[m.end():], "fixes": [[m.start(), m.start() + len(w), m.group()]]}
    r = inject(text, rng, guard)
    if not r:
        return None
    s, e = r["slips"][0]
    right = text[s:len(text) - (len(r["text"]) - e)]
    return None if guess(r["text"][s:e], right) else {"text": r["text"], "fixes": [[s, e, right]]}


def m2_pairs(path, held=None):
    from nitpicky_eval.everyday import detok, fce_essay_ids
    blocks = path.read_text(encoding="utf-8").strip().split("\n\n")
    essays = fce_essay_ids(path) if held is not None else [None] * len(blocks)
    for essay, block in zip(essays, blocks):
        if held is not None and (essay is None or f"fce:{essay}" in held):
            continue
        lines = block.split("\n")
        toks = lines[0][2:].split()
        out = list(toks)
        for a in reversed(lines[1:]):
            span, kind, fix, *_, who = a[2:].split("|||")
            s, e = map(int, span.split())
            if who == "0" and kind != "noop" and s >= 0:
                out[s:e] = fix.split()
        if out:
            yield detok(" ".join(toks)), detok(" ".join(out))


def posts(folder_names, want):
    """{(doc, revision): its untouched sentences} for the posts of one half."""
    from scripts.mine_mistakes import half
    out = defaultdict(list)
    for d in folder_names:
        for p in sorted(Path("data/se3", d).glob("*.jsonl")):
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                if half(r["doc"]) == want:
                    out[(r["doc"], r["rev"])].append(r["text"])
    return out


FOLDERS = ("unchanged", "unchanged2026")


def kept_out(cands):
    """The keys of every text no row may hold: casual-real dev, the style sets and the `test` posts."""
    from nitpicky_eval import casual_real as cr
    from nitpicky_eval.everyday import key
    from scripts.mine_mistakes import half
    block = {key(r["text"]) for r in cr.rows_of("dev")} | {key(x) for p in cr.STYLE_SETS if Path(p).exists() for x in Path(p).read_text(encoding="utf-8").splitlines()}
    block |= {key(x) for v in posts(FOLDERS, "test").values() for x in v}
    block |= {key(r[k]) for r in cands if half(r["doc"]) == "test" for k in ("input", "target")}
    print(len(block), "texts kept out", flush=True)
    return block


def essays(path, held=frozenset()):
    """One list per essay: [(tokens, annotator 0's edits)] in order. path: an M2 whose JSON lies beside it; held: FCE essays to leave out."""
    from nitpicky_eval.everyday import fce_essay_ids
    out, last = [], None
    for doc, block in zip(fce_essay_ids(path), path.read_text(encoding="utf-8").strip().split("\n\n")):
        lines = block.split("\n")
        edits = [(*map(int, e[0].split()), e[1], e[2].split()) for e in (x[2:].split("|||") for x in lines[1:]) if e[1] != "noop" and e[5] == "0"]
        if doc is None or f"fce:{doc}" in held:
            last = None
            continue
        if doc != last:
            out.append([])
            last = doc
        out[-1].append((lines[0][2:].split(), edits))
    return out


def tense_row(toks, edits):
    """The sentence with every correction made except the one-word tense ones: {"text", "fixes"} (fixes empty without any)."""
    from nitpicky_eval.everyday import detok
    good, marks = list(toks), {}
    for s, e, kind, new in sorted(edits, key=lambda x: -x[0]):
        verb = kind == "R:VERB:TENSE" and e - s == len(new) == 1 and toks[s].islower() and (toks[s], new[0]) in tense_pairs()
        good[s:e] = ["\x01" + toks[s]] if verb else new
        if verb:
            marks[s] = new[0]
    text, fixes = detok(" ".join(good)), []
    for s in sorted(marks):
        at = text.index("\x01")
        n = re.match(r"\x01(\S*\w)", text[at:])
        wrong = toks[s]
        if not n or not n[1].startswith(wrong):
            return None
        text = text[:at] + text[at + 1:]
        fixes.append([at, at + len(wrong), marks[s]])
    return {"text": text, "fixes": fixes}


def tense():
    """Rows -> data/corrector/tense-{train,dev}.jsonl: tense corrections with up to two sentences before them, and at least four times as many passages in order
    to leave alone (essays as corrected, stories, posts, chat)."""
    from nitpicky_eval.everyday import detok, key
    from nitpicky_eval.everyday_mlm import FCE_TRAIN
    from scripts.mine_mistakes import TOK as WORDS, edits as changes, half

    from .everyday_data import Guard
    from .gutenberg import normalize, paragraphs, usable
    from .realword_data import chat_hosts
    rng, guard = random.Random(1217), Guard()
    held = set(json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))["fce_essays"])
    cands = [json.loads(x) for x in open("data/se3/cands.jsonl", encoding="utf-8")]
    block, untouched, seen, fixed, clean = kept_out(cands), posts(FOLDERS, "tune"), set(), [], []

    def add(to, r, source, parts):
        ks = [key(x) for x in parts]
        if all(ks) and not any(k in block for k in ks) and ks[-1] not in seen and not any(guard.clash(x) for x in parts):
            seen.add(ks[-1])
            to.append({**r, "source": source})

    sources = [("fce", essays(FCE_TRAIN, held))] + [("wi", essays(Path(f"data/wi_locness/wi+locness/m2/{x}.train.gold.bea19.m2"))) for x in "ABC"]
    for source, docs in sources:
        for doc in docs:
            lead = []
            for toks, edits in doc:
                r = tense_row(toks, edits)
                right = [x for x in toks]
                for s, e, _, new in sorted(edits, key=lambda x: -x[0]):
                    right[s:e] = new
                right = detok(" ".join(right))
                if r and 3 <= len(right.split()) <= 60:
                    k = rng.choice((0, 1, 2, 2, 2))
                    front = lead[len(lead) - min(k, len(lead)):]
                    add(fixed if r["fixes"] else clean, before(r, front), source, front + [r["text"]])
                lead.append(right)
    forms = tense_pairs()
    for r in cands:
        if half(r["doc"]) != "tune" or MESSY.search(r["input"] + r["target"]) or not 3 <= len(r["input"].split()) <= 60:
            continue
        a, b = list(WORDS.finditer(r["input"])), list(WORDS.finditer(r["target"]))
        got = changes([m.group() for m in a], [m.group() for m in b])
        verbs = [(i, n) for (i, j), n in got.items() if j == i + 1 and (a[i].group(), n) in forms]
        if len(got) == len(verbs) == 1 and len(a) == len(b):  # the editor's only change
            i, n = verbs[0]
            lead = [x for x in untouched.get((r["doc"], r["rev"]), []) if x != r["target"] and not MESSY.search(x)][:rng.choice((0, 1, 2))]
            add(fixed, before({"text": r["input"], "fixes": [[a[i].start(), a[i].end(), n]]}, lead), "se-tune", lead + [r["input"]])
    n = len(fixed)
    stories = []
    for p in sorted(Path("data/gutenberg/extra").glob("*.txt")):
        for para in paragraphs(p.read_text(encoding="utf-8", errors="replace")):
            parts = re.split(r'(?<=[.?!]["”])\s+(?=["“A-Z])|(?<=[.?!])\s+(?=["“A-Z])', normalize(para))
            for i in range(0, len(parts), 3):
                if len(parts[i:i + 3]) > 1 and all(usable(x) for x in parts[i:i + 3]):
                    stories.append(("stories", parts[i:i + 3]))
    threads = [("posts", v[i:i + 3]) for v in untouched.values() for v in [[x for x in v if not MESSY.search(x)]] for i in range(0, len(v), 3) if len(v[i:i + 3]) > 1]
    chat = [(s, [t]) for s, t in chat_hosts(rng)]
    rng.shuffle(clean)
    del clean[2 * n:]
    for pool_, share in ((stories, 2), (threads, 2), (chat, 1)):
        rng.shuffle(pool_)
        for source, parts in pool_[:share * n]:
            add(clean, {"text": " ".join(parts), "fixes": []}, source, parts)
    assert len(clean) >= 4 * n, (len(clean), n)
    rows = fixed + clean
    rng.shuffle(rows)
    k = len(rows) // 50
    for name, part in (("tense-dev", rows[:k]), ("tense-train", rows[k:])):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    print(len(rows), "rows", dict(Counter((r["source"], "fix" if r["fixes"] else "clean") for r in rows)), "\nTENSEDONE", flush=True)


def build():
    from nitpicky_eval.everyday import detok, key
    from nitpicky_eval.everyday_mlm import FCE_TRAIN, WI_TRAIN
    from scripts.mine_mistakes import half

    from .everyday_data import Guard, pool
    from .realword_data import POOL_MAX, chat_hosts
    rng, guard = random.Random(1216), Guard()
    held = set(json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))["fce_essays"])
    cands = [json.loads(x) for x in open("data/se3/cands.jsonl", encoding="utf-8")]
    block, untouched = kept_out(cands), posts(FOLDERS, "tune")
    seen, rows, n = set(), [], Counter()

    def add(r, source, alone=None):
        """alone: the row's own sentence(s), checked one by one; default: the whole text."""
        ks = [key(x) for x in (alone or [r["text"]])]
        if not all(ks) or ks[-1] in seen or any(k in block for k in ks) or any(guard.clash(x) for x in (alone or [r["text"]])):
            n[source + " dropped"] += 1
            return
        seen.add(ks[-1])
        rows.append({**r, "source": source})
        n[source] += 1
        n[source + " fixes"] += len(r["fixes"])

    swaps = defaultdict(Counter)  # right -> what people had written
    for r in cands:
        if half(r["doc"]) != "tune" or MESSY.search(r["input"] + r["target"]) or not 3 <= len(r["input"].split()) <= 60:
            continue
        got = row(r["input"], r["target"], guard)
        for s, e, right in got["fixes"]:
            swaps[right][got["text"][s:e]] += 1
        if got["fixes"] or rng.random() < 0.3:
            near = untouched.get((r["doc"], r["rev"]), [])
            k = rng.choice((0, 1, 2))
            lead = [x for x in near if x != r["target"] and not MESSY.search(x)][:k]
            add(before(got, lead), "se-tune", lead + [got["text"]])
    print(dict(n), sum(map(len, swaps.values())), "different swaps", flush=True)
    for name, it in (("fce", m2_pairs(FCE_TRAIN, held)), ("wi", m2_pairs(WI_TRAIN)),
                     ("se2", ((detok(a), detok(b)) for a, b in zip(*(Path(f"data/se2/se-rows.{x}").read_text(encoding="utf-8").splitlines() for x in ("src", "tgt")))))):
        for s, t in it:
            if 3 <= len(t.split()) <= 60:
                add(row(s, t, guard), name)
    print(dict(n), flush=True)
    clean = []
    for v in untouched.values():
        v = [x for x in v if not MESSY.search(x)]
        while v:
            k = rng.choice((1, 2, 3))
            clean.append(("untouched", v[:k]))
            v = v[k:]
    rng.shuffle(clean)
    clean = clean[:UNTOUCHED] + [(s, [t]) for s, t in pool(guard, rng)[:POOL_MAX] + chat_hosts(rng)]
    for source, parts in clean:
        text = " ".join(parts)
        r = swapped(text, rng, guard, swaps) if rng.random() < SWAP_SHARE else None
        add(r or {"text": text, "fixes": []}, source, parts)
    rng.shuffle(rows)
    k = len(rows) // 50
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in (("dev", rows[:k]), ("train", rows[k:])):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    (OUT / "meta.json").write_text(json.dumps({"rows": len(rows), "fixes": sum(len(r["fixes"]) for r in rows), "counts": n}, indent=1), encoding="utf-8")
    print(len(rows), "rows", dict(n), "\nROWSDONE", flush=True)


def selftest():
    from types import SimpleNamespace
    guard = SimpleNamespace(bad_words=set(), bad_typos=set())
    r = row("It had no affect on teh results, we seen it.", "It had no effect on the results; we saw it.", guard)
    assert r["text"] == "It had no affect on the results; we saw it." and r["fixes"] == [[10, 16, "effect"]], r
    b = before(r, ["I ran it twice."])
    s, e, w = b["fixes"][0]
    assert b["text"][s:e] == "affect" and w == "effect" and b["text"].startswith("I ran it twice. It had"), b
    assert row("The colour is fine.", "The color is fine.", guard)["fixes"] == []
    rng = random.Random(0)
    for _ in range(40):
        t = "We walked along the river after dinner yesterday."
        x = swapped(t, rng, guard, {"river": {"driver": 1}})
        s, e, w = x["fixes"][0]
        assert x["text"][s:e] != w and x["text"][:s] + w + x["text"][e:] == t, x
    assert guess("we", "he") and guess("do", "did") and guess("knew", "know") and guess("was", "is")
    assert not any(guess(a, b) for a, b in (("you", "your"), ("do", "does"), ("is", "are"), ("then", "than"), ("woke", "woken")))
    r = tense_row("Yesterday I goed and buy a milk , then I eat it .".split(), [(2, 3, "R:VERB:INFL", ["went"]), (4, 5, "R:VERB:TENSE", ["bought"]), (5, 6, "U:DET", []),
                                                                              (10, 11, "R:VERB:TENSE", ["ate"])])
    assert r["text"] == "Yesterday I went and buy milk, then I eat it." and [(r["text"][s:e], w) for s, e, w in r["fixes"]] == [("buy", "bought"), ("eat", "ate")], r
    print("reword_rows selftest ok")


def test_rows_keep_out_eval_text():
    """The built rows hold no sentence of a `test` post (run after build; skipped without the data)."""
    from nitpicky_eval.everyday import key
    from scripts.mine_mistakes import half
    if not (OUT / "train.jsonl").exists():
        return
    test = {key(r["input"]) for r in map(json.loads, open("data/se3/cands.jsonl", encoding="utf-8")) if half(r["doc"]) == "test"}
    bad = [r for f in ("train", "dev", "tense-train", "tense-dev") if (OUT / f"{f}.jsonl").exists() for r in map(json.loads, open(OUT / f"{f}.jsonl", encoding="utf-8")) if key(r["text"]) in test]
    assert not bad, bad[:3]
    print("no test sentence among the rows")


if __name__ == "__main__":
    {"build": build, "tense": tense, "selftest": selftest, "check": test_rows_keep_out_eval_text}[sys.argv[1]]()
