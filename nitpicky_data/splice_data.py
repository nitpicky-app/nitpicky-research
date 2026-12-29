"""Training rows for the comma-splice judge: is this comma a splice to fix (1) or a comma to keep (0)?

Each row is {"left", "right", "label", "source"}: the sentence up to the comma (comma left out) and the rest of it.
- learner (FCE v2.1 train minus everyday's held-out essays, W&I ABC train; annotator 0): a comma the annotator replaced with
  . ? ! or ; is 1; a comma no edit touches is 0. So the learner splices annotators leave are 0, as the benchmarks score them.
- wikinews (train-split articles, before 2022): two consecutive sentences joined with a comma, the second's first word lowercased
  unless spaCy calls it a proper noun or it is "I": 1. Their own commas: 0.
- fiction (EXTRA_BOOKS: public-domain novels by authors not in the fiction style set's 22 books, so none of its lines or documents)
  and stackexchange (the edited side of data/stack-edits.jsonl): commas with a full clause on both sides (everyday_commas.clause,
  cut at the neighbouring commas), kept as written by the author or a human editor: 0; a sample of their other commas: 0.
Never everyday dev/test (held-out essays and text keys), the GitHub Typo Corpus, the style sets or any tool's outputs.

uv run --extra models python -m nitpicky_data.splice_data fetch    (EXTRA_BOOKS into data/gutenberg/extra, ~10 MB)
uv run --extra models python -m nitpicky_data.splice_data build    -> data/splice/splice-{train,dev}.jsonl
uv run --extra models python -m nitpicky_data.splice_data build2   -> data/splice/cs2-{train,dev}.jsonl (+ real splice
    fixes and kept clause commas from Stack Exchange edits and NUCLE train; every evaluated set kept out by key)
"""
import json
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

OUT = Path("data/splice")
EXTRA = Path("data/gutenberg/extra")
# Published before 1931 by authors who died by 1955 (US public domain); none of them is in nitpicky_data/gutenberg.py's BOOKS.
EXTRA_BOOKS = {174: "Oscar Wilde", 1661: "Arthur Conan Doyle", 2852: "Arthur Conan Doyle", 74: "Mark Twain", 36: "H. G. Wells",
               35: "H. G. Wells", 160: "Kate Chopin", 284: "Edith Wharton", 4517: "Edith Wharton", 120: "Robert Louis Stevenson",
               113: "Frances Hodgson Burnett", 219: "Joseph Conrad", 345: "Bram Stoker", 1400: "Charles Dickens",
               1260: "Charlotte Bronte", 158: "Jane Austen", 2166: "H. Rider Haggard", 55: "L. Frank Baum", 514: "Louisa May Alcott"}
# EV10d's fresh check set: none of these is in BOOKS (the fiction style set) or EXTRA_BOOKS (the judge's training rows).
FRESH_BOOKS = {110: "Thomas Hardy", 209: "Henry James", 33: "Nathaniel Hawthorne", 236: "Rudyard Kipling", 558: "John Buchan",
               95: "Anthony Hope", 60: "Baroness Orczy", 289: "Kenneth Grahame", 73: "Stephen Crane", 233: "Theodore Dreiser",
               78: "Edgar Rice Burroughs", 1300: "Zane Grey"}
FRESH = Path("data/gutenberg/fresh")
FCE_TRAIN = Path("data/everyday/sources/fce/fce/m2/fce.train.gold.bea19.m2")
WI_TRAIN = Path("data/wi_locness/wi+locness/m2/ABC.train.gold.bea19.m2")
FIX_MARKS = {".", "?", "!", ";"}
QUOTES = re.compile(r"[\"“”‘’`]|(?<!\w)'|'(?!\w)")


def fetch(which="extra"):
    from .gutenberg import MIRROR
    books, folder = (FRESH_BOOKS, FRESH) if which == "fresh" else (EXTRA_BOOKS, EXTRA)
    folder.mkdir(parents=True, exist_ok=True)
    for book in books:
        path = folder / f"pg{book}.txt"
        if not path.exists():
            req = urllib.request.Request(MIRROR.format(id=book), headers={"User-Agent": "research-script"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                path.write_bytes(resp.read())
            time.sleep(2)  # the mirror's robot rules
        title = re.search(r"Title: (.*)", path.read_text(encoding="utf-8-sig", errors="replace"))
        print(book, books[book], "|", title and title.group(1).strip(), f"{path.stat().st_size // 1000} KB")


def held():
    from nitpicky_eval.everyday import key
    h = json.loads(Path("data/everyday/heldout.json").read_text(encoding="utf-8"))
    return set(h["fce_essays"]), set(h["keys"]), key


def learner_rows():
    from nitpicky_eval.everyday import detok, fce_essay_ids
    essays_out, keys_out, key = held()
    rows = []
    for path in (FCE_TRAIN, WI_TRAIN):
        blocks = path.read_text(encoding="utf-8").strip().split("\n\n")
        essays = fce_essay_ids(path) if path == FCE_TRAIN else [""] * len(blocks)
        for essay, block in zip(essays, blocks):
            if essay is None or f"fce:{essay}" in essays_out:
                continue
            lines = block.split("\n")
            toks = lines[0][2:].split()
            if key(" ".join(toks)) in keys_out:
                continue
            edits = []
            for a in lines[1:]:
                span, _, corr, *_, who = a[2:].split("|||")
                if who == "0":
                    s, e = map(int, span.split())
                    edits.append((s, e, corr))
            for i, t in enumerate(toks):
                if t != "," or i < 2 or i + 2 >= len(toks) or not toks[i + 1][:1].isalpha():
                    continue
                touch = [(s, e, c) for s, e, c in edits if s <= i < e or (s == e and s in (i, i + 1))]
                if not touch:
                    label = 0
                elif any(s == i and c.split()[:1] and c.split()[0] in FIX_MARKS for s, e, c in touch):
                    label = 1
                else:
                    continue
                rows.append({"left": detok(" ".join(toks[:i])), "right": detok(" ".join(toks[i + 1:])), "label": label,
                             "source": "fce" if path == FCE_TRAIN else "wi"})
    return rows


def commas(sent):
    """(left, right) at each ", " between two words of a sentence."""
    out = []
    for m in re.finditer(r"(?<=[A-Za-z']), (?=[A-Za-z])", sent):
        out.append((sent[:m.start()], sent[m.end():]))
    return out


def two_clauses(left, right):
    from nitpicky_eval.everyday_commas import clause, nlp
    cl = left.split(", ")[-1]
    cr = right.split(", ")[0]
    return clause(nlp()(cl)) == "main" and clause(nlp()(cr)) in ("main", "imperative")


def native_rows(name, sents, rng, n_splice, n_plain):
    """Kept two-clause commas (deliberate splices) and other commas of native sentences, all 0."""
    splices, plain = [], []
    rng.shuffle(sents)
    for s in sents:
        if len(splices) >= n_splice and len(plain) >= n_plain:
            break
        for left, right in commas(s):
            if len(left.split()) < 2 or len(right.split()) < 2:
                continue
            if len(splices) < n_splice and two_clauses(left, right):
                splices.append({"left": left, "right": right, "label": 0, "source": f"{name}-splice"})
            elif len(plain) < n_plain and rng.random() < 0.3:
                plain.append({"left": left, "right": right, "label": 0, "source": name})
    return splices + plain


def fiction_sentences(folder=EXTRA):
    from .gutenberg import paragraphs, usable
    from .rewrite_set import SENTENCE_BREAK
    from .sources import normalize
    out = []
    for path in sorted(folder.glob("pg*.txt")):
        for para in paragraphs(normalize(path.read_text(encoding="utf-8-sig"))):
            out += [s for s in SENTENCE_BREAK.split(para) if usable(s) and not QUOTES.search(s)]
    return out


def wikinews_rows(rng, n_pos, n_plain, limit_s=300):
    from nitpicky_eval.everyday_commas import nlp
    from .rewrite_set import SENTENCE_BREAK, split_of
    from .sources import wikinews
    pos, plain, t0 = [], [], time.time()
    ok = lambda s: s.isascii() and not QUOTES.search(s) and 4 <= len(s.split()) <= 22 and s[-1] == "." and s[:1].isupper()
    for doc, paras in wikinews():
        if split_of(doc) != "train":
            continue
        for para in paras:
            sents = SENTENCE_BREAK.split(para)
            for a, b in zip(sents, sents[1:]):
                if len(pos) < n_pos and ok(a) and ok(b) and rng.random() < 0.5:
                    first = nlp()(b)[0]
                    nb = b if first.pos_ == "PROPN" or first.text == "I" else b[0].lower() + b[1:]
                    pos.append({"left": a[:-1], "right": nb, "label": 1, "source": "wikinews-joined"})
                if len(plain) < n_plain and ok(a) and rng.random() < 0.2:
                    plain += [{"left": l, "right": r, "label": 0, "source": "wikinews"} for l, r in commas(a)[:1]]
        if (len(pos) >= n_pos and len(plain) >= n_plain) or time.time() - t0 > limit_s:
            break
    return pos + plain


def build():
    rng = random.Random(10)
    rows = learner_rows()
    print("learner", Counter((r["source"], r["label"]) for r in rows), flush=True)
    learner0 = [r for r in rows if r["label"] == 0]
    rng.shuffle(learner0)
    rows = [r for r in rows if r["label"] == 1] + learner0[:12000]
    rows += wikinews_rows(rng, 6000, 3000)
    print("wikinews done", flush=True)
    rows += native_rows("fiction", fiction_sentences(), rng, 5000, 3000)
    se = [json.loads(l)["target"] for l in Path("data/stack-edits.jsonl").read_text(encoding="utf-8").splitlines()]
    se = [s for s in se if s.isascii() and not QUOTES.search(s) and 4 <= len(s.split()) <= 40 and "http" not in s]
    rows += native_rows("stackexchange", se, rng, 4000, 2000)
    rng.shuffle(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    dev = rows[:1500]
    for name, part in (("dev", dev), ("train", rows[1500:])):
        with open(OUT / f"splice-{name}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in part)
    print("rows", Counter((r["source"], r["label"]) for r in rows))


def unedited_posts():
    """Sentences of Stack Exchange posts with one body version (never edited) from the 8 reserved sites, every fresh-test post out."""
    import xml.etree.ElementTree as ET
    from .rewrite_set import SENTENCE_BREAK
    from .stackedits import prose
    test = {json.loads(l)["doc"] for l in Path("data/fresh-test.jsonl").read_text(encoding="utf-8").splitlines()}
    out = []
    for path in sorted(Path("data/stackexchange-test").glob("*.PostHistory.xml")):
        site, bodies = path.name.split(".")[0], {}
        for _, row in ET.iterparse(path):
            if row.tag == "row" and row.get("PostHistoryTypeId") in ("2", "5", "8") and row.get("Text"):
                bodies.setdefault(row.get("PostId"), []).append(row.get("Text"))
            row.clear()
        for post, texts in bodies.items():
            if len(texts) == 1 and f"se-{site}-{post}" not in test:
                out += [s for para in prose(texts[0]) for s in SENTENCE_BREAK.split(para)
                        if s.isascii() and 4 <= len(s.split()) <= 35 and s[:1].isupper() and s[-1:] in ".?!" and "http" not in s]
    return out


def fresh():
    """data/splice/fresh-{fiction,casual}.txt: per side 250 lines with a two-clause comma and 250 random lines (EV10d)."""
    rng = random.Random(40)
    for name, sents in (("fiction", fiction_sentences(FRESH)), ("casual", unedited_posts())):
        sents = list(dict.fromkeys(sents))
        rng.shuffle(sents)
        spliced = []
        for s in sents:
            if len(spliced) == 250:
                break
            if any(len(l.split()) >= 2 and len(r.split()) >= 2 and two_clauses(l, r) for l, r in commas(s)):
                spliced.append(s)
        rest = [s for s in sents if s not in set(spliced)][:250]
        (OUT / f"fresh-{name}.txt").write_text("\n".join(spliced + rest) + "\n", encoding="utf-8")
        print(name, len(sents), "sentences;", len(spliced), "with a two-clause comma +", len(rest), "random")


# --- CS2: real splice fixes and the clause commas the same editors kept

SE_PAIRS = (Path("data/stackexchange-more/stack-edits-more.jsonl"), Path("data/stack-edits.jsonl"))
NUCLE = Path("data/nucle/bea2019/nucle.train.gold.bea19.m2")
RESERVED = {p.name.split(".")[0] for p in Path("data/stackexchange-test").glob("*.PostHistory.xml")}
PLAIN_W = re.compile(r"[A-Za-z][A-Za-z']*")


def splice_at(a, b):
    """Word indexes i of a (source words) where the edit to b turns "x, w" into "x. W" / "x? W" / "x! W" / "x; w", both words kept."""
    from difflib import SequenceMatcher
    if not {w[:-1] for w in a if w.endswith(",")} & {w[:-1] for w in b[:-1] if w[-1:] in ".?!;"}:
        return []
    out = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "replace" or i2 - i1 != j2 - j1:
            continue
        for i, j in zip(range(i1, i2), range(j1, j2)):
            m = b[j][-1:]
            if not a[i].endswith(",") or b[j][:-1] != a[i][:-1] or m not in ".?!;" or i + 1 >= len(a) or j + 1 >= len(b):
                continue
            nx = a[i + 1]
            if nx[:1].isalpha() and b[j + 1] == (nx if m == ";" else nx[:1].upper() + nx[1:]):
                out.append(i)
    return out


def kept_at(a, b):
    """Word indexes i of a where "x, w" sits inside a block both versions share word for word."""
    from difflib import SequenceMatcher
    out = []
    for op, i1, i2, _, _ in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out += [i for i in range(i1, i2 - 1) if a[i].endswith(",") and PLAIN_W.fullmatch(a[i][:-1]) and PLAIN_W.match(a[i + 1])]
    return out


def blocked():
    """hit(*texts): a text's key is in an evaluated set (se2.protected), the 8 reserved SE sites (hashed keys) or our spot
    sentences (every text column of runs/spot-grammarly.tsv). Keys stay in memory; nothing is printed."""
    from nitpicky_eval.everyday import key
    from . import se2
    keys = set().union(*se2.protected().values())
    test_site = set((se2.OUT / "test-site-keys.txt").read_text(encoding="utf-8").split())
    keys |= {key(l.split("\t")[-1]) for l in Path("runs/spot-grammarly.tsv").read_text(encoding="utf-8").splitlines()[1:]} - {""}
    return lambda *texts: any((k := key(x)) in keys or se2.h(k) in test_site for x in texts)


def sides_row(left, right, label, source):
    return {"left": left, "right": right, "label": label, "source": source}


def se_cs2(hit, rng, n_kept=5000, n_plain=2500, limit_s=1500):
    """SE pairs (no reserved site): every splice fix between two clauses is 1; clause commas (then a sample of plain ones) kept word
    for word in pairs the editor changed elsewhere are 0, until the quotas or the time limit."""
    pairs = [json.loads(l) for p in SE_PAIRS for l in p.read_text(encoding="utf-8").splitlines()]
    pairs = [r for r in pairs if r["input"] != r["target"] and r["source"].split("-", 1)[-1] not in RESERVED and r["input"].isascii()
             and not QUOTES.search(r["input"]) and "http" not in r["input"] and 4 <= len(r["input"].split()) <= 60]
    rng.shuffle(pairs)
    pos, kept, plain, seen, t0, n_hit = [], [], [], set(), time.time(), 0
    for r in pairs:
        a, b = r["input"].split(), r["target"].split()
        fix = splice_at(a, b)
        want_neg = (len(kept) < n_kept or len(plain) < n_plain) and time.time() - t0 < limit_s
        if not fix and not want_neg:
            continue
        if r["input"] in seen or hit(r["input"], r["target"]):
            n_hit += 1
            continue
        seen.add(r["input"])
        for i in fix:
            left, right = " ".join(a[:i + 1]).rstrip(","), " ".join(a[i + 1:])
            if two_clauses(left, right):
                pos.append(sides_row(left, right, 1, "se-fix"))
        for i in kept_at(a, b) if not fix and want_neg else ():
            left, right = " ".join(a[:i + 1]).rstrip(","), " ".join(a[i + 1:])
            if len(left.split()) < 2 or len(right.split()) < 2:
                continue
            if len(kept) < n_kept and two_clauses(left, right):
                kept.append(sides_row(left, right, 0, "se-kept-splice"))
            elif len(plain) < n_plain and rng.random() < 0.3:
                plain.append(sides_row(left, right, 0, "se-kept"))
    print(f"SE: {len(pairs)} pairs, {n_hit} blocked or repeated; {len(pos)} fixes, {len(kept)} kept clause commas, {len(plain)} plain, "
          f"{time.time() - t0:.0f} s", flush=True)
    return pos + kept + plain


def nucle_cs2(hit, rng, n_kept=3000, n_plain=2000):
    """NUCLE train, annotator 0: a comma whose edit starts with . ? ! ; between two clauses is 1; untouched clause commas (then a
    sample of other untouched commas) are 0."""
    from nitpicky_eval.everyday import detok
    blocks = NUCLE.read_text(encoding="utf-8").strip().split("\n\n")
    rng.shuffle(blocks)
    pos, kept, plain, n_hit = [], [], [], 0
    for block in blocks:
        lines = block.split("\n")
        toks = lines[0][2:].split()
        spots = [i for i, t in enumerate(toks) if t == "," and 2 <= i and i + 2 < len(toks) and toks[i + 1][:1].isalpha()]
        if not spots:
            continue
        if hit(detok(" ".join(toks))):
            n_hit += 1
            continue
        edits = []
        for a in lines[1:]:
            span, _, corr, *_, who = a[2:].split("|||")
            if who == "0":
                s, e = map(int, span.split())
                edits.append((s, e, corr))
        for i in spots:
            touch = [(s, e, c) for s, e, c in edits if s <= i < e or (s == e and s in (i, i + 1))]
            fixed = any(s == i and c.split()[:1] and c.split()[0] in FIX_MARKS for s, e, c in touch)
            if not fixed and (touch or (len(kept) >= n_kept and len(plain) >= n_plain)):
                continue
            left, right = detok(" ".join(toks[:i])), detok(" ".join(toks[i + 1:]))
            if fixed:
                if two_clauses(left, right):
                    pos.append(sides_row(left, right, 1, "nucle-fix"))
            elif len(kept) < n_kept and two_clauses(left, right):
                kept.append(sides_row(left, right, 0, "nucle-kept-splice"))
            elif len(plain) < n_plain and rng.random() < 0.3:
                plain.append(sides_row(left, right, 0, "nucle-kept"))
    print(f"NUCLE: {len(blocks)} sentences, {n_hit} blocked; {len(pos)} fixes, {len(kept)} kept clause commas, {len(plain)} plain",
          flush=True)
    return pos + kept + plain


def build2():
    """cs2-{train,dev} = EV10c's rows (its dev stays dev) + the new rows, deduped on the row's text; 6% of the new rows go to dev."""
    from nitpicky_eval.everyday import key
    rng = random.Random(29)
    hit = blocked()
    read = lambda n: [json.loads(l) for l in (OUT / f"splice-{n}.jsonl").read_text(encoding="utf-8").splitlines()]
    old_train, old_dev = read("train"), read("dev")
    have = {key(r["left"] + " " + r["right"]) for r in old_train + old_dev}
    new = []
    for r in nucle_cs2(hit, rng) + se_cs2(hit, rng):
        k = key(r["left"] + " " + r["right"])
        if k not in have:
            have.add(k)
            new.append(r)
    rng.shuffle(new)
    cut = len(new) * 6 // 100
    train, dev = old_train + new[cut:], old_dev + new[:cut]
    rng.shuffle(train)
    for name, part in (("dev", dev), ("train", train)):
        with open(OUT / f"cs2-{name}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in part)
    c = Counter((r["source"], r["label"]) for r in train + dev)
    meta = {"train": len(train), "dev": len(dev), "new": len(new), "by_source": {f"{s}:{l}": n for (s, l), n in sorted(c.items())}}
    (OUT / "cs2-meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


def selftest():
    a = "Thanks for your letter, it was great .".split()
    assert splice_at(a, "Thanks for your letter. It was great .".split()) == [3]
    assert splice_at(a, "Thanks for your letter; it was great .".split()) == [3]
    assert splice_at(a, "Thanks for your letter. Was great .".split()) == []
    assert splice_at(a, "Thanks for your note. It was great .".split()) == []
    assert kept_at("I came, I saw it".split(), "I came, I saw that".split()) == [1]
    assert kept_at("I came, I saw".split(), "I came. I saw".split()) == []
    print("ok")


if __name__ == "__main__":
    {"fetch": fetch, "build": build, "fresh": fresh, "build2": build2, "selftest": selftest}[sys.argv[1]](*sys.argv[2:])
