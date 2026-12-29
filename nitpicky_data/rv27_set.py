"""The long-text set, data/rv/long/{dev,test}.jsonl (+ SHA256SUMS), split by document.

uv run --no-sync python -m nitpicky_data.rv27_set

Per half: 75 single paragraphs (100-250 words; 15 each from IteraTeR-HUMAN doc-level Wikipedia/Wikinews pre-revision text, Stack
Exchange pre-edit posts, Gutenberg, Wikinews before 2022, Wikinews 2025-2026) and 20 documents (3-8 consecutive paragraphs, 400-1,500
words; Stack Exchange 8, Gutenberg 4, Wikinews 4, fresh Wikinews 4). One item per source document. Excluded by document and by any
sentence (>= 6 words): RV1 dev/test, the old 200, the grammar benchmarks, every JSON/JSONL under data/rv/ but data/rv/long/, and
the Smaug-era rewriter inputs. Prints counts and hashes only: no passage of either half is printed.
"""
import bz2
import hashlib
import itertools
import json
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from nitpicky_eval.baselines import detok

from .gutenberg import ARCHAIC, DIALECT, SINGLE_QUOTED, normalize
from .rv_data import Excluded, key
from .rv_set import extra_gutenberg, half
from .sources import clean_wikitext, gutenberg
from .stackedits import prose

OUT = Path("data/rv/long")
PARAS = {"iterater": 15, "stackexchange": 15, "gutenberg": 15, "wikinews": 15, "wikinews-fresh": 15}  # per half
DOCS = {"stackexchange": 8, "gutenberg": 4, "wikinews": 4, "wikinews-fresh": 4}
SLICE = {"iterater": "needs_work", "stackexchange": "needs_work", "gutenberg": "already_clear", "wikinews": "already_clear",
         "wikinews-fresh": "fresh"}
PARA_WORDS, DOC_WORDS, DOC_PARAS, DOC_PARA_MIN = (100, 250), (400, 1500), (3, 8), 12
SE_CUTOFF = "2022-11-30"  # no chatbot-era text
EXCLUDE_FILES = ["data/rv", "data/job-llm/rw2", "data/job-llm/rw3", "data/train/reword.source.jsonl",
                 *map(str, Path("data/job-llm").glob("rw[23]*.jsonl"))]


def clean(p):
    """rewrite_set.clean_passage without its length limits."""
    return (p.isascii() and p.lstrip('"')[:1].isupper() and p[-1:] in ('.', '?', '!', '"') and p.count('"') % 2 == 0
            and p.count("(") == p.count(")") and not re.search(r"[_*\[\]|<>#&]|--|\.\.|\s[,.;:!?]|\d\s(?:st|nd|rd|th)\b|^[A-Z]{3,}", p)
            and not (ARCHAIC.search(p) or DIALECT.search(p) or SINGLE_QUOTED.search(p)))


def n_words(paras):
    return sum(len(p.split()) for p in paras)


def is_para(p):
    return PARA_WORDS[0] <= len(p.split()) <= PARA_WORDS[1] and clean(p)


def is_doc(paras):
    return (DOC_PARAS[0] <= len(paras) <= DOC_PARAS[1] and DOC_WORDS[0] <= n_words(paras) <= DOC_WORDS[1]
            and all(clean(p) and len(p.split()) >= DOC_PARA_MIN for p in paras))


def windows(paras, from_start=False):
    """Runs of consecutive paragraphs that make a document: from each start the longest run that fits (only the first start if
    from_start)."""
    found = []
    for s in [0] if from_start else range(len(paras)):
        for e in range(min(len(paras), s + DOC_PARAS[1]), s + DOC_PARAS[0] - 1, -1):
            if is_doc(paras[s:e]):
                found.append(paras[s:e])
                break
    return found


# ---------------------------------------------------------------- exclusions

SENT = re.compile(r'(?<=[.?!"])\s+(?=["A-Z])')


class Excl:
    """rv_data.Excluded (RV1 docs and texts, the old 200, test_sentences) + docs and sentence keys of every rewriter file."""

    def __init__(self):
        self.base, self.docs, self.keys = Excluded(), set(), set()
        files = [p for f in EXCLUDE_FILES for p in ([Path(f)] if Path(f).is_file() else Path(f).rglob("*.json*"))
                 if p.suffix in (".json", ".jsonl") and OUT not in p.parents]
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            for line in (text.splitlines() if path.suffix == ".jsonl" else [text]):
                try:
                    self.walk(json.loads(line))
                except ValueError:
                    continue
        print(len(files), "files:", len(self.docs), "documents and", len(self.keys), "sentence keys excluded", flush=True)

    def walk(self, x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("doc", "doc_id") and isinstance(v, (str, int)):
                    self.docs.add(str(v))
                self.walk(v)
        elif isinstance(x, list):
            for v in x:
                self.walk(v)
        elif isinstance(x, str) and len(x.split()) >= 6:
            for part in x.split("[*]"):
                self.keys.add(hash(key(part)))
                self.keys.update(hash(key(s)) for s in SENT.split(part) if len(s.split()) >= 6)

    def __call__(self, doc, paras):
        if {doc, doc.removeprefix("iterater-")} & self.docs or self.base(doc, *paras):
            return True
        return any(hash(key(t)) in self.keys for p in paras for t in [p, *(s for s in SENT.split(p) if len(s.split()) >= 6)])


# ---------------------------------------------------------------- sources: (source, doc, paragraph candidates, document candidates)

def iterater_docs(root="data/iterater/IteraTeR/human_doc_level"):
    """IteraTeR-HUMAN doc-level, Wikipedia/Wikinews part (no "." in the id), the earliest revision of each document."""
    first = {}
    for split in ("train", "dev", "test"):
        for line in open(Path(root) / f"{split}.json", encoding="utf-8"):
            r = json.loads(line)
            if "." not in str(r["doc_id"]) and r["revision_depth"] < first.get(r["doc_id"], {"revision_depth": 1e9})["revision_depth"]:
                first[r["doc_id"]] = r
    for doc_id, r in first.items():
        text = " ".join(detok(normalize(r["before_revision"])).split())
        yield "iterater", f"iterater-{doc_id}", [text] if is_para(text) else [], []


def se_posts(root="data/stackexchange"):
    """The first body of posts created before SE_CUTOFF that were edited later. A document = the whole post when nothing but prose
    is in it; a paragraph = one prose paragraph."""
    for path in sorted(Path(root).glob("*.PostHistory.xml")):
        site, found, edited = path.name.split(".")[0], {}, set()
        for _, row in ET.iterparse(path):
            if row.tag == "row":
                kind, post = row.get("PostHistoryTypeId"), row.get("PostId")
                if kind == "2" and row.get("CreationDate", "9") < SE_CUTOFF and row.get("Text"):
                    body = normalize(row.get("Text"))
                    paras = prose(body)
                    blocks = [b for b in re.split(r"\n\s*\n", re.sub(r"```.*?```", "", body, flags=re.S).replace("\r\n", "\n")) if b.strip()]
                    docs = [paras] if len(paras) == len(blocks) and is_doc(paras) else []
                    singles = [p for p in paras if is_para(p)]
                    if docs or singles:
                        found[post] = (singles, docs)
                elif kind == "5" and post in found:
                    edited.add(post)
                row.clear()
        print(site, len(found), "candidate posts,", len(edited), "edited later", flush=True)
        for post in sorted(edited):
            yield "stackexchange", f"se-{site}-{post}", *found[post]


def fresh_gutenberg():
    """The 12 FRESH_BOOKS novels (grammar's EV10d test lines only, never a rewriter file), chunked like rv_set.extra_gutenberg."""
    from .gutenberg import paragraphs
    from .splice_data import FRESH, FRESH_BOOKS
    for book in FRESH_BOOKS:
        paras = paragraphs(normalize((FRESH / f"pg{book}.txt").read_text(encoding="utf-8-sig")))
        for start in range(0, len(paras), 50):
            yield f"pg{book}-{start // 50}", paras[start:start + 50]


def gutenberg_docs():
    for doc, paras in itertools.chain(gutenberg(), extra_gutenberg(), fresh_gutenberg()):
        yield "gutenberg", doc, [p for p in paras if is_para(p)], windows(paras)


def wikinews_docs(path="data/wikinews/enwikinews-latest-pages-articles.xml.bz2"):
    """Paragraphs = the article's wikitext lines (sources.wikinews joins them into one); before 2022 -> wikinews, 2025+ -> fresh."""
    with bz2.open(path, "rb") as f:
        for _, elem in ET.iterparse(f):
            if not elem.tag.endswith("}page"):
                continue
            ns = elem.tag[:-4]
            text = elem.findtext(f"{ns}revision/{ns}text") or ""
            date = re.search(r"\{\{date\|[^{}]*?(\d{4})\s*\}\}", text, re.I)
            if elem.findtext(f"{ns}ns") == "0" and date and not text.lower().startswith("#redirect"):
                year = int(date.group(1))
                source = "wikinews" if year < 2022 else "wikinews-fresh" if year >= 2025 else None
                if source:
                    paras = [" ".join(normalize(l).split()) for l in clean_wikitext(text).split("\n") if l.strip()]
                    yield source, f"wikinews-{elem.findtext(f'{ns}id')}", [p for p in paras if is_para(p)], windows(paras, from_start=True)
            elem.clear()


# ---------------------------------------------------------------- selection

def main():
    rng = random.Random(27)
    excl = Excl()
    pool = defaultdict(list)  # (half, source) -> (doc, singles, docs)
    dropped = Counter()
    for source, doc, singles, docs in itertools.chain(iterater_docs(), se_posts(), gutenberg_docs(), wikinews_docs()):
        if not (singles or docs):
            continue
        if excl(doc, singles + [p for d in docs for p in d]):
            dropped[source] += 1
            continue
        pool[half(doc), source].append((doc, singles, docs))
    print("excluded candidate documents:", dict(dropped), flush=True)
    items = []
    for h in ("dev", "test"):
        used = set()
        for kind, quota, pick in (("doc", DOCS, 2), ("para", PARAS, 1)):
            carry = Counter()
            for source in PARAS:  # slice order: a source's shortfall moves to the next source of the same slice
                want = quota.get(source, 0) + carry[SLICE[source]]
                cands = [(doc, (s if kind == "para" else d)) for doc, s, d in pool[h, source] if doc not in used and (s if kind == "para" else d)]
                rng.shuffle(cands)
                got = cands[:want]
                for doc, options in got:
                    used.add(doc)
                    paras = rng.choice(options) if kind == "doc" else [rng.choice(options)]
                    items.append({"half": h, "kind": kind, "slice": SLICE[source], "source": source, "doc": doc,
                                  "paragraphs": len(paras), "words": n_words(paras), "text": "\n\n".join(paras)})
                carry[SLICE[source]] = want - len(got)
                print(h, kind, source, "picked", len(got), "of", want, "| pool", len(cands), flush=True)
            if any(carry.values()):
                print(h, kind, "SHORT by slice:", dict(carry), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sums = []
    for h in ("dev", "test"):
        part = [r for r in items if r["half"] == h]
        counts = Counter()
        for r in part:
            counts[r["kind"]] += 1
            r["id"] = f"rv27-{h}-{r['kind'][0]}{counts[r['kind']] - 1:03d}"
        path = OUT / f"{h}.jsonl"
        path.write_text("".join(json.dumps({"id": r.pop("id"), **r}, ensure_ascii=False) + "\n" for r in part), encoding="utf-8", newline="\n")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        sums.append(f"{digest}  {h}.jsonl\n")
        for kind in ("para", "doc"):
            sel = [r for r in part if r["kind"] == kind]
            print(h, kind, len(sel), dict(Counter(r["source"] for r in sel)), "words", sum(r["words"] for r in sel),
                  "over 120 words", sum(any(len(p.split()) > 120 for p in r["text"].split("\n\n")) for r in sel),
                  "paragraphs", dict(Counter(r["paragraphs"] for r in sel)), flush=True)
        print(h, "sha256", digest, flush=True)
    (OUT / "SHA256SUMS").write_text("".join(sums), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
