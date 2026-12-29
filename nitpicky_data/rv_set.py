"""The rewriter's 1,000-passage test set, 500 dev / 500 test, split by source document and length-stratified.

uv run --no-sync python -m nitpicky_data.rv_set            (the set)
uv run --no-sync python -m nitpicky_data.rv_set context    (neighbour context per passage, for RV13)

Slices (per half): "needs work" = the pre-revision side of real human revisions (IteraTeR-HUMAN Wikipedia clarity/fluency
sentences, Stack Exchange edit sources), "already clear" = Gutenberg and Wikinews (before 2022) passages, "fresh" = Wikinews
articles dated 2025-2026 (after Qwen3's training cutoff; never in any training pool, whose Wikinews stops at 2021).
Every document in the rewriter's training inputs (RW2, RW3, reword-1) and in the old 200-passage test is excluded.
Writes data/rv/{dev,test}.jsonl and data/rv/test_docs.json (every document used, both halves, for the data worker to exclude).
The test half is read once, at adoption (RV22): nothing here prints its passages.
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

from .gutenberg import normalize, paragraphs, split_paragraphs
from .rewrite_set import chunks, clean_passage
from .sources import DANGLING, clean_wikitext, gutenberg, wikinews
from .splice_data import EXTRA, EXTRA_BOOKS

OUT = Path("data/rv")
QUOTA = {"iterater": 100, "stackexchange": 100, "gutenberg": 100, "wikinews": 100, "wikinews-fresh": 100}  # per half
SLICE = {"iterater": "needs_work", "stackexchange": "needs_work", "gutenberg": "already_clear", "wikinews": "already_clear",
         "wikinews-fresh": "fresh"}
STRATA = ((12, 24, "short"), (25, 49, "medium"), (50, 90, "long"))
MAX_PER_DOC = 3
USED = ["data/job-llm/rw2/inputs.jsonl", "data/job-llm/rw2/rw2b-inputs.jsonl", "data/job-llm/rw2/test-inputs.jsonl",
        "data/job-llm/rw3/inputs.jsonl", "data/job-llm/rw3/test-inputs.jsonl", "data/train/reword.source.jsonl",
        "eval_sets/rewrite_test.jsonl"]
SE_FILES = ["data/stack-edits.jsonl", "data/stackexchange-more/stack-edits-more.jsonl"]
BAD = re.compile(r"[_*\[\]|<>#&{}\\`~^=@$]|https?:|www\.|--|\.\.|\s[,.;:!?]|\s{2}")


def stratum(text):
    n = len(text.split())
    return next((name for lo, hi, name in STRATA if lo <= n <= hi), None)


def half(doc):
    """By document, so one article, book chunk or post never sits in both halves."""
    return "dev" if int(hashlib.sha256(doc.encode()).hexdigest(), 16) % 2 == 0 else "test"


def plain_sentence(text):
    """A clean single human sentence or short passage (12-90 words) a rewriter can be shown as is."""
    return (stratum(text) is not None and text.isascii() and text[:1].isupper() and text[-1] in '.?!"'
            and text.count('"') % 2 == 0 and text.count("(") == text.count(")") and not BAD.search(text) and not DANGLING.search(text))


def iterater_rows(root="data/iterater/IteraTeR/human_sent_level"):
    """IteraTeR-HUMAN, Wikipedia/Wikinews part only (the arXiv part stays out, DATA_LICENSES.md), clarity and fluency edits."""
    for split in ("train", "dev", "test"):
        for line in open(Path(root) / f"{split}.json", encoding="utf-8"):
            r = json.loads(line)
            if r["labels"] not in ("clarity", "fluency") or "." in str(r["doc_id"]):
                continue
            before, after = (" ".join(detok(normalize(r[k])).split()) for k in ("before_sent", "after_sent"))
            if before != after and plain_sentence(before) and "Category:" not in before:
                yield f"iterater-{r['doc_id']}", before, {"label": r["labels"], "human_revision": after}


def se_rows():
    for path in SE_FILES:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            text = " ".join(normalize(r["input"]).split())
            if r["input"] != r["target"] and plain_sentence(text):
                yield r["doc"], text, {"site": r["source"], "human_revision": " ".join(normalize(r["target"]).split())}


def paragraph_rows(docs):
    for doc, paras in docs:
        for para in paras:
            for passage in chunks(para):
                if clean_passage(passage):
                    yield doc, passage, {}


def extra_gutenberg():
    """The 19 extra public-domain books (grammar's comma-splice judge rows, never the rewriter's), chunked as sources.gutenberg():
    the fixed book list's documents are nearly all in the rewriter's training inputs."""
    for book in EXTRA_BOOKS:
        paras = paragraphs(normalize((EXTRA / f"pg{book}.txt").read_text(encoding="utf-8-sig")))
        for start in range(0, len(paras), 50):
            yield f"pg{book}-{start // 50}", paras[start:start + 50]


def fresh_wikinews(path="data/wikinews/enwikinews-latest-pages-articles.xml.bz2", first_year=2025):
    """Wikinews articles dated 2025 or later (the dump is 2026-11-04), as sources.wikinews() reads the older ones."""
    with bz2.open(path, "rb") as f:
        for _, elem in ET.iterparse(f):
            if not elem.tag.endswith("}page"):
                continue
            ns = elem.tag[:-4]
            text = elem.findtext(f"{ns}revision/{ns}text") or ""
            date = re.search(r"\{\{date\|[^{}]*?(\d{4})\s*\}\}", text, re.I)
            if elem.findtext(f"{ns}ns") == "0" and date and int(date.group(1)) >= first_year and not text.lower().startswith("#redirect"):
                yield f"wikinews-{elem.findtext(f'{ns}id')}", split_paragraphs(normalize(clean_wikitext(text)))
            elem.clear()


def pick(name, rows, used_docs, used_texts, rng, carry):
    """Per half: the source's quota spread evenly over the length strata it has, at most MAX_PER_DOC passages per document."""
    pool = defaultdict(list)  # (half, stratum) -> candidates
    seen = set()
    for doc, text, extra in rows:
        if doc in used_docs or text in used_texts or text in seen:
            continue
        seen.add(text)
        pool[half(doc), stratum(text)].append((doc, text, extra))
    chosen = []
    for h in ("dev", "test"):
        strata = [s for _, _, s in STRATA if pool[h, s]]
        per_doc, need = Counter(), QUOTA[name] + carry.pop(h, 0)
        for k, s in enumerate(strata):
            want = need // (len(strata) - k)  # an exhausted stratum's share moves to the next ones
            cands = pool[h, s]
            rng.shuffle(cands)
            got = 0
            for doc, text, extra in cands:
                if got == want:
                    break
                if per_doc[doc] < MAX_PER_DOC:
                    per_doc[doc] += 1
                    got += 1
                    chosen.append({"half": h, "slice": SLICE[name], "source": name, "stratum": s, "doc": doc, "text": text, **extra})
            need -= got
        carry[h] = need  # a shortfall moves to the next source of the same slice
        print(name, h, "short of quota by", need, "| pool", {s: len(pool[h, s]) for _, _, s in STRATA}, flush=True)
    return chosen


def main():
    rng = random.Random(1130)
    used_docs, used_texts = set(), set()
    for path in USED:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            used_docs.add(r.get("doc")), used_texts.add(r["text"])
    print(len(used_docs), "documents already used by the rewriter or the old test: excluded", flush=True)
    rows, carry = [], {}
    for name, source in [("iterater", iterater_rows()), ("stackexchange", se_rows()),
                         ("gutenberg", paragraph_rows(itertools.chain(gutenberg(), extra_gutenberg()))),
                         ("wikinews", paragraph_rows(wikinews())), ("wikinews-fresh", paragraph_rows(fresh_wikinews()))]:
        if name in ("gutenberg", "wikinews-fresh"):
            carry = {}  # a new slice starts
        rows += pick(name, source, used_docs, used_texts, rng, carry)
    OUT.mkdir(parents=True, exist_ok=True)
    for h in ("dev", "test"):
        part = [r for r in rows if r["half"] == h]
        for k, r in enumerate(part):
            r["id"] = f"rv-{h}-{k:04d}"
        path = OUT / f"{h}.jsonl"
        path.write_text("".join(json.dumps({"id": r.pop("id"), **r}, ensure_ascii=False) + "\n" for r in part), encoding="utf-8", newline="\n")
        print(h, len(part), Counter((r["slice"], r["source"]) for r in part), Counter(r["stratum"] for r in part),
              "sha256", hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    docs = sorted({r["doc"] for r in rows})
    (OUT / "test_docs.json").write_text(json.dumps({
        "note": "RV1 (2026-11-30): every document in the rewriter's dev and test halves. Exclude these from all training pools.",
        "docs": docs, "by_source": dict(Counter(r["source"] for r in rows))}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(len(docs), "documents written to", OUT / "test_docs.json")



def contexts():
    """RV13's context arm: L7-style neighbour context ("prev [*] next", the data worker's rv_data.doc_units + tidy_context) for every
    paragraph-source passage, '' for the single-sentence sources (Stack Exchange, IteraTeR have no neighbours here).
    Writes data/rv/{dev,test}_context.jsonl ({id, context}); the dev/test files themselves stay unchanged."""
    from .rv_data import doc_units
    from .rv_filters import tidy_context
    rows = {h: [json.loads(l) for l in (OUT / f"{h}.jsonl").read_text(encoding="utf-8").splitlines()] for h in ("dev", "test")}
    wanted = {r["doc"] for part in rows.values() for r in part if r["source"] in ("gutenberg", "wikinews", "wikinews-fresh")}
    docs = itertools.chain(gutenberg(), extra_gutenberg(), wikinews(), fresh_wikinews())
    found = {(doc, text): tidy_context(ctx) for doc, text, ctx in doc_units((d, p) for d, p in docs if d in wanted)}
    for h, part in rows.items():
        out = [{"id": r["id"], "context": found.get((r["doc"], r["text"]), "")} for r in part]
        (OUT / f"{h}_context.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8", newline="\n")
        print(h, sum(bool(o["context"]) for o in out), "of", len(out), "have context", flush=True)


if __name__ == "__main__":
    import sys
    contexts() if sys.argv[1:] == ["context"] else main()
