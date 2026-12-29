"""Read each licensed text source. See DATA_LICENSES.md for what each one permits."""
import bz2
import collections
import html
import json
import re
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from nitpicky_eval.baselines import detok

from .gutenberg import BOOKS, normalize, paragraphs, split_paragraphs, usable

# Not cleared for release: never use in a published model or upload to a third party.
LOCAL_ONLY = {"oanc", "iterater-arxiv", "iterater-wiki"}
# Written prose only. OANC's spoken transcripts are full of disfluencies, and its technical papers are off-register.
OANC_DIRS = ["written_1/journal", "written_1/letters", "written_1/fiction", "written_2/travel_guides",
             "written_2/non-fiction", "written_2/government"]
TATOEBA_STOCK_NAMES = re.compile(r"\b(Tom|Mary|John|Alice|Ziri|Rima|Layla|Sami|Yanni|Skura)\b")
MAX_REVISION_CHANGE = 0.4
DANGLING = re.compile(r"\b(of|on|in|to|the|a|an|and|for|from|with|by|at|as)\s*[.,;:\"?!]")


def gutenberg(root="data/gutenberg/books"):
    """Each book in chunks of 50 paragraphs, so the small book list can still split into train and dev."""
    for book in BOOKS:
        paras = paragraphs(normalize((Path(root) / f"pg{book}.txt").read_text(encoding="utf-8-sig")))
        for start in range(0, len(paras), 50):
            yield f"pg{book}-{start // 50}", paras[start:start + 50]


def oanc(root="data/oanc/OANC/data"):
    for sub in OANC_DIRS:
        for path in sorted((Path(root) / sub).rglob("*.txt")):
            yield path.stem, split_paragraphs(normalize(path.read_text(encoding="utf-8", errors="replace")))


def clean_wikitext(text):
    """Plain prose from wikitext: templates, refs and link markup removed, non-prose lines dropped."""
    text = re.sub(r"<ref[^>]*/>|<ref.*?</ref>|<!--.*?-->", "", text, flags=re.S)
    # Wikinews writes links as {{w|Target}} or {{w|Target|shown text}}, and those words are part of the sentence.
    text = re.sub(r"\{\{w\|([^{}|]*)(?:\|([^{}|]*))?[^{}]*\}\}", lambda m: m.group(2) or m.group(1), text, flags=re.I)
    while (stripped := re.sub(r"\{\{[^{}]*\}\}|\{\|[^{}]*\|\}", "", text)) != text:
        text = stripped
    text = re.sub(r"\[\[(?:File|Image|Category)[^\]]*\]\]", "", text, flags=re.I)
    text = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]|\[\[([^\]]*)\]\]", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"\[https?://\S+ ?([^\]]*)\]", r"\1", text)
    text = html.unescape(re.sub(r"<[^>]+>|'{2,}", "", text)).replace(" ", " ")
    return "\n".join(l for l in text.split("\n") if l.strip() and l.lstrip()[0] not in "=*#|:;!{}")


def wikinews(path="data/wikinews/enwikinews-latest-pages-articles.xml.bz2"):
    """Articles dated before 2022, so none can contain LLM-written text."""
    with bz2.open(path, "rb") as f:
        for _, elem in ET.iterparse(f):
            if not elem.tag.endswith("}page"):
                continue
            ns = elem.tag[:-4]
            text = elem.findtext(f"{ns}revision/{ns}text") or ""
            date = re.search(r"\{\{date\|[^{}]*?(\d{4})\s*\}\}", text, re.I)
            if elem.findtext(f"{ns}ns") == "0" and date and int(date.group(1)) < 2022 and not text.lower().startswith("#redirect"):
                yield f"wikinews-{elem.findtext(f'{ns}id')}", split_paragraphs(normalize(clean_wikitext(text)))
            elem.clear()


def tatoeba(root="data/tatoeba"):
    """Short everyday sentences from self-reported native speakers, added 2010-2021 and never edited.

    Yields (author, sentence). Stock names are heavily overused, so 19 in 20 of those sentences are skipped.
    """
    with tarfile.open(Path(root) / "user_languages.tar.bz2") as tar:
        lines = tar.extractfile(tar.getmembers()[0]).read().decode("utf-8").split("\n")
    native = {p[2] for p in (l.split("\t") for l in lines) if len(p) >= 3 and p[0] == "eng" and p[1] == "5"}
    stock_seen = 0
    with bz2.open(Path(root) / "eng_sentences_detailed.tsv.bz2", "rt", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6 or p[3] not in native or not "2010" <= p[4][:4] <= "2021" or p[4] != p[5]:
                continue
            if TATOEBA_STOCK_NAMES.search(p[2]):
                stock_seen += 1
                if stock_seen % 20:
                    continue
            yield p[3], normalize(p[2])


def iterater(root="data/iterater/IteraTeR"):
    """Real human revisions that keep the meaning. Yields dicts, human-labelled rows first.

    Wikipedia and Wikinews rows share an ID format and can't be separated, so both count as iterater-wiki.
    The source data lost some linked words, leaving sentences like "a ban on.", which are filtered out.
    """
    seen = set()
    for level in ("human_sent_level", "full_sent_level"):
        for split in ("train", "dev", "test"):
            with open(Path(root) / level / f"{split}.json", encoding="utf-8") as f:
                rows = [json.loads(l) for l in f if l.strip()]
            for r in rows:
                before = " ".join(detok(normalize(r["before_sent"])).split())
                after = " ".join(detok(normalize(r["after_sent"])).split())
                if (r["labels"] not in ("fluency", "clarity", "coherence") or before == after or (before, after) in seen
                        or float(r.get("confidence", 1)) < 0.95 or not usable(after) or not usable(before)
                        or "Category:" in before or "\\" in before + after or DANGLING.search(before) or DANGLING.search(after)):
                    continue
                if Levenshtein.distance(before.split(), after.split()) / max(len(before.split()), 1) > MAX_REVISION_CHANGE:
                    continue
                seen.add((before, after))
                source = "iterater-arxiv" if "." in str(r["doc_id"]) else "iterater-wiki"
                yield {"source": source, "doc": str(r["doc_id"]), "task": r["labels"], "input": before, "target": after}


def counts(items, key):
    return dict(collections.Counter(key(i) for i in items).most_common())
