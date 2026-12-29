"""Choose human passages for the rewrite test and for rewrite training, and the word list the test checks spelling with.

uv run python -m nitpicky_data.rewrite_set

Only cleared sources. Test documents are the ones the grammar models held out as dev, so none of our models trained on them.
"""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from .build import DEV_SHARE
from .gutenberg import ARCHAIC, DIALECT, SINGLE_QUOTED, usable
from .sources import gutenberg, tatoeba, wikinews

MIN_WORDS, MAX_WORDS = 25, 90  # short enough for a raw prompt, and it holds a prompt and its answer in 336 tokens
MIN_SENTENCE_WORDS = 10  # Tatoeba rows are single sentences, so they get their own floor
CHUNK_WORDS = 45  # long text is cut at the first sentence end past this many words
MAX_PER_DOC = 6
WANTED = {"test": {"wikinews": 80, "gutenberg": 80, "tatoeba": 40},
          "dev": {"wikinews": 160, "gutenberg": 140, "tatoeba": 100},
          "train": {"wikinews": 4800, "gutenberg": 4200, "tatoeba": 3000}}
VOCAB_SIZE = 80000
LOWER_WORD = re.compile(r"(?<![\w'-])[a-z]+(?:'[a-z]+)?")
SENTENCE_BREAK = re.compile(r'(?<=[.?!"])\s+(?=["A-Z])')
ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|Sen|Gov|Rep|Gen|Lt|Col|Jr|Sr|Inc|Co|No|vs|[A-Z])\.$")


def split_of(doc):
    """The same hash as the grammar data's dev split, whose documents become the test set here."""
    bucket = int(hashlib.md5(doc.encode()).hexdigest(), 16) % DEV_SHARE
    return "test" if bucket == 0 else "dev" if bucket == 1 else "train"


def clean_passage(para):
    """Like gutenberg.usable, but it allows the long sentences and acronyms that fact-heavy passages need."""
    return (MIN_WORDS <= len(para.split()) <= MAX_WORDS and para.isascii() and para.lstrip('"')[:1].isupper() and para[-1] in '.?!"'
            and para.count('"') % 2 == 0 and para.count("(") == para.count(")")
            and not re.search(r"[_*\[\]|<>#&]|--|\.\.|\s[,.;:!?]|\d\s(?:st|nd|rd|th)\b|^[A-Z]{3,}", para)
            and not (ARCHAIC.search(para) or DIALECT.search(para) or SINGLE_QUOTED.search(para)))


def chunks(para):
    """Passages from one paragraph. Wikinews articles arrive as one long paragraph, so those get cut at sentence ends."""
    if len(para.split()) <= MAX_WORDS:
        return [para]
    done, current = [], []
    for sentence in SENTENCE_BREAK.split(para):
        current.append(sentence)
        if sum(len(c.split()) for c in current) >= CHUNK_WORDS and not ABBREVIATION.search(sentence):
            done.append(" ".join(current))
            current = []
    return done  # anything left over is too short, and is usually a closing credit


def from_documents(name, docs, rng, vocab):
    """Whole paragraphs, in random order, until every split has what it wants."""
    candidates = []
    for doc, paras in docs:
        for para in paras:
            vocab.update(LOWER_WORD.findall(para))
            candidates += [(doc, passage) for passage in chunks(para) if clean_passage(passage)]
    rng.shuffle(candidates)
    print(name, "clean passages:", Counter(split_of(doc) for doc, _ in candidates), flush=True)
    need = {split: wanted[name] for split, wanted in WANTED.items()}
    per_doc = Counter()
    rows = []
    for doc, para in candidates:
        split = split_of(doc)
        if need[split] and per_doc[doc] < MAX_PER_DOC:
            rows.append({"split": split, "source": name, "doc": doc, "text": para})
            need[split] -= 1
            per_doc[doc] += 1
    return rows


def from_tatoeba(rng, vocab):
    pool = sorted({(author, text) for author, text in tatoeba()})
    for _, text in pool:
        vocab.update(LOWER_WORD.findall(text))
    rng.shuffle(pool)
    need = {split: wanted["tatoeba"] for split, wanted in WANTED.items()}
    rows = []
    for author, text in pool:
        doc = f"tatoeba-{hashlib.md5(text.encode()).hexdigest()[:12]}"
        split = split_of(doc)
        if need[split] and len(text.split()) >= MIN_SENTENCE_WORDS and usable(text):
            rows.append({"split": split, "source": "tatoeba", "doc": doc, "author": author, "text": text})
            need[split] -= 1
    return rows


def main():
    rng = random.Random(13)
    vocab = Counter()
    rows = from_documents("wikinews", wikinews(), rng, vocab) + from_documents("gutenberg", gutenberg(), rng, vocab) + from_tatoeba(rng, vocab)
    print(Counter((r["split"], r["source"]) for r in rows))

    write = lambda path, chosen: Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen),
                                                       encoding="utf-8", newline="\n")
    write("data/train/reword.source.jsonl", rows)
    write("eval_sets/rewrite_test.jsonl", [{k: v for k, v in r.items() if k != "split"} for r in rows if r["split"] == "test"])
    # Rare words are dropped so a typo in the source text can't count as a real word.
    words = [w for w, n in vocab.most_common(VOCAB_SIZE) if n >= 3]
    Path("eval_sets/rewrite_vocab.txt").write_text("\n".join(sorted(words)) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(words)} words in the spelling list")


if __name__ == "__main__":
    main()
