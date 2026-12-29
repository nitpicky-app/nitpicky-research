"""Build the voice test set: real human sentences in intentional styles that should be left alone.

uv run python -m nitpicky_data.voice_set
"""
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import spacy

from nitpicky_eval.grammar import tokenize

from .gutenberg import BOOKS, fetch, normalize, paragraphs, usable

OUT = Path("eval_sets")
PER_CATEGORY = 100
PER_BOOK = 12
FINITE = {"VBD", "VBZ", "VBP", "MD"}
OPENER = re.compile(r"(And|But|Or|So|Yet)\b")
# Deliberate repetition only: a word echoed with a comma ("no, no"), an intensifier ("very very"),
# or a sentence opening picked up again by a later clause ("Nothing could..., nothing could").
REPEAT = re.compile(r"\b(\w{2,}), \1\b|\b(very|so|really) \2\b|^\W*(\w+ \w+)\b.*[,;] \3\b", re.I)
CASUAL = re.compile(r"\b(?:ain't|i guess|i suppose|anyway|you know|gee|lots of|kids?|guys?)\b|^\W*(?:well|oh),", re.I)


def is_fragment(sent, nlp):
    """No finite verb, no verb with a subject, and not an imperative or a title."""
    words = sent.split()
    if not 2 <= len(words) <= 10 or not sent.endswith("."):
        return False
    if len(words) >= 3 and sum(w[0].isupper() for w in words) / len(words) > 0.5:
        return False
    doc = nlp(sent)
    return not any(t.tag_ in FINITE or (t.pos_ in ("VERB", "AUX") and (t.dep_ == "ROOT" or any(c.dep_ == "nsubj" for c in t.children)))
                   for t in doc)


def category(sent, nlp):
    """Which intentional style a sentence shows, if any. Checked in order of how distinctive it is."""
    words = sent.split()
    if REPEAT.search(sent):
        return "repetition"
    if OPENER.match(sent) and len(words) >= 4:
        return "starts_with_conjunction"
    if is_fragment(sent, nlp):
        return "fragment"
    if CASUAL.search(sent) and "'" in sent:
        return "casual"
    if 8 <= len(words) <= 25 and '"' not in sent:
        return "plain"
    return None


def main():
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    found = defaultdict(lambda: defaultdict(list))
    books = fetch()
    for book in BOOKS:
        text = normalize((books / f"pg{book}.txt").read_text(encoding="utf-8-sig"))
        for doc in nlp.pipe(paragraphs(text), batch_size=64):
            for span in doc.sents:
                sent = span.text.strip()
                if usable(sent):
                    label = category(sent, nlp)
                    if label:
                        found[label][book].append(sent)

    rng = random.Random(13)
    rows = []
    for label in ("fragment", "starts_with_conjunction", "repetition", "casual", "plain"):
        picks = []
        for book, sents in sorted(found[label].items()):
            picks += [(s, book) for s in rng.sample(sorted(set(sents)), min(PER_BOOK, len(set(sents))))]
        rng.shuffle(picks)
        rows += [(label, book, s) for s, book in picks[:PER_CATEGORY]]

    OUT.mkdir(exist_ok=True)
    raw = [s for _, _, s in rows]
    (OUT / "voice_nochange.raw.txt").write_text("\n".join(raw) + "\n", encoding="utf-8", newline="\n")
    (OUT / "voice_nochange.m2").write_text("".join(f"S {tokenize(s)}\n\n" for s in raw), encoding="utf-8", newline="\n")
    meta = ["category\tbook\tauthor"] + [f"{c}\t{b}\t{BOOKS[b]}" for c, b, _ in rows]
    (OUT / "voice_nochange.meta.tsv").write_text("\n".join(meta) + "\n", encoding="utf-8", newline="\n")
    print(Counter(c for c, _, _ in rows))


if __name__ == "__main__":
    main()
