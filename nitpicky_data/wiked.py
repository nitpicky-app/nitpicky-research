"""Corrective Wikipedia edits from the WikEd Error Corpus (Grundkiewicz and Junczys-Dowmunt 2014), filtered to grammar and spelling fixes.

The web taggers catch too little on error-dense formal text (GMEG-wiki), and our training mix has
no corrections by native writers of formal text. Credit Wikipedia, CC BY-SA).

WikEd's 28.6M pairs are mostly not grammar fixes (content edits, OCR fragments, other languages), so a pair is kept only if:
- both sides are complete sentences of 8-50 words, mostly ASCII, starting with a capital and ending in . ? or !;
- the edit changes 1-3 words, and none of its parts brings in or removes a content word (edits.swaps_words, the voice filter's rule),
  turns a mid-sentence capitalized word into a different word (a factual edit), brings in a word that isn't in our spelling list,
  changes a number, or only swaps British and American spelling (both right; the writer's choice);
- neither side is in a benchmark (open_set.test_sentences, which covers GMEG's dev and test).
Moses tokenization and HTML entities are undone first, the same way as the other corpora. Streams the first lines only.

uv run --extra models python -m nitpicky_data.wiked
"""
import html
import json
import random
import re
from functools import lru_cache
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from nitpicky_eval.baselines import detok
from nitpicky_model.edits import span_edits, swaps_words

from .open_set import key, test_sentences
from .wi_stage import tidy

SOURCE = Path("data/wiked/extracted/wiked.tok")
OUT = Path("data/wiked-train.jsonl")
WANTED, SCAN = 30_000, 3_000_000
SENTENCE = re.compile(r'^["(]?[A-Z].*[.?!][")]?$')
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def clean(line):
    return tidy(detok(html.unescape(line.strip())))


def usable(src, tgt):
    words = src.split()
    if not (8 <= len(words) <= 50 and SENTENCE.match(src) and SENTENCE.match(tgt)):
        return False
    if sum(ch.isascii() for ch in src + tgt) < 0.98 * len(src + tgt):
        return False
    if not 1 <= Levenshtein.distance(words, tgt.split()) <= 3:
        return False
    if tgt.count("..") > src.count(".."):  # "success." to "success.." made it worse
        return False
    edits = span_edits(src, tgt)
    return bool(edits) and not any(swaps_words(src[e["start"]:e["end"]], e["replacement"]) or changes_name(src, e) or unknown_words(src, e)
                                   or changes_numbers(src, e) or respells(src, e) for e in edits)


def changes_numbers(src, e):
    """A changed number is a factual edit ("18th" to "19th"); spacing around the same digits ("20,1947" to "20, 1947") is fine."""
    return re.findall(r"\d+", src[e["start"]:e["end"]]) != re.findall(r"\d+", e["replacement"])


def respells(src, e):
    """British to American spelling or back ("utilise" to "utilize"): both are right, and the writer's choice is theirs."""
    old, new = WORD.findall(src[e["start"]:e["end"]].lower()), WORD.findall(e["replacement"].lower())
    if len(old) != len(new):
        return False
    variants = lambda w: {w, w.replace("ise", "ize"), w.replace("ize", "ise"), w.replace("isation", "ization"), w.replace("our", "or"),
                          w.replace("or", "our"), w.replace("ae", "e"), w.replace("oe", "e"), w.replace("re", "er"), w.replace("er", "re"),
                          w.replace("ll", "l"), w.replace("l", "ll"), w.replace("yse", "yze"), w.replace("yze", "yse"), w.replace("ence", "ense")}
    return any(a != b and b in variants(a) for a, b in zip(old, new))


def changes_name(src, e):
    """A capitalized word mid-sentence turned into a different word: usually a factual edit (Turkmenistan to Uzbekistan), not a fix."""
    old, new = WORD.findall(src[e["start"]:e["end"]]), WORD.findall(e["replacement"])
    return e["start"] > 0 and any(w[0].isupper() for w in old) and {w.lower() for w in old} != {w.lower() for w in new}


def unknown_words(src, e):
    """New words that are neither real words nor already in the sentence: a vandal's or a typo's target ("fightst")."""
    return any(w.lower() not in vocab() and w not in src for w in WORD.findall(e["replacement"]))


@lru_cache(maxsize=1)
def vocab():
    return set(Path("eval_sets/rewrite_vocab.txt").read_text(encoding="utf-8").split())


def main():
    held_back = test_sentences()
    kept, seen = [], set()
    with open(f"{SOURCE}.err", encoding="utf-8", errors="replace") as err, open(f"{SOURCE}.cor", encoding="utf-8", errors="replace") as cor:
        for n, (a, b) in enumerate(zip(err, cor)):
            if n >= SCAN:
                break
            src, tgt = clean(a), clean(b)
            k = key(src)
            if src == tgt or k in seen or k in held_back or key(tgt) in held_back or not usable(src, tgt):
                continue
            seen.add(k)
            kept.append({"kind": "wiked", "source": "wiked", "doc": f"wiked-{n // 50}", "task": "gec", "input": src, "target": tgt})
    rows = random.Random(13).sample(kept, min(WANTED, len(kept)))
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(kept)} usable pairs in the first {SCAN:,} lines; wrote {len(rows)} to {OUT}", flush=True)


if __name__ == "__main__":
    main()
