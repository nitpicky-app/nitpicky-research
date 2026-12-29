"""Majority-vote ensembles: keep an edit only if enough member models made it (Tarnavskyi et al. 2022's method, written fresh).

Each member's saved output is diffed against the input over spaCy tokens and the spaces between them, so text that no majority
changed stays exactly as typed. Works from saved outputs, so no model is rerun.
"""
from collections import Counter
from difflib import SequenceMatcher

from .grammar import annotator


def pieces(text):
    """Tokens and the whitespace after each, so joining them gives back the text exactly."""
    out = []
    for t in annotator().nlp.tokenizer(text):
        out.append(t.text)
        if t.whitespace_:
            out.append(t.whitespace_)
    return out


def changes(source, target):
    a, b = pieces(source), pieces(target)
    found = set()
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            found.add((i1, i2, "".join(b[j1:j2])))
    return found


def vote(source, outputs, min_count=2):
    """The source with only the changes at least `min_count` outputs agree on."""
    counts = Counter(change for out in outputs for change in changes(source, out))
    kept = sorted((c for c, n in counts.items() if n >= min_count), key=lambda c: (c[0], c[1]))
    a, result, cursor = pieces(source), [], 0
    for i1, i2, new in kept:
        if i1 < cursor:  # overlaps a change already applied; can't happen with three members, kept as a guard
            continue
        result += a[cursor:i1] + [new]
        cursor = i2
    return "".join(result + a[cursor:])
