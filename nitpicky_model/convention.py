"""The writer's own spelling convention (document features): in a document that mostly spells the British way
("colour", "organise"), a stray American spelling ("color") is flagged to match the writer, and the other way round. It never
imposes either standard: a document with no clear majority (fewer than 2 more of one side) is left alone.

Variant pairs come from SCOWL: a word in only one of the US and GB lists whose respelling (our/or, ise/ize, yse/yze, re/er,
ogue/og, ence/ense, doubled l) is in only the other list.

python -m nitpicky_model.convention   (self-check)
"""
import re
from functools import lru_cache

from .spell import find

RULES = [("our", "or"), ("ise", "ize"), ("ised", "ized"), ("ising", "izing"), ("isation", "ization"), ("yse", "yze"), ("tre", "ter"),
         ("ogue", "og"), ("ence", "ense"), ("lled", "led"), ("lling", "ling"), ("ller", "ler")]
WORD = re.compile(r"[A-Za-z]+")


@lru_cache(maxsize=1)
def pairs():
    """{word: (side, other spelling)} for British-only and American-only words with a respelling on the other side."""
    us = set(find("us").read_text(encoding="utf-8").split())
    gb = set(find("gb").read_text(encoding="utf-8").split())
    last = lambda w, old, new: w[::-1].replace(old[::-1], new[::-1], 1)[::-1]  # respell the last occurrence
    out = {}
    # A one-side-only word whose respelling is accepted on the other side. "organize" is in both lists (Oxford spelling allows -ize),
    # so it is neither side's evidence and never flagged, while "organise" counts as British.
    for words, other, side, rules in ((gb - us, us, "gb", RULES), (us - gb, gb, "us", [(a, b) for b, a in RULES])):
        for w in words:
            for old, new in rules:
                if old in w and (cand := last(w, old, new)) in other and cand != w:
                    out[w] = (side, cand)
                    break
    return out


def edits(text):
    """Span edits that bring minority-convention spellings into line with the document's majority."""
    found = [(m, pairs()[m.group().lower()]) for m in WORD.finditer(text) if m.group().lower() in pairs()]
    sides = [side for _, (side, _) in found]
    gb, us = sides.count("gb"), sides.count("us")
    if abs(gb - us) < 2:
        return []
    keep = "gb" if gb > us else "us"
    out = []
    for m, (side, other) in found:
        if side != keep:
            new = other[0].upper() + other[1:] if m.group()[:1].isupper() else other
            out.append({"start": m.start(), "end": m.end(), "replacement": new, "reason": f"you mostly use {'British' if keep == 'gb' else 'American'} spelling"})
    return out


def demo():
    doc = "The colour of the walls was lovely. We will organise the party. Her favourite color is blue, and she realised it early."
    e = edits(doc)
    assert [doc[x["start"]:x["end"]] + "->" + x["replacement"] for x in e] == ["color->colour"], e
    assert edits("The color is nice. I like the colour.") == []  # no clear majority
    us = "We organized the center. Her favorite color changed. The flavour was odd."
    assert [x["replacement"] for x in edits(us)] == ["flavor"], edits(us)
    print("convention self-check passed;", len(pairs()), "variant spellings")


if __name__ == "__main__":
    demo()
