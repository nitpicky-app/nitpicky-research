"""The slip guards of nitpicky_eval.rs1.flags (RV25b's token-multiset guards: numbers, quantifiers, certainty, negation, tense, attribution; and
gates.names_in's names), copied so the kernel needs no other package. Copied from nitpicky_eval/rv25b.py: training/test_force_dpo.py holds
`flags` equal to rs1.flags on saved rewrites, so a drift in either shows up there.
"""
import re
from collections import Counter

from gates import names_in

CALENDAR = set("January February March April May June July August September October November December "
               "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split())  # capitalized only: "may", "march" are other words
QUANT = set("all most some many few every each both none only also even just".split())
CERTAINTY = {**{w: w for w in "may might must will would can could should likely probably reportedly allegedly apparently".split()},
             **{w: "seem" for w in ("seem", "seems", "seemed")}, **{w: "appear" for w in ("appear", "appears", "appeared")}}
NEG = set("not no never without".split())
ATTRIB = {**{w: "say" for w in ("say", "says", "said")}, **{w: "report" for w in ("report", "reports", "reported")},
          **{w: "claim" for w in ("claim", "claims", "claimed")}}


def tokens(text):
    """Words with contractions split (won't -> will not, can't/cannot -> can not, X n't -> X not, 'll -> will), case kept."""
    t = text.replace("’", "'")
    t = re.sub(r"\b([Ww])on't\b", r"\1ill not", t)
    t = re.sub(r"\b([Cc])an(?:'t|not)\b", r"\1an not", t)
    t = re.sub(r"\b([Ss])han't\b", r"\1hall not", t)
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"'ll\b", " will", t)
    return re.findall(r"[A-Za-z]+", t)


def _words(text, table):
    return Counter(table[w.lower()] if isinstance(table, dict) else w.lower() for w in tokens(text)
                   if w.lower() in table and not (w == "May" and table is CERTAINTY))


UNITS = {w: n for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
TENS = {w: 10 * n for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
MULT = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9, "dozen": 12}
SPECIAL = {"decade": 10, "decades": 10, "century": 100, "couple": 2, "twice": 2, "half": 0.5, "fortnight": 14}  
ORDINALS = {w: n for n, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}
RELATIVE = {("the", "following", "year"): 1, ("the", "next", "year"): 1, ("the", "previous", "year"): -1, ("the", "year", "before"): -1}


def _numbers(text):
    """Numbers, years and dates as exact values, so exact equivalents match (ten = 10, a decade = 10, a dozen = 12, half = 50% = 0.5,
    "the following year" = Y+1 after a year Y earlier in the passage) and real changes don't (2006 -> 2007)."""
    toks = re.findall(r"\d+(?:\.\d+)?%?|[A-Za-z]+", re.sub(r"(?<=\d),(?=\d)", "", text))
    low = [t.lower() for t in toks]
    found, year, i = Counter(), None, 0
    while i < len(toks):
        t, w, v, nxt = toks[i], low[i], None, low[i + 1] if i + 1 < len(toks) else ""
        rel = next((d for p, d in RELATIVE.items() if tuple(low[i:i + 3]) == p), None)
        if rel is not None:
            found[year + rel if year else f"rel{rel:+d}"] += 1
            year = year + rel if year else None
            i += 3
            continue
        if t[0].isdigit():
            v = float(t.rstrip("%"))
            if nxt in ("st", "nd", "rd", "th"):
                found[f"ord{int(v)}"] += 1
                i += 2
                continue
            if t.endswith("%") or nxt == "percent" or (nxt == "per" and low[i + 2:i + 3] == ["cent"]):
                v, i = v / 100, i + (0 if t.endswith("%") else 1 if nxt == "percent" else 2)
        elif w in UNITS or w in TENS:
            v = UNITS.get(w, TENS.get(w))
            if w in TENS and nxt in UNITS and 0 < UNITS[nxt] < 10:
                v, i = v + UNITS[nxt], i + 1
        elif w in ("a", "an") and nxt in MULT:
            v, i = MULT[nxt], i + 1
        elif w in MULT or w in SPECIAL:
            v = MULT.get(w, SPECIAL.get(w))
        elif w in ORDINALS:
            found[f"ord{ORDINALS[w]}"] += 1
        elif t in CALENDAR:
            found[t] += 1
        if v is not None:
            nxt = low[i + 1] if i + 1 < len(toks) else ""
            if nxt in MULT:
                v, i = v * MULT[nxt], i + 1
            if t[0].isdigit() and v == int(v) and 1000 <= v <= 2100:
                year = int(v)
            found[round(v, 6) if v != int(v) else int(v)] += 1
        i += 1
    return found


PAST = re.compile(r"\b(?:was|were|had|did)\b", re.I)  # nitpicky_eval.rv
PRESENT = re.compile(r"\b(?:is|are|am|has|have|does|do)\b", re.I)


def _tense(src, out):
    """nitpicky_eval.rv.tense_shift: past auxiliaries fall while present ones rise, or the reverse."""
    past = len(PAST.findall(out)) - len(PAST.findall(src))
    return past * (len(PRESENT.findall(out)) - len(PRESENT.findall(src))) < 0


def _attribution(text):
    return _words(text, ATTRIB) + Counter({"according to": len(re.findall(r"\baccording to\b", text, re.I))})


GUARDS = {
    "numbers": lambda s, o: _numbers(s) != _numbers(o),
    "quantifiers": lambda s, o: _words(s, QUANT) != _words(o, QUANT),
    "certainty": lambda s, o: _words(s, CERTAINTY) != _words(o, CERTAINTY),
    "negation": lambda s, o: _words(s, NEG) != _words(o, NEG),
    "tense": _tense,
    "attribution": lambda s, o: +_attribution(s) != +_attribution(o),
}


BASE_FLAGS = ("numbers", "negation", "certainty", "tense")  # rs1.flags(extended=False), plus names below
EXTRA_FLAGS = ("quantifiers", "attribution")  # rs1.flags(extended=True), without its qualifiers / location


def flags(src, out, extended=True):
    """The guards that fire on this rewrite (empty = clean): rs1.flags without the NLI part (the caller has the NLI score)."""
    found = [k for k in BASE_FLAGS + (EXTRA_FLAGS if extended else ()) if GUARDS[k](src, out)]
    if Counter(names_in(src)) != Counter(names_in(out)):
        found.append("names")
    return found
