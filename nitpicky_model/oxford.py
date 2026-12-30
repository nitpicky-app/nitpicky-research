"""The comma before the last "and" or "or" of a list (the Python reference; rules-new.js `oxford` and desktop/engine/src/rules_new.rs `oxford` port it).

always=True writes "eggs, milk, and bread"; always=False writes "eggs, milk and bread". The writer picks one in Settings ("As I write it" leaves both
alone), so the rules "oxford-comma" and "no-oxford-comma" are off by default. A comma is not always a list's: "On Monday, John and Mary left", "my sisters,
Anna and Beth" and "eggs, milk, and she left" are no lists. When it is not clear, nothing changes. The word lists are "oxford" in shared/phrases.json.
"""
import re
from functools import lru_cache

CONJ = re.compile(r"(,?) (and|or) (?=\w)")
STOP = r".;:!?()\[\]{}\"“”\n—–/|*`"
ITEM = re.compile(rf", ([^,{STOP}]+)$")
HEAD = re.compile(rf"(?:^|[{STOP}])([^{STOP}]*)$")
AFTER = re.compile(rf"((?:[^\s,{STOP}]+ ?){{1,8}})(,?)")
WORD = re.compile(r"[^\W_]+(?:['.-][^\W_]+)*")
DIGIT = re.compile(r"[0-9]")
REACH = 400  # characters before the conjunction that are read


@lru_cache(None)
def lists():
    from nitpicky_model.rules_new import phrases_json
    return {k: set(v.split("," if k == "pairs" else None)) for k, v in phrases_json()["oxford"].items()}


def _words(s):
    return WORD.findall(s.replace("’", "'"))


def _low(s):
    return [w.lower() for w in _words(s)]


def _upper(w):
    return w[0].isupper()


def in_list(text, start, end, always):
    """Whether text[start:end], " and " or " or " with or without its comma, stands before the last of three or more short items."""
    L, before = lists(), text[max(0, start - REACH):start]
    m, tail = ITEM.search(before), AFTER.match(text, end)
    if not m or not tail or m[1] != m[1].strip() or len(m[1].split(" ")) > 4:
        return False
    head = HEAD.search(before[:m.start()])
    parts = head[1].split(", ") if head else [""]
    item, prev, last = _words(m[1]), _words(parts[-1]), _words(tail[1])
    first, middle = _low(parts[0]), [_low(p) for p in parts[1:]]
    if not (item and prev and last and first) or len(item) > 4:
        return False
    li, lp, ll = _low(m[1]), _low(parts[-1]), _low(tail[1])
    many = len(parts) > 1 and all(len(p) <= 4 for p in middle)  # four items or more: surely a list
    a, b, second = li[0], ll[0], ll[1] if len(ll) > 1 else ""

    # What follows is a clause, or the list goes on
    if b in L["subject"] | L["links"] | L["finite"] and not (b == "i" and _upper(item[0]) and _upper(prev[-1])):  # "Tom, Mary and I"
        return False
    if b in L["preps"] and a != b or b in L["goes_on"] or b == "so" and not (many and second in ("on", "forth")):
        return False
    if second == "that" or not many and second in L["finite"] | L["subject"] and second not in L["plural_verbs"]:
        return False
    if any(w in ("and", "or") for w in ll[1:2 if many else 4] + li + lp[-3:]) or tail[2] and len(ll) <= 4:
        return False
    # The item before it is no item: a clause, an opening word, a phrase, half of a pair ("bread and butter"), a date
    if a in L["subject"] | L["links"] | L["finite"] or any(w in L["clause"] for w in li):
        return False
    if a in L["preps"] | L["openers"] and a != b and a not in lp or f"{li[-1]} {b}" in L["pairs"] or li[-1] in ("go", "come", "try", "sure"):
        return False
    if DIGIT.search(m[1]) and (DIGIT.match(a) or DIGIT.match(lp[-1]) or lp[-1] in L["months"] or any(w in L["months"] for w in li)):
        return False
    if li[-1] in L["months"] and lp[-1] not in L["months"]:
        return False
    if any(p == ["of", "course"] or len(p) == 1 and (p[0] in L["openers"] or p[0].endswith("ly")) for p in middle):  # "what, exactly, ham and eggs"
        return False
    if any(w in L["objects"] for w in li) and not any(w in L["objects"] for w in lp):
        return False
    # The items don't match each other
    if (b in L["numbers"] or a in L["numbers"]) and not (many or a in L["numbers"] and lp[0] in L["numbers"]):
        return False
    if not many:
        if b in ("his", "her", "their", "its") and a not in L["dets"] or a in ("never", "not", "very") or a != b and lp[0] in L["preps"] and len(parts) > 1:
            return False
        if any(w in L["preps"] for w in li[1:]) or a in L["dets"] and not (b in L["dets"] and any(w in L["dets"] for w in lp)):
            return False
        if any(w in L["few"] for w in lp[-5:]) or a in ("a", "an", "my") and lp[-1].endswith("s") and a not in lp:  # "two pets, a cat and a dog"
            return False
    if b in ("more", "less", "most") and not any(w in ("more", "less", "most") or w.endswith("er") for w in lp):
        return False
    if any(a.endswith(e) and len(a) > 4 and not any(w.endswith(e) for w in lp) for e in ("ing", "ly")):  # "He smiled, laughing and waving"
        return False
    # Names after a common noun explain it ("my sisters, Anna and Beth"); a name and its verb ("a day later, Tom closed the shop and left")
    if _upper(item[0]) and not _upper(prev[-1]) and (_upper(last[0]) or len(item) > 1 and not _upper(item[1])):
        return False
    if not always and _upper(last[0]) and not _upper(item[0]):
        return False
    # An opening phrase before the list ("On Monday, John and Mary"), unless it has its own subject ("At the store we bought eggs, milk and bread")
    if len(parts) == 1:
        f = first[0]
        opens = f in L["openers"] | L["preps"] | L["links"] | L["months"] or f.endswith("ly") or f.endswith("ing") and f != "bring" and not a.endswith("ing")
        if opens and (f in L["conditions"] or not any(w in L["subject"] for w in first[1:])) or first == ["please"]:
            return False
    return True


def fix(text, always):
    """The text with the comma before the last item's "and" / "or" in every clear list (always), or without it."""
    out, last = "", 0
    for m in CONJ.finditer(text):
        if bool(m[1]) != always and in_list(text, m.start(), m.end(), always):
            out += text[last:m.start()] + ("," if always else "")
            last = m.start() + len(m[1])
    return out + text[last:]
