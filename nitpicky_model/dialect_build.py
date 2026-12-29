"""Builds shared/dialect.json, the spelling-dialect pair table, from SCOWL's database text (ESDB, en-wl/wordlist,
release rel-2026.02.25, data/scowl-pre.txt; licence in DATA_LICENSES.md). Stdlib only; the input is untrusted data, so run it isolated:

    python -I nitpicky_model/dialect_build.py data/dialect/scowl/scowl-pre.txt shared/dialect.json data/scowl/en_US-large.txt data/scowl/en_GB-large.txt

SCOWL groups the spellings of one word in a block (lines up to a blank line); each line says which dialects use the spelling (A US, B UK
"ise", Z UK "ize", C Canada, D Australia, a variant level after the letter: none/. / = standard, v common variant, V acceptable, - uncommon,
@ archaic, x invalid). Lines of one block that stand in the same place (head word, the k-th inflection line's i-th form) are the same word
spelled differently. For each dialect D the table keeps, for a spelling that is not acceptable in D (no level up to V), the form that is the
standard (level up to =) in D. Dropped: a spelling that some other group makes acceptable in D (UK "program", US "tire"), several different
targets, words above size 70 (obscure), anything not plain lowercase letters. UK and Australia also accept the Z ("ize") spelling: a writer
using Oxford spelling is not wrong, so "organize" is never changed there. Both spellings of a pair must also be in the older en_US-large /
en_GB-large lists (the same release): SCOWL has odd groupings ("perv" / "prev") that are not dialect pairs.
Output: {"us": {"colour": "color", ...}, "uk": {...}, "ca": {...}, "au": {...}}.
"""
import json
import re
import sys

DIALECTS = ("us", "uk", "ca", "au")
LEVEL = {"": 0, ".": 1, "=": 2, "?": 3, "v": 4, "~": 5, "V": 6, "-": 7, "@": 8, "x": 9}
INFO = re.compile(r"^([ABZCD_])([.=?v~V@x-]?)(?: \{\d+\})?$")
FORM = re.compile(r"^[a-z]+(?:'[a-z]+)?$")
MAX_SIZE = 60
# A pair is kept only when one regular spelling rule explains it (one substitution anywhere in the word, either way), or it is one of the
# stems below (the rest of the word, suffixes included, must be equal). SCOWL also pairs words that differ in more than spelling
# ("arse" / "ass", "gaol" / "jail", "aeroplane" / "airplane"): those are never suggested.
RULES = (("our", "or"), ("re", "er"), ("is", "iz"), ("ys", "yz"), ("ll", "l"), ("ence", "ense"), ("ae", "e"), ("oe", "e"), ("mme", "m"),
         ("ogue", "og"), ("ph", "f"), ("ium", "um"), ("eing", "ing"), ("ement", "ment"), ("ou", "o"))
STEMS = (("grey", "gray"), ("tyre", "tire"), ("kerb", "curb"), ("cheque", "check"), ("storey", "story"), ("speciality", "specialty"),
         ("artefact", "artifact"), ("pyjama", "pajama"), ("cosy", "cozy"), ("cosi", "cozi"), ("sceptic", "skeptic"), ("plough", "plow"),
         ("mould", "mold"), ("learnt", "learned"), ("dreamt", "dreamed"), ("burnt", "burned"), ("spelt", "spelled"), ("spoilt", "spoiled"),
         ("smelt", "smelled"), ("leapt", "leaped"), ("jewellery", "jewelry"), ("sulphur", "sulfur"), ("kilometre", "kilometer"))
VALID = 6  # acceptable (V) or better


def parse_info(text):
    """'A Cv DV' -> {'A': 0, 'C': 4, 'D': 6}, or None when text is not spelling info."""
    out = {}
    for tok in text.split():
        m = INFO.match(tok)
        if not m:
            return None
        out[m.group(1)] = LEVEL[m.group(2)]
    return out or None


def split_top(text, sep):
    """Split on `sep` outside parentheses."""
    parts, depth, cur = [], 0, ""
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    return parts + [cur]


def forms_of(text):
    """The inflection list -> [[(form, info or None)]] one list of alternatives per position."""
    out = []
    for item in split_top(text.split(" #")[0], ","):
        item = item.strip()
        alts = []
        if item.startswith("(") and item.endswith(")"):
            for alt in item[1:-1].split(" | "):
                info, _, form = alt.rpartition(": ")
                alts.append((form.strip(), parse_info(info) if info else None))
        else:
            alts.append((item, None))
        out.append([(re.sub(r"[-@~!*†_]+$", "", f), i) for f, i in alts])
    return out


def parse_line(line):
    """-> (size, info, head or None, pos, forms) or None."""
    parts = line.split(": ")
    if len(parts) < 2:
        return None
    m = re.match(r"\d+", parts[0])
    size = int(m.group()) if m else 99
    rest = parts[1:]
    info = parse_info(rest[0]) if len(rest) > 1 else None
    if info is not None:
        rest = rest[1:]
    head = re.match(r"^(\S+) <([^>]*)>", rest[0])
    if not head:
        return None
    word = None if head.group(1) == "-" else head.group(1)
    return size, info, word, head.group(2), forms_of(": ".join(rest[1:])) if len(rest) > 1 else []


def implied(infos):
    """The dialect codes a block's lines stand for: B implies Z and D, Z implies C when those are missing from the whole block."""
    have = {c for i in infos if i for c in i}
    return {"Z": "B" if "Z" not in have else None, "D": "B" if "D" not in have else None, "C": "Z" if "C" not in have else None}


def level_of(info, imp, dialect):
    """Level of a spelling with `info` in `dialect` (None: not used there)."""
    if info is None:
        return 0
    if "_" in info:
        return info["_"]
    codes = {"us": ("A",), "uk": ("B", "Z"), "ca": ("C",), "au": ("D", "Z")}[dialect]
    best = [info[c] for c in codes if c in info]
    for target, src in imp.items():  # B -> Z, B -> D, Z -> C
        if src and {"uk": "Z", "ca": "C", "au": "D"}.get(dialect) == target and src in info and target not in info:
            best.append(info[src])
    return min(best) if best else None


CA_KEEP = {"licence", "licence's", "licences"}  # SCOWL lists the noun as British only; Canada writes it too
EXCLUDE = {"manila", "manilla", "spelt", "mitre", "miter"}  # real words in the other dialect too, or a name in lowercase


def rule_at(w, c, a, b, i):
    """One substitution a -> b at i turns w into c, where "re" / "er" follows a consonant ("centre", not "perv") and "ae" / "oe" is not last."""
    if not (w.startswith(a, i) and w[:i] + b + w[i + len(a):] == c):
        return False
    if {a, b} == {"re", "er"}:
        return i > 0 and w[i - 1] not in "aeiouy" and (i + 2 == len(w) or w[i + 2] in "sd'")
    if {a, b} <= {"ae", "e", "oe"}:
        return i + len(a) < len(w) and i + len(b) < len(c)
    return True


def explained(w, c):
    if w in EXCLUDE or c in EXCLUDE:
        return False
    stem = any(w.startswith(a) and c.startswith(b) and w[len(a):] == c[len(b):] for a0, b0 in STEMS for a, b in ((a0, b0), (b0, a0)))
    return stem or any(rule_at(w, c, a, b, i) for a0, b0 in RULES for a, b in ((a0, b0), (b0, a0)) for i in range(len(w)))


def build(path, known):
    """`known`: the words of SCOWL's en_US-large and en_GB-large lists; both spellings of a pair must be in it (drops odd groupings)."""
    blocks = open(path, encoding="utf-8").read().split("\n\n")
    slots = []   # [{form: (size, {dialect: level})}] one dict per slot
    valid = {d: set() for d in DIALECTS}  # every spelling some group makes acceptable
    for block in blocks:
        rows = [r for r in (parse_line(l) for l in block.split("\n")) if r]
        if not rows:
            continue
        imp = implied([r[1] for r in rows])
        by_sig, local = {}, {}
        for size, info, word, pos, forms in rows:
            sig = tuple(sorted(info.items())) if info else None
            k = by_sig.setdefault((sig, pos), [0])
            slot_key = ("H", pos) if word else ("N", pos, k[0])
            if word is None:
                k[0] += 1
            cells = ([[(word, None)]] if word else []) + forms
            for i, alts in enumerate(cells):
                for form, inline in alts:
                    if not FORM.match(form):
                        continue
                    one = inline if inline is not None else info
                    levels = {d: level_of(one, imp, d) for d in DIALECTS}
                    for d in DIALECTS:
                        if levels[d] is not None and levels[d] <= VALID:
                            valid[d].add(form)
                    seen = local.setdefault((slot_key, i), {})
                    if form in seen:  # the same spelling in two senses of one slot: the best level per dialect
                        levels = {d: min((x for x in (levels[d], seen[form][1][d]) if x is not None), default=None) for d in DIALECTS}
                        size = min(size, seen[form][0])
                    seen[form] = (size, levels)
        slots.extend(local.values())
    table = {d: {} for d in DIALECTS}
    clash = {d: set() for d in DIALECTS}
    for slot in slots:
        for d in DIALECTS:
            std = sorted((lv[d], f) for f, (size, lv) in slot.items() if lv[d] is not None and lv[d] <= 2)
            if not std or (len(std) > 1 and std[0][0] == std[1][0]):
                continue
            target = std[0][1]
            for f, (size, lv) in slot.items():
                if (d == "ca" and f in CA_KEEP) or f == target or size > MAX_SIZE or f in valid[d] or not explained(f, target) or f not in known or target not in known:
                    continue
                if table[d].setdefault(f, target) != target:
                    clash[d].add(f)
    for d in DIALECTS:
        for f in clash[d]:
            del table[d][f]
        table[d] = dict(sorted(table[d].items()))
    return table


if __name__ == "__main__":
    known = set()
    for name in sys.argv[3:]:
        known |= set(open(name, encoding="utf-8").read().split())
    table = build(sys.argv[1], known)
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(table, f, ensure_ascii=False, indent=0, separators=(",", ":"))
        f.write("\n")
    print({d: len(t) for d, t in table.items()})
