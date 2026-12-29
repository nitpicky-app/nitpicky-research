"""Light's wide easy gate, with the retrained easy tagger: besides the edits easy_merge.easy_kind lets the easy model make, it may
change one word's capitals, or swap one real word for another (both 3+ letters, 1-2 letters apart, both in the dictionary). Light's folder only (its
config.json says "easy_wide"); the Rust (grammar.rs wide_kind) and JS (grammar-engine.js wideKind) gates must agree with this one on
fixtures/easy_wide_cases.json. ponytail: str.isalpha is Unicode letters, Rust's is_alphabetic and JS's \\p{L} differ on a few marks; the cases pin ASCII and accents."""


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def wide_kind(old, new, known):
    o, n = old.strip(), new.strip()
    if not o or not n or o == n or not o.isalpha() or not n.isalpha():
        return False
    lo, ln = o.lower(), n.lower()
    return lo == ln or (len(lo) >= 3 and len(ln) >= 3 and 1 <= distance(lo, ln) <= 2 and known(lo) and known(ln))
