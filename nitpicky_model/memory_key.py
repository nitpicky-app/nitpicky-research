"""The lasting dismissal key, in Python so the JS (extension/public/memory.js) and Rust (desktop/engine/src/memory.rs) ones
have a cross-check. A dismissed suggestion is kept under SHA-1 hex of
    before \x01 original \x01 replacement \x01 after
where `before` and `after` are the 3 words (runs without space, tab, newline, CR or no-break space) on each side of the original words,
and all four parts are lowercased with whitespace collapsed. The same pair in another sentence, or with a neighbouring word changed, is another key.

    ignore_key(text, start, end, replacement)   the key; positions in characters
    context(text, start, end)                   the words before, the original and the words after, as the settings list shows them

python -m nitpicky_model.memory_key   rewrites shared/fixtures/memory-keys.json (the fixture all three languages are held to)
"""
import hashlib
import json
import re
from pathlib import Path

FIXTURE = Path(__file__).resolve().parent.parent / "shared" / "fixtures" / "memory-keys.json"
SPACE = re.compile(r"[ \t\n\r\u00a0]+")  # an explicit set: each language's own idea of whitespace differs at the edges
NEAR = 3


def _words(s):
    return [w for w in SPACE.split(s) if w]


def _norm(s):
    return " ".join(_words(s)).lower()  # as JS (words(s).join(" ").toLowerCase()) and Rust: str.strip() would also drop whitespace outside SPACE


def ignore_key(text, start, end, replacement):
    before, after = _words(text[:start])[-NEAR:], _words(text[end:])[:NEAR]
    parts = [_norm(" ".join(before)), _norm(text[start:end]), _norm(replacement), _norm(" ".join(after))]
    return hashlib.sha1("\x01".join(parts).encode("utf-8")).hexdigest()


def context(text, start, end):
    before, after = _words(text[:start])[-NEAR:], _words(text[end:])[:NEAR]
    return " ".join(before + [text[start:end]] + after).strip()


CASES = [
    ("I saw teh cat on the mat today.", "teh", "the"),
    ("I saw teh cat on the mat today.", "teh", "that"),
    ("He saw teh cat on the mat today.", "teh", "the"),
    ("I saw teh cat on a mat today.", "teh", "the"),
    ("I saw teh cat on the mat.", "teh", "the"),
    ("teh end", "teh", "the"),
    ("Is this  Teh\tCAT  here\u00a0now?", "Teh", "The"),
    ("Café wíth über résumé and naïve façade.", "wíth", "with"),
    ("It cost  too  much\nfor us.", "too  much", "too much"),
    ("Please   dont go.", "dont", "don't"),
    ("Is this\u2003 teh cat\x1c here?", "teh", "the"),  # whitespace that is not in SPACE is part of a word in all three languages (str.strip() would drop it)
]


def cases():
    out = []
    for text, original, replacement in CASES:
        start = text.index(original)
        end = start + len(original)
        out.append({"text": text, "start": start, "end": end, "replacement": replacement, "key": ignore_key(text, start, end, replacement),
                    "context": context(text, start, end)})
    return out


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps(cases(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", FIXTURE)
