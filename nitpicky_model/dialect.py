"""The spelling-dialect fix (the Python reference; rules-new.js `dialectFix` and desktop/engine/src/dialect.rs port it).

The writer has ONE dialect (us, uk, ca, au): chosen in the setup, defaulting from the system language (`from_locale`), never read from the text.
In that dialect the other dialects' spellings get a suggestion toward it: "colour" -> "color" in US, "color" -> "colour" in UK. dialect.json
(built from SCOWL by dialect_build.py) has {dialect: {spelling that is not acceptable there: its standard form there}}, true spelling pairs only.
A word the dialect itself accepts is never in its table, so it is never changed. Only plain lowercase words are touched: a capitalized word
may be a name ("Labour Party", "Colorado" is no pair anyway), and a word inside inline code, a URL, a path, an e-mail or a hyphenated
compound is left. Switch: rules_new.RULES["spelling_dialect"] (rule id "spelling-dialect"). apply_text(src, out, dialect) runs it last.
"""
import json
import re
from pathlib import Path

DIALECTS = ("us", "uk", "ca", "au")
TABLE = json.loads((Path(__file__).resolve().parents[1] / "shared" / "dialect.json").read_text(encoding="utf-8"))
REGIONS = {"gb": "uk", "ie": "uk", "ca": "ca", "au": "au", "nz": "au"}

# A lowercase word (with an optional 's), not part of a longer word, a hyphenated compound, a path, a handle or a domain.
TOKEN = re.compile(r"(?<![\w@#/.\\-])[a-z]+(?:['’]s)?(?![\w@/\\-]|['’]\w|\.\w)")
CODE = re.compile(r"\(\)|(?<![=!<>])=(?![=>])|;[ \t]*$", re.M)  # rules_new.CODE_TOKEN: two of these, the text is code
MASK = re.compile(r"`[^`\n]*`|\S*(?:://|www\.|/|@)\S*")  # rules_new.MASK: inline code, URLs, paths, e-mails


def from_locale(tag):
    """The dialect a system language gives: en-GB and en-IE UK, en-CA Canada, en-AU and en-NZ Australia, anything else US."""
    parts = re.split(r"[-_]", (tag or "").strip().lower())
    return REGIONS.get(parts[1], "us") if len(parts) > 1 and parts[0] == "en" else "us"


def fix(text, dialect="us"):
    """`text` with every spelling the dialect does not use changed to its own form."""
    table = TABLE.get(dialect)
    if not table or len(CODE.findall(text)) >= 2:
        return text
    masked = MASK.sub(lambda m: "\0" * len(m[0]), text)
    out, last = [], 0
    for m in TOKEN.finditer(masked):
        new = table.get(m[0].replace("’", "'"))
        if new:
            out += [text[last:m.start()], new.replace("'", "’") if "’" in m[0] else new]
            last = m.end()
    return "".join(out) + text[last:]


def changes(before, after):
    """(old, new) of every word the fix changed, for scoring (the two texts have the same words, so they line up)."""
    return [(a, b) for a, b in zip(re.findall(r"\S+", before), re.findall(r"\S+", after)) if a != b]
