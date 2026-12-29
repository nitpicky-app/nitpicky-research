"""Sources a commercially clean model may learn from.

A source counts by its own stated licence. Every row of a clean mix carries "src"; check_rows refuses anything not
listed here, Stack Exchange rows not from the 2024-03-31 dump, and any sentence of REALEC's held-out essays (dev and test).
"""
import json
from functools import lru_cache
from pathlib import Path

ALLOWED = {
    "realec": "REALEC 2014-2019 manual part, CC BY-SA 4.0 (realec.org)",
    "stackexchange": "Stack Exchange edit histories, 2024-03-31 dump only, CC BY-SA 2.5-4.0",
    "wiked": "WikEd Error Corpus, Wikipedia text, CC BY-SA",
    "c4_200m": "C4_200M edits CC BY 4.0, C4 text ODC-BY",
    "script_errors": "our own generators on Wikinews (CC BY), Gutenberg (public domain), Tatoeba (CC BY 2.0 FR), C4 (ODC-BY)",
    "ellipse": "ELLIPSE corpus, upstream GitHub copy, CC BY 4.0 since 2026-10-27 (not the Kaggle copy)",
    "persuade": "PERSUADE 2.0, upstream GitHub copy, CC BY 4.0 since 2026-10-27",
    "eracond": "ErAConD, MIT",
    "unchanged_wikinews": "Wikinews, CC BY 2.5",
    "unchanged_gutenberg": "Project Gutenberg, public domain in the US",
    "unchanged_tatoeba": "Tatoeba, CC BY 2.0 FR",
    "unchanged_c4": "C4, ODC-BY",
}
# Teacher labels: only models whose licence file was read and is Apache 2.0 or MIT.
TEACHERS = {"gpt-oss-20b": "openai/gpt-oss-20b, Apache 2.0 (used where all 5 answers agree)"}
SE_DUMP = "2024-03-31"
REALEC = Path("data/realec")


def allowed(src):
    return src in ALLOWED or (src.startswith("teacher_") and src[len("teacher_"):] in TEACHERS)


def se_dump_ok(row):
    return row.get("dump") == SE_DUMP


@lru_cache(maxsize=1)
def held_out_texts():
    """Every sentence of REALEC dev and test, both sides."""
    out = set()
    for split in ("dev", "test"):
        path = REALEC / f"{split}.jsonl"
        if path.exists():
            for line in open(path, encoding="utf-8"):
                row = json.loads(line)
                out.update((row["text"], row["target"]))
    return frozenset(out)


def check_rows(rows):
    """Raise ValueError naming the first row a clean model must not see."""
    held = held_out_texts()
    for i, row in enumerate(rows):
        src = row.get("src", "")
        if not allowed(src):
            raise ValueError(f"row {i}: source {src!r} is not allowed")
        if src == "stackexchange" and not se_dump_ok(row):
            raise ValueError(f"row {i}: Stack Exchange row without the {SE_DUMP} dump date: {row.get('dump')!r}")
        if row.get("text") in held or row.get("target") in held:
            raise ValueError(f"row {i}: sentence from REALEC's held-out essays")
