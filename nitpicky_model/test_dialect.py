"""The spelling-dialect fix. The fixture (shared/fixtures/dialect.json) is the pin the JS and Rust ports are tested
against; this is the Python side, plus the table's own sanity.

uv run --no-sync python -m nitpicky_model.test_dialect
"""
import json
from pathlib import Path

from nitpicky_model import dialect as d

FIXTURE = Path(__file__).resolve().parent.parent / "shared" / "fixtures" / "dialect.json"
FX = json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_the_fixture_cases():
    for c in FX["cases"]:
        assert d.fix(c["text"], c["dialect"]) == c["out"], c


def test_the_three_named_fixes_and_what_is_left_alone():
    assert d.fix("colour", "us") == "color" and d.fix("color", "uk") == "colour" and d.fix("organise", "us") == "organize"
    assert d.fix("colour", "uk") == "colour" and d.fix("color", "us") == "color"
    assert d.fix("Colorado", "uk") == "Colorado" and d.fix("Colorado", "us") == "Colorado" and d.fix("zxqv", "us") == "zxqv"


def test_the_locale_table_one_row_per_locale():
    for tag, want in FX["locales"]:
        assert d.from_locale(tag) == want, tag
    assert d.from_locale(None) == "us"


def test_the_table_is_pairs_only():
    for dialect, table in d.TABLE.items():
        assert dialect in d.DIALECTS
        for w, c in table.items():
            assert w != c and w.islower() and c.islower(), (dialect, w, c)
    # a spelling is never sent to a dialect's own other spelling: the targets are never keys of the same table
    for dialect, table in d.TABLE.items():
        assert not set(table.values()) & set(table), dialect


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
