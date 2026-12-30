"""The comma before the last item of a list. shared/fixtures/oxford.json is the pin the JS and Rust ports are tested against too.

uv run --no-sync python -m nitpicky_model.test_oxford
"""
import json
from pathlib import Path

from nitpicky_model import oxford, rules_new

ROWS = json.loads((Path(__file__).resolve().parents[1] / "shared" / "fixtures" / "oxford.json").read_text(encoding="utf-8"))


def test_rows():
    bad = [(t, always, got, want) for t, a, n in ROWS["rows"] for always, want in ((True, a), (False, n)) if (got := oxford.fix(t, always)) != want]
    assert not bad, bad


def test_off_as_shipped_and_on_by_the_writer():
    text = "We had eggs, milk and bread."
    assert rules_new.apply_text(text, text) == text
    with rules_new.only("oxford_comma"):
        assert rules_new.apply_text(text, text) == "We had eggs, milk, and bread."
    with rules_new.only("no_oxford_comma"):
        assert rules_new.apply_text(text, "We had eggs, milk, and bread.") == text


if __name__ == "__main__":
    test_rows()
    test_off_as_shipped_and_on_by_the_writer()
    print("test_oxford: ok")
