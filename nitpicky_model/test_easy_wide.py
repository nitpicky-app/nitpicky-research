"""The wide easy gate (the same cases run in extension/tests/engine/test-easy-wide.js and desktop/engine's unit test):
uv run --no-sync python -m nitpicky_model.test_easy_wide"""
import json
from pathlib import Path

from .easy_wide import wide_kind

CASES = json.loads((Path(__file__).resolve().parents[1] / "shared" / "fixtures" / "easy_wide_cases.json").read_text(encoding="utf-8"))


def main():
    known = set(CASES["known"])
    for c in CASES["cases"]:
        assert wide_kind(c["old"], c["new"], lambda w: w in known) is c["want"], c
    print(f"easy_wide: {len(CASES['cases'])} cases ok")


if __name__ == "__main__":
    main()
