"""Writes shared/fixtures/cap1.json: messages with what easy_merge.cap_starts (CAP1's parts, {"i_start"}) makes of them,
for the JS (test-text-stage.js) and Rust (text_stage.rs) tests, which read it with their own small dictionaries (the words below are
all in any dictionary; none is a chat word).

uv run --no-sync python -m nitpicky_model.export_cap1_fixture
"""
import json
from pathlib import Path

from nitpicky_eval.easy_merge import cap_starts

# (writer's text, text after the sentence stage); the evidence is the writer's
CASES = [
    ("i went home. I was tired. it rained.", "i went home. I was tired. it rained."),
    ("but we went home. I was tired. it rained.", "but we went home. I was tired. it rained."),
    ("but we went home.", "but we went home."),
    ("but we went home.", "but I went home."),
    ("but we went home. I was very tired. it rained.", "but we went home. I was very tired. it rained."),
    ("but we went home. it was very tired. it rained.", "but we went home. it was very tired. it rained."),
]
OUT = Path(__file__).resolve().parent.parent / "shared" / "fixtures" / "cap1.json"

if __name__ == "__main__":
    rows = [{"original": o, "merged": m, "expected": cap_starts(o, m, {"i_start"})} for o, m in CASES]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows -> {OUT}")
