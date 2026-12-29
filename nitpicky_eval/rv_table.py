"""Print the RV baseline table from saved scores: python -m nitpicky_eval.rv_table NAME ..."""
import json
import sys
from pathlib import Path

COLS = [("usable", "usable"), ("meaning_fail", "meaning fails"), ("drift", "drift*"), ("ai_tone", "AI tone added"),
        ("over_edit_clear", "over-edit clear"), ("unchanged", "unchanged"), ("tense_shift", "tense shift"), ("s_per_100w", "s/100w")]

if __name__ == "__main__":
    print("| system | " + " | ".join(c for _, c in COLS) + " | by slice (needs work / clear / fresh) |")
    print("|---" * (len(COLS) + 2) + "|")
    for name in sys.argv[1:]:
        s = json.loads(Path(f"runs/rv/{name}.dev.score.json").read_text(encoding="utf-8"))["summary"]
        cell = lambda k: "-" if s.get(k) is None or s[k] != s[k] else (f"{s[k]:.1f}" if k == "s_per_100w" else f"{100 * s[k]:.1f}%")
        sl = s["by_slice"]
        print(f"| {name} | " + " | ".join(cell(k) for k, _ in COLS) + " | " +
              " / ".join(f"{100 * sl[x]['usable']:.1f}" for x in ("needs_work", "already_clear", "fresh") if x in sl) + " |")
