"""Scores the spelling-dialect fix on the desk tier. The fix is a last text step (rules_new.apply_text's end), so it is applied to the
frozen finals (runs/ship.desk.<set>.json) and scored with the same scorer as runs/ship-scores.json. Writes only runs/dialect.* files.

  runs/dialect.desk.<set>.<dialect>.json   the finals after the fix
  runs/dialect-scores.json                 {set: {"base": score, <dialect>: {"score": ..., "changed": n, "pairs": [[old, new, count]...]}}}

Pass rule: every change is a pair in dialect.json (a true dialect pair), with 0
other changes; everyday dev, BEA dev and CoNLL each drop no more than 0.1 in US mode.

PYTHONPATH=<worktree> python -m nitpicky_eval.dialect_score [set,...]      (run from a folder with data/, runs/ and eval_sets/)
"""
import json
import sys
from collections import Counter
from pathlib import Path

from nitpicky_model import dialect

SETS = ("dev", "casual-real-dev", "kinds-dev", "bea19-dev", "conll14")
OUT = Path("runs/dialect-scores.json")


def main(sets):
    from . import ship
    scores = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for name in sets:
        finals = json.loads(Path(f"runs/ship.desk.{name}.json").read_text(encoding="utf-8"))
        pairs = ship.sentence_pairs("desk", name, None)
        memo = {}
        line = {"base": ship.score_set(name, pairs, finals, memo), "texts": len(finals)}
        for d in dialect.DIALECTS:
            out = [dialect.fix(t, d) for t in finals]
            changed = Counter(c for a, b in zip(finals, out) if a != b for c in dialect.changes(a, b))
            table = dialect.TABLE[d]
            stray = [c for c in changed if c[0].strip(".,;:!?\"'()").replace("’", "'") not in table and c[0].replace("’", "'") not in table]
            Path(f"runs/dialect.desk.{name}.{d}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            line[d] = {"score": ship.score_set(name, pairs, out, memo), "texts_changed": sum(a != b for a, b in zip(finals, out)),
                       "words_changed": sum(changed.values()), "not_in_table": len(stray),
                       "pairs": [[a, b, n] for (a, b), n in changed.most_common()]}
            print(name, d, json.dumps({k: v for k, v in line[d].items() if k != "pairs"}), "base", line["base"], flush=True)
        scores[name] = line
        OUT.write_text(json.dumps(scores, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else SETS)
