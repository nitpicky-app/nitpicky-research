"""What the spelling layer does with every unknown word in the Stack Exchange edits (runs/spell-se-words.jsonl) against what the human editor did, with
today's parts and with the new ones (G1). Standard's main tagger reads each sentence.

uv run --extra models python scripts/spell_use_check.py tune|test [limit] [part/parts]   # 0/4 .. 3/4 side by side, then: ... tune|test merge
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path[:0] = ["."]
from nitpicky_eval import consolidate, easy_merge  # noqa: E402
from nitpicky_model import spell  # noqa: E402

NEW = ("real", "starts", "listed", "used")


def outcome(r, fix):
    if fix is None:
        return "silent"
    same = fix.lower().replace("’", "'") == r["to"].lower().replace("’", "'")
    return "right" if same else "on a word left" if r["to"].lower() == r["w"].lower() else "other fix"


def report(got, examples):
    for a, c in got.items():
        print(f"{a:10}", dict(c), "| against today: right %+d, on a word left %+d, other fix %+d" % tuple(c[x] - got["today"][x] for x in ("right", "on a word left", "other fix")))
    for key, ex in sorted(examples.items(), key=lambda t: -len(t[1])):
        print(f"\n{key}: {len(ex)}\n  ", "; ".join(ex[:: max(1, len(ex) // 40)][:40]))


def merge(half):
    got, examples = {}, {}
    for f in sorted(Path("runs").glob(f"spell-use-check.{half}.[0-9].json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for a, c in d["arms"].items():
            got.setdefault(a, Counter()).update(c)
        for k, ex in d["changes"].items():
            examples.setdefault(k, []).extend(ex)
    report(got, examples)


def main():
    half, limit = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
    consolidate.setup("std")
    seen, rows = set(), []
    for r in map(json.loads, open("runs/spell-se-words.jsonl", encoding="utf-8")):
        # a Capitalized word's edit was only recorded where it opens the sentence
        if r["half"] == half and r["to"] is not None and r["w"].isalpha() and (r["w"].islower() or r["first"]) and (r["doc"], r["w"]) not in seen:
            seen.add((r["doc"], r["w"]))
            rows.append(r)
    # only words the new parts can touch: the rest come out the same by construction
    touched = lambda w, first: (spell.counts().get(w, 0) >= 10 and spell.slip(w)) or first or w in spell.listed() or w in spell.uses()["used"]
    rows = [r for r in rows[:limit] if "--all" in sys.argv or touched(r["w"].lower(), not r["w"].islower())]
    part, parts = map(int, sys.argv[3].split("/")) if len(sys.argv) > 3 else (0, 1)
    rows = rows[part::parts]
    print(half, len(rows), "words", flush=True)
    today = set(spell.SP1) - set(NEW)
    arms = {"today": today} | {"+" + p: today | {p} for p in NEW} | {"all four": today | set(NEW)}
    got, examples, t0 = {a: Counter() for a in arms}, {}, time.time()
    for k, r in enumerate(rows):
        fixes = {}
        for a, sp in arms.items():
            spell.SP = sp
            hit = [e for e in easy_merge.spelling_edits(r["text"], []) if e["start"] == r["start"]]
            fixes[a] = hit[0]["replacement"] if hit else None
            got[a][outcome(r, fixes[a])] += 1
        for a in NEW:
            if fixes["+" + a] != fixes["today"] and outcome(r, fixes["+" + a]) != "right":
                examples.setdefault(f"+{a} not right", []).append(f"{r['w']}: {fixes['today']} / {fixes['+' + a]} ({r['to']})")
        if fixes["all four"] != fixes["today"]:
            key = (outcome(r, fixes["today"]), outcome(r, fixes["all four"]))
            examples.setdefault(" -> ".join(key), []).append(f"{r['w']}: {fixes['today']} / {fixes['all four']} ({r['to']})")
        spell.LABEL_CACHE.clear()
        if k % 250 == 249:
            print(k + 1, round(time.time() - t0), "s", {a: dict(c) for a, c in got.items() if a in ("today", "all four")}, flush=True)
    Path(f"runs/spell-use-check.{half}.{part}.json").write_text(json.dumps({"arms": {a: dict(c) for a, c in got.items()}, "changes": examples}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    merge(sys.argv[1]) if sys.argv[2:] == ["merge"] else main()
