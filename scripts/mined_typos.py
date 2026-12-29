"""SP "mined" (G7e): typos that editors corrected the same way in three or more posts, and in nine of every ten posts that have them
-> data/spell_mined.json. The learning half of the Stack Exchange edits only (scripts/mine_mistakes.half).

uv run --no-sync python scripts/mined_typos.py
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path[:0] = ["."]
from nitpicky_model import spell
from scripts.mine_mistakes import TOK, edits, half

MIN_POSTS, SHARE = 3, 0.9
# Casual spellings, dropped g's, valid variants and other languages' words: the writer may mean them.
NOT = set("vids okey noice goin usin workin anythin followin manny echos visum lier matrixes donde thous jist someones everyones anyones".split())


def near(a, b):
    """Two letters apart at most (a swap of neighbours counts as one)."""
    before, row = None, list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            v = min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y))
            if before and j > 1 and x == b[j - 2] and a[i - 2] == y:
                v = min(v, before[j - 2] + 1)
            new.append(v)
        before, row = row, new
    return row[-1] <= 2


def main():
    votes = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in map(json.loads, open("data/se3/cands.jsonl", encoding="utf-8")):
        if half(r["doc"]) != "tune":
            continue
        a, at = TOK.findall(r["input"]), {}
        for (i, j), new in edits(a, TOK.findall(r["target"])).items():
            at.update({k: new if j == i + 1 else "~" for k in range(i, j)})
        for k, w in enumerate(a):
            if len(w) > 3 and w.isascii() and w.isalpha() and w.islower() and not spell.known(w):
                votes[w][at.get(k, "=")].add(r["doc"])
    us, gb = (set(spell.find(n).read_text(encoding="utf-8").split()) for n in ("us", "gb"))
    out = {}
    for w, by in votes.items():
        fix = max(by, key=lambda x: (len(by[x]), x))
        n = len(by[fix])
        if (n >= MIN_POSTS and n >= SHARE * sum(map(len, by.values())) and re.fullmatch(r"[a-z']+", fix) and spell.known(fix) and (fix in us) == (fix in gb)
                and near(w, fix) and w not in NOT and w not in spell.CHAT and not re.search(r"(.)\1\1$", w)):
            out[w] = fix
    Path("data/spell_mined.json").write_text(json.dumps(dict(sorted(out.items())), indent=0), encoding="utf-8")
    print(len(out), "typos -> data/spell_mined.json")


if __name__ == "__main__":
    main()
