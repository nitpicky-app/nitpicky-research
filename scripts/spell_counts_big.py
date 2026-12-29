"""Word counts from the corrected side of all 200M C4_200M sentences (data/c4_200m/data.zip), for the spelling layer's
"is this a real word, and how common?" (nitpicky_model/spell.py's own file counts 2M).

uv run --no-sync python scripts/spell_counts_big.py      -> data/spell-big/shard-N.json: {word: [uses in lowercase, all uses]}, seen 3+ times in the shard
uv run --no-sync python scripts/spell_counts_big.py sum  -> data/spell-big/counts.json (8+ uses in all)
"""
import io
import json
import re
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

OUT = Path("data/spell-big")
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")  # spell.build's


def shard(n):
    path = OUT / f"shard-{n}.json"
    if path.exists():
        return n
    seen, part = Counter(), []
    with zipfile.ZipFile("data/c4_200m/data.zip") as z, z.open(f"C4_200M.tsv-{n:05d}-of-00010") as raw:
        for k, line in enumerate(io.TextIOWrapper(raw, encoding="utf-8", newline="")):
            seen.update(WORD.findall(line.rstrip("\r\n").split("\t")[-1]))
            if k % 4_000_000 == 3_999_999:  # words seen once so far are mostly noise: dropped so memory stays small
                seen = Counter({w: c for w, c in seen.items() if c > 1})
    low = {}
    for w, c in seen.items():
        a = low.setdefault(w.lower(), [0, 0])
        a[0] += c * w.islower()
        a[1] += c
    path.write_text(json.dumps({w: c for w, c in low.items() if c[1] >= 3}), encoding="utf-8")
    return n


def total():
    all_ = {}
    for n in range(10):
        for w, (a, b) in json.loads((OUT / f"shard-{n}.json").read_text(encoding="utf-8")).items():
            t = all_.setdefault(w, [0, 0])
            t[0] += a
            t[1] += b
    all_ = {w: c for w, c in all_.items() if c[1] >= 8}
    (OUT / "counts.json").write_text(json.dumps(all_), encoding="utf-8")
    print(len(all_), "words;", {w: all_.get(w) for w in ("exaggerates", "exagerrates", "disobedient", "preprint", "lampholder", "sachin", "occuring", "upvote")})


if __name__ == "__main__":
    if sys.argv[1:] == ["sum"]:
        total()
    else:
        with ProcessPoolExecutor(5) as ex:
            for n in ex.map(shard, range(10)):
                print("shard", n, "done", flush=True)
        total()
