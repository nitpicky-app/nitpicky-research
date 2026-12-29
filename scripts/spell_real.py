"""Which words missing from the dictionary are real, judged by use: how often each turns up in 200M web sentences against how often it would turn up as a
slip of the dictionary word that explains it best (Kernighan, Church and Gale's error model, nitpicky_model/spell.channel_logp).

  e(w) = log(uses of w + 4) - max over words c within reach of [log(uses of c) + log P(w typed for c)]

uv run --no-sync python scripts/spell_real.py        # data/spell-big/counts.json -> data/spell-big/e.json {word: e}, words of 4-20 letters seen 8+ times
uv run --no-sync python scripts/spell_real.py table  # e.json -> data/spell_use.json, what spell.uses() reads
"""
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path[:0] = ["."]
from rapidfuzz import process  # noqa: E402
from rapidfuzz.distance import OSA  # noqa: E402

from nitpicky_model import spell  # noqa: E402

BIG = Path("data/spell-big")
C = json.loads((BIG / "counts.json").read_text(encoding="utf-8"))
LEX = defaultdict(list)
for word in spell.dictionary()[0]:
    if word == word.lower() and word.isascii() and C.get(word, [0, 0])[1] >= 20:
        LEX[word.replace("'", "")].append(word)
KEYS = list(LEX)
TOP = [max(C[w][1] for w in LEX[k]) for k in KEYS]
edits, chars = spell.channel()["edits"], spell.channel()["chars"]
BEST = max(math.log((n + 0.5) / (chars.get(spell.opportunity(*k.split("|")), 0) + 15)) for k, n in edits.items())  # the likeliest single edit


def explained(w):
    """max over dictionary words c of log(uses of c) + log P(w | c), or None."""
    near = process.extract(w, KEYS, scorer=OSA.distance, score_cutoff=2 if len(w) < spell.LONG_EDITS_AT else 3, limit=None)
    best = None
    for bound, i in sorted(((d * BEST + math.log(TOP[i]), i) for _, d, i in near), reverse=True):
        if best is not None and bound <= best:
            break
        for c in LEX[KEYS[i]]:
            if c != w and spell.keeps_affix(w, c) and not (c == w[1:] and w[0] != w[1]):
                score = math.log(C[c][1]) + spell.channel_logp(w, c)
                best = score if best is None else max(best, score)
    return best


def one(w):
    x = explained(w)
    return w, round(math.log(C[w][1] + 4) - x, 2) if x is not None else 99


def table():
    """The three word lists of spell.uses(). e = 99 (no dictionary word is near) is left out: there is nothing to offer. `starts` leaves out the words
    spell.rare_use() gets right without it, with 1.0 to spare (its estimate was at most 0.73 too low on 395 words)."""
    e = {w: x for w, x in json.loads((BIG / "e.json").read_text(encoding="utf-8")).items() if x < 99}
    alone = lambda w, x: math.log(4) - math.log(C[w][1] + 4) + x  # e as it would be had w been seen no more than a new word
    out = {"slips": [w for w, x in e.items() if x < spell.SLIP_USE and spell.counts().get(w, 0) >= spell.SP_COMMON],
           "starts": [w for w, x in e.items() if spell.START_USE <= x < spell.USED and alone(w, x) < spell.START_USE + 1],
           "used": [w for w, x in e.items() if x >= spell.USED]}
    Path("data/spell_use.json").write_text(json.dumps({k: " ".join(sorted(ws)) for k, ws in out.items()}), encoding="utf-8")
    print({k: len(ws) for k, ws in out.items()})


if __name__ == "__main__" and sys.argv[1:] == ["table"]:
    table()
elif __name__ == "__main__":
    print("best edit", BEST, len(KEYS), "words to offer", flush=True)
    words = [w for w in C if w.isalpha() and w.isascii() and 4 <= len(w) <= 20 and not spell.known(w)]
    print(len(words), "unknown words", flush=True)
    out = {}
    with ProcessPoolExecutor(10) as ex:
        for k, (w, e) in enumerate(ex.map(one, words, chunksize=200)):
            out[w] = e
            if k % 20000 == 0:
                print(k, flush=True)
    (BIG / "e.json").write_text(json.dumps(out), encoding="utf-8")
    print("done", flush=True)
