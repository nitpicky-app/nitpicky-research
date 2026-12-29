"""Sentences for the round-4 vote to label, to train a browser-sized tagger (DeBERTa-base) on its corrections.

Tarnavskyi et al. (2022) trained single taggers on text an ensemble labelled. A small student learning from a strong vote is where
that pays off; our earlier try distilled into a decoder and lost recall, a different setup. Inputs only: the teachers supply targets.
- 80,000 C4_200M sources from shard 1, which no earlier run used: web sentences with realistic errors (CC BY 4.0 edits, ODC-BY text);
- 30,000 cLang-8 learner sentences, from scale A's pool;
- 20,000 WikEd sentences from past the lines nitpicky_data/wiked.py used.
None is in a benchmark. Writes data/job-distill2/pool.jsonl.

uv run --extra models python -m nitpicky_data.distill_pool
"""
import io
import json
import random
import sys
import zipfile
from pathlib import Path

from .open_set import key, test_sentences, web_sentence
from .scale import ONE_SENTENCE
from .wiked import SENTENCE, SOURCE, clean

OUT = Path("data/job-distill2")
C4_SHARD = "C4_200M.tsv-00001-of-00010"
WANT = {"c4_200m": 80_000, "clang8": 30_000, "wiked": 20_000}
# --big (improvement #2): 350,000 sentences for a second distillation round, into data/job-distill3.
BIG, BIG_OUT = {"c4_200m": 200_000, "clang8": 75_000, "wiked": 75_000}, Path("data/job-distill3")
WIKED_FROM = 3_000_000  # nitpicky_data.wiked scans the lines before this


def c4(held_back):
    with zipfile.ZipFile("data/c4_200m/data.zip") as z, z.open(C4_SHARD) as raw:
        for number, line in enumerate(io.TextIOWrapper(raw, encoding="utf-8", newline="")):
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) == 2:
                text = " ".join(parts[0].split())
                if web_sentence(text) and not ONE_SENTENCE.search(text) and key(text) not in held_back:
                    yield text


def clang8(held_back):
    for line in open("data/job-scale/rewrite-scale-a.train.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["source"] == "clang8" and key(r["input"]) not in held_back:
            yield r["input"]


def wiked(held_back):
    with open(f"{SOURCE}.err", encoding="utf-8", errors="replace") as f:
        for number, line in enumerate(f):
            if number >= WIKED_FROM:
                text = clean(line)
                if 8 <= len(text.split()) <= 50 and SENTENCE.match(text) and text.isascii() and key(text) not in held_back:
                    yield text


def main():
    want, out = (BIG, BIG_OUT) if "--big" in sys.argv else (WANT, OUT)
    held_back = test_sentences()
    out.mkdir(parents=True, exist_ok=True)
    rng, rows, seen = random.Random(17), [], set()
    for source, stream in (("c4_200m", c4), ("clang8", clang8), ("wiked", wiked)):
        found = []
        for text in stream(held_back):
            if key(text) not in seen:
                seen.add(key(text))
                found.append(text)
            if len(found) >= 3 * want[source]:  # read past the quota, then sample, so one stretch of the file doesn't dominate
                break
        chosen = rng.sample(found, min(want[source], len(found)))
        rows += [{"source": source, "text": t} for t in chosen]
        print(f"{source}: {len(chosen)} of {len(found)} read", flush=True)
    rng.shuffle(rows)
    with open(out / "pool.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"benchmark": "pool", "i": i, **r}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} sentences -> {out / 'pool.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
