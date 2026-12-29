"""Runs A and B at 400k: do injected errors help once caution is held equal?

Both are 40% unchanged sentences, the very same ones: half cLang-8's (correct learner text) and half clean text (ours and C4's web text).
A fills the rest with corrected cLang-8 pairs. B swaps a quarter of those for injected errors, so they are the only difference.

With --full: scale A's recipe on every usable corrected cLang-8 pair. The clean half needs more text than we had, so it adds C4_200M's targets.
In a read of 100, 6 had errors, against 18 of 100 of cLang-8's unchanged sentences, and half of those ran two sentences together.

uv run python -m nitpicky_data.scale [--full]
"""
import argparse
import io
import json
import random
import re
import shutil
import zipfile
from pathlib import Path

from .build import is_dev
from .c4 import SHARD
from .lang8 import examples
from .open_set import key, test_sentences, web_sentence
from .package import read_rows, write_experiment

OUT = Path("data/job-scale")
SIZES = {"train": 400_000, "dev": 5_000}
UNCHANGED, INJECTED = 0.40, 0.15


def mixes(learner, clang_same, clean_same, injected, size, seed=13):
    """A and B for one split. B keeps A's unchanged sentences and most of its corrected pairs."""
    rng = random.Random(seed)
    n_same, n_injected = int(size * UNCHANGED), int(size * INJECTED) if injected else 0
    same = rng.sample(clang_same, n_same // 2) + rng.sample(clean_same, n_same - n_same // 2)
    corrected = rng.sample(learner, size - n_same)
    a = corrected + same
    b = corrected[:size - n_same - n_injected] + rng.sample(injected, n_injected) + same
    for rows in (a, b):
        rng.shuffle(rows)
    return a, b


def clean_pools(rows, n_injected, seed=13):
    """Injected pairs to use, and clean unchanged sentences that are none of their sentences."""
    rng = random.Random(seed)
    injected = [r for r in rows if r["kind"] == "injected"]
    rng.shuffle(injected)
    used, spare = injected[:n_injected], injected[n_injected:]
    taken = {r["target"] for r in used}
    same = [r for r in rows if r["kind"] == "no_change"]
    same += [{"kind": "no_change", "source": r["source"], "doc": r["doc"], "task": r["task"], "input": r["target"], "target": r["target"]} for r in spare]
    seen, clean = set(taken), []
    for r in same:
        if r["input"] not in seen:
            seen.add(r["input"])
            clean.append(r)
    return used, clean


# Two sentences run together; most errors in the C4 read were in these. Titles and initials ("Mr. Smith", "J. Smith") aren't sentence ends.
ONE_SENTENCE = re.compile(r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bvs)(?<!\b[A-Z])[.!?] [A-Z]")


def c4_clean(want, skip, held_back, start=1_000_000):
    """Clean unchanged sentences from C4_200M's targets, past the pairs earlier runs drew from."""
    rows, seen = [], set(skip)
    with zipfile.ZipFile("data/c4_200m/data.zip") as z, z.open(SHARD) as raw:
        for number, line in enumerate(io.TextIOWrapper(raw, encoding="utf-8", newline="")):
            if number < start:
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 2:
                continue
            target = " ".join(parts[1].split())
            if target in seen or not web_sentence(target) or ONE_SENTENCE.search(target) or key(target) in held_back:
                continue
            seen.add(target)
            rows.append({"kind": "no_change", "source": "c4_200m", "doc": f"c4-{number}", "task": "gec", "input": target, "target": target})
            if len(rows) == want:
                return rows
    raise SystemExit(f"Only {len(rows)} clean C4 sentences found, short of {want}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--full", action="store_true", help="every corrected cLang-8 pair, with A's recipe")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    held_back = {key(s) for s in test_sentences()}
    exclude = set(Path("eval_sets/voice_nochange.raw.txt").read_text(encoding="utf-8").split("\n"))
    clang = [r for r in examples("data/lang8/lang-8-20111007-2.0.zip", "data/lang8/clang8_en.detokenized.tsv", exclude) if key(r["input"]) not in held_back]
    for split, size in SIZES.items():
        ours = read_rows("nitpicky-100000-cleared", split) + read_rows("open", split)
        ours = [{k: r[k] for k in ("kind", "source", "doc", "task", "input", "target")} for r in ours if r["kind"] in ("injected", "no_change") and key(r["input"]) not in held_back and key(r["target"]) not in held_back]
        injected, clean = clean_pools(ours, 0 if args.full else int(size * INJECTED))  # the full run uses no injected errors
        mine = [r for r in clang if is_dev(r["doc"]) == (split == "dev")]
        learner = [r for r in mine if r["kind"] == "learner"]
        clang_same = [r for r in mine if r["kind"] == "no_change"]
        print(f"{split}: {len(learner)} corrected, {len(clang_same)} cLang-8 unchanged, {len(clean)} clean unchanged, {len(injected)} injected", flush=True)
        if args.full:
            # Every corrected pair, so the total follows from the unchanged share. Dev stays the same size as before.
            size = len(learner) * 10 // 6 if split == "train" else size
            short = (int(size * UNCHANGED) - int(size * UNCHANGED) // 2) - len(clean)
            if short > 0:
                clean += c4_clean(short, {r["input"] for r in ours} | {r["target"] for r in ours}, held_back)
            print(f"{split}: {size} rows with {len(clean)} clean unchanged available", flush=True)
            a, _ = mixes(learner, clang_same, clean, [], size)
            write_experiment(OUT, f"rewrite-full.{split}", a)
            continue
        a, b = mixes(learner, clang_same, clean, injected, size)
        write_experiment(OUT, f"rewrite-scale-a.{split}", a)
        write_experiment(OUT, f"rewrite-scale-b.{split}", b)
    shutil.copy("training/train.py", OUT)


if __name__ == "__main__":
    main()
