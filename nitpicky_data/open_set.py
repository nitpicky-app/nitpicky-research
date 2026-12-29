"""The releasable training set: real web writing, with errors from C4_200M and our injector, and no-change sentences from the same web text.

The C4 run changed 15.8% of correct BEA sentences but only 1.0% of the fiction test, and its error examples and no-change examples came
from different kinds of text. Using one kind of text for both means the model can't learn "this kind of text is left alone" instead.
A smaller share of no-change sentences keeps deliberate style: fragments, sentences starting with "And", repetition and casual wording.

uv run python -m nitpicky_data.open_set
Upload the resulting data/job-open folder as a private dataset.
"""
import argparse
import hashlib
import io
import json
import random
import re
import shutil
import zipfile
from pathlib import Path

import spacy

from nitpicky_eval.baselines import BENCHMARKS, detok, read_m2

from .build import INTENTIONAL, MIN_WORDS_TO_INJECT, is_dev
from .c4 import SHARD, pairs
from .gutenberg import usable
from .inject import inject
from .package import read_rows, write_experiment
from .voice_set import category

SIZES = {"train": 190116, "dev": 4942}  # twice the earlier runs for training; dev only needs enough to pick the best checkpoint
NO_CHANGE = 0.25  # as in the earlier runs
STYLE_SHARE = 0.2  # of no-change sentences: deliberate style. Random web text has too little of it.


# Web text has its own errors, and a no-change example would teach the model to keep them. These are the ones a pattern can catch.
# ponytail: patterns catch only the obvious cases, so some errors stay. Use a stricter check if no-change quality shows up in the scores.
LOOKS_WRONG = re.compile(r"\bi\b(?!\.)|\b(\w{2,}) \1\b|\b(?:dont|doesnt|didnt|cant|wont|isnt|wasnt|alot|teh|recieve\w*|definately|seperate\w*|occured)\b|\b(?:could|should|would) of\b|\b(?:a) [aeiou]\w+ (?:is|was)\b|,[^\s\d\"]|\s\s")


def web_sentence(text):
    """A target that reads as a clean sentence, fit to corrupt or to leave unchanged."""
    return usable(text) and not re.search(r"https?:|www\.|@|\d{3}|^\d", text) and not LOOKS_WRONG.search(text)


def key(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


class Held(set):
    """The scoring keys, plus the fresh sealed set, which is kept only as key hashes (eval_sets/fresh_keys.sha, made by
    nitpicky_eval.ft1): `key in held` is also true for any key whose hash is there. Unions of a Held stay Held."""

    def __contains__(self, k):
        from nitpicky_eval.sealed import fresh_hashes
        if not hasattr(Held, "_fresh"):
            Held._fresh = fresh_hashes()
        return super().__contains__(k) or hashlib.sha256(k.encode("utf-8")).hexdigest()[:16] in Held._fresh

    __or__ = __ror__ = lambda self, other: Held(set(self) | set(other))


def test_sentences():
    """Everything used for scoring, so none of it can end up in training. Only compared, never printed.
    Includes the fresh sealed set (FT1) as hashes: a builder that needs a plain set can use set(...) but then loses that check."""
    found = Held()
    for ref in BENCHMARKS.values():
        found |= {key(detok(s)) for s in read_m2(ref)[0]}
    for pattern in ("data/heldout/cweb/data/raw/*.test.*", "data/heldout/jfleg/*/*.src", "data/heldout/jfleg/*/*.ref*"):
        for path in Path().glob(pattern):
            found |= {key(line) for line in path.read_text(encoding="utf-8", errors="replace").splitlines()}
    for path in Path("data/style_sources").glob("*/*.conllu"):
        found |= {key(line.split("=", 1)[1]) for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("# text =")}
    found.discard("")
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", type=Path, default=Path("data/c4_200m/data.zip"))
    ap.add_argument("--scan", type=int, default=2_500_000, help="how many pairs to read from the shard")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", type=Path, default=Path("data/job-open"))
    args = ap.parse_args()
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    rng = random.Random(args.seed)
    held_back = test_sentences()
    print(f"{len(held_back)} scoring sentences to keep out", flush=True)

    with zipfile.ZipFile(args.zip) as z, z.open(SHARD) as raw:
        reader = io.TextIOWrapper(raw, encoding="utf-8", newline="")
        rows = [r for r in pairs(line for _, line in zip(range(args.scan), reader)) if key(r["input"]) not in held_back and key(r["target"]) not in held_back]
    rng.shuffle(rows)
    print(f"{len(rows)} usable pairs", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for split, size in SIZES.items():
        pool = [r for r in rows if is_dev(r["doc"]) == (split == "dev")]
        want_same = int(size * NO_CHANGE)
        want_style = int(want_same * STYLE_SHARE)
        ours = [r for r in read_rows("nitpicky-100000-cleared", split) if r["kind"] == "no_change" and key(r["target"]) not in held_back]
        rng.shuffle(ours)
        style = [r for r in ours if category(r["target"], nlp) in INTENTIONAL][:want_style]
        want_web = want_same - len(style)
        half = (size - want_same) // 2

        # Each line of C4_200M is used once: as its own error pair, or its clean side as a no-change sentence or for our injector.
        c4_pairs, clean = pool[:half], [r for r in pool[half:] if web_sentence(r["target"])]
        same = [{**r, "kind": "no_change", "input": r["target"]} for r in clean[:want_web]]
        injected = []
        candidates = [r for r in clean[want_web:] if len(r["target"].split()) >= MIN_WORDS_TO_INJECT][:(size - want_same - half) * 2]
        for r, doc in zip(candidates, nlp.pipe((c["target"] for c in candidates), batch_size=256)):
            result = inject(doc, rng)
            if result:
                injected.append({**r, "kind": "injected", "source": "c4_web", "input": result[0], "errors": result[1]})
                if len(injected) == size - want_same - half:
                    break
        picked = c4_pairs + same + style + injected
        rng.shuffle(picked)
        print(split, {k: sum(r["kind"] == k for r in picked) for k in ("c4", "no_change", "injected")}, "of which deliberate style:", len(style), flush=True)
        if len(picked) != size:
            raise SystemExit(f"{split}: built {len(picked)} of {size}. Scan more of the shard with --scan.")
        leaked = [r for r in picked if key(r["input"]) in held_back or key(r["target"]) in held_back]
        if leaked:
            raise SystemExit(f"{split}: {len(leaked)} rows match scoring sentences.")
        Path(f"data/train/open.{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked), encoding="utf-8", newline="\n")
        write_experiment(args.out, f"rewrite-open.{split}", picked)
    shutil.copy("training/train.py", args.out)
    print(f"Upload {args.out} as a private dataset.")


if __name__ == "__main__":
    main()
