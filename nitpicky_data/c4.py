"""Errors from C4_200M, with our own cleared "no change" sentences: can data we might be able to release catch up with learner data?

C4_200M's edits are CC BY 4.0 and C4's text is ODC-BY. Credit them in any release; see DATA_LICENSES.md.

uv run python -m nitpicky_data.c4
Upload the resulting data/job-c4 and data/job-c4mix folders as private datasets.
"""
import argparse
import io
import json
import random
import shutil
import zipfile
from pathlib import Path

from .build import is_dev
from .lang8 import NO_CHANGE, keep
from .package import read_rows, write_experiment

SHARD = "C4_200M.tsv-00000-of-00010"  # the corpus is shuffled, and one shard holds about 20 million pairs
SIZES = {"train": 95058, "dev": 4942}  # the same as the v3, learner and mix runs


def pairs(lines):
    """Corrected pairs from `source<TAB>target` lines, skipping the malformed and those that fail the learner data's checks."""
    seen = set()
    for number, line in enumerate(lines):
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) != 2:
            continue
        source, target = (" ".join(p.split()) for p in parts)
        if source != target and source not in seen and keep(source, target):
            seen.add(source)
            yield {"kind": "c4", "source": "c4_200m", "doc": f"c4-{number}", "task": "gec", "input": source, "target": target}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zip", type=Path, default=Path("data/c4_200m/data.zip"))
    ap.add_argument("--scan", type=int, default=1_000_000, help="how many pairs to read from the shard")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", type=Path, default=Path("data/job-c4"))
    ap.add_argument("--mix-out", type=Path, default=Path("data/job-c4mix"))
    args = ap.parse_args()
    with zipfile.ZipFile(args.zip) as z, z.open(SHARD) as raw:
        reader = io.TextIOWrapper(raw, encoding="utf-8", newline="")
        rows = list(pairs(line for _, line in zip(range(args.scan), reader)))
    print(f"{len(rows)} usable pairs of {args.scan}", flush=True)

    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    args.mix_out.mkdir(parents=True, exist_ok=True)
    for split, size in SIZES.items():
        same = [r for r in read_rows("nitpicky-100000-cleared", split) if r["kind"] == "no_change"]
        want_same = min(int(size * NO_CHANGE), len(same))  # the dev split comes up slightly short, which only affects dev loss
        errors = [r for r in rows if is_dev(r["doc"]) == (split == "dev")]
        picked = rng.sample(same, want_same) + rng.sample(errors, size - want_same)
        rng.shuffle(picked)
        Path(f"data/train/c4.{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked), encoding="utf-8", newline="\n")
        write_experiment(args.out, f"rewrite-c4.{split}", picked)
        # The same recipe as the mix run, with C4_200M in place of the learner half. Both are already shuffled.
        # Built by kind, because both halves draw on the same no-change sentences and would otherwise repeat them.
        unchanged = [r for r in picked if r["kind"] == "no_change"]
        half = (size - len(unchanged)) // 2
        injected = [r for r in read_rows("nitpicky-100000-cleared", split) if r["kind"] != "no_change"][:half]
        mixed = unchanged + injected + [r for r in picked if r["kind"] == "c4"][:size - len(unchanged) - half]
        random.Random(args.seed).shuffle(mixed)
        write_experiment(args.mix_out, f"rewrite-c4mix.{split}", mixed)
    for folder in (args.out, args.mix_out):
        shutil.copy("training/train.py", folder)
        print(f"Upload {folder} as a private dataset.")


if __name__ == "__main__":
    main()
