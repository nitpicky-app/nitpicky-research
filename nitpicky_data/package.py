"""Render training sets for training. Refuses anything local-only.

The learner and mix sets contain Lang-8 text, so the dataset must stay private. See DATA_LICENSES.md.

uv run python -m nitpicky_data.package
Upload the resulting data/package folder as a private dataset.
"""
import argparse
import json
import random
import shutil
from pathlib import Path

from nitpicky_model.edits import PROMPTS, decode, edit_lines

from .sources import LOCAL_ONLY


def completion(fmt, source, target):
    return edit_lines(source, target) if fmt == "edits" else f" {target}"


def read_rows(name, split):
    path = Path(f"data/train/{name}.{split}.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_experiment(out, name, rows):
    if {r["source"] for r in rows} & LOCAL_ONLY:
        raise SystemExit(f"{name} contains local-only sources.")
    lines = []
    for r in rows:
        done = completion("rewrite", r["input"], r["target"])
        assert decode(r["input"], done, "rewrite") == r["target"].strip(), r
        lines.append(json.dumps({**r, "prompt": PROMPTS["rewrite"].format(r["input"]), "completion": done}, ensure_ascii=False) + "\n")
    (out / f"{name}.jsonl").write_text("".join(lines), encoding="utf-8", newline="\n")
    print(f"{name}: {len(lines)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="nitpicky-50000-cleared")
    ap.add_argument("--out", type=Path, default=Path("data/package"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        rows = [json.loads(line) for line in
                Path(f"data/train/{args.name}.{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        blocked = {r["source"] for r in rows} & LOCAL_ONLY
        if blocked:
            raise SystemExit(f"{args.name} contains local-only sources {blocked}. Rebuild with --cleared-only.")
        for fmt in ("rewrite",):  # the first run showed rewrite-then-diff is far more accurate than direct edits
            lines = []
            for r in rows:
                done = completion(fmt, r["input"], r["target"])
                # A bad target is expensive to find out about on the GPU machine.
                assert decode(r["input"], done, fmt) == r["target"].strip(), r
                lines.append(json.dumps({**r, "prompt": PROMPTS[fmt].format(r["input"]), "completion": done},
                                        ensure_ascii=False) + "\n")
            (args.out / f"{fmt}.{split}.jsonl").write_text("".join(lines), encoding="utf-8", newline="\n")
            print(f"{fmt}.{split}: {len(lines)}")
    # The preference round uses a separate sample: uv run python -m nitpicky_data.build --size 5000 --cleared-only --seed 14 --out data/train/dpo
    rows = [json.loads(line) for line in Path("data/train/dpo/nitpicky-5000-cleared.train.jsonl").read_text(encoding="utf-8").splitlines()]
    if {r["source"] for r in rows} & LOCAL_ONLY:
        raise SystemExit("The preference round's data contains local-only sources. Rebuild with --cleared-only.")
    lines = [json.dumps({**r, "prompt": PROMPTS["rewrite"].format(r["input"])}, ensure_ascii=False) + "\n" for r in rows]
    (args.out / "dpo.train.jsonl").write_text("".join(lines), encoding="utf-8", newline="\n")
    print(f"dpo.train: {len(lines)}")
    # Rewrite mode's passages: uv run python -m nitpicky_data.rewrite_set
    rows = [json.loads(line) for line in Path("data/train/reword.source.jsonl").read_text(encoding="utf-8").splitlines()]
    if {r["source"] for r in rows} & LOCAL_ONLY:
        raise SystemExit("Rewrite mode's passages contain local-only sources.")
    lines = [json.dumps({**r, "template": PROMPTS["reword"]}, ensure_ascii=False) + "\n" for r in rows]
    (args.out / "reword.source.jsonl").write_text("".join(lines), encoding="utf-8", newline="\n")
    print(f"reword.source: {len(lines)}")
    # Three runs of the same size, to see what the learner data adds: uv run python -m nitpicky_data.build --size 100000 --cleared-only, and nitpicky_data.lang8
    for split in ("train", "dev"):
        synthetic = read_rows("nitpicky-100000-cleared", split)
        learner = read_rows("clang8", split)
        size = min(len(synthetic), len(learner))
        write_experiment(args.out, f"rewrite-v3.{split}", synthetic[:size])
        write_experiment(args.out, f"rewrite-learner.{split}", learner[:size])
        # Both are already shuffled, and half of each keeps the size the same.
        mixed = synthetic[:size // 2] + learner[:size - size // 2]
        random.Random(13).shuffle(mixed)
        write_experiment(args.out, f"rewrite-mix.{split}", mixed)
    for script in ("train.py", "dpo.py", "reword.py", "gates.py"):
        shutil.copy(f"training/{script}", args.out)
    print(f"Upload {args.out} as a private dataset.")


if __name__ == "__main__":
    main()
