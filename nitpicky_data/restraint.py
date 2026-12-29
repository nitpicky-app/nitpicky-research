"""What keeps the mix recipe restrained? Runs that each change one thing.

Both have the same corrected cLang-8 pairs and the same share of unchanged sentences. learnerfix takes them from cLang-8, and about 18% of
those looked to still have errors in an audit of 100. learnerclean takes them from our clean human text instead, and has no injected errors.
A rerun of the learner recipe is needed because the original learner model predates the spacing repair and was trained on a T4.

mixclean is the mix recipe with each injected-error pair replaced by its own clean sentence, left unchanged. If it's as restrained as repaired mix,
then having fewer corrected pairs is what does it, and the injected errors teach nothing special.

learnertarget is learnerfix with each unchanged sentence taken from a corrected pair's own target instead, as Staruch et al. (2025) do: correct
learner-domain text, of which about 10% looked to still have errors in our audit, against 18% of cLang-8's unchanged sentences.

uv run python -m nitpicky_data.restraint
"""
import json
import random
import shutil
from pathlib import Path

from .lang8 import keep
from .package import read_rows, write_experiment

OUT = Path("data/job-restraint")
LEARNER = "data/job-v4/rewrite-learner.{}.jsonl"  # the same sample as the learner and mix runs


def build(learner, clean, seed=13):
    """The two row lists for one split: the same corrected pairs, with unchanged sentences from each source."""
    usable = [r for r in learner if keep(r["input"], r["target"])]
    corrected = [r for r in usable if r["kind"] == "learner"]
    same = [r for r in usable if r["kind"] == "no_change"]
    swapped = random.Random(seed).sample(clean, min(len(same), len(clean)))
    runs = {"learnerfix": corrected + same, "learnerclean": corrected + swapped}
    for rows in runs.values():
        random.Random(seed).shuffle(rows)
    return runs


def with_target_copies(learner, seed=13):
    """learnerfix's corrected pairs, with as many unchanged rows made from the targets of the same pairs."""
    corrected = [r for r in learner if r["kind"] == "learner" and keep(r["input"], r["target"])]
    n_same = sum(r["kind"] == "no_change" and keep(r["input"], r["target"]) for r in learner)
    copies = [{**r, "kind": "no_change", "input": r["target"]} for r in random.Random(seed).sample(corrected, n_same)]
    rows = corrected + copies
    random.Random(seed).shuffle(rows)
    return rows


def without_injected(mix):
    """The mix rows, with each injected error's clean sentence as an unchanged example instead."""
    seen = {r["input"] for r in mix if r["kind"] != "injected"}
    rows = []
    for r in mix:
        if r["kind"] != "injected":
            rows.append(r)
        elif r["target"] not in seen:
            seen.add(r["target"])
            rows.append({"kind": "no_change", "source": r["source"], "doc": r["doc"], "task": r["task"], "input": r["target"], "target": r["target"]})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        learner = [json.loads(line) for line in Path(LEARNER.format(split)).read_text(encoding="utf-8").splitlines()]
        clean = [r for r in read_rows("nitpicky-100000-cleared", split) if r["kind"] == "no_change"]
        for name, rows in build(learner, clean).items():
            write_experiment(OUT, f"rewrite-{name}.{split}", rows)
        mix = [json.loads(line) for line in Path(LEARNER.format(split).replace("learner", "mix")).read_text(encoding="utf-8").splitlines()]
        write_experiment(OUT, f"rewrite-mixclean.{split}", without_injected(mix))
        write_experiment(OUT, f"rewrite-learnertarget.{split}", with_target_copies(learner))
    shutil.copy("training/train.py", OUT)


if __name__ == "__main__":
    main()
