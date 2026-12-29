"""The W&I+LOCNESS final stage: a short pass over W&I's training set, the same source as BEA-2019 dev, on top of a trained model.

GECToR and most strong systems end with this stage. It flatters BEA-2019 dev because the text is so alike, so BEA dev scores after it
are labeled as such and checked on CoNLL-2014 and the held-out tests. 
Only the train split (ABC.train) is used. Corrections are annotator 0's, and its correct sentences stay as unchanged examples.

uv run python -m nitpicky_data.wi_stage
"""
import re
import shutil
from pathlib import Path

from nitpicky_eval.baselines import detok, gold_outputs
from nitpicky_eval.grammar import read_m2

from .build import is_dev
from .lang8 import keep
from .open_set import key, test_sentences
from .package import write_experiment

TRAIN = "data/wi_locness/wi+locness/m2/ABC.train.gold.bea19.m2"
OUT = Path("data/job-wi")
ESSAY = 20  # the M2 file has no essay ids, so neighboring sentences are grouped and dev is split by group


LEFTOVER_SPACING = ((re.compile(r"(\w) ([-/]) (\w)"), r"\1\2\3"), (re.compile(r"\$ (\d)"), r"$\1"), (re.compile(r"(\ws) ' (\w)"), r"\1' \2"))


def tidy(text):
    """Undo spacing the corpus's tokens leave and detok doesn't: "medium - sized", "and / or", "$ 5", "students ' books"."""
    # ponytail: a real dash between words ("said - no") gets joined too. In W&I's own essays 1,187 of 1,353 are hyphens, so this
    # mostly helps. Use the JSON's raw text instead if dashes start showing up wrongly joined.
    for pattern, repl in LEFTOVER_SPACING:
        text = pattern.sub(repl, text)
    return text


def rows(m2=TRAIN):
    sources = [tidy(detok(s)) for s in read_m2(m2)[0]]
    held_back = {key(s) for s in test_sentences()}
    out = []
    for i, target, _ in gold_outputs(m2, list(enumerate(sources))):
        source, target = sources[i], tidy(target)
        if key(source) in held_back or not keep(source, target):
            continue
        out.append({"kind": "no_change" if source == target else "wi", "source": "wi_locness", "doc": f"wi-{i // ESSAY}", "task": "gec",
                    "input": source, "target": target})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    everything = rows()
    for split in ("train", "dev"):
        chosen = [r for r in everything if is_dev(r["doc"]) == (split == "dev")]
        print(f"{split}: {len(chosen)} rows, {sum(r['kind'] == 'no_change' for r in chosen)} unchanged", flush=True)
        write_experiment(OUT, f"rewrite-wi.{split}", chosen)
    shutil.copy("training/train.py", OUT)


if __name__ == "__main__":
    main()
