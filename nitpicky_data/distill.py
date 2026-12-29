"""Scale A with its cLang-8 targets replaced by the three-tagger vote: does a cleaner, more consistent teacher beat cLang-8's own targets?

cLang-8 itself is Lang-8 re-labelled by a strong model (Rothe et al. 2021); this re-labels the same learner sentences with our best vote
(gotutiyan's RoBERTa, XLNet and DeBERTa large taggers, an edit kept when 2 of 3 make it), which scores BEA 0.588 / CoNLL 0.631 against
cLang-8-trained T5-large's 0.542 / 0.602. Grammarly's checkpoint isn't a teacher. Clean unchanged rows stay as they are, so the only change
from scale A is who wrote the learner targets. All 320k cLang-8 sentences are re-labelled, including the 80k cLang-8 left unchanged.

uv run python -m nitpicky_data.distill inputs   # data/job-distill/inputs.jsonl, tagged on the GPU machine by training/launch_generate.py --tagger
uv run --extra models python -m nitpicky_data.distill build   # after the three outputs are back
"""
import json
import sys
from pathlib import Path

from .package import write_experiment

SCALE_A = "data/job-scale/rewrite-scale-a.{}.jsonl"
OUT = Path("data/job-distill")
TAGGERS = ("gector-roberta-large-5k", "gector-xlnet-large-cased-5k", "gector-deberta-large-5k")


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def inputs():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "inputs.jsonl", "w", encoding="utf-8") as f:
        for split in ("train", "dev"):
            for i, r in enumerate(read(SCALE_A.format(split))):
                if r["source"] == "clang8":
                    f.write(json.dumps({"benchmark": split, "i": i, "text": r["input"]}, ensure_ascii=False) + "\n")


def build():
    from nitpicky_eval.ensemble import vote

    outs = {}
    for name in TAGGERS:
        for r in read(OUT / f"{name}.outputs.jsonl"):
            outs.setdefault((r["benchmark"], r["i"]), []).append(r["out"])
    for split in ("train", "dev"):
        rows, moved = [], {"corrected->unchanged": 0, "unchanged->corrected": 0, "same target": 0}
        for i, r in enumerate(read(SCALE_A.format(split))):
            if r["source"] == "clang8":
                assert len(outs[(split, i)]) == 3, (split, i)
                target = vote(r["input"], outs[(split, i)])
                kind = "learner" if target != r["input"] else "no_change"
                moved["corrected->unchanged"] += r["kind"] == "learner" and kind == "no_change"
                moved["unchanged->corrected"] += r["kind"] == "no_change" and kind == "learner"
                moved["same target"] += target == r["target"]
                r = {**r, "target": target, "kind": kind}
            rows.append({k: r[k] for k in ("kind", "source", "doc", "task", "input", "target") if k in r})
        unchanged = sum(r["kind"] == "no_change" for r in rows)
        print(f"{split}: {len(rows)} rows, {unchanged} unchanged ({unchanged / len(rows):.0%}); cLang-8 rows {moved}", flush=True)
        write_experiment(OUT, f"rewrite-distill.{split}", rows)
    (OUT / "train.py").write_bytes(Path("training/train.py").read_bytes())


if __name__ == "__main__":
    {"inputs": inputs, "build": build}[sys.argv[1]]()
