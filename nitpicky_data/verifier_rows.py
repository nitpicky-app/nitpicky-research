"""Rows for the edit checker, a small model that reads a sentence before and after ONE edit and says whether the edit is right.

`build` picks the sentences (data/clean/verifier-src.jsonl); training/job_verifier.py lets a tagger that never saw their fixes propose edits at a
bold cutoff, and edit_rows labels each: right when the reference makes the same edit, wrong when the reference left that place alone.
REALEC's teachers often marked only part of a sentence, so its rows give right edits only ("neg": false).

    PYTHONUTF8=1 uv run --no-sync --extra models python -m nitpicky_data.verifier_rows build
"""
import json
import random
import sys

GOOD, REALEC, FICTION, CASUAL = 150_000, 50_000, 20_000, 20_000


def edit_rows(row, hyp):
    from nitpicky_model.edits import apply_edits, span_edits
    text, gold = row["text"], span_edits(row["text"], row["target"])
    same = {(g["start"], g["end"], g["replacement"]) for g in gold}
    out = []
    for e in span_edits(text, hyp):
        right = (e["start"], e["end"], e["replacement"]) in same
        if not right and (not row["neg"] or any(e["start"] < g["end"] and g["start"] < e["end"] for g in gold)):
            continue
        out.append({"before": text, "after": apply_edits(text, [e]), "label": int(right), "part": row.get("part", "")})
    return out


def build(seed=0):
    from collections import Counter

    from .clean_mix import CLEAN, _read, drop_held, fiction_rows, write
    from .clean_sources import held_out_texts
    from .realec import is_comment
    rng, held = random.Random(seed), held_out_texts()
    good = rng.sample(_read(CLEAN / "good.jsonl"), GOOD)
    realec = [r for p in ("data/realec/train.jsonl", "data/realec/more.jsonl") for r in _read(p) if r["text"] != r["target"] and not is_comment(r["text"], r["target"])]
    lower = [r for r in _read(CLEAN / "easy2.jsonl") if r["text"] == r["target"]]
    picks = [(good, True, "good"), (rng.sample(realec, min(REALEC, len(realec))), False, "realec"), (rng.sample(fiction_rows(), FICTION), True, "fiction"),
             (rng.sample(lower, CASUAL), True, "casual")]
    rows = {r["text"]: {**r, "neg": neg, "part": name} for part, neg, name in picks for r in drop_held(part, held)}
    rows = list(rows.values())
    rng.shuffle(rows)
    write(CLEAN / "verifier-src.jsonl", rows)
    print(len(rows), Counter(r["part"] for r in rows), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
