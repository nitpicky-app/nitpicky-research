"""The two 20k-pair training sets that differ from the bake-off's only in the labels of its 10,000 vote rows.

Arm A: those 10,000 pool sentences relabelled by the new vote (12B + UL2-20B + LLaMA-2-13B-FT + GECToR-2024 + G22, 3 of 5), every
token teacher's answer put back onto the raw sentence with onto_raw(). Arm B: the same rows replaced by 10,000 cLang-8 pairs (their
targets are Google's gT5-xxl corrections). The bake-off's human half and its order are untouched, so the bake-off Gemma is the control.

uv run --no-sync python -m nitpicky_data.l3_arms data/job-llm/out-t2a
"""
import json
import random
import sys
from pathlib import Path

from nitpicky_eval.baselines import detok
from nitpicky_eval.ensemble import vote

from .open_set import key, test_sentences
from .teachers import OUT as LOCAL, onto_raw, tokenized

LLM = Path("data/job-llm")
CLANG8 = Path("data/train/clang8.train.jsonl")


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def bakeoff():
    return read(LLM / "bakeoff.train.jsonl")


def members(remote):
    """Every member's answer per pool index, as raw text."""
    pool = {r["i"]: r["text"] for r in read(LLM / "teachers/raw.jsonl")}
    by_i = lambda rows, k=lambda r: r["i"]: {k(r): r["out"] for r in rows}
    out = {"12B": by_i(read(Path(remote) / "gemma-4-12B-export.outputs.jsonl")),
           "G22": by_i(read(LOCAL / "gector-ft-debertalarge-g22-e1.pool10k.jsonl")),
           "GECToR-2024": by_i(read(LOCAL / "gector-2024.pool10k.jsonl"))}
    for name, file in (("UL2-20B", "ul2-nf4"), ("LLaMA-13B", "llama-nf4-inst")):
        answers = {r["i"]: r["out"] for r in read(Path(remote) / f"{file}.outputs.jsonl") if str(r["i"]).startswith("pool-")}
        out[name] = {i: onto_raw(text, tokenized(text), tokenized(detok(answers[f"pool-{i}"]))) for i, text in pool.items()}
    return pool, out


def arm_a(remote, need=3, double=()):
    """double: members whose answer counts twice (arm A2: the 12B and G22, need 4 of 7; their weight keeps the learner-trained
    teachers from outvoting them on web text: cweb-tune 59.34 vs 49.40 for 3 of 5, measured before A2 was trained)."""
    pool, out = members(remote)
    by_text = {text: i for i, text in pool.items()}
    labelled = {}
    for i, text in pool.items():
        labelled[i] = " ".join(vote(text, [out[m][i] for m in out] + [out[m][i] for m in double], need).split())
    return [{**r, "target": labelled[by_text[r["input"]]], "source": "vote-l3"} if r["source"] == "vote" else r for r in bakeoff()]


def arm_b(seed=61):
    rows = bakeoff()
    held_back, human = test_sentences(), {key(r["input"]) for r in rows if r["source"] == "human"}
    pairs = [r for r in read(CLANG8) if key(r["input"]) not in held_back and key(r["target"]) not in held_back and key(r["input"]) not in human]
    random.Random(seed).shuffle(pairs)
    it = iter(pairs)
    out = []
    for r in rows:
        if r["source"] == "vote":
            p = next(it)
            r = {"input": p["input"], "target": p["target"], "source": "clang8"}
        out.append(r)
    return out


def write(name, rows):
    (LLM / f"{name}.train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    (LLM / f"{name}.dev.jsonl").write_bytes((LLM / "bakeoff.dev.jsonl").read_bytes())
    changed = sum(r["input"] != r["target"] for r in rows) / len(rows)
    print(f"{name}: {len(rows)} rows, {changed:.1%} changed", flush=True)


if __name__ == "__main__":
    write("armA", arm_a(sys.argv[1]))
    write("armB", arm_b())
    write("armA2", arm_a(sys.argv[1], need=4, double=("12B", "G22")))
