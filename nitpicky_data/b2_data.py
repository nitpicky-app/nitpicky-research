"""Training pairs for the small browser LLMs (Qwen3-0.6B-Base, Qwen3-1.7B-Base), in training/remote_llm.py's format.

Two teachers on the SAME sentences, so a probe isolates the teacher: 10,000 human pairs (the probe's own human rows, first 10,000) plus
10,000 pool sentences the 12B corrected for B1 (data/job-llm/b1-labels/labels.jsonl), labelled either by the 12B ('b2-12b') or by
G7's vote ('b2-vote', data/job-llm/labels.jsonl, the labels the browser models learned from). With --context, W&I rows carry their
essay context exactly as L7's did (copied from l7.train.jsonl). Dev: the probe's 500 W&I dev pairs (from l7.dev.jsonl with --context).

uv run --no-sync python -m nitpicky_data.b2_data [--context]
uv run --no-sync python -m nitpicky_data.b2_data test
"""
import json
import random
import sys
from pathlib import Path

LLM = Path("data/job-llm")


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def build(human, teacher, vote, n=10_000, seed=61):
    """human: rows {input, target, source='human'[, context]}; teacher/vote: {i: row} for the same pool sentences.
    -> (12B-taught rows, vote-taught rows), the same inputs in the same order."""
    pool = sorted(set(teacher) & set(vote))
    assert len(pool) >= n, f"only {len(pool)} pool sentences have both labels"
    pick = random.Random(seed).sample(pool, n)
    for i in pick:
        assert teacher[i]["input"] == vote[i]["input"], f"pool sentence {i} differs between the two label files"
    mine = human[:n]
    rng = random.Random(seed + 1)
    order = list(range(2 * n))
    rng.shuffle(order)
    out = []
    for labels in (teacher, vote):
        rows = [{k: r[k] for k in ("input", "target")} | {"source": "human", "context": r.get("context", "")} for r in mine]
        rows += [{"input": labels[i]["input"], "target": labels[i]["target"], "source": "teacher", "context": ""} for i in pick]
        out.append([rows[k] for k in order])
    return out


def main(context=False):
    train = read(LLM / ("l7.train.jsonl" if context else "probe.train.jsonl"))
    human = [r for r in train if r["source"] == "human"]
    teacher = {r["i"]: r for r in read(LLM / "b1-labels/labels.jsonl")}
    vote = {r["i"]: r for r in read(LLM / "labels.jsonl")}
    dev = read(LLM / ("l7.dev.jsonl" if context else "probe.dev.jsonl"))
    tag = "-ctx" if context else ""
    for name, rows in zip((f"b2-12b{tag}", f"b2-vote{tag}"), build(human, teacher, vote)):
        (LLM / f"{name}.train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
        (LLM / f"{name}.dev.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev), encoding="utf-8", newline="\n")
        changed = sum(r["input"] != r["target"] for r in rows if r["source"] == "teacher")
        print(f"{name}: {len(rows)} rows, {sum(bool(r['context']) for r in rows)} with context; teacher changed {changed} of 10000")


def test():
    human = [{"input": f"h{k}", "target": f"H{k}", "source": "human"} for k in range(3)]
    teacher = {i: {"input": f"p{i}", "target": f"T{i}"} for i in range(5)}
    vote = {i: {"input": f"p{i}", "target": f"V{i}"} for i in range(1, 6)}
    a, b = build(human, teacher, vote, n=3)
    assert [r["input"] for r in a] == [r["input"] for r in b], "the two arms must see the same inputs in the same order"
    assert sorted(r["input"] for r in a if r["source"] == "human") == ["h0", "h1", "h2"]
    assert all(r["target"].startswith("T") for r in a if r["source"] == "teacher")
    assert all(r["target"].startswith("V") for r in b if r["source"] == "teacher")
    assert all(r["input"][1:] in "1234" for r in a if r["source"] == "teacher")  # only sentences both teachers labelled
    try:
        build(human, teacher, {9: {"input": "p9", "target": "x"}}, n=1)
        raise AssertionError("no shared pool sentence must stop the build")
    except AssertionError as e:
        assert "both labels" in str(e)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    test() if sys.argv[1:] == ["test"] else main(context="--context" in sys.argv)
