"""The 12B's corrections of the 75,000 pool sentences -> labels.jsonl ({i, source, input, target}, the format
training/job_student.py reads, as G7's vote wrote it).

uv run --no-sync python -m nitpicky_data.b1_labels <export outputs.jsonl> data/job-llm/b1-labels/labels.jsonl
"""
import json
import sys
from pathlib import Path

POOL = "data/job-llm/b1-pool.jsonl"


def labels(pool, outs):
    """pool rows {i, source, text}; outs {i: the 12B's answer}. An empty answer means no change."""
    missing = [r["i"] for r in pool if r["i"] not in outs]
    assert not missing, f"{len(missing)} pool sentences have no correction, e.g. {missing[:3]}"
    return [{"i": r["i"], "source": r["source"], "input": r["text"], "target": " ".join(outs[r["i"]].split()) or r["text"]} for r in pool]


def main(outputs, dest):
    pool = [json.loads(line) for line in open(POOL, encoding="utf-8")]
    outs = {r["i"]: r["out"] for r in map(json.loads, open(outputs, encoding="utf-8")) if r["benchmark"] == "pool"}
    rows = labels(pool, outs)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Path(dest).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    changed = sum(r["target"] != " ".join(r["input"].split()) for r in rows)
    print(f"{dest}: {len(rows)} labels, {changed} changed by the 12B ({changed / len(rows):.1%})")


def test():
    pool = [{"i": 5, "source": "wiked", "text": "She go  home."}, {"i": 9, "source": "clang8", "text": "Fine."}]
    got = labels(pool, {5: " She goes home.\n", 9: ""})
    assert got == [{"i": 5, "source": "wiked", "input": "She go  home.", "target": "She goes home."},
                   {"i": 9, "source": "clang8", "input": "Fine.", "target": "Fine."}], got
    try:
        labels(pool, {5: "x"})
        raise AssertionError("a missing correction must stop the conversion")
    except AssertionError as e:
        assert "no correction" in str(e)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else main(*sys.argv[1:3])
