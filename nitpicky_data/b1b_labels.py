"""G7's 350,000 labels, where the 12B corrected a sentence (B1's 75,000) its target gains the 12B's lone edits of the
L2c types (vote_plus.TYPES). Output: labels.jsonl ({i, source, input, target}) for training/job_student.py, row for row like G7's.

uv run --no-sync python -m nitpicky_data.b1b_labels data/job-llm/b1b-labels/labels.jsonl
uv run --no-sync python -m nitpicky_data.b1b_labels test
"""
import json
import sys
from pathlib import Path

G7 = "data/job-llm/labels.jsonl"
LLM = "data/job-llm/out-b1/gemma-4-12B-export.outputs.jsonl"


def merged(raw, target, llm):
    """G7's target plus the 12B's edits it lacks, of L2c's types only (g15b.with_types, as vote_plus does on BEA test)."""
    from nitpicky_eval import g15b
    from nitpicky_eval.grammar import annotator
    from nitpicky_eval.vote_plus import TYPES

    src = " ".join(t.text for t in annotator().parse(raw, True))
    return g15b.with_types([src], [raw], [target], [" ".join(llm.split()) or raw], TYPES)[0]


def labels(g7, outs):
    """g7 rows {i, source, input, target}; outs {i: the 12B's answer} for some of them (an empty answer means no change)."""
    known = {r["i"] for r in g7}
    stray = [i for i in outs if i not in known]
    assert not stray, f"{len(stray)} 12B answers are for sentences not in G7's labels, e.g. {stray[:3]}"
    return [{**r, "target": merged(r["input"], r["target"], outs[r["i"]])} if r["i"] in outs else r for r in g7]


def main(dest):
    g7 = [json.loads(line) for line in open(G7, encoding="utf-8")]
    outs = {r["i"]: r["out"] for r in map(json.loads, open(LLM, encoding="utf-8")) if r["benchmark"] == "pool"}
    rows = labels(g7, outs)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Path(dest).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    grown = sum(a["target"] != b["target"] for a, b in zip(g7, rows))
    print(f"{dest}: {len(rows)} labels, {grown} targets gained 12B edits ({grown / len(outs):.1%} of the {len(outs)} it corrected)")


def test():
    # R:DET from the 12B is kept on top of G7's verb fix.
    assert merged("He have the car and a apple.", "He has the car and a apple.", "He has the car and an apple.") ==         "He has the car and an apple."
    # R:VERB:TENSE is not an L2c type: G7's target stays.
    assert merged("Yesterday I go home.", "Yesterday I go home.", "Yesterday I went home.") == "Yesterday I go home."
    # An edit touching one of G7's edits loses to G7's.
    assert merged("He have a apple.", "He has a apple.", "He had a apple.") == "He has a apple."
    # Spelling (R:SPELL) where G7 changed nothing.
    assert merged("I recieved it.", "I recieved it.", "I received it.") == "I received it."
    g7 = [{"i": 0, "source": "c4_200m", "input": "I recieved it.", "target": "I recieved it."},
          {"i": 1, "source": "wiked", "input": "Fine.", "target": "Fine."}]
    got = labels(g7, {0: " I received it.\n"})
    assert got == [{**g7[0], "target": "I received it."}, g7[1]], got
    try:
        labels(g7, {7: "x"})
        raise AssertionError("a 12B answer for a sentence G7 never labelled must stop the merge")
    except AssertionError as e:
        assert "not in G7" in str(e), e
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else main(sys.argv[1])
