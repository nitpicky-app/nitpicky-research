"""uv run --no-sync python -m nitpicky_data.test_l3_arms  (after nitpicky_data.l3_arms has written armA and armB)"""
import json
from pathlib import Path

from .open_set import key, test_sentences

LLM = Path("data/job-llm")
read = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines()]


def main():
    bake, a, b, a2 = (read(LLM / f) for f in ("bakeoff.train.jsonl", "armA.train.jsonl", "armB.train.jsonl", "armA2.train.jsonl"))
    assert len(a) == len(b) == len(bake) == 20000
    for arm in (a, b, a2):  # the human half: the same rows in the same places
        assert all(x == y for x, y in zip(arm, bake) if y["source"] == "human")
    assert all(x["input"] == y["input"] for x, y in zip(a, bake) if y["source"] == "vote"), "arm A must relabel the same sentences"
    assert sum(x["source"] == "vote-l3" for x in a) == 10000 and sum(x["source"] == "vote-l3" for x in a2) == 10000 and sum(x["source"] == "clang8" for x in b) == 10000
    # No label may differ from its sentence only by spacing (the failure onto_raw() exists to prevent).
    assert not [x for x in a if x["input"] != x["target"] and x["input"].split() == x["target"].split()]
    held_back = set(test_sentences())  # a plain set leaves out the fresh set's hashes: it was built two weeks after these files
    assert not [x for x in b if x["source"] == "clang8" and (key(x["input"]) in held_back or key(x["target"]) in held_back)]
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
