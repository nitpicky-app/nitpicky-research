"""uv run --no-sync python -m nitpicky_data.test_teachers"""
import json
from pathlib import Path

from nitpicky_eval.baselines import detok

from .teachers import onto_raw, pool_inputs, tokenized


def main():
    # A token teacher's fix lands on the raw text; untouched text keeps its own characters.
    assert onto_raw("I has a apple.", tokenized("I has a apple."), "I have an apple .") == "I have an apple."
    assert onto_raw("However it rained.", tokenized("However it rained."), "However , it rained .") == "However, it rained."
    assert onto_raw("the the cat sat.", tokenized("the the cat sat."), "the cat sat .") == "the cat sat."
    assert onto_raw("I dont know.", tokenized("I dont know."), tokenized("I don't know.")) == "I don't know."
    assert onto_raw("Hello  world, it rain.", tokenized("Hello  world, it rain."), "Hello world , it rains .") == "Hello  world, it rains."
    assert onto_raw('He said "hi" to me', tokenized('He said "hi" to me'), 'He said " hi " to me .') == 'He said "hi" to me.'
    # Sentences whose tokens don't join back to the raw text: an unchanged answer must give the raw text back exactly.
    rows = pool_inputs(10000, 51)
    odd = [r["text"] for r in rows if detok(tokenized(r["text"])) != r["text"]][:200]
    assert len(odd) >= 20, len(odd)
    assert all(onto_raw(t, tokenized(t), tokenized(t)) == t for t in odd)
    # Arm A relabels exactly the bake-off's 10,000 vote sentences.
    bake = [json.loads(l) for l in Path("data/job-llm/bakeoff.train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["text"] for r in rows] == [r["input"] for r in bake if r["source"] == "vote"]
    assert len({r["i"] for r in rows}) == 10000
    print(f"ALL CHECKS PASSED ({len(odd)} sentences whose tokens don't join back)")


if __name__ == "__main__":
    main()
