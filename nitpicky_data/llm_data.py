"""Text pairs for the bigger LLM corrector: the same two sources G22 learned from, as plain sentences.

- Human-labelled: web3h (W&I train, cLang-8, clean book/news/web text, CWEB train x3, hyphen pairs), rebuilt by gector_stage.web3h_sets.
  Checked against the tagged copy G22 trained on: same count, same sentences.
- The vote's labels: G7's four teachers on the 350,000-sentence pool (the GPU machine your-name/nitpicky-gector-student2, labels.jsonl), the
  labels G22 was distilled from. Download: launch datasets download your-name/nitpicky-gector-student2 -f labels.jsonl -p data/job-llm/

uv run --no-sync python -m nitpicky_data.llm_data bakeoff 10000 10000   (name, human rows, vote rows; "all" takes every row)
Writes data/job-llm/<name>.train.jsonl and <name>.dev.jsonl (500 held-out W&I dev pairs, for picking a checkpoint by loss).
"""
import json
import random
import sys
from pathlib import Path

from nitpicky_eval.grammar import annotator

from .gector_stage import OUT as GECTOR, read, tokens, web3h_sets
from .open_set import key, test_sentences

LLM = Path("data/job-llm")
VOTE = LLM / "labels.jsonl"


def human_rows(held_back):
    wi_dev, _, _, web = web3h_sets(held_back)
    rows = web["web3h"]
    src = (GECTOR / "web3h.train.src").read_text(encoding="utf-8").splitlines()
    nlp = annotator().nlp
    assert len(rows) == len(src), (len(rows), len(src))
    assert all(tokens(nlp, r["input"]) == s for r, s in zip(rows[:200], src[:200])), "web3h no longer matches G22's training file"
    return wi_dev, rows


def build(name, n_human, n_vote):
    held_back = test_sentences()
    wi_dev, human = human_rows(held_back)
    vote = [r for r in read(VOTE) if key(r["input"]) not in held_back and key(r["target"]) not in held_back]
    rng = random.Random(51)
    pick = lambda rows, n: rows if n == "all" else rng.sample(rows, int(n))
    train = [{"input": r["input"], "target": r["target"], "source": "human"} for r in pick(human, n_human)]
    train += [{"input": r["input"], "target": r["target"], "source": "vote"} for r in pick(vote, n_vote)]
    rng.shuffle(train)
    dev = [{"input": r["input"], "target": r["target"]} for r in random.Random(52).sample(wi_dev, 500)]
    LLM.mkdir(parents=True, exist_ok=True)
    for part, rows in (("train", train), ("dev", dev)):
        (LLM / f"{name}.{part}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    changed = sum(r["input"] != r["target"] for r in train) / len(train)
    print(f"{name}: {len(train)} train ({changed:.1%} changed; human {len(human)}, vote {len(vote)} available), {len(dev)} dev", flush=True)


if __name__ == "__main__":
    build(*sys.argv[1:4])
