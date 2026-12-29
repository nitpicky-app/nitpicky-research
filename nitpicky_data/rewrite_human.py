"""Rewrite-mode training pairs with human targets: real writers' own revisions from IteraTeR, for fine-tuning Qwen3-1.7B (instruct).

Its arXiv part stays out (abstracts keep their authors' terms).
Kept: clarity, coherence and style revisions, not fluency (mostly grammar, which the tagger handles) or meaning-changed. Then:
- no wiki markup, one revision per original sentence, 10-60% of words changed, length within 0.7-1.4 times;
- our fact gates pass (no lost names, numbers or quotes; negation kept), since some IteraTeR "clarity" edits delete facts;
- nothing that overlaps a benchmark or a rewrite test passage.
Prompts use the rewrite test's own instruction (nitpicky_eval.rewrite.REWRITE_ASK) in Qwen3's chat template with thinking off, so
training matches how the model is asked. Writes data/job-rewrite/rewrite-iterater.{train,dev}.jsonl and copies training/train.py.

uv run --extra models python -m nitpicky_data.rewrite_human
"""
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from training.gates import negation_changed, problems

from .open_set import key, test_sentences

ITERATER = Path("data/iterater/IteraTeR/full_sent_level")
OUT = Path("data/job-rewrite")
INTENTS = ("clarity", "coherence", "style")
ARXIV = re.compile(r"^\d{4}\.\d{4,5}")  # arXiv ids; Wikipedia and Wikinews ids are plain numbers
MARKUP = re.compile(r"[|\[\]{}<>=*#_]|https?:|\bpx\b|''")
INSTRUCT = ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")  # Apache 2.0


def usable(before, after):
    share = Levenshtein.distance(before.split(), after.split()) / max(len(before.split()), 1)
    return (0.1 <= share <= 0.6 and 0.7 <= len(after.split()) / max(len(before.split()), 1) <= 1.4 and not MARKUP.search(before + after)
            and not problems(before, after) and not negation_changed(before, after))


def main():
    from transformers import AutoTokenizer

    from nitpicky_eval.rewrite import REWRITE_ASK, TEST_SET

    tok = AutoTokenizer.from_pretrained(INSTRUCT[0], revision=INSTRUCT[1])
    held_back = test_sentences()
    passages = [key(json.loads(line)["text"]) for line in TEST_SET.read_text(encoding="utf-8").splitlines()]
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        rows = [json.loads(line) for line in (ITERATER / f"{split}.json").read_text(encoding="utf-8").splitlines()]
        seen, out, why = set(), [], Counter()
        for r in rows:
            before, after = " ".join(r["before_sent"].split()), " ".join(r["after_sent"].split())
            if ARXIV.match(str(r["doc_id"])) or r["labels"] not in INTENTS:
                why["arXiv or other intent"] += 1
                continue
            if before in seen or before == after:
                why["duplicate or unchanged"] += 1
                continue
            seen.add(before)
            k = key(before)
            if k in held_back or key(after) in held_back or any(k and k in p for p in passages):
                why["in a test set"] += 1
                continue
            if not usable(before, after):
                why["failed a filter"] += 1
                continue
            prompt = tok.apply_chat_template([{"role": "user", "content": REWRITE_ASK.format(before)}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
            out.append({"kind": r["labels"], "source": "iterater", "doc": f"iterater-{r['doc_id']}", "task": "rewrite",
                        "input": before, "target": after, "prompt": prompt, "completion": after})
        (OUT / f"rewrite-iterater.{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
        print(f"{split}: {len(out)} pairs kept of {len(rows)} ({dict(why)}); by intent {dict(Counter(r['kind'] for r in out))}", flush=True)
    shutil.copy("training/train.py", OUT / "train.py")


if __name__ == "__main__":
    main()
