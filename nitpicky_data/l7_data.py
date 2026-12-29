"""The probe's training rows with real document context, and the scoring inputs with and without it.

- Train: data/job-llm/probe.train.jsonl row for row (same rows, same order: the probe's seed and order then isolate context). A W&I
  train sentence gets the sentences around it in its own essay (training.run_state.context_window); W&I's annotators corrected whole
  essays, so its labels already see context. Every other row (cLang-8, CWEB, clean text, the vote's labels) gets none: their sources
  aren't in document order, or their labels came from sentence-level teachers.
- Dev: probe.dev.jsonl (500 W&I dev pairs) with their essays' context, for the checkpoint's dev loss.
- Inputs: the six tuning sets plain, as the probe saw them; BEA-2019 dev with its essay ('+essay') and with a window that ignores essay
  boundaries ('+window', as BEA-2019 test must be run: its file has no boundaries); CoNLL-2014 with its essay; BEA-2019 test plain and
  '+window'.

uv run --no-sync python -m nitpicky_data.l7_data
"""
import json
from collections import defaultdict
from pathlib import Path

from training.run_state import context_window

LLM = Path("data/job-llm")
WI = "data/job-wi/rewrite-wi.{}.jsonl"
SETS = ("bea19-dev", "cweb-tune", "conll14", "gmeg-wiki-dev", "voice", "casual")


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def wi_contexts(split):
    """input sentence -> its context in its own essay (the first essay it appears in). The rows' 'doc' ids are not essays (one id spans
    many), so each row is matched to its W&I JSON essay (rows are in essay order: checked, the match never goes back)."""
    from nitpicky_eval.l7_essays import ROOT, filled, owner_of
    sents = [r["input"] for r in read(WI.format(split))]
    parts = "ABC" if split == "train" else "ABCN"
    essays = [json.loads(line)["text"] for f in parts for line in open(f"{ROOT}/json/{f}.{split}.json", encoding="utf-8")]
    owner = filled(owner_of(sents, essays))
    assert all(a <= b for a, b in zip(owner, owner[1:])), "W&I rows out of essay order"
    out = {}
    for s, c in zip(sents, by_document(sents, owner)):
        out.setdefault(s, c)
    return out


def with_context(rows, contexts, only_human=False):
    return [{**r, "context": contexts.get(r["input"], "") if not only_human or r.get("source") == "human" else ""} for r in rows]


def by_document(texts, owner):
    docs = defaultdict(list)
    for k, o in enumerate(owner):
        docs[o].append(k)
    out = [""] * len(texts)
    for ks in docs.values():
        for n, k in enumerate(ks):
            out[k] = context_window([texts[j] for j in ks], n)
    return out


def inputs():
    from nitpicky_eval.l5v import bench_inputs
    from nitpicky_eval.l6 import test_inputs
    from nitpicky_eval.l7_essays import conll_doc_of, essay_of, filled
    rows = []
    add = lambda name, texts, ctx: rows.extend({"benchmark": name, "i": k, "text": t, "context": c} for k, (t, c) in enumerate(zip(texts, ctx)))
    texts = {b: bench_inputs(b)[1] for b in SETS}
    for b in SETS:
        add(b, texts[b], [""] * len(texts[b]))
    bea = texts["bea19-dev"]
    add("bea19-dev+essay", bea, by_document(bea, filled(essay_of())))
    add("bea19-dev+window", bea, [context_window(bea, k) for k in range(len(bea))])
    add("conll14+essay", texts["conll14"], by_document(texts["conll14"], filled(conll_doc_of())))
    test = test_inputs()[1]
    add("bea19-test", test, [""] * len(test))
    add("bea19-test+window", test, [context_window(test, k) for k in range(len(test))])
    return rows


def main():
    train = with_context(read(LLM / "probe.train.jsonl"), wi_contexts("train"), only_human=True)
    dev = with_context(read(LLM / "probe.dev.jsonl"), wi_contexts("dev"))
    ins = inputs()
    for name, rows in (("l7.train.jsonl", train), ("l7.dev.jsonl", dev), ("inputs-l7.jsonl", ins)):
        (LLM / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
        ctx = [r["context"] for r in rows if r["context"]]
        words = sum(len(c.split()) for c in ctx) / max(1, len(ctx))
        print(f"{name}: {len(rows)} rows, {len(ctx)} with context ({len(ctx) / len(rows):.1%}), {words:.0f} context words on average")


def test():
    rows = [{"input": "B.", "target": "B!", "source": "human"}, {"input": "B.", "target": "B!", "source": "vote"}, {"input": "Z.", "target": "Z."}]
    got = with_context(rows, {"B.": "A. [*] C."}, only_human=True)
    assert [r["context"] for r in got] == ["A. [*] C.", "", ""], got
    assert [{k: v for k, v in r.items() if k != "context"} for r in got] == rows  # nothing else changes
    assert by_document(["a.", "b.", "c.", "d."], [0, 0, 1, 1]) == ["[*] b.", "a. [*]", "[*] d.", "c. [*]"]
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    import sys
    test() if sys.argv[1:] == ["test"] else main()
