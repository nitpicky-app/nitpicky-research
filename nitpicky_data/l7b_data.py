"""L7's data with context that carries information, not a genre. L7 gave context only to W&I learner sentences, so the
model learned 'context line = learner essay = correct boldly'. Here, on the probe's same 100,000 rows in the same order:

- the clean book and news sentences (Gutenberg, Wikinews; targets = the sentence unchanged) get their real neighbours, rebuilt from
  their own document (the paragraph they sit in and one paragraph either side, split by spaCy as the pool was built), so a context
  line also comes with text to leave alone;
- half the W&I rows (seeded) lose their context, so learner text is also corrected without one;
- no benchmark or held-out sentence may appear inside any context (the fiction set also comes from Gutenberg books).

uv run --no-sync python -m nitpicky_data.l7b_data        -> data/job-llm/l7b.train.jsonl, l7b.dev.jsonl
uv run --no-sync python -m nitpicky_data.l7b_data test
"""
import json
import random
import sys
from pathlib import Path

from training.run_state import context_window

LLM = Path("data/job-llm")
RESTRAINT = "data/job-restraint/rewrite-learnerclean.train.jsonl"
DROP = 0.5  # share of W&I rows whose context is removed


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def doc_contexts(docs, wanted, nlp, banned):
    """docs: {doc_id: paragraphs}; wanted: {sentence: doc_id} -> {sentence: context}. Context sentences in `banned` (benchmark keys)
    are left out; a sentence not found in its document gets none."""
    from nitpicky_data.open_set import key
    out = {}
    by_doc = {}
    for s, d in wanted.items():
        by_doc.setdefault(d, []).append(s)
    for d, sents in by_doc.items():
        paras = docs.get(d) or []
        for s in sents:
            at = next((i for i, p in enumerate(paras) if s in p), None)
            if at is None:
                continue
            around = [x.text.strip() for p in nlp.pipe(paras[max(0, at - 1):at + 2]) for x in p.sents if x.text.strip()]
            around = [x for x in around if x == s or key(x) not in banned]
            if s in around:
                out[s] = context_window(around, around.index(s))
    return out


def build(train, wi_context, clean_context, seed=71):
    """train: the probe's rows; wi_context: {input: context} for W&I rows (L7's); clean_context: {input: context} for clean rows."""
    rng = random.Random(seed)
    out = []
    for r in train:
        if r["input"] in wi_context and wi_context[r["input"]]:
            ctx = "" if rng.random() < DROP else wi_context[r["input"]]
        else:
            ctx = clean_context.get(r["input"], "") if r["input"] == r["target"] else ""
        out.append({**r, "context": ctx})
    return out


def main():
    import spacy
    from nitpicky_data.open_set import key, test_sentences
    from nitpicky_data.sources import gutenberg, wikinews
    train = read(LLM / "probe.train.jsonl")
    l7 = read(LLM / "l7.train.jsonl")
    wi_context = {r["input"]: r["context"] for r in l7 if r["context"]}
    probe_inputs = {r["input"] for r in train if r["source"] == "human" and r["input"] == r["target"]}
    wanted = {r["input"]: r["doc"] for r in read(RESTRAINT) if r.get("source") in ("gutenberg", "wikinews") and r["input"] in probe_inputs}
    need = {d for d in wanted.values()}
    docs = {d: p for d, p in gutenberg() if d in need}
    docs.update({d: p for d, p in wikinews() if d in need})
    nlp = spacy.load("en_core_web_sm", disable=["ner", "tagger", "lemmatizer", "attribute_ruler"])
    banned = test_sentences()
    clean_context = doc_contexts(docs, wanted, nlp, banned)
    rows = build(train, wi_context, clean_context)
    assert [{k: v for k, v in r.items() if k != "context"} for r in rows] == train, "rows must be the probe's, in its order"
    (LLM / "l7b.train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    (LLM / "l7b.dev.jsonl").write_text((LLM / "l7.dev.jsonl").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    wi = sum(1 for r in rows if r["input"] in wi_context and r["context"])
    clean = sum(1 for r in rows if r["input"] in clean_context and r["context"] and r["input"] not in wi_context)
    print(f"l7b.train.jsonl: {len(rows)} rows; context on {wi} W&I rows (of {sum(r['input'] in wi_context for r in rows)}) "
          f"and {clean} clean book/news rows (of {len(wanted)} found in the probe)")


def test():
    rows = [{"input": f"w{k}", "target": f"W{k}", "source": "human"} for k in range(200)]
    rows += [{"input": "c.", "target": "c.", "source": "human"}, {"input": "v.", "target": "V.", "source": "vote"}]
    got = build(rows, {f"w{k}": "ctx" for k in range(200)}, {"c.": "a. [*] b.", "v.": "x"})
    kept = sum(r["context"] == "ctx" for r in got[:200])
    assert 70 < kept < 130, kept  # about half the W&I rows keep their context
    assert got[200]["context"] == "a. [*] b."  # a clean sentence left alone gets its document's context
    assert got[201]["context"] == ""  # a changed row that isn't W&I gets none
    assert [{k: v for k, v in r.items() if k != "context"} for r in got] == rows
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    test() if sys.argv[1:] == ["test"] else main()
