"""The rewriter pilot's data. Human passages from the cleared rewrite pool (nitpicky_data/rewrite_set.py: Gutenberg,
Wikinews, Tatoeba; the test documents are held out by the same hash as the grammar dev split), rewritten twice each by Smaug on a
GPU (training/remote_smaug.py), then filtered on the test machine with every RW1 check: per passage, the passing sample that keeps
the meaning best.

uv run --no-sync python -m nitpicky_data.rw2_data passages   -> data/job-llm/rw2/inputs.jsonl (6,000 train + 400 dev, with Smaug's prompt)
uv run --no-sync python -m training.launch_generate --rw2 --inputs data/job-llm/rw2/inputs.jsonl ...
uv run --no-sync python -m nitpicky_data.rw2_data pairs      -> data/job-llm/rw2.train.jsonl, rw2.dev.jsonl, rw2/test-inputs.jsonl
"""
import json
import random
import sys
from pathlib import Path

POOL = Path("data/train/reword.source.jsonl")
LLM = Path("data/job-llm")
OUT = LLM / "rw2"
TRAIN_PASSAGES = 6000


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def write(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def passages():
    from nitpicky_eval.rewrite import MODELS, TEST_SET
    test = {r["text"] for r in read(TEST_SET)}
    # 7 Wikinews passages still carry link markup ("through a anchor=Penalty"); none are in the test
    pool = [r for r in read(POOL) if r["split"] in ("train", "dev") and r["text"] not in test and "anchor=" not in r["text"]]
    train = random.Random(91).sample([r for r in pool if r["split"] == "train"], TRAIN_PASSAGES)
    rows = train + [r for r in pool if r["split"] == "dev"]
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "inputs.jsonl", [{"i": k, "split": r["split"], "source": r["source"], "doc": r["doc"], "text": r["text"],
                                  "prompt": MODELS["smaug"]["user"].format(r["text"])} for k, r in enumerate(rows)])
    print(f"{len(rows)} passages ({len(train)} train) -> {OUT / 'inputs.jsonl'}")


NEW = {"wikinews": 4800, "gutenberg": 4200, "tatoeba": 3000}  # 12,000 more, the pilot's mix


def more(name="rw3"):
    """RW3: new training-split passages from the same sources and cleaning (rewrite_set.py), none already in the pool or the test.
    Gutenberg's per-book limit (6) is lifted: the pool already took nearly every book's six, so these are other paragraphs."""
    from collections import Counter

    from nitpicky_eval.rewrite import MODELS, TEST_SET

    from . import rewrite_set as rs
    from .sources import gutenberg, wikinews
    seen = {r["text"] for r in read(POOL)} | {r["text"] for r in read(TEST_SET)}
    rs.WANTED = {s: {k: 2 * n if s == "train" else 0 for k, n in NEW.items()} for s in ("test", "dev", "train")}  # spare for dropped ones
    rs.MAX_PER_DOC = 10 ** 6
    rng = random.Random(113)
    found = (rs.from_documents("wikinews", wikinews(), rng, Counter()) + rs.from_documents("gutenberg", gutenberg(), rng, Counter())
             + rs.from_tatoeba(rng, Counter()))
    rows, taken = [], Counter()
    for r in found:
        if r["split"] == "train" and r["text"] not in seen and "anchor=" not in r["text"] and taken[r["source"]] < NEW[r["source"]]:
            rows.append(r), seen.add(r["text"])
            taken[r["source"]] += 1
    out = LLM / name
    out.mkdir(parents=True, exist_ok=True)
    write(out / "inputs.jsonl", [{"i": k, "split": r["split"], "source": r["source"], "doc": r["doc"], "text": r["text"],
                                  "prompt": MODELS["smaug"]["user"].format(r["text"])} for k, r in enumerate(rows)])
    print(f"{len(rows)} new passages {dict(taken)} -> {out / 'inputs.jsonl'}")


def best(samples):
    """samples: [(out, check, usable)] for one passage -> the usable one with the highest meaning (then style), or None."""
    kept = [(c["meaning"], c["style"], out) for out, c, ok in samples if ok]
    return max(kept)[2] if kept else None


CURLY = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def quotes_like(src, out):
    """Smaug turns typed straight quotes into curly ones (89 of 3,843 kept targets): a change the writer didn't ask for, so they go back
    to straight unless the writer used curly ones."""
    return out if src != src.translate(CURLY) else out.translate(CURLY)


def pairs(name="rw2"):
    from nitpicky_eval import rw1
    from nitpicky_eval.rewrite import TEST_SET
    OUT = LLM / name
    rows = {r["i"]: r for r in read(OUT / "inputs.jsonl")}
    outs = [o for o in read(OUT / "smaug.outputs.jsonl") if o["i"] in rows]
    for o in outs:
        o["out"] = rw1.TEMPLATE_TAG.split(o["out"])[0].strip()  # a stray end-of-turn tag ends the text, as a stop string would have
    checked = OUT / "smaug.checked.jsonl"  # the slow part (NLI, style, grammar on ~13k pairs), kept so a rerun skips it
    if not checked.exists():
        found = rw1.checks([rows[o["i"]]["text"] for o in outs], [o["out"] for o in outs])
        write(checked, [{**o, **c} for o, c in zip(outs, found)])
    by_passage = {}
    for c in read(checked):
        src = rows[c["i"]]["text"]
        by_passage.setdefault(c["i"], []).append((c["out"], c, rw1.usable(src, c["out"], c)))
    kept = {split: [] for split in ("train", "dev")}
    for i, samples in sorted(by_passage.items()):
        out = best(samples)
        if out:
            r = rows[i]
            kept[r["split"]].append({"input": r["text"], "target": quotes_like(r["text"], out), "source": r["source"], "doc": r["doc"]})
    for split, items in kept.items():
        write(LLM / f"{name}.{split}.jsonl", items)
    write(OUT / "test-inputs.jsonl", [{"benchmark": "rewrite", "i": k, "text": r["text"]} for k, r in enumerate(read(TEST_SET))])
    passed = sum(ok for s in by_passage.values() for *_, ok in s)
    print(f"{len(outs)} samples for {len(by_passage)} passages; {passed / len(outs):.1%} of samples usable; kept "
          f"{len(kept['train'])} train / {len(kept['dev'])} dev pairs ({sum(map(len, kept.values())) / len(by_passage):.1%} of passages)")


def test():
    ok = {"meaning": 0.9, "style": 0.9}
    assert best([("a", ok, False), ("b", {**ok, "meaning": 0.6}, True), ("c", ok, True)]) == "c"
    assert best([("a", ok, False)]) is None
    assert quotes_like("He said \"no\".", "He said “nope”, didn’t he?") == "He said \"nope\", didn't he?"
    assert quotes_like("“Hi”", "“Hello”") == "“Hello”"  # the writer typed curly ones: kept
    print("rw2_data: ALL CHECKS PASSED")


if __name__ == "__main__":
    {"passages": passages, "more": more, "pairs": pairs, "test": test}[sys.argv[1]](*sys.argv[2:])
