"""Build a training set: injected errors, human revisions and no-change examples.

uv run python -m nitpicky_data.build --size 5000
uv run python -m nitpicky_data.build --size 5000 --cleared-only   # safe to upload for training
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import spacy

from .gutenberg import usable
from .inject import PREFERRED, TARGET_RE, inject
from .sources import LOCAL_ONLY, counts, gutenberg, iterater, oanc, tatoeba, wikinews
from .voice_set import category, is_fragment

# 28 to 35% of benchmark sentences need no change. v2 used 40%, and it mostly learned to copy.
INJECTED, REVISION, NO_CHANGE = 0.60, 0.15, 0.25
# Newest text first, because the benchmarks are modern writing. Gutenberg is archaic and Tatoeba is very short.
SOURCE_SHARE = {"wikinews": 0.5, "gutenberg": 0.25, "tatoeba": 0.25, "oanc": 0.25}
INTENTIONAL = {"fragment", "starts_with_conjunction", "repetition", "casual"}
DOCUMENT_SOURCES = {"gutenberg": gutenberg, "wikinews": wikinews, "oanc": oanc}
DEV_SHARE = 20  # one document in 20 goes to dev
MIN_WORDS_TO_INJECT = 5
TARGETED_SHARE = 0.1  # of injected examples: sentences found because a rare error type can apply to them. At 0.3, common errors lost out.
MAX_FRAGMENT_WORDS = 10
MAX_PARAGRAPHS_SEARCHED = 80000  # parsing is the slow part, and this still finds thousands of each


def targeted(sources, nlp, rng, exclude, tatoeba_rows, wanted):
    """Random sampling hardly ever finds what the rare error types and fragments need, so search for them.

    Returns (sentences a preferred rule applies to, likely fragments).
    """
    rows, fragments = [], []
    for source in sources:
        for doc_id, paras in DOCUMENT_SOURCES[source]():
            for para in paras:
                short = len(para.split()) <= MAX_FRAGMENT_WORDS
                if short or TARGET_RE.search(para):
                    rows.append((source, doc_id, para))
    rng.shuffle(rows)
    rows = rows[:MAX_PARAGRAPHS_SEARCHED]
    picked, seen = [], set()
    per_family = wanted // len(PREFERRED)
    filled = Counter()

    def consider(source, doc_id, text, doc):
        # Each error type gets a share, or the most common ones would fill the whole quota.
        can_use = [name for name, find in PREFERRED.items() if find(doc, rng) and filled[name] < per_family]
        if can_use:
            picked.append((source, doc_id, text))
            filled.update(can_use)

    for (source, doc_id, para), parsed in zip(rows, nlp.pipe((r[2] for r in rows), batch_size=64)):
        for span in parsed.sents:
            text = span.text.strip()
            if text in seen or text in exclude or not usable(text):
                continue
            seen.add(text)
            if len(text.split()) <= MAX_FRAGMENT_WORDS:
                fragments.append((source, doc_id, text))
            consider(source, doc_id, text, span.as_doc())
    candidates = [t for _, t in tatoeba_rows if TARGET_RE.search(t) and t not in seen and t not in exclude]
    for text in rng.sample(candidates, min(MAX_PARAGRAPHS_SEARCHED, len(candidates))):
        consider("tatoeba", f"tatoeba-{hashlib.md5(text.encode()).hexdigest()[:12]}", text, nlp(text))
    print("targeted by error type:", dict(filled), flush=True)
    rng.shuffle(picked)
    return picked, fragments


def is_dev(doc):
    """Split by document, not sentence, so dev text never shares a document with training text."""
    return int(hashlib.md5(doc.encode()).hexdigest(), 16) % DEV_SHARE == 0


def sentences(source, wanted, nlp, rng, exclude):
    """Sample about `wanted` usable sentences from a document source, from randomly ordered documents."""
    docs = list(DOCUMENT_SOURCES[source]())
    rng.shuffle(docs)
    out = []
    for doc_id, paras in docs:
        if len(out) >= wanted:
            break
        paras = rng.sample(paras, min(len(paras), 25))  # keep any single document from dominating
        for parsed in nlp.pipe(paras, batch_size=32):
            out += [(doc_id, s.text.strip()) for s in parsed.sents
                    if usable(s.text.strip()) and s.text.strip() not in exclude]
    rng.shuffle(out)
    return out[:wanted]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--size", type=int, default=5000)
    ap.add_argument("--cleared-only", action="store_true", help="leave out anything not cleared for release")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", type=Path, default=Path("data/train"))
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    exclude = set(Path("eval_sets/voice_nochange.raw.txt").read_text(encoding="utf-8").split("\n"))

    revisions = [r for r in iterater() if not args.cleared_only or r["source"] not in LOCAL_ONLY]
    rng.shuffle(revisions)
    revisions = revisions[:int(args.size * REVISION)]

    sources = [s for s in DOCUMENT_SOURCES if not args.cleared_only or s not in LOCAL_ONLY]
    # Twice what's needed, because some sentences can't take an injected error or fail a filter.
    total_share = sum(SOURCE_SHARE[s] for s in sources) + SOURCE_SHARE["tatoeba"]
    wanted = lambda s: int(2 * (args.size - len(revisions)) * SOURCE_SHARE[s] / total_share)
    pool = [(s, d, t) for s in sources for d, t in sentences(s, wanted(s), nlp, rng, exclude)]
    tatoeba_rows = sorted({(a, t) for a, t in tatoeba() if usable(t) and t not in exclude})
    # Tatoeba sentences stand alone, so each is its own document; the author is kept for attribution.
    authors = {}
    for a, t in rng.sample(tatoeba_rows, min(wanted("tatoeba"), len(tatoeba_rows))):
        authors[t] = a
        pool.append(("tatoeba", f"tatoeba-{hashlib.md5(t.encode()).hexdigest()[:12]}", t))
    rng.shuffle(pool)

    no_change_target = int(args.size * NO_CHANGE)
    injected_target = args.size - len(revisions) - no_change_target
    examples = [{"kind": "revision", **r} for r in revisions]
    wanted_rare = int(injected_target * TARGETED_SHARE)
    rare, fragment_pool = targeted(sources, nlp, rng, exclude, tatoeba_rows, wanted_rare)
    authors.update({t: a for a, t in tatoeba_rows})
    print(f"targeted: {len(rare)} sentences for rare errors, {len(fragment_pool)} short sentences to check for fragments", flush=True)
    in_pool = {t for _, _, t in pool}
    # Fragments go first, so they're claimed as intentional style rather than left behind. Only real ones: every
    # other short sentence would crowd out the normal mix, and news has by far the most of them.
    pool = [p for p in fragment_pool if p[2] not in in_pool and is_fragment(p[2], nlp)] + pool
    rare_texts = {t for _, _, t in rare}
    pool = [p for p in pool if p[2] not in rare_texts]
    no_change = injected = 0
    for source, doc, text in rare:
        result = inject(nlp(text), rng)
        if result:
            examples.append({"kind": "injected", "source": source, "doc": doc, "task": "gec",
                             "input": result[0], "target": text, "errors": result[1]})
            injected += 1
    # Intentional style is rarer than plain text, so claim it first, with a share for each kind so none is crowded out.
    per_style = no_change_target // (2 * len(INTENTIONAL))
    claimed = Counter()
    leftover = []
    for source, doc, text in pool:
        style = category(text, nlp)
        if style in INTENTIONAL and claimed[style] < per_style:
            examples.append({"kind": "no_change", "source": source, "doc": doc, "task": "gec", "input": text, "target": text})
            no_change += 1
            claimed[style] += 1
        else:
            leftover.append((source, doc, text))
    for source, doc, text in leftover:
        if no_change < no_change_target and (injected >= injected_target or rng.random() < 0.5):
            examples.append({"kind": "no_change", "source": source, "doc": doc, "task": "gec", "input": text, "target": text})
            no_change += 1
        elif injected < injected_target and len(text.split()) >= MIN_WORDS_TO_INJECT:
            result = inject(nlp(text), rng)
            if result:
                examples.append({"kind": "injected", "source": source, "doc": doc, "task": "gec",
                                 "input": result[0], "target": text, "errors": result[1]})
                injected += 1

    # Checks at the boundary: a bad training set is expensive to find out about on the GPU machine.
    for e in examples:
        if e["source"] == "tatoeba":
            e["author"] = authors[e["target"]]
        assert (e["input"] == e["target"]) == (e["kind"] == "no_change"), e
        assert e["target"] not in exclude, e
        assert not args.cleared_only or e["source"] not in LOCAL_ONLY, e
    if len(examples) < args.size * 0.95:
        raise SystemExit(f"only built {len(examples)} of {args.size} examples")

    rng.shuffle(examples)
    dev = [e for e in examples if is_dev(e["doc"])]
    train = [e for e in examples if not is_dev(e["doc"])]
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"nitpicky-{args.size}" + ("-cleared" if args.cleared_only else "-local")
    for split, rows in (("train", train), ("dev", dev)):
        lines = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in rows)
        (args.out / f"{name}.{split}.jsonl").write_text(lines, encoding="utf-8", newline="\n")
    print(json.dumps({"name": name, "train": len(train), "dev": len(dev), "intentional_style": dict(claimed), "kinds": counts(examples, lambda e: e["kind"]),
                      "sources": counts(examples, lambda e: e["source"]),
                      "errors": counts([f for e in examples for f in e.get("errors", [])], str)}, indent=2))
    for kind in ("injected", "no_change", "revision"):
        for e in [e for e in examples if e["kind"] == kind][:12]:
            print(f"[{kind}/{e['source']}] {e['input']}" + (f"\n   => {e['target']}" if kind != "no_change" else ""))


if __name__ == "__main__":
    main()
