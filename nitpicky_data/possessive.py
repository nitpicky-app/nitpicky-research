"""Training data for the possessive head: clean text with its possessive apostrophes taken out,
so the original is the label. Each word ending in -s (as the writer would type it without the apostrophe) is one example:
  0 keep     "dogs" stays "dogs" (a plural; the hard ones sit right before a noun: "sports car", "systems engineer")
  1 's       "dogs" -> "dog's", "childrens" -> "children's"
  2 s'       "dogs" -> "dogs'"
A possessive is found by spaCy's tag POS ('s or ' after a noun), which tells it from the contraction ("it's" = it is). Every possessive
in a sentence is stripped, since a writer who drops one usually drops them all. Names ending in -s with 's ("James's") are left out:
the writer's form is "James", not a word ending in -s. The head reads the frozen browser model, as the sound-alike head does
(training/job_soundalike.py with HEAD_NAME=possessive), so the data has the same shape: tokens, pos, label, shown (always 0), set 0.

Sources for training: clean C4_200M web sentences (benchmark sentences held back), the fixed side of the Stack Exchange edits, and
Wikinews' training split. Held back for thresholds and testing: Wikinews' dev and test splits (heldout.jsonl: stripped sentence and
the original), never trained on.

uv run --no-sync --extra models python -m nitpicky_data.possessive   -> data/possessive/{train,dev,heldout}.jsonl, meta.json
"""
import json
import random
from pathlib import Path

OUT = Path("data/possessive")
MEMBERS = [["keep"], ["'s"], ["s'"]]
STOP = {"is", "was", "has", "this", "his", "its", "us", "yes", "as", "does", "thus", "less", "unless", "plus", "bus", "gas", "class", "glass",
        "always", "perhaps", "sometimes", "whereas", "towards", "afterwards", "besides", "across", "news", "series", "species", "means",
        "physics", "mathematics", "politics", "economics", "ours", "yours", "theirs", "hers", "whose", "process", "success", "access", "business"}
APOS = ("'", "’")
NOUN = {"NN", "NNS", "NNP", "NNPS"}


def stripped(doc):
    """(tokens without possessive apostrophes, [(position, label)] for every candidate -s word, hard-negative flags), or None."""
    tokens, labels, hard = [], [], []
    toks = [t for t in doc if not t.is_space]
    k = 0
    while k < len(toks):
        t = toks[k]
        nxt = toks[k + 1] if k + 1 < len(toks) else None
        if nxt is not None and nxt.tag_ == "POS" and nxt.text in ("'s", "’s") and t.is_alpha:
            if t.text.lower().endswith("s"):  # "James's": not a missing-apostrophe form
                return None
            tokens.append(t.text + "s")
            labels.append((len(tokens) - 1, 1))
            hard.append(False)
            k += 2
            continue
        if nxt is not None and nxt.tag_ == "POS" and nxt.text in APOS and t.is_alpha and t.text.lower().endswith("s"):
            tokens.append(t.text)
            labels.append((len(tokens) - 1, 2))
            hard.append(False)
            k += 2
            continue
        tokens.append(t.text)
        w = t.text
        if t.is_alpha and len(w) >= 3 and w.lower().endswith("s") and w.lower() not in STOP and not w.isupper():
            labels.append((len(tokens) - 1, 0))
            hard.append(nxt is not None and nxt.tag_ in NOUN)
        k += 1
    return tokens, labels, hard


def fix(word, label):
    """The writer's -s word with the head's label applied, in its own case."""
    return word if label == 0 else word[:-1] + "'s" if label == 1 else word + "'"


def main(dev_share=0.03, want_pos=60_000):
    import spacy

    from .gector_stage import test_sentences, web_sentences
    from .rewrite_set import SENTENCE_BREAK, split_of
    from .sources import wikinews
    rng = random.Random(53)
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    train_texts = web_sentences(test_sentences(), 3_000_000)
    train_texts += [json.loads(line)["target"] for line in Path("data/stack-edits.jsonl").read_text(encoding="utf-8").splitlines()]
    held_texts = []
    for doc, paras in wikinews():
        sents = [s for p in paras for s in SENTENCE_BREAK.split(p)]
        (train_texts if split_of(doc) == "train" else held_texts).extend(sents)
    ok = lambda t: 5 <= len(t.split()) <= 50 and t.isascii() or (5 <= len(t.split()) <= 50 and all(ord(c) < 128 or c == "’" for c in t))
    train_texts = [t for t in dict.fromkeys(train_texts) if ok(t)]
    held = set(held_texts)
    train_texts = [t for t in train_texts if t not in held]
    rng.shuffle(train_texts)
    rows, n_pos, n_neg_easy = {"train": [], "dev": []}, 0, 0
    for doc in nlp.pipe(train_texts, batch_size=2000):
        got = stripped(doc)
        if not got:
            continue
        tokens, labels, hard = got
        has_pos = any(lab for _, lab in labels)
        for (pos, lab), h in zip(labels, hard):
            # all possessives; hard negatives (before a noun) always; others sparingly, so "keep" doesn't drown the rest
            if lab == 0 and not h:
                if rng.random() > 0.08:
                    continue
                n_neg_easy += 1
            if lab == 0 and h and not has_pos and rng.random() > 0.5:
                continue
            n_pos += lab > 0
            rows["dev" if rng.random() < dev_share else "train"].append({"tokens": tokens, "pos": pos, "label": lab, "shown": 0, "set": 0})
        if n_pos >= want_pos:
            break
    heldout = []
    for doc in nlp.pipe([t for t in dict.fromkeys(held_texts) if ok(t)], batch_size=2000):
        got = stripped(doc)
        if got and any(lab for _, lab in got[1]):
            tokens, labels, _ = got
            heldout.append({"text": doc.text, "tokens": tokens, "labels": labels})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "meta.json").write_text(json.dumps({"members": MEMBERS, "sets": [[0, 1, 2]]}), encoding="utf-8")
    for split, items in rows.items():
        (OUT / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
    rng.shuffle(heldout)
    (OUT / "heldout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in heldout), encoding="utf-8")
    from collections import Counter
    for split, items in rows.items():
        print(split, len(items), Counter(r["label"] for r in items))
    print("heldout sentences with a possessive:", len(heldout))


def demo():
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    tokens, labels, _ = stripped(nlp("The dog's bowl and the teams' coaches, but it's fine and the cars run."))
    assert tokens[:3] == ["The", "dogs", "bowl"] and (1, 1) in labels, (tokens, labels)
    assert "teams" in tokens and (tokens.index("teams"), 2) in labels
    assert "it" in tokens and "'s" in tokens  # the contraction stays
    assert (tokens.index("cars"), 0) in labels
    assert stripped(nlp("James's book is here.")) is None
    assert fix("dogs", 1) == "dog's" and fix("dogs", 2) == "dogs'" and fix("Childrens", 1) == "Children's"


if __name__ == "__main__":
    import sys
    demo() if sys.argv[1:] == ["demo"] else main()
