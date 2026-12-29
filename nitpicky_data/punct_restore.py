"""Training data for the run-on model (plan C): windows of 2-5 clean sentences with their punctuation taken
out; the model learns which mark (comma, full stop, question mark, or none) follows each word.

Sources (all recorded in DATA_LICENSES.md): Wikinews training-split paragraphs (CC BY 2.5, real coherent runs), the fixed side of
Stack Exchange edits (CC BY-SA, casual register), clean C4_200M web sentences (ODC-BY; benchmark sentences held back). Windows with
quotes, brackets, colons, semicolons, dashes or abbreviations are skipped, so every mark left is one of the three we teach.

uv run --no-sync python -m nitpicky_data.punct_restore   -> data/punct/{train,dev}.jsonl  ({"words": [...], "labels": [...]})
"""
import json
import random
import re
from pathlib import Path

OUT = Path("data/punct")
LABELS = ["O", "COMMA", "PERIOD", "QUESTION"]
MARK = {",": "COMMA", ".": "PERIOD", "!": "PERIOD", "?": "QUESTION"}
BAD = re.compile(r'["()\[\]{}:;]|--| - |\.\w|\.\.|\b(?:Mr|Mrs|Ms|Dr|St|Sen|Gov|Rep|Gen|Lt|Col|Jr|Sr|Inc|Co|No|vs|etc|e\.g|i\.e|[A-Z])\.')
WORD_END = re.compile(r"[,.!?]+$")
KEEP_CAPS = {"I", "I'm", "I've", "I'll", "I'd"}


def window(sents):
    """("words without marks", labels) for clean sentences, or None if a mark we don't teach is in them."""
    text = " ".join(sents)
    if BAD.search(text) or not text.isascii() or "http" in text:
        return None
    words, labels = [], []
    for w in text.split():
        m = WORD_END.search(w)
        bare = w[:m.start()] if m else w
        if not bare or not re.search(r"\w", bare):
            return None
        words.append(bare)
        labels.append(MARK[m.group()[-1]] if m else "O")
    return words, labels


def noisy(words, labels, rng):
    """How run-on writers type: sentence starts lowercased half the time, everything lowercased sometimes."""
    r = rng.random()
    out = list(words)
    for k, w in enumerate(out):
        start = k == 0 or labels[k - 1] in ("PERIOD", "QUESTION")
        if (r < 0.15 or (r < 0.65 and start)) and w not in KEEP_CAPS:
            out[k] = w[:1].lower() + w[1:] if r >= 0.15 else w.lower()
    return out


def windows_from(sents, rng, lo=12, hi=90):
    """Consecutive groups of 2-5 sentences."""
    k = 0
    while k < len(sents) - 1:
        n = rng.choice((2, 3, 3, 4, 5))
        group = sents[k:k + n]
        k += n
        if len(group) >= 2 and lo <= sum(len(s.split()) for s in group) <= hi:
            yield group


def main(per_source=70_000, dev_share=0.03):
    from .gector_stage import test_sentences, web_sentences
    from .rewrite_set import SENTENCE_BREAK, split_of
    from .sources import wikinews
    rng = random.Random(30)
    rows = {"train": [], "dev": []}

    def add(split, group):
        found = window(group)
        if found:
            words, labels = found
            rows[split].append({"words": noisy(words, labels, rng), "labels": labels})

    n = 0
    for doc, paras in wikinews():  # Wikinews: real paragraphs; the rewrite test's articles stay out
        split = {"train": "train", "dev": "dev"}.get(split_of(doc))
        if not split:
            continue
        for para in paras:
            for group in windows_from(SENTENCE_BREAK.split(para), rng):
                add(split, group)
                n += 1
    print("wikinews", len(rows["train"]), len(rows["dev"]), flush=True)

    se = [json.loads(line)["target"] for line in Path("data/stack-edits.jsonl").read_text(encoding="utf-8").splitlines()]
    se = [s for s in se if s[:1].isupper() and s[-1:] in ".?!" and 4 <= len(s.split()) <= 40]
    web = web_sentences(test_sentences(), 2_000_000)
    for name, pool in (("stackexchange", se), ("web", web)):
        rng.shuffle(pool)
        before = len(rows["train"])
        for group in windows_from(pool, rng):  # unrelated sentences joined: boundaries from syntax alone
            add("dev" if rng.random() < dev_share else "train", group)
            if len(rows["train"]) - before >= per_source:
                break
        print(name, len(rows["train"]) - before, flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    for split, items in rows.items():
        rng.shuffle(items)
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r) + "\n" for r in items)
        print(split, len(items), "windows ->", OUT / f"{split}.jsonl")


JOINERS = ("and", "so", "but", "and then")


def casual(n=40_000, dev_share=0.05):
    """Casual run-ons as people write them: 3-6 of Tatoeba's everyday sentences in a row, a third of the joins made with
    ", and" / ", so" / ", but" (the comma is the standard fix), and 40% of windows typed all in lowercase. -> data/punct/casual*.jsonl"""
    from .sources import tatoeba
    rng = random.Random(31)
    held = set(Path("data/style_sources/casual_nochange.raw.txt").read_text(encoding="utf-8").split("\n"))
    pool = [s for _, s in tatoeba() if s not in held and s[-1:] in ".?!" and 3 <= len(s.split()) <= 20]
    rng.shuffle(pool)
    rows, k = {"train": [], "dev": []}, 0
    while k < len(pool) and len(rows["train"]) < n:
        group = pool[k:k + rng.randint(3, 6)]
        k += len(group)
        parts = [group[0]]
        for s in group[1:]:
            if rng.random() < 0.33 and parts[-1].endswith(".") and s[:1].isupper() and not s.startswith("I "):
                parts[-1] = parts[-1][:-1] + f", {rng.choice(JOINERS)} " + s[0].lower() + s[1:]
            else:
                parts.append(s)
        found = window([" ".join(parts)])
        if not found:
            continue
        words, labels = found
        words = [w.lower() for w in words] if rng.random() < 0.4 else noisy(words, labels, rng)
        rows["dev" if rng.random() < dev_share else "train"].append({"words": words, "labels": labels})
    for split, items in rows.items():
        (OUT / f"casual_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
        print("casual", split, len(items))


if __name__ == "__main__":
    import sys
    casual() if sys.argv[1:] == ["casual"] else main()
