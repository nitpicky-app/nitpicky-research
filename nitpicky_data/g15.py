"""G15 training mix: the browser model's recipe (G7 labels + web3h) plus real fixes of easy kinds only (spelling,
sound-alikes, punctuation, commas, capitals, run-on splits) from the 8 new Stack Exchange sites and the 2024-25 Wikipedia newcomer
copyedits, every post or article in the fresh test left out: web3hfx. Easy kinds only, since adding all Stack Exchange fixes (G8c)
taught rewording. (Write & Improve 2024 is not used: it can't be published freely.)

uv run --extra models python -m nitpicky_data.g15   -> data/job-gector/realfix.train.tagged and web3hfx.train.tagged
"""
import json
import random
from difflib import SequenceMatcher
from pathlib import Path

from .gector_stage import OUT, tag
from .open_set import key, test_sentences

EASY_KINDS = {"spelling", "sound-alike", "punctuation", "comma", "capital", "run-on"}


def realfix_rows(held):
    from nitpicky_eval.fresh_test import kind
    from .rewrite_set import SENTENCE_BREAK
    from .stackedits import site_pairs
    from .wiked import usable
    test = [json.loads(line) for line in Path("data/fresh-test.jsonl").read_text(encoding="utf-8").splitlines()]
    test_docs, test_keys = {r["doc"] for r in test}, {key(r["wrong"]) for r in test} | {key(r["right"]) for r in test}
    held = held | test_keys
    rows, seen = [], set()
    for path in sorted(Path("data/stackexchange-test").glob("*.PostHistory.xml")):
        for r in site_pairs(path, held, seen):
            if (r["by_other"] or r["says_fix"]) and r["doc"] not in test_docs and kind(r["input"], r["target"]) in EASY_KINDS:
                rows.append({"input": r["input"], "target": r["target"]})
    for n, line in enumerate(Path("data/wikiedits-multigec/english.jsonl").read_text(encoding="utf-8").splitlines()):
        if f"wikiedits-{n}" in test_docs:
            continue
        r = json.loads(line)
        a, b = SENTENCE_BREAK.split(" ".join(r["text"].split())), SENTENCE_BREAK.split(" ".join(r["correction"].split()))
        for t, x1, x2, y1, y2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if t == "replace" and x2 - x1 <= 2 and y2 - y1 <= 2:
                s, g = " ".join(a[x1:x2]), " ".join(b[y1:y2])
                if s != g and key(s) not in held and key(s) not in seen and usable(s, g) and kind(s, g) in EASY_KINDS:
                    seen.add(key(s))
                    rows.append({"input": s, "target": g})
    return rows


def main():
    import spacy
    held = test_sentences()
    nlp = spacy.load("en_core_web_sm")
    fixes = realfix_rows(held)
    print(f"real fixes of easy kinds: {len(fixes)}", flush=True)
    tag(fixes, "realfix.train", nlp)
    base = (OUT / "web3h.train.tagged").read_text(encoding="utf-8").splitlines()
    extra_lines = (OUT / "realfix.train.tagged").read_text(encoding="utf-8").splitlines()
    for name, extra in (("web3hfx", extra_lines),):
        lines = base + extra
        random.Random(15).shuffle(lines)
        (OUT / f"{name}.train.tagged").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{name}: {len(base)} web3h + {len(extra)} new = {len(lines)} lines", flush=True)


if __name__ == "__main__":
    main()
