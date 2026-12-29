"""The spelling layer's suggestions as the extension would show them (nitpicky_model.spell.candidates), against human typo fixes.

A typo here is a one-word edit whose old word is a lowercase word missing from the dictionary and whose new word is in it.
  sure, right:   the layer showed one fix and it is the human's
  sure, wrong:   one fix, not the human's
  list, has it:  it showed 2-3 choices and the human's word is among them
  list, misses:  choices without the human's word
  nothing:       no suggestion at all
Sets: Stack Exchange edits whose comment says typo or spelling (the rules were tuned on these), and WikEd edits by Wikipedia editors
from lines the project never used (6.0M-6.3M; unseen).

uv run --extra models python -m nitpicky_eval.spellcheck
"""
import json
import re
from collections import Counter
from pathlib import Path

from nitpicky_model.spell import candidates, known

STRIP = re.compile(r"^\W+|\W+$")


def typos(pairs):
    for src, tgt in pairs:
        a, b = src.split(), tgt.split()
        if len(a) != len(b):
            continue
        diffs = [k for k, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(diffs) != 1:
            continue
        k = diffs[0]
        old, new = STRIP.sub("", a[k]), STRIP.sub("", b[k])
        if old.isalpha() and old.islower() and not known(old) and known(new) and old.lower() != new.lower():
            yield old, new, STRIP.sub("", a[k - 1]) if k else "", STRIP.sub("", a[k + 1]) if k + 1 < len(a) else ""


def report(name, cases):
    tally = Counter()
    for old, new, left, right in cases:
        found = candidates(old, left, right)
        if not found:
            tally["nothing"] += 1
        elif found["sure"]:
            tally["sure, right" if found["words"][0] == new else "sure, wrong"] += 1
        else:
            tally["list, has it" if new in found["words"] else "list, misses"] += 1
    n = sum(tally.values())
    sure = tally["sure, right"] + tally["sure, wrong"]
    lists = tally["list, has it"] + tally["list, misses"]
    print(f"{name}: {n} typos")
    print(f"  one sure fix for {sure} ({sure / n:.0%}): right {tally['sure, right'] / max(sure, 1):.1%}")
    print(f"  a list of 2-3 for {lists} ({lists / n:.0%}): the human's word in it {tally['list, has it'] / max(lists, 1):.1%}")
    print(f"  nothing for {tally['nothing']} ({tally['nothing'] / n:.0%})")
    print(f"  overall, the human's word was offered for {(tally['sure, right'] + tally['list, has it']) / n:.1%} of typos")


def main():
    from nitpicky_data.wiked import clean
    rows = [json.loads(line) for line in Path("data/stack-edits.jsonl").read_text(encoding="utf-8").splitlines()]
    report("Stack Exchange typo edits (tuned on)", list(typos((r["input"], r["target"]) for r in rows if re.search(r"typo|spell", r["comment"], re.I))))
    pairs = []
    with open("data/wiked/extracted/wiked.tok.err", encoding="utf-8", errors="replace") as e, \
         open("data/wiked/extracted/wiked.tok.cor", encoding="utf-8", errors="replace") as c:
        for n, (x, y) in enumerate(zip(e, c)):
            if n >= 6_300_000:
                break
            if n >= 6_000_000 and x != y:
                pairs.append((clean(x), clean(y)))
    report("WikEd edits by Wikipedia editors (unseen)", list(typos(pairs)))


if __name__ == "__main__":
    main()
