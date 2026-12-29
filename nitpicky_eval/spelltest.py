"""The spelling layer (nitpicky_model.spell.suggest) on its own, against human spelling fixes.

For each word the layer would change, in an M2 file's sentences: right if an annotator replaced that same word with the same text
(any edit type), wrong otherwise. Also how many of the file's R:SPELL edits it catches, and how many words it flags in clean text
(fiction and casual, where every flag is a false alarm). Tune on W&I train (ABC.train), check on BEA dev (ABCN.dev); not a final set.

uv run --extra models python -m nitpicky_eval.spelltest [--margin 2.0] [--m2 data/wi_locness/wi+locness/m2/ABC.train.gold.bea19.m2]
"""
import argparse
from pathlib import Path

from nitpicky_model.spell import suggest

from .__main__ import read_lines


def flags(tokens, margin):
    out = []
    for k, w in enumerate(tokens):
        if k > 0 and w[:1].isupper():  # a capitalized word mid-sentence is usually a name
            continue
        fix = suggest(w, tokens[k - 1] if k else "", tokens[k + 1] if k + 1 < len(tokens) else "", margin)
        if fix:
            out.append((k, fix))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--m2", default="data/wi_locness/wi+locness/m2/ABC.train.gold.bea19.m2")
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=6000, help="sentences to read")
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args(argv)
    right = wrong = caught = spell_total = 0
    shown = []
    for block in Path(args.m2).read_text(encoding="utf-8").strip().split("\n\n")[:args.limit]:
        lines = block.split("\n")
        tokens = lines[0][2:].split()
        gold = {}
        for e in lines[1:]:
            span, kind, cor, *_, who = e[2:].split("|||")
            if who != "0" or kind == "noop":
                continue
            s, t = map(int, span.split())
            if t == s + 1:
                gold[s] = (cor, kind)
            if kind == "R:SPELL":
                spell_total += 1
        for k, fix in flags(tokens, args.margin):
            ok = k in gold and gold[k][0].lower() == fix.lower()
            right += ok
            wrong += not ok
            caught += ok and gold[k][1] == "R:SPELL"
            if not ok and len(shown) < args.show:
                shown.append(f"  {tokens[k]} -> {fix} (gold: {gold.get(k, ('no change',))[0]}) | {' '.join(tokens[max(0, k - 4):k + 5])}")
    # Native writers' typo fixes: Stack Exchange edits whose comment says typo/spelling, one word changed, old word not in the dictionary.
    import json
    import re

    from nitpicky_model.spell import known
    strip = lambda s: re.sub(r"^\W+|\W+$", "", s)
    se_right = se_wrong = 0
    se_shown = []
    for line in Path("data/stack-edits.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if not re.search(r"typo|spell", r["comment"], re.I):
            continue
        a, b = r["input"].split(), r["target"].split()
        diffs = [k for k, (x, y) in enumerate(zip(a, b)) if x != y] if len(a) == len(b) else []
        if len(diffs) != 1:
            continue
        k = diffs[0]
        old, new = strip(a[k]), strip(b[k])
        if not old.isalpha() or not old.islower() or known(old):
            continue
        fix = suggest(old, strip(a[k - 1]) if k else "", strip(a[k + 1]) if k + 1 < len(a) else "", args.margin)
        if fix:
            se_right += fix == new
            se_wrong += fix != new
            if fix != new and len(se_shown) < args.show:
                se_shown.append(f"  SE: {old} -> {fix} (human: {new}) | {' '.join(a[max(0, k - 4):k + 5])}")
    clean_flags = 0
    for name in ("voice", "casual"):
        for text in read_lines(Path(f"runs/gector-ft-debertabase-g8-e1.{name}.filtered.input.txt")):
            clean_flags += len(flags(text.split(), args.margin))
    total = right + wrong
    print(f"margin {args.margin}: {total} suggestions, {right} right ({right / max(total, 1):.1%}); caught {caught} of {spell_total} "
          f"R:SPELL edits ({caught / max(spell_total, 1):.1%}); flags in clean fiction + casual: {clean_flags}")
    print(f"  Stack Exchange typo fixes by native writers: {se_right + se_wrong} suggestions, {se_right} match the human fix "
          f"({se_right / max(se_right + se_wrong, 1):.1%})")
    print("\n".join(shown + se_shown))


if __name__ == "__main__":
    main()
