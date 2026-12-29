"""The shipped tier three ways, by the rule written before any score: A = sentence word counts (shipped), B = document
counts, C = document counts + the repeated-typo guard. Documents from nitpicky_eval/l7_essays; fiction and casual are single sentences.

uv run --no-sync python -m nitpicky_eval.e2
"""
from collections import defaultdict
from pathlib import Path

from . import easy_merge as em
from . import g15b
from .__main__ import read_lines
from .l5v import bench_inputs, bench_score
from .l7_essays import conll_doc_of, essay_of, filled

SETS = ("bea19-dev", "conll14", "voice", "casual")
OWNERS = {"bea19-dev": lambda: filled(essay_of()), "conll14": lambda: filled(conll_doc_of())}


def tier(bench, inputs, docs=None, guard=False):
    """g15b.tier with E2's options: docs, one document(...) per sentence (None: the sentence alone)."""
    em.WEAK_KINDS["on"] = True
    try:
        rows = zip(inputs, g15b.outputs(g15b.BASE, bench), g15b.outputs(g15b.EASY, bench), em.sound_edits(bench, inputs),
                   em.possessive_edits(bench, inputs), docs or [None] * len(inputs))
        return [em.merge(s, b, e, True, True, sound=h, possessive=p, doc=d, spell_guard=guard) for s, b, e, h, p, d in rows]
    finally:
        em.WEAK_KINDS["on"] = False


def documents(bench, inputs):
    if bench not in OWNERS:
        return None
    owner, texts = OWNERS[bench](), defaultdict(list)
    for o, t in zip(owner, inputs):
        texts[o].append(t)
    built = {o: em.document(ts) for o, ts in texts.items()}
    return [built[o] for o in owner]


def main():
    table = {}
    for b in SETS:
        srcs, inputs = bench_inputs(b)
        assert inputs == read_lines(Path(f"runs/{g15b.BASE}.{b}.filtered.input.txt")), b
        docs = documents(b, inputs)
        for name, outs in (("A shipped", tier(b, inputs)), ("B document", tier(b, inputs, docs)), ("C document + guard", tier(b, inputs, docs, True))):
            table.setdefault(name, {})[b] = (bench_score(b, srcs, inputs, outs), outs)
    for name, r in table.items():
        print(f"{name:<20}" + "".join(f"  {b} {r[b][0]:.2f}" for b in SETS))
    same = lambda x, y, b: table[x][b][1] == table[y][b][1]
    ok = lambda n: all(table[n][b][0] >= table["A shipped"][b][0] - 1e-9 for b in ("bea19-dev", "conll14")) and all(
        same(n, "A shipped", b) for b in ("voice", "casual"))
    pick = "C document + guard" if ok("C document + guard") else "B document" if ok("B document") else "A shipped"
    changed = {n: sum(x != y for x, y in zip(table[n]["bea19-dev"][1], table["A shipped"]["bea19-dev"][1])) for n in table}
    print("BEA dev sentences that differ from A:", changed)
    print("E2:", pick, "is adopted" if pick != "A shipped" else "stays (nothing passes)")


if __name__ == "__main__":
    main()
