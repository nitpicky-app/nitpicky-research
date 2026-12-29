"""Turn teacher samples into one correction. Edits are ensemble.changes (spaCy tokens and the spaces between),
so text no rule keeps stays exactly as typed."""
from collections import Counter

from .ensemble import changes, pieces


def _apply(src, kept):
    a, out, cursor = pieces(src), [], 0
    for i1, i2, new in sorted(kept):
        if i1 < cursor:  # overlaps a kept change: the earlier one wins
            continue
        out += a[cursor:i1] + [new]
        cursor = i2
    return "".join(out + a[cursor:])


def vote(samples, src, quorum):
    """The edits at least `quorum` samples made."""
    counts = Counter(c for s in samples for c in changes(src, s))
    return _apply(src, [c for c, n in counts.items() if n >= quorum])


def union2(a, b, src):
    """The edits both model families made (any sample of each)."""
    family = lambda outs: set().union(*(changes(src, s) for s in outs))
    return _apply(src, family(a) & family(b))
