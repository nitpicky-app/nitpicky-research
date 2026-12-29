"""Two free checks on L6's C1+ (ORTH at 2 of 5; stricter added punctuation), from saved outputs, by the rule written
before any score. Pass = one new BEA-2019 test zip.

uv run --no-sync python -m nitpicky_eval.l6b [test]   (test: also write the chosen candidate's BEA-2019 test zip, if one passes)
uv run --no-sync python -m nitpicky_eval.l6b check
"""
import json
import sys
from pathlib import Path

from . import bea_test, g15b
from .ensemble import vote
from .l5v import bench_inputs, bench_score
from .l6 import FIVE, members, test_inputs
from .vote_plus import TYPES

BASE, BEA, CONLL = "C1+", "bea19-dev", "conll14"
SETS = (BEA, CONLL, "cweb-tune")  # cweb-tune for the record only
ORTH, PUNCT = {"R:ORTH"}, {"M:PUNCT"}


def candidates(srcs, inputs, m):
    """C1+ and each L6b change, plus the two combinations the rule may need."""
    k = lambda need: [" ".join(vote(t, list(row), need).split()) for t, *row in zip(inputs, *(m[n] for n in FIVE))]
    three, two = k(3), k(2)
    add = lambda base, kinds, extra: g15b.with_types(srcs, inputs, base, extra, kinds)
    out = {BASE: add(three, TYPES, m["12B"])}
    out["D1"] = add(out[BASE], ORTH, two)
    out["D2"] = add(three, TYPES - PUNCT, m["12B"])
    out["D3"] = add(out["D2"], PUNCT, two)
    out["D1+D2"], out["D1+D3"] = add(out["D2"], ORTH, two), add(out["D3"], ORTH, two)
    return out


def decide(s):
    """The rule: +0.20 BEA dev and CoNLL -0.20 at worst against C1+; one comma change at most; combine, else the best single change."""
    ok = lambda n: s[n][BEA] - s[BASE][BEA] >= 0.20 and s[n][CONLL] - s[BASE][CONLL] >= -0.20
    comma = max((d for d in ("D2", "D3") if ok(d)), key=lambda d: s[d][BEA], default=None)
    single = [d for d in ("D1", comma) if d and ok(d)]
    if len(single) == 2 and ok(f"D1+{comma}"):
        return f"D1+{comma}"
    return max(single, key=lambda d: s[d][BEA], default=BASE)


def main(test=False):
    table = {}
    for b in SETS:
        srcs, inputs = bench_inputs(b)
        for name, outs in candidates(srcs, inputs, members(b, inputs)).items():
            table.setdefault(name, {})[b] = bench_score(b, srcs, inputs, outs)
    print(f"{'':<8}" + "".join(f"{b:>12}" for b in SETS))
    for n, r in table.items():
        print(f"{n:<8}" + "".join(f"{r[b]:>12.2f}" for b in SETS))
    pick = decide(table)
    print(f"L6b: {pick}" + (" (nothing passes: C1+ stays)" if pick == BASE else " passes"))
    if test and pick != BASE:
        lines, inputs = test_inputs()
        outs = candidates(lines, inputs, members("bea19-test", inputs))[pick]
        name = "l6b-" + pick.lower().replace("+", "-")
        Path(f"runs/{name}.bea19-test.progress.jsonl").write_text(
            "".join(json.dumps({"i": i, "out": o, "s": 0.0}, ensure_ascii=False) + chr(10) for i, o in enumerate(outs)), encoding="utf-8", newline=chr(10))
        bea_test.main(["--model", name, "--raw"])


def check():
    row = lambda bea, conll: {BEA: bea, CONLL: conll}
    base = {BASE: row(63.68, 66.66)}
    flat = {**base, **{n: row(63.70, 66.66) for n in ("D1", "D2", "D3", "D1+D2", "D1+D3")}}
    assert decide(flat) == BASE, "+0.02 is under the 0.20 bar"
    assert decide({**flat, "D1": row(63.90, 66.50)}) == "D1"
    assert decide({**flat, "D1": row(64.00, 66.40)}) == BASE, "CoNLL -0.26 fails"
    both = {**flat, "D1": row(63.90, 66.6), "D2": row(63.95, 66.7), "D3": row(64.10, 66.7)}
    assert decide({**both, "D1+D3": row(64.30, 66.7)}) == "D1+D3", "D3 beats D2; the combination passes"
    assert decide({**both, "D1+D3": row(63.80, 66.7)}) == "D3", "combination fails: the best single change"
    assert decide({**flat, "D2": row(63.95, 66.7)}) == "D2"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main(test=sys.argv[1:] == ["test"])
