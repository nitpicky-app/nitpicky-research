"""Put a stage-2 arm into L2c's vote, scored from saved outputs (no model run), by the rule written before any L5 score.

SWAP = arm + G22 + T5-large, 2 of 3, plus the arm's lone edits of L2c's 8 types.
ADD  = 12B probe + arm + G22 + T5-large, 3 of 4, plus the better single model's (BEA dev) lone edits of the 8 types.
uv run --no-sync python -m nitpicky_eval.l5v llm-s2a-gemma4-12b llm-s2b-gemma4-12b [test]
  Every arm whose BEA dev (no filters) is at least the probe's is tried both ways; the one candidate with the highest BEA dev is judged
  against the bars, and with "test" only that candidate's BEA-2019 test zip is written (one upload).
uv run --no-sync python -m nitpicky_eval.l5v check                        (reproduces L2c's BEA dev 62.60 with the probe as the "arm")
"""
import json
import sys
import tempfile
from pathlib import Path

from . import bea_test, g15b
from .__main__ import read_lines
from .baselines import BENCHMARKS, detok
from .ensemble import vote
from .grammar import read_m2, score
from .sweep import m2_block
from .vote_plus import TYPES
from .voice import only_added_commas

PROBE, G22, T5 = "llm-probe-gemma4-12b", "gector-ft-debertalarge-g22-e1", "gec-t5-large-clang8"
SETS = ("bea19-dev", "cweb-tune", "gmeg-wiki-dev", "conll14", "voice", "casual")
BARS = {"bea19-dev": 62.90, "cweb-tune": 61.15}  # L2c's 62.60 + 0.3 and 61.65 - 0.5


def saved(model, bench):
    rows = sorted(map(json.loads, open(f"runs/{model}.{bench}.progress.jsonl", encoding="utf-8")), key=lambda r: r["i"])
    return [r["out"] for r in rows]


def candidate(kind, arm, srcs, inputs, out, lone):
    """kind 'swap' or 'add'; out(model) -> that model's corrections; lone: the model whose lone edits of TYPES are added."""
    members = [arm, G22, T5] if kind == "swap" else [PROBE, arm, G22, T5]
    need = 2 if kind == "swap" else 3
    outs = [out(m) for m in members + [lone]]
    assert all(len(o) == len(inputs) for o in outs), "a member's saved outputs are incomplete"
    voted = [" ".join(vote(t, row, need).split()) for t, *row in zip(inputs, *outs[:-1])]
    return g15b.with_types(srcs, inputs, voted, outs[-1], TYPES)


def bench_score(b, srcs, inputs, outs):
    """F0.5 (x100) on a benchmark, or the share of sentences changed beyond commas (%) on the style sets."""
    assert len(outs) == len(inputs), "incomplete outputs"
    if b in ("voice", "casual"):
        norm = lambda s: " ".join(s.split())
        return 100 * sum(norm(o) != norm(s) and not only_added_commas(s.split(), o.split()) for s, o in zip(inputs, outs)) / len(inputs)
    with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as fh:
        fh.write("\n\n".join(m2_block(s, r, h, g15b.MEMO) for s, r, h in zip(srcs, inputs, outs)) + "\n\n")
    f = score(fh.name, BENCHMARKS[b])["f0.5"] * 100
    Path(fh.name).unlink()
    return f


def bench_inputs(b):
    """(srcs, inputs) of a tuning set: the benchmark's tokenized sources (the inputs on the style sets) and the raw sentences."""
    inputs = read_lines(Path(f"runs/{PROBE}.{b}.input.txt"))
    return (read_m2(BENCHMARKS[b])[0] if b not in ("voice", "casual") else inputs), inputs


def dev(kind, arm, lone):
    res = {}
    for b in SETS:
        srcs, inputs = bench_inputs(b)
        res[b] = bench_score(b, srcs, inputs, candidate(kind, arm, srcs, inputs, lambda m: saved(m, b), lone))
    return res


def passes(r):
    return all(r[b] >= v for b, v in BARS.items())


def write_test(kind, arm, lone, name):
    lines = Path(bea_test.TEST).read_text(encoding="utf-8").split("\n")
    lines = lines[:-1] if lines and not lines[-1] else lines
    inputs = [detok(s) for s in lines]
    outs = candidate(kind, arm, lines, inputs, lambda m: saved(m, "bea19-test"), lone)
    assert len(outs) == 4477
    Path(f"runs/{name}.bea19-test.progress.jsonl").write_text(
        "".join(json.dumps({"i": i, "out": o, "s": 0.0}, ensure_ascii=False) + "\n" for i, o in enumerate(outs)), encoding="utf-8", newline="\n")
    bea_test.main(["--model", name, "--raw"])


def single(model):
    return json.loads(Path(f"runs/{model}.bea19-dev.json").read_text(encoding="utf-8"))["correction"]["f0.5"] * 100


def main(arms, test=False):
    rows = {}
    for arm in arms:
        if single(arm) < single(PROBE):
            print(f"{arm}: BEA dev {single(arm):.2f} < the probe's {single(PROBE):.2f}, not tried")
            continue
        lone = arm if single(arm) >= single(PROBE) else PROBE
        rows[("swap", arm, arm)] = dev("swap", arm, arm)
        rows[("add", arm, lone)] = dev("add", arm, lone)
    if not rows:
        print("L5v: no arm qualifies; L2c stays")
        return
    print(f"{'candidate':<28}" + "".join(f"{b:>14}" for b in SETS) + "  passes")
    for k, r in rows.items():
        print(f"{k[0] + ' ' + k[1]:<28}" + "".join(f"{r[b]:>14.2f}" for b in SETS) + f"  {passes(r)}")
    best = max(rows, key=lambda k: rows[k]["bea19-dev"])
    print(f"L5v: {best[0]} {best[1]} has the highest BEA dev; " + ("passes the bars" if passes(rows[best]) else "fails the bars: L2c stays"))
    if test and passes(rows[best]):
        write_test(*best, f"l5v-{best[0]}-{best[1].split('-')[1]}")


def check():
    r = dev("swap", PROBE, PROBE)
    print(r)
    assert abs(r["bea19-dev"] - 62.60) < 0.05 and abs(r["cweb-tune"] - 61.65) < 0.05, "does not reproduce L2c"
    print("ALL CHECKS PASSED (reproduces L2c on BEA dev and CWEB-tune)")


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else main([a for a in sys.argv[1:] if a != "test"], test="test" in sys.argv[2:])
