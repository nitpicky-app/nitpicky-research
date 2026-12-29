"""12B Max through the voice version's two filters, against the voice version (the 12B through the same filters), by the
rule written before any score. Saved outputs only.

uv run --no-sync python -m nitpicky_eval.h1b
"""
from nitpicky_model.max import voice

from .l5v import PROBE, bench_inputs, bench_score, candidate, saved

SETS = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev", "conll14", "voice", "casual")
MEAN = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev")


def passes(new, old):
    eps = 1e-9  # 1.7 - 1.4 is 0.30000000000000004 in floats; the bars are meant exactly
    return (sum(new[b] for b in MEAN) - sum(old[b] for b in MEAN)) / 3 >= 0.5 - eps and all(new[b] - old[b] <= 0.3 + eps for b in ("voice", "casual"))


def main():
    table = {"voice version": {}, "Max (no filters)": {}, "Max-voice": {}}
    for b in SETS:
        srcs, inputs = bench_inputs(b)
        llm = saved(PROBE, b)
        best = candidate("swap", PROBE, srcs, inputs, lambda m: saved(m, b), PROBE)
        for name, outs in (("voice version", [voice(t, o) for t, o in zip(inputs, llm)]), ("Max (no filters)", best),
                           ("Max-voice", [voice(t, o) for t, o in zip(inputs, best)])):
            table[name][b] = bench_score(b, srcs, inputs, outs)
    print(f"{'':<18}" + "".join(f"{b:>15}" for b in SETS) + f"{'mean of 3':>11}")
    for name, r in table.items():
        print(f"{name:<18}" + "".join(f"{r[b]:>15.2f}" for b in SETS) + f"{sum(r[b] for b in MEAN) / 3:>11.2f}")
    print("H1b:", "PASSES: Max-voice becomes the voice version" if passes(table["Max-voice"], table["voice version"])
          else "fails: the voice version stays")


def check():
    old = {"cweb-tune": 55.0, "gmeg-wiki-dev": 63.0, "bea19-dev": 60.0, "voice": 1.4, "casual": 1.3}
    assert passes({**old, "cweb-tune": 56.5, "voice": 1.7, "casual": 1.6}, old)  # mean +0.5, style +0.3 each
    assert not passes({**old, "cweb-tune": 56.4}, old)  # mean +0.47
    assert not passes({**old, "cweb-tune": 58.0, "voice": 1.71}, old)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    import sys
    check() if sys.argv[1:] == ["check"] else main()
