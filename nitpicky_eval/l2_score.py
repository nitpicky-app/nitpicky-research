"""Score the committed grid of votes (performance setting, no filters) and apply the S1 rule.

uv run --no-sync python -m nitpicky_eval.l2_score > runs/l2-s1.txt
Each vote is scored by baselines from its members' saved outputs, like any model; a set already scored is not scored again.
"""
import json
from pathlib import Path

from . import baselines

BASE = "llm-probe-gemma4-12b"
GRID = ["l2-3of3-n2", "l2-4-n2", "l2-4-n3", "l2-6-n3", "l2-6-n4", "l2-w3-n2", "l2-w3-n3", "l2-w6-n3", "l2-w6-n4"]
SETS = ("bea19-dev", "cweb-tune", "gmeg-wiki-dev", "conll14", "voice", "casual")
RULE = ("bea19-dev", "cweb-tune", "gmeg-wiki-dev")


def mean(row):
    return sum(row[b] for b in RULE) / len(RULE)


def pick(rows, base_mean, base_bea):
    """The S1 rule: pass = BEA dev >= base + 1.0 and mean >= base + 0.5; the best mean wins, unless a passing vote within 0.3 of it
    has fewer distinct models. None if nothing passes."""
    passing = {n: r for n, r in rows.items() if r["bea19-dev"] >= base_bea + 1.0 and mean(r) >= base_mean + 0.5}
    if not passing:
        return None
    best = max(passing, key=lambda n: mean(passing[n]))
    close = [n for n in passing if mean(passing[n]) >= mean(passing[best]) - 0.3]
    return min(close, key=lambda n: (passing[n]["members"], -mean(passing[n])))


def report(model, bench):
    return json.loads(Path(f"runs/{model}.{bench}.json").read_text(encoding="utf-8"))


def main():
    for name in GRID:
        for bench in SETS:
            if not Path(f"runs/{name}.{bench}.json").exists():
                baselines.main(["--model", name, "--benchmark", bench])
    rows = {}
    print(f"{'vote':<14}" + "".join(f"{b:>15}" for b in SETS[:4]) + f"{'mean':>8}{'fiction':>9}{'casual':>8}")
    for name in [BASE, *GRID]:
        f = {b: report(name, b)["correction"]["f0.5"] * 100 for b in SETS[:4]}
        style = {b: report(name, b)["voice"]["sentences_changed_beyond_commas"] * 100 for b in ("voice", "casual")}
        members = len(set(baselines.MODELS[name]["members"])) if name != BASE else 1
        rows[name] = {**f, "members": members}
        print(f"{name:<14}" + "".join(f"{f[b]:>15.2f}" for b in SETS[:4]) + f"{mean(f):>8.2f}{style['voice']:>8.1f}%{style['casual']:>7.1f}%")
    base = rows.pop(BASE)
    chosen = pick(rows, mean(base), base["bea19-dev"])
    print(f"S1 choice: {chosen}" if chosen else "S1: none passes; the 12B alone stays the performance candidate")


if __name__ == "__main__":
    main()
