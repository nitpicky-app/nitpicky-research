"""The open-weight vote (12B, G22, UL2-20B, LLaMA-2-13B-FT, GECToR-2024), scored from saved outputs by the rule written
before any full-dev score. The token teachers' answers are put back onto the raw sentence with teachers.onto_raw, as in L3.

uv run --no-sync python -m nitpicky_eval.l6 [test]   (test: also write the chosen candidate's BEA-2019 test zip, if it passes)
uv run --no-sync python -m nitpicky_eval.l6 check    (the teachers read exactly tokenized(raw) for every sentence used)
"""
import json
import sys
from pathlib import Path

from nitpicky_data.teachers import onto_raw, tokenized

from . import bea_test, g15b
from .baselines import detok
from .ensemble import vote
from .l5v import G22, PROBE, bench_inputs, bench_score, saved
from .vote_plus import TYPES

SETS = ("bea19-dev", "cweb-tune", "conll14", "voice", "casual")
LLM = Path("data/job-llm")
TEACHERS = {"UL2": "ul2-nf4", "LLaMA": "llama-nf4-inst"}  # L3's setups: nf4, LLaMA with the 'inst' template
RUNS = (LLM / "out-l6", LLM / "out-t2a")  # L6: BEA dev, BEA test, CoNLL; T2: CWEB-tune, fiction, casual
INPUTS = (LLM / "teachers/l6-inputs.jsonl", LLM / "teachers/t2-inputs.jsonl")
GECTOR = LLM / "teachers/gector-2024.l6.jsonl"
BAR = 62.90  # L2c's BEA dev 62.60 + 0.3
FIVE = ["12B", "G22", "UL2", "LLaMA", "GECToR-2024"]
CANDIDATES = {"C1": (FIVE, 3, False), "C2": (FIVE + ["12B", "G22"], 4, False), "C1+": (FIVE, 3, True), "C2+": (FIVE + ["12B", "G22"], 4, True)}


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def answers(file):
    out = {}
    for run in RUNS:
        if (run / f"{file}.outputs.jsonl").exists():
            out.update({r["i"]: r["out"] for r in rows(run / f"{file}.outputs.jsonl")})
    return out


def members(b, inputs):
    """Every member's corrections of a set's raw sentences, in order."""
    out = {"12B": saved(PROBE, b), "G22": saved(G22, b)}
    for name, file in TEACHERS.items():
        ans = answers(file)
        out[name] = [onto_raw(t, tokenized(t), tokenized(detok(ans[f"{b}-{k}"]))) for k, t in enumerate(inputs)]
    g = {r["i"]: r["out"] for r in rows(GECTOR)}
    out["GECToR-2024"] = [g[f"{b}-{k}"] for k in range(len(inputs))]
    assert all(len(o) == len(inputs) for o in out.values()), {n: len(o) for n, o in out.items()}
    return out


def candidate(name, srcs, inputs, m):
    names, need, plus = CANDIDATES[name]
    voted = [" ".join(vote(t, list(row), need).split()) for t, *row in zip(inputs, *(m[n] for n in names))]
    return g15b.with_types(srcs, inputs, voted, m["12B"], TYPES) if plus else voted


def test_inputs():
    lines = Path(bea_test.TEST).read_text(encoding="utf-8").split("\n")
    lines = lines[:-1] if lines and not lines[-1] else lines
    return lines, [detok(s) for s in lines]


def main(test=False):
    table = {}
    for b in SETS:
        srcs, inputs = bench_inputs(b)
        m = members(b, inputs)
        for n in ("UL2", "LLaMA", "GECToR-2024"):  # each member alone, for the record
            table.setdefault(n, {})[b] = bench_score(b, srcs, inputs, m[n])
        for c in CANDIDATES:
            table.setdefault(c, {})[b] = bench_score(b, srcs, inputs, candidate(c, srcs, inputs, m))
    print(f"{'':<12}" + "".join(f"{b:>12}" for b in SETS))
    for n, r in table.items():
        print(f"{n:<12}" + "".join(f"{r[b]:>12.2f}" for b in SETS))
    best = max(CANDIDATES, key=lambda c: table[c]["bea19-dev"])
    ok = table[best]["bea19-dev"] >= BAR
    print(f"L6: {best} has the highest BEA dev, {table[best]['bea19-dev']:.2f}; " + (f"passes (>= {BAR})" if ok else f"fails (< {BAR}): nothing is uploaded, L2c stays"))
    if test and ok:
        lines, inputs = test_inputs()
        outs = candidate(best, lines, inputs, members("bea19-test", inputs))
        name = f"l6-{best.lower().replace('+', '-plus')}"
        Path(f"runs/{name}.bea19-test.progress.jsonl").write_text(
            "".join(json.dumps({"i": i, "out": o, "s": 0.0}, ensure_ascii=False) + "\n" for i, o in enumerate(outs)), encoding="utf-8", newline="\n")
        bea_test.main(["--model", name, "--raw"])


def check():
    """The teachers must have read tokenized(raw) of the very sentences voted on, or onto_raw would put answers in the wrong place."""
    read = {r["i"]: r["text"] for path in INPUTS for r in rows(path)}
    for b in (*SETS, "bea19-test"):
        inputs = test_inputs()[1] if b == "bea19-test" else bench_inputs(b)[1]
        bad = [k for k, t in enumerate(inputs) if read.get(f"{b}-{k}") != tokenized(t)]
        assert not bad, f"{b}: {len(bad)} sentences differ from what the teachers read, e.g. {bad[:3]}"
        print(f"{b}: {len(inputs)} sentences, all as the teachers read them")
    assert vote("She go home .", ["She goes home .", "She goes home .", "She go home ."], 2) == "She goes home ."
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main(test=sys.argv[1:] == ["test"])
