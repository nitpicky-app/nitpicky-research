"""Import the two stage-2 arms (and their second passes), score them with no filters, and apply the L5 rule written
before any score.

uv run --no-sync python -m nitpicky_eval.l5_score data/job-llm/out-l5 > runs/l5.txt
"""
import json
import sys
from pathlib import Path

from . import baselines, import_outputs

BASE = "llm-probe-gemma4-12b"
SETS = ("bea19-dev", "cweb-tune", "gmeg-wiki-dev", "conll14", "voice", "casual")
PASS2 = ("bea19-dev", "cweb-tune", "voice", "casual")  # the sets the run corrected twice
RULE = ("bea19-dev", "cweb-tune", "gmeg-wiki-dev")


def scores(model, sets=SETS, filtered=False):
    out = {}
    for b in sets:
        r = json.loads(Path(f"runs/{model}.{b}{'.filtered' if filtered else ''}.json").read_text(encoding="utf-8"))
        out[b] = r["voice"]["sentences_changed_beyond_commas"] * 100 if b in ("voice", "casual") else r["correction"]["f0.5"] * 100
    return out


def passes(arm, base):
    """The replacement bar: BEA dev >= the probe's + 1.0 and CWEB-tune >= the probe's - 0.5 (no filters)."""
    return arm["bea19-dev"] >= base["bea19-dev"] + 1.0 and arm["cweb-tune"] >= base["cweb-tune"] - 0.5


def two_pass_ok(one, two):
    """Correcting twice is adopted only if BEA dev +0.5 or more, CWEB-tune -0.5 or better, fiction and casual +0.3 points or less."""
    return (two["bea19-dev"] >= one["bea19-dev"] + 0.5 and two["cweb-tune"] >= one["cweb-tune"] - 0.5
            and two["voice"] <= one["voice"] + 0.3 and two["casual"] <= one["casual"] + 0.3)


def winner(rows, base):
    """The passing arm with the highest mean of BEA dev, CWEB-tune and GMEG; None if none passes."""
    ok = [n for n, r in rows.items() if passes(r, base)]
    return max(ok, key=lambda n: sum(rows[n][b] for b in RULE)) if ok else None


def ensure(model, path, sets, filtered=False):
    if not Path(f"runs/{model}.{sets[0]}.progress.jsonl").exists():
        import_outputs.main([str(path), "--model", model])
    for b in sets:
        if not Path(f"runs/{model}.{b}{'.filtered' if filtered else ''}.json").exists():
            baselines.main(["--model", model, "--benchmark", b, *(["--filter"] if filtered else [])])


def main(out):
    out = Path(out)
    rows, two = {BASE: scores(BASE)}, {}
    for arm in ("s2a", "s2b"):
        model = f"llm-{arm}-gemma4-12b"
        if not (out / f"gemma-4-12B-{arm}.outputs.jsonl").exists():
            print(f"{arm}: no outputs")
            continue
        ensure(model, out / f"gemma-4-12B-{arm}.outputs.jsonl", SETS)
        rows[model] = scores(model)
        if (out / f"gemma-4-12B-{arm}.pass2.outputs.jsonl").exists():
            ensure(f"{model[:-11]}-pass2-gemma4-12b", out / f"gemma-4-12B-{arm}.pass2.outputs.jsonl", PASS2)
            two[model] = scores(f"{model[:-11]}-pass2-gemma4-12b", PASS2)
    print(f"{'model':<26}" + "".join(f"{b:>14}" for b in SETS[:4]) + f"{'mean':>8}{'fiction':>9}{'casual':>8}  pass")
    for n, r in rows.items():
        print(f"{n:<26}" + "".join(f"{r[b]:>14.2f}" for b in SETS[:4]) + f"{sum(r[b] for b in RULE) / 3:>8.2f}{r['voice']:>8.1f}%"
              f"{r['casual']:>7.1f}%  {'' if n == BASE else passes(r, rows[BASE])}")
    for n, r in two.items():
        print(f"{n} corrected twice: BEA dev {r['bea19-dev']:.2f}, CWEB {r['cweb-tune']:.2f}, fiction {r['voice']:.1f}%, casual "
              f"{r['casual']:.1f}%; adopted: {two_pass_ok(rows[n], r)}")
    base = rows.pop(BASE)
    w = winner(rows, base)
    print(f"L5 winner: {w}" if w else "L5: no arm passes; the 12B probe stays")
    if w:  # the voice version: both filters (voice, then hyphen joins, as l1b scores the probe), L1's style bars
        from . import l1b
        ensure(w, out / "unused", SETS, filtered=True)
        l1b.main(w)
        print("voice-version bars: fiction <= 2.9%, casual <= 2.4%")


def test():
    base = {"bea19-dev": 60.01, "cweb-tune": 60.58, "gmeg-wiki-dev": 64.6}
    a = {"bea19-dev": 61.01, "cweb-tune": 60.08, "gmeg-wiki-dev": 60.0}
    b = {"bea19-dev": 61.5, "cweb-tune": 61.0, "gmeg-wiki-dev": 65.0}
    assert passes(a, base) and not passes({**a, "bea19-dev": 61.0}, base) and not passes({**a, "cweb-tune": 60.07}, base)
    assert winner({"a": a, "b": b}, base) == "b" and winner({"a": {**a, "cweb-tune": 50}}, base) is None
    one = {"bea19-dev": 61.0, "cweb-tune": 60.0, "voice": 2.0, "casual": 2.0}
    assert two_pass_ok(one, {"bea19-dev": 61.5, "cweb-tune": 59.5, "voice": 2.3, "casual": 2.3})
    assert not two_pass_ok(one, {"bea19-dev": 61.4, "cweb-tune": 60.0, "voice": 2.0, "casual": 2.0})
    assert not two_pass_ok(one, {"bea19-dev": 62.0, "cweb-tune": 60.0, "voice": 2.4, "casual": 2.0})
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else main(sys.argv[1])
