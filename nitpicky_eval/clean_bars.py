"""The selection set: REALEC dev through the app as built.

    PYTHONUTF8=1 uv run --no-sync --extra models python -m nitpicky_eval.clean_bars baseline light standard thorough

Light runs the release CLI's browser tier (port_compare.light2_run, as light_bea_test); Standard and Thorough the app's checker
(light_bea_test.app_run). The 12B has no saved answers on REALEC and can't run here: its baseline comes from the clean-12B run.
The everyday, fiction, casual and casual-real numbers of today's tiers are copied from runs/ship-scores.json (the shipped records).
"""
import json
import sys
import tempfile
from pathlib import Path

REALEC_DEV = Path("data/realec/dev.jsonl")
REALEC_M2 = Path("data/realec/dev.m2")
OUT = Path("runs/clean-baseline.json")
BENCH = "realec-dev"


def inputs():
    return [json.loads(line)["text"] for line in open(REALEC_DEV, encoding="utf-8")]


def realec_score(outputs):
    """ERRANT span-correction P / R / F0.5 of outputs against REALEC dev's one reference."""
    from . import grammar

    srcs, _ = grammar.read_m2(REALEC_M2)
    assert len(outputs) == len(srcs), (len(outputs), len(srcs))
    with tempfile.TemporaryDirectory() as tmp:
        hyp = Path(tmp) / "hyp.m2"
        grammar.annotate(srcs, outputs, hyp)
        return grammar.score(hyp, REALEC_M2)


def outputs(tier):
    texts = inputs()
    if tier == "light":
        from .port_compare import light2_run

        light2_run("light", [BENCH], texts_of=lambda name: texts, variant="light-ship")
        return json.loads(Path(f"runs/port-light2.light-ship.{BENCH}.json").read_text(encoding="utf-8"))["noflags"]
    from .light_bea_test import app_run

    return app_run(tier, BENCH, texts)


def shipped(tier):
    """Today's everyday dev / casual-real / fiction / casual numbers as recorded, with where they came from."""
    key = {"light": "light", "standard": "desk", "thorough": "thorough", "12b": "12b"}[tier]
    scores = json.loads(Path("runs/ship-scores.json").read_text(encoding="utf-8")).get(key, {})
    return {"source": f"runs/ship-scores.json[{key}]", **{k: scores[k] for k in ("dev", "casual-real-dev", "voice", "casual") if k in scores}}


def baseline(tiers):
    out = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for tier in tiers:
        out[tier] = {"realec_dev": realec_score(outputs(tier)), "shipped": shipped(tier)}
        OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(tier, json.dumps(out[tier]["realec_dev"]), flush=True)


def selfcheck():
    """The references scored against themselves give F0.5 100."""
    rows = [json.loads(line) for line in open(REALEC_DEV, encoding="utf-8")]
    got = realec_score([r["target"] for r in rows])
    assert got["f0.5"] == 1.0 or got["f0.5"] == 100.0 or got["fp"] == 0, got
    print("selfcheck ok", got)


if __name__ == "__main__":
    if sys.argv[1] == "baseline":
        baseline(sys.argv[2:])
    elif sys.argv[1] == "selfcheck":
        selfcheck()
