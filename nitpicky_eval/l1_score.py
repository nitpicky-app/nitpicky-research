"""Import an LLM run's outputs, score the six tuning sets with the voice filter, and print them next to G22 (epoch 1).

uv run --no-sync python -m nitpicky_eval.l1_score bakeoff data/job-llm/out
Imports <out>/Qwen3.5-9B-Base.outputs.jsonl and <out>/gemma-4-12B.outputs.jsonl (whichever exist) as llm-<run>-<name>, scores each set
once, and prints F0.5 per set, the mean the rule decides on (cweb-tune, gmeg-wiki-dev, bea19-dev) and the fiction/casual style changes.
"""
import json
import sys
from pathlib import Path

from . import baselines, import_outputs

SETS = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev", "conll14", "voice", "casual")
RULE = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev")
FILES = {"qwen35-9b": "Qwen3.5-9B-Base", "gemma4-12b": "gemma-4-12B"}


def row(model):
    reports = {b: json.loads(Path(f"runs/{model}.{b}.filtered.json").read_text(encoding="utf-8")) for b in SETS}
    f = {b: reports[b]["correction"]["f0.5"] * 100 for b in SETS if b not in ("voice", "casual")}
    style = {b: reports[b]["voice"]["sentences_changed_beyond_commas"] * 100 for b in ("voice", "casual")}
    return f, sum(f[b] for b in RULE) / len(RULE), style


def main(run, out):
    models = ["gector-ft-debertalarge-g22-e1"]
    for name, file in FILES.items():
        path = Path(out) / f"{file}.outputs.jsonl"
        if not path.exists():
            continue
        model = f"llm-{run}-{name}"
        if not Path(f"runs/{model}.bea19-dev.progress.jsonl").exists():
            import_outputs.main([str(path), "--model", model])
        for bench in SETS:
            if not Path(f"runs/{model}.{bench}.filtered.json").exists():
                baselines.main(["--model", model, "--benchmark", bench, "--filter"])
        models.append(model)
    print(f"{'model':<32}" + "".join(f"{b:>15}" for b in SETS[:4]) + f"{'rule mean':>11}{'fiction':>9}{'casual':>8}")
    for model in models:
        f, mean, style = row(model)
        print(f"{model:<32}" + "".join(f"{f[b]:>15.2f}" for b in SETS[:4]) + f"{mean:>11.2f}{style['voice']:>8.1f}%{style['casual']:>7.1f}%")


def bea_test(outputs, model, nohyphen=False):
    """The export run's BEA-2019 test corrections -> runs/<model>.bea19-test.progress.jsonl, then bea_test writes the submission zip.
    nohyphen (L1b): the voice-filtered correction with hyphen joins dropped is what bea_test receives (its filters leave it as it is)."""
    from nitpicky_model.edits import apply_edits, suggestions

    from . import bea_test as bt
    from .baselines import detok
    from .l1b import without_joins
    rows = [json.loads(line) for line in Path(outputs).read_text(encoding="utf-8").splitlines()]
    rows = sorted((r for r in rows if r["benchmark"] == "bea19-test"), key=lambda r: r["i"])
    assert [r["i"] for r in rows] == list(range(4477)), "not the full BEA-2019 test"
    if nohyphen:
        lines = Path(bt.TEST).read_text(encoding="utf-8").split("\n")
        srcs = [detok(s) for s in lines[:4477]]
        rows = [{**r, "out": without_joins(src, apply_edits(src, suggestions(src, r["out"])))} for r, src in zip(rows, srcs)]
    progress = Path(f"runs/{model}.bea19-test.progress.jsonl")
    progress.write_text("".join(json.dumps({"i": r["i"], "out": r["out"], "s": r["s"]}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    bt.main(["--model", model])


if __name__ == "__main__":
    if sys.argv[1] == "beatest":  # l1_score beatest <outputs.jsonl> <model> [nohyphen]
        bea_test(sys.argv[2], sys.argv[3], nohyphen=sys.argv[4:] == ["nohyphen"])
    else:
        main(*sys.argv[1:3])
