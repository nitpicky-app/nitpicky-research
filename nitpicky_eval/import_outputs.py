"""Bring model outputs made elsewhere into runs/, so baselines scores them without rerunning the model.

uv run --extra models python -m nitpicky_eval.import_outputs data/job-score/gec-t5-large-clang8.outputs.jsonl --model gec-t5-large-clang8
Then score each benchmark with baselines as usual; it finds every sentence already done.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from .baselines import BENCHMARKS, MODELS, detok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outputs")
    ap.add_argument("--model", required=True, choices=MODELS)
    args = ap.parse_args(argv)
    cfg = MODELS[args.model]
    by_bench = defaultdict(list)
    for line in Path(args.outputs).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        # The same post-processing the model would get if baselines had run it.
        by_bench[r["benchmark"]].append({"i": r["i"], "out": detok(r["out"]) if cfg.get("detok") else r["out"], "s": r["s"]})
    for bench, rows in by_bench.items():
        if bench not in BENCHMARKS:  # e.g. held-out W&I dev, scored on the machine that made it
            continue
        progress = Path("runs") / f"{args.model}.{bench}.progress.jsonl"
        if progress.exists():
            raise SystemExit(f"{progress} already exists; move it aside first so outputs aren't mixed.")
        progress.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(rows, key=lambda r: r["i"])), encoding="utf-8", newline="\n")
        print(f"{bench}: {len(rows)} outputs -> {progress}")


if __name__ == "__main__":
    main()
