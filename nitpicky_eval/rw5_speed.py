"""RW5 S1: prompt lookup for the rewriter student. Lookup length tuned on 60 dev passages, the best confirmed on the 200 test
passages against plain, one passage at a time (nitpicky_eval/l8_speed.py's setup: CPU, 12 threads, greedy, one server per setup).

uv run --no-sync python -m nitpicky_eval.rw5_speed tune      -> runs/rw5-tune.json
uv run --no-sync python -m nitpicky_eval.rw5_speed confirm NAME
"""
import json
import random
import sys
from pathlib import Path

from .l8_speed import TUNE, run

GGUF = "data/models/nitpicky-rewriter-1.7b.Q8_0.gguf"


def passages(kind):
    if kind == "dev":
        rows = [json.loads(l) for l in open("data/job-llm/rw2/inputs.jsonl", encoding="utf-8")]
        return random.Random(5).sample([r["text"] for r in rows if r["split"] == "dev"], 60)
    return [json.loads(l)["text"] for l in open("eval_sets/rewrite_test.jsonl", encoding="utf-8")]


def compare(setups, texts, out):
    res = {}
    for name, extra in setups.items():
        outs, secs = run(extra, texts, gguf=GGUF, prompt="voice-rewrite")
        res[name] = {"outs": outs, "seconds": secs}
        same = sum(a == b for a, b in zip(outs, res["plain"]["outs"]))
        print(f"{name:<8} {sum(secs):7.1f} s for {len(texts)} passages ({sum(secs) / len(texts):.2f} s each), "
              f"{sum(res['plain']['seconds']) / sum(secs):.2f}x, identical to plain: {same}/{len(texts)}", flush=True)
    Path(out).write_text(json.dumps({"texts": texts, **res}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        compare(TUNE, passages("dev"), "runs/rw5-tune.json")
    else:
        compare({"plain": [], sys.argv[2]: TUNE[sys.argv[2]]}, passages("test"), "runs/rw5-confirm.json")
