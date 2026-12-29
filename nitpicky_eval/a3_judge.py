"""A3 (the GPU machine round 2's variant) against RS2b the way the app rewrites: four tries, the gate, the picking rule; then the blind meaning check.
Rule and setup: our notes.

  LLAMA_SERVER=data/llama-b12855/llama-server.exe uv run --no-sync --extra models python -m nitpicky_eval.a3_judge decode     -> runs/rv/a3-<system>.<try>.jsonl (resumable)
  uv run --no-sync --extra models python -m nitpicky_eval.a3_judge build      data/rv/a3-real{,-strict}.json, a3-real-map.json (the map isn't for the judges)
  uv run --no-sync --extra models python -m nitpicky_eval.a3_judge tally sonnet=a.json,b.json strict=c.json,d.json    -> runs/rv/a3-tally.json
"""
import json
import random
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import fdpo_judge as F
from . import rv, rv25

DEV, SEED, N = Path("data/rv/fdpo3-dev.jsonl"), 61, 300
MODELS = {"RS2b": "data/models/nitpicky-rewriter-2b-rs2b.Q8_0.gguf", "A": "data/models/nitpicky-rewriter-2b-a3.Q8_0.gguf"}  # "A" = A3: fdpo_judge's name for the new one
TRIES = ("first", "s14", "s15", "s16")
F.FILE, F.STRICT, F.MAP, F.TALLY = Path("data/rv/a3-real.json"), Path("data/rv/a3-real-strict.json"), Path("data/rv/a3-real-map.json"), rv.RUNS / "a3-tally.json"


def passages():
    data = {r["id"]: r for r in map(json.loads, DEV.read_text(encoding="utf-8").splitlines())}
    return {i: data[i] for i in random.Random(SEED).sample(sorted(data), N)}


def saved(system, key):
    p = rv.RUNS / f"a3-{system}.{key}.jsonl"
    return p, {r["id"]: r["out"] for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())} if p.exists() else {}


def decode():
    from nitpicky_model.edits import PROMPTS
    PROMPTS["voice-rewrite-mid"] = "Change: mid\n" + PROMPTS["voice-rewrite"]
    data = passages()
    for system, path in MODELS.items():
        cfg = {"kind": "gguf", "path": path, "format": "voice-rewrite-mid"}
        todo = [(i, k) for k in TRIES for i in data if i not in saved(system, k)[1]]

        def one(task):
            i, k = task
            return i, k, (rv.ask_banned(post, cfg, data[i]["text"])[0] if k == "first" else rv.ask(post, cfg, data[i]["text"], rv.sampling(cfg, k)))
        if todo:
            with rv.serve(path) as post, ThreadPoolExecutor(4) as pool:
                for n, (i, k, out) in enumerate(pool.map(one, todo), 1):
                    with open(saved(system, k)[0], "a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps({"id": i, "out": out}, ensure_ascii=False) + "\n")
                    if n % 100 == 0:
                        print(system, n, "of", len(todo), flush=True)
    print("DECODED")


def shown():
    """{system: {id: (rewrite, passes the app's gate)}}, quotes put back in every try of both."""
    from training.gates import restore_quotes
    data, out = passages(), {}
    for s in MODELS:
        runs = [saved(s, k)[1] for k in TRIES]
        assert all(set(r) == set(data) for r in runs), s
        out[s] = {}
        for i, r in data.items():
            pick = rv.mbr_pick(r["text"], [restore_quotes(r["text"], run[i].strip()) for run in runs])
            out[s][i] = (pick, rv.passes(r["text"], pick))
    return data, out


def build():
    data, outs = shown()
    items, amap = F.make(data, outs, seed=SEED, n=N)
    for path, ask in ((F.FILE, rv25.JUDGE_ASK), (F.STRICT, F.STRICT_ASK)):
        path.write_text(json.dumps({"question": ask, "items": items}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    F.MAP.write_text(json.dumps(amap, indent=1) + "\n", encoding="utf-8")
    for s in MODELS:
        ok = [(data[i]["text"], o) for i, (o, p) in outs[s].items() if p]
        print(s, f"shown {len(ok)} of {len(data)}, words changed {statistics.mean(rv.changed(a, b) for a, b in ok):.3f}, with a slip flag {sum(bool(rv.slip_flags(a, b)) for a, b in ok)}")
    print(len(items), "items")


if __name__ == "__main__":
    {"decode": decode, "build": build, "tally": F.tally}[sys.argv[1]](*sys.argv[2:])
