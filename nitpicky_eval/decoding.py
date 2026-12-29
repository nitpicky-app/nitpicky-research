"""Can a trained model catch more errors just by decoding differently? No retraining.

Iterative: feed each changed output back in until nothing changes.
Copy bias: where the model would copy the next source word, take its second choice if that's at least this likely.

uv run --extra models python -m nitpicky_eval.decoding --model nitpicky-rewrite-best --gguf data/models/nitpicky-rewrite-best.Q8_0.gguf
"""
import argparse
import json
import math
import shutil
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nitpicky_model.edits import PROMPTS

from .baselines import BENCHMARKS, detok
from .grammar import annotate, read_m2, score

PORT = 8946
BASE = f"http://127.0.0.1:{PORT}"
PARALLEL = 4
PASSES = 3
BIASES = (0.05, 0.1, 0.2, 0.3)
SWEEP_EVERY = 4  # the bias sweep is slow, and BEA's file runs from beginner to advanced, so sample across it
WINDOW = 4  # how far ahead a word can match after a skipped one


def post(route, body):
    request = urllib.request.Request(BASE + route, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as reply:
        return json.load(reply)


def next_source_index(chosen, source, at):
    """Where the source continues after the model wrote `chosen`: past it if it's nearby, or else one word on."""
    for i in range(at, min(at + WINDOW, len(source))):
        if source[i] == chosen:
            return i + 1
    return at + 1


def greedy(text):
    return post("/completion", {"prompt": PROMPTS["rewrite"].format(text), "temperature": 0, "top_k": 1, "repeat_penalty": 1.0,
                                "n_predict": max(64, len(text)), "stop": ["\n"]})["content"]


def biased(text, bias):
    """Greedy, one token at a time, except that copying loses to a second choice at least `bias` likely."""
    source = post("/tokenize", {"content": f" {text}"})["tokens"]
    ids = post("/tokenize", {"content": PROMPTS["rewrite"].format(text)})["tokens"]
    written, at = [], 0
    for _ in range(max(64, len(text))):
        step = post("/completion", {"prompt": ids + written, "n_predict": 1, "temperature": 0, "repeat_penalty": 1.0, "n_probs": 2})
        probabilities = step["completion_probabilities"]
        if not probabilities:  # the model ended the text
            break
        top = probabilities[0]["top_logprobs"]
        chosen = top[0]
        if step.get("stop_type") == "eos" or "\n" in chosen["token"]:
            break
        # A second choice that ends the text would only cut the sentence short.
        if len(top) > 1 and at < len(source) and chosen["id"] == source[at] and math.exp(top[1]["logprob"]) >= bias \
                and "\n" not in top[1]["token"] and not top[1]["token"].startswith("<|"):
            chosen = top[1]
        written.append(chosen["id"])
        at = next_source_index(chosen["id"], source, at)
    return post("/detokenize", {"tokens": written})["content"] if written else ""


def report(name, inputs, outputs, ref, srcs, clean, out_dir):
    hyps = [" ".join(o.split()) for o in outputs]
    m2 = out_dir / f"{name}.m2"
    tokens = annotate(srcs, hyps, m2, False, inputs)
    result = score(m2, ref, "-cs")
    changed = [t != s for t, s in zip(tokens, srcs)]
    clean_changed = sum(c for c, k in zip(changed, clean) if k)
    row = {"name": name, "f0.5": result["f0.5"], "precision": result["precision"], "recall": result["recall"],
           "clean_changed": clean_changed / max(1, sum(clean)), "sentences_changed": sum(changed) / len(changed)}
    print(json.dumps(row), flush=True)
    return row


def subset_m2(ref, every, out):
    blocks = Path(ref).read_text(encoding="utf-8").strip().split("\n\n")
    out.write_text("\n\n".join(blocks[::every]) + "\n\n", encoding="utf-8", newline="\n")
    return out


def bench_rows(ref):
    srcs, clean = read_m2(ref)
    raw = Path(ref).with_suffix(".raw.txt")
    inputs = raw.read_text(encoding="utf-8").splitlines() if raw.exists() else [detok(s) for s in srcs]
    return inputs, srcs, clean


def iterate(pool, model, bench, out_dir):
    """The saved greedy run is pass 1, and later passes only need the sentences that changed."""
    ref = BENCHMARKS[bench]
    inputs, srcs, clean = bench_rows(ref)
    saved = {r["i"]: r["out"] for r in map(json.loads, open(f"runs/{model}.{bench}.progress.jsonl", encoding="utf-8"))}
    current = [saved[i].strip() for i in range(len(inputs))]
    report(f"{model}.{bench}.pass1", inputs, current, ref, srcs, clean, out_dir)
    for n in range(2, PASSES + 1):
        todo = [i for i in range(len(inputs)) if " ".join(current[i].split()) != " ".join((inputs[i] if n == 2 else before[i]).split())]
        before = list(current)
        print(f"pass {n}: {len(todo)} sentences", flush=True)
        for i, out in zip(todo, pool.map(lambda i: greedy(before[i]).strip(), todo)):
            current[i] = out
        report(f"{model}.{bench}.pass{n}", inputs, current, ref, srcs, clean, out_dir)


def sweep(pool, model, bench, every, out_dir):
    ref = subset_m2(BENCHMARKS[bench], every, out_dir / f"{bench}.every{every}.m2")
    srcs, clean = read_m2(ref)
    all_inputs, *_ = bench_rows(BENCHMARKS[bench])
    inputs = all_inputs[::every]
    for bias in BIASES:
        began = time.time()
        outputs = list(pool.map(lambda text: biased(text, bias).strip(), inputs))
        name = f"{model}.{bench}.every{every}.bias{bias}"
        (out_dir / f"{name}.txt").write_text("\n".join(" ".join(o.split()) for o in outputs) + "\n", encoding="utf-8", newline="\n")
        report(name, inputs, outputs, ref, srcs, clean, out_dir)
        print(f"  {(time.time() - began) / len(inputs):.2f} s a sentence with {PARALLEL} at once", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="name of a saved run in runs/")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--skip-sweep", action="store_true")
    args = ap.parse_args()
    out_dir = Path("runs/decoding")
    out_dir.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen([shutil.which("llama-server"), "-m", args.gguf, "--port", str(PORT), "-t", "12", "--device", "none", "--parallel", str(PARALLEL), "-c", str(2048 * PARALLEL)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(f"{BASE}/health", timeout=5)
                break
            except OSError:
                time.sleep(1)
        with ThreadPoolExecutor(PARALLEL) as pool:
            for bench in ("bea19-dev", "voice", "conll14"):
                iterate(pool, args.model, bench, out_dir)
            if not args.skip_sweep:
                # Tuned on BEA dev and the voice test. CoNLL-2014 stays out of the choice.
                sweep(pool, args.model, "bea19-dev", SWEEP_EVERY, out_dir)
                sweep(pool, args.model, "voice", 1, out_dir)
    finally:
        server.kill()


if __name__ == "__main__":
    main()
