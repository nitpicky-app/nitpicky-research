"""Does llama.cpp's n-gram prompt lookup make the 12B GGUF faster on this laptop with the same output?

A correction mostly copies its input, so drafting tokens from the prompt (--spec-type ngram-simple) should be accepted often. Same
sentences, one at a time (as the desktop app would ask), CPU only (--device none, 12 threads), greedy, each setup in its own server.
Rule: adopted if every output is identical to the plain setup's and it is at least 1.5x faster in total.

uv run --no-sync python -m nitpicky_eval.l8_speed       -> runs/l8-speed.json
"""
import json
import random
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from nitpicky_model.edits import PROMPTS

GGUF = "data/models/nitpicky-grammar-12b.Q4_K_M.gguf"
PORT = 8093
SETUPS = {"plain": [], "ngram": ["--spec-type", "ngram-simple"],
          "ngram-8": ["--spec-type", "ngram-simple", "--spec-draft-n-max", "8"],
          "ngram-16": ["--spec-type", "ngram-simple", "--spec-draft-n-max", "16"]}


def sentences(seed=8, n=(100, 50)):
    pick = lambda name, k: random.Random(seed).sample(Path(f"runs/llm-probe-gemma4-12b.{name}.input.txt").read_text(encoding="utf-8").splitlines(), k)
    return pick("cweb-tune", n[0]) + pick("voice", n[1])


# Round 2 (the defaults gave 1.16x: drafting waits for a 12-token match): lookup length tuned on 50 OTHER sentences (seed 9), then the
# best setup confirmed on the round-1 150 against plain, both measured again in the same session.
TUNE = {"plain": [], **{f"n{n}-m16": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", str(n), "--spec-ngram-simple-size-m", "16"]
                        for n in (2, 3, 4)}}


def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)


def run(extra, texts, gguf=GGUF, prompt="rewrite"):
    """prompt: a key of nitpicky_model.edits.PROMPTS (RW5 times the rewriter student with "voice-rewrite")."""
    server = subprocess.Popen([shutil.which("llama-server"), "-m", gguf, "--port", str(PORT), "-t", "12", "--device", "none",
                               "--parallel", "1", "-c", "2048", *extra], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
                break
            except OSError:
                if server.poll() is not None:
                    raise SystemExit(f"llama-server exited with code {server.returncode} for {extra}")
                time.sleep(1)
        ask = lambda t: post({"prompt": PROMPTS[prompt].format(t), "n_predict": max(64, len(t)), "stop": ["\n"],
                              "temperature": 0, "top_k": 1, "repeat_penalty": 1.0})["content"].strip()
        ask(texts[0]), ask(texts[1])  # warm-up, not timed
        outs, seconds = [], []
        for t in texts:
            began = time.perf_counter()
            outs.append(ask(t))
            seconds.append(time.perf_counter() - began)
        return outs, seconds
    finally:
        server.kill()


def main(setups=SETUPS, texts=None, out="runs/l8-speed.json"):
    texts = texts or sentences()
    res = {}
    for name, extra in setups.items():
        outs, secs = run(extra, texts)
        res[name] = {"outs": outs, "seconds": secs}
        same = sum(a == b for a, b in zip(outs, res["plain"]["outs"]))
        print(f"{name:<9} {sum(secs):7.1f} s for {len(texts)} sentences ({sum(secs) / len(texts):.2f} s each), "
              f"{res['plain'] and sum(res['plain']['seconds']) / sum(secs):.2f}x, identical to plain: {same}/{len(texts)}", flush=True)
    Path(out).write_text(json.dumps({"texts": texts, **res}, ensure_ascii=False), encoding="utf-8")
    return res


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["tune"]:
        main(TUNE, sentences(9, (35, 15)), "runs/l8-tune.json")
    elif sys.argv[1:2] == ["confirm"]:  # confirm <setup name from TUNE>
        main({"plain": [], sys.argv[2]: TUNE[sys.argv[2]]}, None, "runs/l8-confirm.json")
    else:
        main()
