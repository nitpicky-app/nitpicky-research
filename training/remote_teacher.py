"""Each teacher in turn behind `vllm serve`, 1 greedy answer and 4 samples (T 0.7) per sentence.

  python3 remote_teacher.py JOB.json
JOB.json: {"models": [{"name", "repo", "serve": [extra vllm args], "body": {extra request fields}}], "messages": [few-shot chat turns],
           "items": path of [{"id", "text"}], "out": dir, "gate_rate": 5, "gate_seconds": 600, "samples": 4}
Writes OUT/NAME.jsonl ({"id", "greedy", "samples"}) and OUT/NAME.done ({"rate", "seconds", "dropped"}). A teacher under gate_rate
sentences a second after gate_seconds is stopped there (dropped). Each model's download is deleted before the next. Stdlib only.
A model with "prompt" (a template with {} for the sentence) is our own trained corrector: raw completions, one greedy answer, and
"lp" ([written piece, log probability] pairs) for the edit-confidence cutoff, unless the model says "lp": false.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8000/v1/chat/completions"
VLLM = "/workspace/venv/bin/vllm"


def post(body, url=URL):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=600))["choices"]
        except Exception as error:  # a busy server: wait and ask again
            last = error
            time.sleep(2 + attempt * 3)
    raise last


def first_line(text):
    return next((l.strip() for l in (text or "").splitlines() if l.strip()), "")


def corrections(model, items, ask=post):
    """Our own corrector's answers to a few sentences in one request: [{"id", "greedy", "lp"}]."""
    choices = ask({"model": "t", "prompt": [model["prompt"].format(it["text"]) for it in items], "temperature": 0, "max_tokens": 200,
                   "stop": ["\n"], **({"logprobs": 0} if model.get("lp", True) else {})}, URL.replace("chat/", ""))
    return [{"id": items[c["index"]]["id"], "greedy": first_line(c["text"]),
             **({"lp": [[t, round(p, 4)] for t, p in zip(c["logprobs"]["tokens"], c["logprobs"]["token_logprobs"])]} if c.get("logprobs") else {})}
            for c in choices]


def serve(model, log):
    proc = subprocess.Popen([VLLM, "serve", model["repo"], "--served-model-name", "t", "--port", "8000", "--max-model-len", "2048",
                             "--gpu-memory-utilization", "0.92", "--max-num-seqs", "128", *model.get("serve", [])], stdout=log, stderr=subprocess.STDOUT)
    for _ in range(720):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5)
            return proc
        except Exception:
            if proc.poll() is not None:
                raise RuntimeError(f"{model['name']}: server exited {proc.returncode}")
            time.sleep(5)
    proc.kill()
    raise RuntimeError(f"{model['name']}: server not ready in 60 min")


def run(job, model, items):
    out = open(os.path.join(job["out"], model["name"] + ".jsonl"), "a", encoding="utf-8")
    lock, t0, done, stop = threading.Lock(), time.time(), [0], threading.Event()
    base = {"model": "t", "max_tokens": 256, **model.get("body", {})}

    def one(it):
        if stop.is_set():
            return
        messages = job["messages"] + [{"role": "user", "content": it["text"]}]
        greedy = post({**base, "messages": messages, "temperature": 0})
        samples = post({**base, "messages": messages, "temperature": 0.7, "n": job["samples"], "seed": 1})
        row = {"id": it["id"], "greedy": first_line(greedy[0]["message"]["content"]), "samples": [first_line(c["message"]["content"]) for c in samples]}
        with lock:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[0] += 1
            spent = time.time() - t0
            if spent > job["gate_seconds"] and done[0] / spent < job["gate_rate"]:
                stop.set()

    def few(chunk):
        rows = corrections(model, chunk)
        with lock:
            out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            done[0] += len(rows)
    with ThreadPoolExecutor(64) as pool:
        list(pool.map(few, [items[k:k + 16] for k in range(0, len(items), 16)]) if model.get("prompt") else pool.map(one, items))
    out.close()
    spent = time.time() - t0
    return {"rate": round(done[0] / spent, 2), "seconds": round(spent), "done": done[0], "dropped": stop.is_set()}


def main(path):
    job = json.load(open(path, encoding="utf-8"))
    items = json.load(open(job["items"], encoding="utf-8"))
    os.makedirs(job["out"], exist_ok=True)
    for model in job["models"]:
        if os.path.exists(os.path.join(job["out"], model["name"] + ".done")):
            continue
        with open(os.path.join(job["out"], model["name"] + ".server.log"), "w") as log:
            proc = serve(model, log)
            try:
                result = run(job, model, items)
            finally:
                proc.terminate()
                proc.wait(60)
        json.dump(result, open(os.path.join(job["out"], model["name"] + ".done"), "w"))
        print(model["name"], result, flush=True)
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub/models--" + model["repo"].replace("/", "--")), ignore_errors=True)
    open(os.path.join(job["out"], "ALL.done"), "w").close()


if __name__ == "__main__":
    main(sys.argv[1])
