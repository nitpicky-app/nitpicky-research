"""Ask the vLLM server (localhost:8000) one item at a time, write answer files.

  python remote_oj1.py JOB.json
JOB.json: {"model", "items": path of [{qid, original, rewrite}], "template", "question", "setups": {"S": text, "T": text},
           "runs": {"1": {"temperature": 0, "seed": null}, "2": {"temperature": 0.7, "seed": 1}}, "out": "prefix"}
Writes OUT-{setup}{run}.json ({qid: "same" | "changed: ..."}) and OUT-raw.jsonl. A file is written only when every item parsed (3 retries,
temperature 0.7, new seeds); otherwise OUT-{setup}{run}.incomplete.json and the exit code is 1. Stdlib only.
"""
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8000/v1/chat/completions"


def parse(text):
    """The first line, lower-cased, must start with 'same' or 'changed'; decoration around it (markdown, quotes) is ignored."""
    line = (text or "").strip().splitlines()[0].strip().strip("*`\"' ") if (text or "").strip() else ""
    low = line.lower()
    if low.startswith("same"):
        return "same"
    if low.startswith("changed"):
        rest = line[len("changed"):].lstrip(": ").strip()
        return "changed: " + (rest or "(no reason given)")
    return None


def ask(job, prompt, temperature, seed):
    body = {"model": job["model"], "messages": [{"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False}}
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"]
        except Exception as error:  # a busy server: wait and ask again
            last = error
            time.sleep(2 + attempt * 3)
    raise last


def main(path):
    job = json.load(open(path, encoding="utf-8"))
    items = json.load(open(job["items"], encoding="utf-8"))
    raw = open(job["out"] + "-raw.jsonl", "a", encoding="utf-8")
    lock = threading.Lock()
    failed_any = False
    for sname, setup in job["setups"].items():
        for rname, run in job["runs"].items():
            t0 = time.time()
            bad = []

            def one(it):
                prompt = job["template"].format(question=job["question"], setup=setup, original=it["original"], rewrite=it["rewrite"])
                temperature, seed, tries = run["temperature"], run["seed"], []
                for attempt in range(4):  # the first try as registered, then 3 retries at T 0.7 with new seeds
                    text = ask(job, prompt, temperature, seed)
                    got = parse(text)
                    tries.append(text)
                    if got:
                        break
                    temperature, seed = 0.7, 1000 + attempt
                with lock:
                    raw.write(json.dumps({"run": sname + rname, "qid": it["qid"], "tries": tries}, ensure_ascii=False) + "\n")
                return it["qid"], got
            with ThreadPoolExecutor(64) as pool:
                results = list(pool.map(one, items))
            raw.flush()
            ans = {q: a for q, a in results if a}
            bad = [q for q, a in results if not a]
            name = f"{job['out']}-{sname}{rname}"
            if bad:
                failed_any = True
                json.dump({"unparsed": bad, "answers": ans}, open(name + ".incomplete.json", "w"))
            else:
                json.dump(ans, open(name + ".json", "w"), ensure_ascii=False)
            print(f"{name}: {len(items)} items, {len(bad)} unparsed, {sum(a.startswith('changed') for a in ans.values())} changed, {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if failed_any else 0)


if __name__ == "__main__":
    main(sys.argv[1])
