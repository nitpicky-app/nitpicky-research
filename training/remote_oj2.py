"""One greedy forward per item and setup against the vLLM server (localhost:8000), p(changed) from the first token's top-20 logprobs.

  python3 remote_oj2.py JOB.json     (JOB.json as OJ1's: model, items, template, question, setups, out)
Writes OUT-{setup}-p.json {qid: {"p": p(changed) or null, "pc": .., "ps": .., "text": greedy full answer or null}}. p is null when neither word is among the top 20 first tokens;
then "text" holds the greedy full answer (parsed as in OJ1), and an unparseable one stops the run. Stdlib only.
"""
import json
import math
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from remote_oj1 import ask, parse

URL = "http://127.0.0.1:8000/v1/chat/completions"


def mass(top):
    """pc, ps: summed probability of the top tokens that are a prefix (>= 2 characters, stripped, lower-cased) of 'changed' / of 'same'."""
    pc = ps = 0.0
    for t in top:
        w = t["token"].strip().lower()
        if len(w) >= 2 and "changed".startswith(w):
            pc += math.exp(t["logprob"])
        elif len(w) >= 2 and "same".startswith(w):
            ps += math.exp(t["logprob"])
    return pc, ps


def first_token(job, prompt):
    body = {"model": job["model"], "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        except Exception as error:
            last = error
            time.sleep(2 + attempt * 3)
    raise last


def main(path):
    job = json.load(open(path, encoding="utf-8"))
    items = json.load(open(job["items"], encoding="utf-8"))
    for sname, setup in job["setups"].items():
        t0 = time.time()

        def one(it):
            prompt = job["template"].format(question=job["question"], setup=setup, original=it["original"], rewrite=it["rewrite"])
            pc, ps = mass(first_token(job, prompt))
            if pc + ps > 0:
                return it["qid"], {"p": pc / (pc + ps), "pc": pc, "ps": ps, "text": None}
            got = parse(ask(job, prompt, 0, None))
            if not got:
                raise SystemExit(f"unparseable greedy answer for {it['qid']}")
            return it["qid"], {"p": None, "pc": pc, "ps": ps, "text": got}
        with ThreadPoolExecutor(64) as pool:
            res = dict(pool.map(one, items))
        json.dump(res, open(f"{job['out']}-{sname}-p.json", "w"))
        neither = sum(v["p"] is None for v in res.values())
        print(f"{job['out']}-{sname}: {len(items)} items, {neither} with neither word in the top 20, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
