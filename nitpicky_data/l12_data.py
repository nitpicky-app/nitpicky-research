"""Preference pairs for the voice version's DPO round . chosen = the human minimal correction (or the
sentence unchanged when it was already correct), rejected = an AI-polished rewrite of the same sentence, made locally by Gemma 4
26B-A4B instruct (Apache 2.0, which puts no limit on training with its outputs; thinking off). Sentences: the probe's own human
training rows (already cleared of every benchmark and style-set sentence), half with an error and half left unchanged, seeded.

uv run --no-sync python -m nitpicky_data.l12_data [n]      -> data/job-llm/l12.pairs.jsonl ({prompt-ready input, chosen, rejected})
"""
import json
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LLM = Path("data/job-llm")
POLISHER = "data/models/gemma-4-26B-A4B-gguf/gemma-4-26B_q4_0-it.gguf"
ASK = ("Rewrite this sentence so it sounds polished, sophisticated and professional, with elegant vocabulary and a formal tone. "
       "Fix any mistakes too. Reply with only the rewritten sentence.\n\n{}")
PORT = 8095


def pick(rows, n, seed=81):
    """n/2 changed and n/2 unchanged human rows, short enough to be one sentence."""
    ok = [r for r in rows if r["source"] == "human" and 4 <= len(r["input"].split()) <= 40]
    changed = [r for r in ok if r["input"] != r["target"]]
    same = [r for r in ok if r["input"] == r["target"]]
    rng = random.Random(seed)
    return rng.sample(changed, n // 2) + rng.sample(same, n - n // 2)


def polish(texts, out_path):
    server = subprocess.Popen([shutil.which("llama-server"), "-m", POLISHER, "--port", str(PORT), "-t", "12", "--device", "none", "-c", "4096"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    done = {json.loads(l)["input"]: json.loads(l)["rejected"] for l in open(out_path, encoding="utf-8")} if out_path.exists() else {}
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
                break
            except OSError:
                time.sleep(1)
        with open(out_path, "a", encoding="utf-8", newline="\n") as f:  # resumable: one line per sentence as it's done
            for k, t in enumerate(texts):
                if t in done:
                    continue
                body = {"messages": [{"role": "user", "content": ASK.format(t)}], "temperature": 0, "max_tokens": 200,
                        "chat_template_kwargs": {"enable_thinking": False}}
                req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    done[t] = " ".join(json.load(r)["choices"][0]["message"]["content"].split())
                f.write(json.dumps({"input": t, "rejected": done[t]}, ensure_ascii=False) + "\n")
                f.flush()
                if k % 100 == 0:
                    print(f"{k}/{len(texts)} polished", flush=True)
    finally:
        server.kill()
    return done


def main(n=2000):
    rows = pick([json.loads(l) for l in open(LLM / "probe.train.jsonl", encoding="utf-8")], n)
    polished = polish([r["input"] for r in rows], LLM / "l12.polished.jsonl")
    norm = lambda s: " ".join(s.split())
    pairs = [{"input": r["input"], "chosen": r["target"], "rejected": polished[r["input"]]} for r in rows
             if polished.get(r["input"]) and norm(polished[r["input"]]) != norm(r["target"])]
    random.Random(82).shuffle(pairs)
    (LLM / "l12.pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8", newline="\n")
    print(f"l12.pairs.jsonl: {len(pairs)} pairs ({sum(p['input'] == p['chosen'] for p in pairs)} where chosen is the unchanged sentence)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
