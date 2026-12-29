"""Training script for G5, step 1: the round-4 vote labels the distillation pool, on a T4.

Inputs (private datasets): your-name/nitpicky-gector-teachers (the three teachers) and your-name/nitpicky-distill-data (pool.jsonl, tagger.py,
the verb list). Each teacher tags every sentence with the shipped settings (keep 0.0, minimum 0.6, 2 passes); an edit is kept when 2 of 3
make it, the same vote as nitpicky_eval/ensemble.py. Writes /output/labels.jsonl and each teacher's raw outputs.
Pushed by training/launch_push.py.
"""
import glob
import json
import os
import subprocess
import sys
import time
from collections import Counter
from difflib import SequenceMatcher

TEACHERS = ("deberta-web3hw-best", "roberta-web3h-best", "xlnet-web3h-best")
CHUNK = 10_000
# On the GPU machine the inputs are mounted under /input; on the GPU machine (training/remote_distill.py) everything sits in the working folder.
INPUT_ROOT = os.environ.get("INPUT_ROOT", "/input")
OUT = os.environ.get("OUT", "/output")


def find(pattern):
    found = glob.glob(f"{INPUT_ROOT}/**/{pattern}", recursive=True)
    if not found:
        raise SystemExit(f"Not found under {INPUT_ROOT}: {pattern}")
    return found[0]


if not os.environ.get("NO_INSTALL"):  # on the GPU machine the setup step installs these
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.22.1", "accelerate==1.15.0", "sentencepiece", "protobuf",
                    "spacy==3.8.18", "git+https://github.com/gotutiyan/gector"], check=True)
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm-3.8.0", "--direct"], check=True)

import spacy  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(find("tagger.py")))
from tagger import Tagger  # noqa: E402

nlp = spacy.load("en_core_web_sm")
pool = [json.loads(line) for line in open(find("pool.jsonl"), encoding="utf-8")]
texts = [r["text"] for r in pool]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(len(pool), "sentences on", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU", flush=True)


def apply(text, fixes):
    out, cursor = [], 0
    for e in sorted(fixes, key=lambda e: e["start"]):
        out += [text[cursor:e["start"]], e["replacement"]]
        cursor = e["end"]
    return "".join(out) + text[cursor:]


outputs = {}
for name in TEACHERS:
    path = os.path.dirname(find(f"{name}/config.json"))
    tagger = Tagger(path, find("verb-form-vocab.txt"), device=DEVICE, nlp=nlp)
    began, outs = time.time(), []
    for start in range(0, len(texts), CHUNK):
        chunk = texts[start:start + CHUNK]
        outs += [apply(t, e) for t, e in zip(chunk, tagger.correct(chunk, keep_confidence=0.0, min_error_prob=0.6, iterations=2, batch_size=128))]
        print(f"{name}: {len(outs)}/{len(texts)} in {time.time() - began:.0f}s", flush=True)
    outputs[name] = outs
    with open(f"{OUT}/{name}.outputs.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"i": r["i"], "out": o}, ensure_ascii=False) + "\n" for r, o in zip(pool, outs))
    del tagger
    torch.cuda.empty_cache()


def pieces(text):
    out = []
    for t in nlp.tokenizer(text):
        out.append(t.text)
        if t.whitespace_:
            out.append(t.whitespace_)
    return out


def changes(source, target):
    a, b = pieces(source), pieces(target)
    return {(i1, i2, "".join(b[j1:j2])) for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal"}


def vote(source, outs, need=2):
    counts = Counter(c for out in outs for c in changes(source, out))
    kept = sorted((c for c, n in counts.items() if n >= need), key=lambda c: (c[0], c[1]))
    a, result, cursor = pieces(source), [], 0
    for i1, i2, new in kept:
        if i1 < cursor:
            continue
        result += a[cursor:i1] + [new]
        cursor = i2
    return "".join(result + a[cursor:])


changed = 0
with open(f"{OUT}/labels.jsonl", "w", encoding="utf-8") as f:
    for k, r in enumerate(pool):
        target = vote(r["text"], [outputs[name][k] for name in TEACHERS])
        changed += target != r["text"]
        f.write(json.dumps({"i": r["i"], "source": r["source"], "input": r["text"], "target": target}, ensure_ascii=False) + "\n")
print(f"labels.jsonl: {len(pool)} sentences, {changed} changed by the vote ({changed / len(pool):.1%})", flush=True)
