"""Runs on a GPU (sent by training/launch_generate.py --distill2): improvements #2 and #3, a bigger and better-labelled distillation.

1. Download the three round-4 taggers from the private dataset (token sent over SSH into .token, read once, deleted).
2. Tag the 350,000-sentence pool and both tuning sets with the three taggers, and with T5-large cLang-8 (public; bf16, 3 beams).
3. Score three votes on cweb-tune and gmeg-wiki-dev here (ERRANT, both annotators, no voice filter): the taggers 2 of 3, all four
   2 of 4, all four 3 of 4. The best mean F0.5 labels the pool.
4. training/job_student.py trains DeBERTa-base on those labels plus web3h; remote_gector.py keeps its best epoch.
5. The student and the labels go to the private dataset your-name/nitpicky-gector-student2, since copying checkpoints from some
   machines to the test machine crawls. KEPT is left empty, so the test machine copies back only small files.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
import re
from collections import Counter
from difflib import SequenceMatcher

env = {**os.environ, "INPUT_ROOT": ".", "OUT": ".", "WORK": ".", "NO_INSTALL": "1", "STUDENT_NAME": "debertabase-distill2", "NO_DONE": "1"}
with open(".token", encoding="utf-8") as f:
    TOKEN = f.read().strip()
os.remove(".token")
job_env = {**env, "JOB_API_TOKEN": TOKEN}
if not os.path.isdir("teachers"):
    subprocess.run([sys.executable, "-m", "dataset_tool", "datasets", "download", "your-name/nitpicky-gector-teachers", "-p", "teachers"],
                   env=job_env, check=True)
    for archive in glob.glob("teachers/*.zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall("teachers")
        os.remove(archive)
    for archive in glob.glob("teachers/**/*.tar", recursive=True):
        with tarfile.open(archive) as t:
            t.extractall(os.path.dirname(archive))
        os.remove(archive)

import errant  # noqa: E402
import spacy  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, ".")
from tagger import Tagger  # noqa: E402

nlp = spacy.load("en_core_web_sm")
annotate = errant.load("en", nlp)
pool = [json.loads(line) for line in open("pool.jsonl", encoding="utf-8")]
inputs = [json.loads(line) for line in open("inputs.jsonl", encoding="utf-8")]
TUNE = ("cweb-tune", "gmeg-wiki-dev")
tune_rows = {b: [r for r in inputs if r["benchmark"] == b] for b in TUNE}
texts = [r["text"] for r in pool] + [r["text"] for b in TUNE for r in tune_rows[b]]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # the CPU only for a local smoke test
print(len(pool), "pool sentences +", len(texts) - len(pool), "tuning sentences on", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU", flush=True)
TEACHERS = ("deberta-web3hw-best", "roberta-web3h-best", "xlnet-web3h-best")


def find(pattern):
    return glob.glob(f"teachers/**/{pattern}", recursive=True)[0]


def apply(text, fixes):
    out, cursor = [], 0
    for e in sorted(fixes, key=lambda e: e["start"]):
        out += [text[cursor:e["start"]], e["replacement"]]
        cursor = e["end"]
    return "".join(out) + text[cursor:]


def detok(s):
    """nitpicky_eval.baselines.detok: T5 cLang-8 writes tokenized text."""
    parts = re.split(r'\s*"\s*', s)
    s = "".join(f' "{p}" ' if i % 2 else p for i, p in enumerate(parts)).strip() if len(parts) % 2 else s
    s = re.sub(r"\s+([.,;:!?%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{])\s+", r"\1", s)
    return re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", s).strip()


outputs = {}
for name in TEACHERS:
    tagger = Tagger(os.path.dirname(find(f"{name}/config.json")), "verb-form-vocab.txt", device=DEVICE, nlp=nlp)
    began, outs = time.time(), []
    for start in range(0, len(texts), 20_000):
        chunk = texts[start:start + 20_000]
        outs += [apply(t, e) for t, e in zip(chunk, tagger.correct(chunk, keep_confidence=0.0, min_error_prob=0.6, iterations=2, batch_size=256))]
        print(f"{name}: {len(outs)}/{len(texts)} in {time.time() - began:.0f}s", flush=True)
    outputs[name] = outs
    del tagger
    torch.cuda.empty_cache()

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

T5 = os.environ.get("T5", "gotutiyan/gec-t5-large-clang8")  # a local copy for the smoke test
tok = AutoTokenizer.from_pretrained(T5)
t5 = AutoModelForSeq2SeqLM.from_pretrained(T5, dtype=torch.bfloat16).to(DEVICE).eval()
order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
t5_outs, began = [None] * len(texts), time.time()
for start in range(0, len(order), 128):
    batch = order[start:start + 128]
    enc = tok([texts[k] for k in batch], return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
    with torch.inference_mode():
        ids = t5.generate(**enc, max_length=128, num_beams=3)
    for k, out in zip(batch, tok.batch_decode(ids, skip_special_tokens=True)):
        t5_outs[k] = detok(out)
    if start % (128 * 200) == 0:
        print(f"t5-large: {start}/{len(texts)} in {time.time() - began:.0f}s", flush=True)
outputs["t5"] = t5_outs
del t5
torch.cuda.empty_cache()
print(f"t5-large: done in {time.time() - began:.0f}s", flush=True)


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


def vote(source, outs, need):
    counts = Counter(c for out in outs for c in changes(source, out))
    kept = sorted((c for c, n in counts.items() if n >= need), key=lambda c: (c[0], c[1]))
    a, result, cursor = pieces(source), [], 0
    for i1, i2, new in kept:
        if i1 < cursor:
            continue
        result += a[cursor:i1] + [new]
        cursor = i2
    return "".join(result + a[cursor:])


NOOP = "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0"


def tune_score(bench, outs):
    srcs = [b.split("\n")[0][2:] for b in open(f"{bench}.m2", encoding="utf-8").read().strip().split("\n\n")]
    blocks = []
    for src, row, hyp in zip(srcs, tune_rows[bench], outs):
        hyp = " ".join(hyp.split())
        unchanged = hyp == " ".join(row["text"].split())
        cor = annotate.parse(src if unchanged else hyp, not unchanged)
        text = " ".join(t.text for t in cor)
        edits = [NOOP] if text == src else [e.to_m2() for e in annotate.annotate(annotate.parse(src), cor)]
        blocks.append("\n".join([f"S {src}", *edits]))
    with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8") as f:
        f.write("\n\n".join(blocks) + "\n\n")
    out = subprocess.run([sys.executable, "-m", "errant.commands.compare_m2", "-hyp", f.name, "-ref", f"{bench}.m2", "-cs"],
                         capture_output=True, encoding="utf-8", check=True).stdout
    return float(out.strip().split("\n")[-2].split("\t")[-1])


VOTES = {"taggers 2 of 3": (TEACHERS, 2), "taggers + T5, 2 of 4": (TEACHERS + ("t5",), 2), "taggers + T5, 3 of 4": (TEACHERS + ("t5",), 3)}
offset, scores = len(pool), {}
for label, (members, need) in VOTES.items():
    per_bench = []
    start = offset
    for bench in TUNE:
        n = len(tune_rows[bench])
        outs = [vote(texts[k], [outputs[m][k] for m in members], need) for k in range(start, start + n)]
        per_bench.append(tune_score(bench, outs))
        start += n
    scores[label] = sum(per_bench) / len(per_bench)
    print(f"vote {label}: cweb-tune {per_bench[0]:.4f}, gmeg-wiki-dev {per_bench[1]:.4f}, mean {scores[label]:.4f}", flush=True)
best = max(scores, key=scores.get)
members, need = VOTES[best]
print(f"labelling the pool with: {best}", flush=True)
changed = 0
with open("labels.jsonl", "w", encoding="utf-8") as f:
    for k, r in enumerate(pool):
        target = vote(r["text"], [outputs[m][k] for m in members], need)
        changed += target != r["text"]
        f.write(json.dumps({"i": r["i"], "source": r["source"], "input": r["text"], "target": target}, ensure_ascii=False) + "\n")
print(f"labels.jsonl: {len(pool)} sentences, {changed} changed by the vote ({changed / len(pool):.1%})", flush=True)
del outputs

subprocess.run([sys.executable, "job_student.py"], env=env, check=True)

# The kept student, joined back into one file, and the labels, to a private dataset.
kept = open("KEPT", encoding="utf-8").read().split()[0]
os.makedirs("upload/student", exist_ok=True)
for f in glob.glob(f"{kept}/*"):
    if not os.path.basename(f).startswith("model.safetensors.part") and not f.endswith("parts.sha256"):
        shutil.copy(f, "upload/student/")
with open("upload/student/model.safetensors", "wb") as out:
    for part in sorted(glob.glob(f"{kept}/model.safetensors.part*")):
        with open(part, "rb") as p:
            shutil.copyfileobj(p, out)
shutil.copy("labels.jsonl", "upload/labels.jsonl")
json.dump({"title": "nitpicky gector student2", "id": "your-name/nitpicky-gector-student2", "licenses": [{"name": "other"}]},
          open("upload/dataset-metadata.json", "w"))
began = time.time()
if not os.environ.get("SKIP_UPLOAD"):  # the smoke test stops short of the GPU machine
    subprocess.run([sys.executable, "-m", "dataset_tool", "datasets", "create", "-p", "upload", "--dir-mode", "tar", "-q"], env=job_env, check=True)
print(f"student and labels uploaded to the GPU machine in {time.time() - began:.0f}s (kept {kept})", flush=True)
open("KEPT", "w").close()  # nothing for the test machine to copy over SSH
open("DONE", "w").close()
