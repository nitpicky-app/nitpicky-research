"""Runs on a GPU (sent by training/launch_generate.py --gector-train): restraint-trains GECToR taggers and tags with each epoch.

History: round 1 found restraint data the win; round 2 restraint-trained DeBERTa, RoBERTa and XLNet (epoch 2 kept).
Round 3: web text in the mix. The jobs come from jobs.json: each names a base model, a training file and a seed.
A job marked "intermediate" is a first stage (G8 two-stage training) and isn't copied back. Any job can start from an earlier job's
"<name>-best" ("base"); "add_labels" adds labels such as $SPELL,$SPLIT to its base (training/gector_train.py).
Same recipe as before (stage-3-like: lr 1e-5 constant, batch 128, fp32 since DeBERTa v1 overflows in bf16). Every epoch tags all
scoring sentences, and is scored here on cweb-tune (both annotators, no voice filter) so only each job's best epoch is kept.
Kept checkpoints are split into 200 MB parts for a safer copy, and listed in KEPT.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import errant
import spacy
import torch

sys.path.insert(0, ".")
from tagger import Tagger  # noqa: E402  (copied next to this script on the machine)
from gector_train import select_sets, train_command  # noqa: E402  (also copied next to it)

rows = [json.loads(line) for line in open("inputs.jsonl", encoding="utf-8")]
jobs = json.load(open("jobs.json", encoding="utf-8"))
nlp = spacy.load("en_core_web_sm")
annotate = errant.load("en", nlp)
# Tuning sets on the machine: always cweb-tune; gmeg-wiki-dev too when its file was sent (round four). The best epoch is the one
# with the highest mean F0.5 over them.
# Clean jobs choose on their own "select" sets, e.g. realec-dev, never on W&I, CWEB or GMEG.
HAVE = [name[:-3] for name in sorted(os.listdir(".")) if name.endswith(".m2")]
TUNE = select_sets({}, HAVE)
tune_srcs = {name: [b.split("\n")[0][2:] for b in open(f"{name}.m2", encoding="utf-8").read().strip().split("\n\n")] for name in HAVE}
print(len(rows), "sentences on", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "|", len(jobs), "jobs", flush=True)
NOOP = "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0"


def tune_score(name, outs):
    """A tuning set's F0.5 as nitpicky_eval.grammar.annotate and ERRANT's compare_m2 -cs give it, without the voice filter."""
    texts = [r["text"] for r in rows if r["benchmark"] == name]
    blocks = []
    for src, raw, hyp in zip(tune_srcs[name], texts, outs):
        hyp = " ".join(hyp.split())
        unchanged = hyp == " ".join(raw.split())
        cor = annotate.parse(src if unchanged else hyp, not unchanged)
        text = " ".join(t.text for t in cor)
        edits = [NOOP] if text == src else [e.to_m2() for e in annotate.annotate(annotate.parse(src), cor)]
        blocks.append("\n".join([f"S {src}", *edits]))
    with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8") as f:
        f.write("\n\n".join(blocks) + "\n\n")
    out = subprocess.run([sys.executable, "-m", "errant.commands.compare_m2", "-hyp", f.name, "-ref", f"{name}.m2", "-cs"],
                         capture_output=True, encoding="utf-8", check=True).stdout
    tp, fp, fn, p, r, f05 = out.strip().split("\n")[-2].split("\t")
    return float(f05), float(p), float(r)


def run(name, path, max_length=80):
    tagger = Tagger(path, "verb-form-vocab.txt", max_length=max_length, device="cuda" if torch.cuda.is_available() else "cpu", nlp=nlp)
    texts = [r["text"] for r in rows]
    began = time.time()
    found = tagger.correct(texts, keep_confidence=0.0, min_error_prob=0.6, batch_size=256)
    seconds = (time.time() - began) / len(texts)
    outs = []
    for text, fixes in zip(texts, found):
        out, cursor = [], 0
        for e in sorted(fixes, key=lambda e: e["start"]):
            out += [text[cursor:e["start"]], e["replacement"]]
            cursor = e["end"]
        outs.append("".join(out) + text[cursor:])
    with open(f"{name}.outputs.jsonl", "w", encoding="utf-8") as f:
        for r, out in zip(rows, outs):
            f.write(json.dumps({"benchmark": r["benchmark"], "i": r["i"], "out": out, "s": seconds}, ensure_ascii=False) + "\n")
    scores = []
    for bench in TUNE:
        f05, p, rec = tune_score(bench, [o for r, o in zip(rows, outs) if r["benchmark"] == bench])
        print(f"{name}: {bench} F0.5 {f05:.4f} (P {p:.3f}, R {rec:.3f}), {seconds:.4f} s a sentence", flush=True)
        scores.append(f05)
    del tagger
    torch.cuda.empty_cache()
    return sum(scores) / len(scores)


kept = []
for job in jobs:
    began = time.time()
    TUNE = select_sets(job, HAVE)
    subprocess.run(train_command(job), check=True)
    print(f"{job['name']}: trained in {time.time() - began:.0f}s", flush=True)
    for d in sorted((x for x in os.listdir(job["name"]) if x.startswith("rows")), key=lambda x: int(x[4:])):  # Data curve
        run(f"{job['name']}-{d}", f"{job['name']}/{d}", job.get("max_len", 80))  # kept in place: a later job may start from one
    scores = {e: run(f"{job['name']}-e{e}", f"{job['name']}/epoch{e}", job.get("max_len", 80)) for e in range(job.get("epochs", 3))}
    best = max(scores, key=scores.get)
    for e in scores:
        if e != best:
            shutil.rmtree(f"{job['name']}/epoch{e}")
    keep = f"{job['name']}-best"
    shutil.move(f"{job['name']}/epoch{best}", keep)
    if job.get("intermediate"):  # a first stage: a later job starts from it ("base": "<name>-best"), and it isn't copied back
        print(f"{job['name']}: kept epoch {best} as {keep}/ for the next stage", flush=True)
        continue
    kept.append(keep)
    print(f"{job['name']}: kept epoch {best} as {keep}/", flush=True)
    if os.environ.get("HF_REPO") and os.path.exists(".hf_token"):  # each model goes up as soon as it exists: a crash or the cost cap later can't lose it. push_to_hf confirms all of them at the end
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=open(".hf_token").read().strip())
            api.create_repo(os.environ["HF_REPO"], private=True, exist_ok=True)
            assert api.model_info(os.environ["HF_REPO"]).private, "the repo is not private"
            api.upload_folder(folder_path=keep, path_in_repo=keep, repo_id=os.environ["HF_REPO"], commit_message=f"{keep} (kept epoch)")
            for done in sorted(f for f in os.listdir(".") if f.startswith(job["name"]) and f.endswith(".outputs.jsonl")):
                api.upload_file(path_or_fileobj=done, path_in_repo=f"outputs/{done}", repo_id=os.environ["HF_REPO"])
            print(f"{keep}: uploaded", flush=True)
        except Exception as e:
            print(f"{keep}: early upload failed ({type(e).__name__}); the end tries again", flush=True)


def push_to_hf(repo, names, token_file=".hf_token"):
    """LG1: after the 1.6 GB checkpoint copy over SSH died and the machine was destroyed with the model on it, each kept
    checkpoint goes to a PRIVATE Hugging Face repo from the box first. Writes HF_OK (one JSON line: size and sha256 of every model.safetensors,
    for the test machine to compare with the repo's own LFS metadata) or HF_FAILED. The token is read from a root-only file and deleted; never printed."""
    import hashlib
    from huggingface_hub import HfApi
    token = open(token_file).read().strip()
    os.remove(token_file)
    api = HfApi(token=token)
    try:
        api.create_repo(repo, private=True, exist_ok=True)
        assert api.model_info(repo).private, "the repo is not private"
        sums = {}
        for name in names:
            h, size = hashlib.sha256(), os.path.getsize(f"{name}/model.safetensors")
            with open(f"{name}/model.safetensors", "rb") as f:
                for block in iter(lambda: f.read(1 << 24), b""):
                    h.update(block)
            sums[f"{name}/model.safetensors"] = {"size": size, "sha256": h.hexdigest()}
        for attempt in range(5):
            try:
                for name in names:
                    api.upload_folder(folder_path=name, path_in_repo=name, repo_id=repo, commit_message=f"{name} (kept epoch)")
                break
            except Exception as e:  # resumes: already uploaded files are skipped by hash
                print(f"HF upload try {attempt + 1}/5 failed: {type(e).__name__}", flush=True)
                time.sleep(30)
        else:
            raise RuntimeError("upload failed 5 times")
        got = {s.rfilename: (s.size, s.lfs.sha256 if s.lfs else None) for s in api.model_info(repo, files_metadata=True).siblings}
        assert all(got.get(k) == (v["size"], v["sha256"]) for k, v in sums.items()), "the repo's files differ from the box's"
        assert api.model_info(repo).private, "the repo is not private after the upload"
        open("HF_OK", "w").write(json.dumps({"repo": repo, "files": sums}) + "\n")
        print("HF upload confirmed:", repo, list(sums), flush=True)
    except Exception as e:
        open("HF_FAILED", "w").write(f"{type(e).__name__}: {str(e)[:200]}\n")
        print("HF upload FAILED:", type(e).__name__, str(e)[:200], flush=True)


if os.environ.get("HF_REPO") and kept and os.path.exists(".hf_token"):
    push_to_hf(os.environ["HF_REPO"], kept)
# Split only after every job, so any job can start from an earlier one's whole checkpoint.
for keep in kept:
    subprocess.run(f"cd {keep} && split -b 200M -d model.safetensors model.safetensors.part && rm model.safetensors && sha256sum model.safetensors.part* > parts.sha256",
                   shell=True, check=True)
open("KEPT", "w").write("\n".join(kept) + "\n")
if not os.environ.get("NO_DONE"):  # a driver that does more afterwards writes DONE itself
    open("DONE", "w").close()
