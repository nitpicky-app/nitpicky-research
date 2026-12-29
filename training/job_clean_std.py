"""Training script: trains GECToR taggers from jobs.json, one chain of jobs on each T4 at the same time.

Input: one private dataset of ours with the files remote_gector.py reads and the checkpoint folders the jobs start from. Each chain gets its
own folder under /output with its own jobs.json, so the two can't overwrite each other. Pushed by training/launch_push.py.
"""
import glob
import json
import os
import subprocess
import sys

JOBS = None  # launch_push can write a job list here; else the dataset's jobs.json


def chains(jobs):
    """jobs.json's entries as one list of jobs for each T4: an entry is a job, or a list of jobs run one after the other in one folder
    (a later one's "base" may be an earlier one's "<name>-best")."""
    return [e if isinstance(e, list) else [e] for e in jobs]


OPENERS = {tuple(o.split()) for o in ("However|Moreover|Furthermore|Therefore|Nevertheless|In conclusion|For example|For instance|In addition|On the other hand|"
           "First of all|Firstly|Secondly|Finally|As a result|In my opinion|To sum up|Nowadays").split("|")}


NO_COMMA = {"much", "many", "long", "hard", "and", "or", "that", "of", "is", "are", "was", "to"}  # "However much", "In addition to"


def sure_keeps(words, labels, p_error, floor, fixes=None):
    """A row whose unfixed words carry <PAD> (clean_mix.py partial), with $KEEP put back on every word the model is sure about. <PAD> (no
    loss) stays only where a mistake was probably left in: the model's error probability is at least floor, or an opener has no comma.
    (with no $KEEP at all in 142,432 rows the tagger learned to edit everything, precision 47 -> 15.)
    fixes: the model's own sure fix for each word, or None; given, it goes in where the human left the word, and so does an opener's comma."""
    opener = next((n for n in range(1, 5) if tuple(words[1:1 + n]) in OPENERS and words[1 + n:2 + n] != [","]), None)  # words[0] is $START
    out = [label if label != "<PAD>" or p >= floor or i == opener else "$KEEP" for i, (label, p) in enumerate(zip(labels, p_error))]
    if fixes:
        comma = opener if opener and words[opener + 1:opener + 2] and words[opener + 1].lower() not in NO_COMMA else None
        out = [("$APPEND_," if i == comma else fixes[i] or x) if x == "<PAD>" else x for i, x in enumerate(out)]
    return out


def put_back(train, base, out, floor, rows=None, fill=None):
    """train with sure_keeps on its <PAD> rows; base (the checkpoint the job starts from, which hasn't seen these answers) is the model. fill: a fix it
    gives at least this probability goes into the answer (sure_keeps fixes)."""
    import torch
    from gector_train import AutoTokenizer, restore
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = restore(base).to(device).eval(), AutoTokenizer.from_pretrained(base)
    keep = model.config.label2id["$KEEP"]
    lines = open(train, encoding="utf-8").read().split("\n")[:rows]
    todo = sorted((i for i, line in enumerate(lines) if "SEPR<PAD>" in line), key=lambda i: len(lines[i]))
    before = after = filled = 0
    for at in range(0, len(todo), 64):
        split = [[x.split("SEPL|||SEPR") for x in lines[i].split(" ")] for i in todo[at:at + 64]]
        enc = tok([[w for w, _ in r] for r in split], is_split_into_words=True, truncation=True, max_length=80, padding=True, return_tensors="pt")
        with torch.no_grad():
            probs = model(enc["input_ids"].to(device), enc["attention_mask"].to(device)).logits_labels.softmax(-1)
            p, (top, best) = 1 - probs[:, :, keep].cpu(), (x.cpu() for x in probs.max(-1))
        for b, (i, r) in enumerate(zip(todo[at:at + 64], split)):
            error, fixes = [0.0] * len(r), [None] * len(r)
            for t, w in reversed(list(enumerate(enc.word_ids(b)))):  # ends on each word's first piece, the one that is tagged
                if w is not None:
                    error[w] = float(p[b, t])
                    label = model.config.id2label[int(best[b, t])]
                    fixes[w] = label if fill and float(top[b, t]) >= fill and label[0] == "$" and label != "$KEEP" else None
            labels = sure_keeps([w for w, _ in r], [x for _, x in r], error, floor, fixes if fill else None)
            before, after = before + sum(x == "<PAD>" for _, x in r), after + labels.count("<PAD>")
            filled += sum(was == "<PAD>" and x not in ("<PAD>", "$KEEP") for (_, was), x in zip(r, labels))
            lines[i] = " ".join(f"{w}SEPL|||SEPR{x}" for (w, _), x in zip(r, labels))
    open(out, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    print(f"{len(todo)} rows: {after} of {before} unfixed words keep no label ({after / before:.1%}), {filled} got the model's fix", flush=True)
    assert 0.002 < (after + filled) / before < 0.15, "the mask is far from what the sample gave"


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.22.1", "accelerate==1.15.0", "sentencepiece", "protobuf",
                    "spacy==3.8.18", "errant==3.0.2", "git+https://github.com/gotutiyan/gector"], check=True)
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm-3.8.0", "--direct"], check=True)
    import torch

    data = os.path.dirname(glob.glob("/input/**/remote_gector.py", recursive=True)[0])
    todo = chains(JOBS or json.load(open(f"{data}/jobs.json", encoding="utf-8")))
    gpus = torch.cuda.device_count()
    print(gpus, "GPUs,", len(todo), "chains", flush=True)
    ready, running, filled = [], [], []
    for jobs in todo[:gpus]:
        folder = f"/output/run-{jobs[-1]['name']}"
        os.makedirs(folder)
        for name in os.listdir(data):  # links, not copies: the working folder keeps 20 GB
            if name != "jobs.json":
                os.symlink(f"{data}/{name}", f"{folder}/{name}")
        base = os.path.dirname(glob.glob(f"{data}/**/{jobs[0]['base']}/**/config.json", recursive=True)[0])
        first = {**jobs[0], "base": base}
        if first.get("floor"):  # clean_mix.py partial, with $KEEP back wherever the base is sure; one file for each base
            out = f"/output/suspects-{first['floor']}-{first.get('fill')}-{jobs[0]['base']}.tagged"
            if out not in filled:
                sys.path.insert(0, data)
                put_back(glob.glob(f"/input/**/{first['train']}", recursive=True)[0], base, out, first["floor"], fill=first.get("fill"))
                torch.cuda.empty_cache()
                filled.append(out)
            first["train"] = out
        json.dump([first, *jobs[1:]], open(f"{folder}/jobs.json", "w"))
        ready.append(folder)
    for gpu, folder in enumerate(ready):  # after every file is made: put_back needs the first GPU's memory
        running.append((folder, subprocess.Popen([sys.executable, "remote_gector.py"], cwd=folder, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})))
    failed = [name for name, p in running if p.wait()]
    for link in glob.glob("/output/run-*/*"):
        if os.path.islink(link):
            os.remove(link)
    for out in filled:
        os.remove(out)
    if failed or gpus < len(todo):
        raise SystemExit(f"failed: {failed}; chains not started: {[c[-1]['name'] for c in todo[gpus:]]}")


if __name__ == "__main__":
    main()
