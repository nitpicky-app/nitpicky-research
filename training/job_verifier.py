"""Training script: the edit checker. On one T4:

1. a tagger that never saw these sentences' fixes (clean-s1b2-best, stage 1 only) proposes edits at a bold cutoff (keep -0.3, error 0.3);
2. nitpicky_data.verifier_rows labels each edit right or wrong against the reference;
3. distilroberta-base (Apache 2.0) reads the sentence before and after one edit and learns which it is. Kept: the epoch with the best dev AUC.

Input: your-name/nitpicky-clean-seeds-data (tagger) and your-name/nitpicky-verifier-data (sentences, code), both private. Pushed by training/launch_push.py.
Smoke test on the test machine: VERIFY_PAIRS=<edit rows .jsonl> VERIFY_BASE=hf-internal-testing/tiny-random-roberta VERIFY_OUT=<folder> python training/job_verifier.py
"""
import glob
import json
import os
import random
import subprocess
import sys
import time

BASE = os.environ.get("VERIFY_BASE", "distilroberta-base")
PAIRS = os.environ.get("VERIFY_PAIRS")
OUT = os.environ.get("VERIFY_OUT", "/output/verifier")
EPOCHS, BATCH, LR, MAX_LEN, DEV = 2, 64, 3e-5, 256, 0.05


def propose():
    """Edit rows from the tagger's bold suggestions."""
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.22.1", "sentencepiece", "protobuf", "rapidfuzz", "spacy==3.8.18",
                    "git+https://github.com/gotutiyan/gector"], check=True)
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm-3.8.0", "--direct"], check=True)
    import spacy
    source = glob.glob("/input/**/verifier-src.jsonl", recursive=True)[0]
    seeds = os.path.dirname(glob.glob("/input/**/remote_gector.py", recursive=True)[0])
    sys.path[:0] = [glob.glob("/input/**/code", recursive=True)[0], seeds]
    from nitpicky_data.verifier_rows import edit_rows
    from nitpicky_model.edits import apply_edits
    from tagger import Tagger
    rows = [json.loads(line) for line in open(source, encoding="utf-8")]
    base = os.path.dirname(glob.glob(f"{seeds}/**/clean-s1b2-best/**/config.json", recursive=True)[0])
    tagger = Tagger(base, f"{seeds}/verb-form-vocab.txt", max_length=80, device="cuda", nlp=spacy.load("en_core_web_sm"))
    out, began = [], time.time()
    for s in range(0, len(rows), 20_000):
        part = rows[s:s + 20_000]
        for row, edits in zip(part, tagger.correct([r["text"] for r in part], keep_confidence=-0.3, min_error_prob=0.3, batch_size=256)):
            for e in edit_rows(row, apply_edits(row["text"], edits)):
                out.append({**e, "row": row["text"]})
        print(f"{s + len(part)} sentences, {len(out)} edits, {time.time() - began:.0f}s", flush=True)
    with open("/output/edit-rows.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    return out


def split(rows):
    """Train and dev by sentence, so no sentence is on both sides."""
    texts = sorted({r["before"] for r in rows})
    random.Random(0).shuffle(texts)
    dev = set(texts[:max(1, int(len(texts) * DEV))])
    return [r for r in rows if r["before"] not in dev], [r for r in rows if r["before"] in dev]


def auc(scores, labels):
    """The chance that a right edit scores above a wrong one."""
    order, rank, pos = sorted(range(len(scores)), key=lambda k: scores[k]), 0.0, sum(labels)
    i = 0
    while i < len(order):  # tied scores share their mean rank
        j = i
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        rank += sum(labels[k] for k in order[i:j]) * (i + j + 1) / 2
        i = j
    neg = len(labels) - pos
    return (rank - pos * (pos + 1) / 2) / max(pos * neg, 1)


def main():
    rows = [json.loads(line) for line in open(PAIRS, encoding="utf-8")] if PAIRS else propose()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    random.seed(0)
    train, dev = split(rows)
    for name, part in (("train", train), ("dev", dev)):
        print(name, len(part), "edits,", sum(r["label"] for r in part), "right", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2).to(device)

    def batches(part):
        for s in range(0, len(part), BATCH):
            chunk = part[s:s + BATCH]
            enc = tok([r["before"] for r in chunk], [r["after"] for r in chunk], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
            yield enc.to(device), torch.tensor([r["label"] for r in chunk], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
    sched = get_linear_schedule_with_warmup(opt, steps // 20, steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")  # fp16: T4s have no bf16
    best, began = -1.0, time.time()
    for epoch in range(EPOCHS):
        model.train()
        random.shuffle(train)
        for step, (enc, lab) in enumerate(batches(train)):
            with torch.autocast(device, enabled=device == "cuda"):
                loss = model(**enc, labels=lab).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()
            if step % 500 == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {loss.item():.4f} {time.time() - began:.0f}s", flush=True)
        model.eval()
        scores = []
        with torch.no_grad():
            for enc, _ in batches(dev):
                with torch.autocast(device, enabled=device == "cuda"):
                    scores += model(**enc).logits.float().softmax(-1)[:, 1].tolist()
        labels = [r["label"] for r in dev]
        report = {"epoch": epoch, "auc": round(auc(scores, labels), 4)}
        for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            kept = [l for s, l in zip(scores, labels) if s >= t]
            report[str(t)] = {"right kept": round(sum(kept) / max(sum(labels), 1), 4), "wrong kept": round((len(kept) - sum(kept)) / max(len(labels) - sum(labels), 1), 4)}
        print("dev", json.dumps(report), flush=True)
        if report["auc"] > best:
            best = report["auc"]
            model.save_pretrained(OUT)
            tok.save_pretrained(OUT)
            json.dump(report, open(f"{OUT}/dev_report.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
