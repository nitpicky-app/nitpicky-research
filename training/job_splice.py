"""Comma-splice judge: distilroberta-base (Apache 2.0) reads (sentence up to a comma, the rest) and says whether the
comma is a splice to fix (1) or a comma to keep (0); rows from nitpicky_data/splice_data.py. GPU in fp16
(training/launch_push.py splice), or a laptop smoke test: SPLICE_BASE=hf-internal-testing/tiny-random-roberta SPLICE_LIMIT=200
"""
import glob
import json
import os
import random
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

DATA = os.path.dirname(next(iter(glob.glob("/input/**/splice-train.jsonl", recursive=True)), "data/splice/splice-train.jsonl"))
OUT = "/output/splice-model" if os.path.exists("/output") else "data/splice/model-smoke"
BASE = os.environ.get("SPLICE_BASE", "distilroberta-base")
LIMIT = int(os.environ.get("SPLICE_LIMIT", "0")) or None
EPOCHS, BATCH, LR, MAX_LEN = 3, 32, 3e-5, 128
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(BASE)


def load(name):
    rows = [json.loads(line) for line in open(f"{DATA}/splice-{name}.jsonl", encoding="utf-8")][:LIMIT]
    enc = tok([r["left"] for r in rows], [r["right"] for r in rows], truncation=True, max_length=MAX_LEN)
    return [(ids, r["label"], r["source"]) for ids, r in zip(enc["input_ids"], rows)]


def batches(items, shuffle):
    order = list(range(len(items)))
    if shuffle:
        random.shuffle(order)
    for s in range(0, len(order), BATCH):
        chunk = [items[k] for k in order[s:s + BATCH]]
        n = max(len(ids) for ids, _, _ in chunk)
        ids = torch.tensor([ids + [tok.pad_token_id] * (n - len(ids)) for ids, _, _ in chunk])
        yield ids.to(device), (ids != tok.pad_token_id).long().to(device), torch.tensor([l for _, l, _ in chunk]).to(device), chunk


def evaluate(model, dev):
    """Per source: share of rows called 1 at p >= 0.5; overall precision/recall of 1."""
    model.eval()
    called, n, tp, fp, fn = {}, {}, 0, 0, 0
    with torch.no_grad():
        for ids, mask, lab, chunk in batches(dev, False):
            with torch.autocast(device, enabled=device == "cuda"):
                p = model(input_ids=ids, attention_mask=mask).logits.float().softmax(-1)[:, 1]
            for (_, l, src), q in zip(chunk, p.tolist()):
                key = f"{src}:{l}"
                n[key] = n.get(key, 0) + 1
                called[key] = called.get(key, 0) + (q >= 0.5)
                tp += l == 1 and q >= 0.5
                fp += l == 0 and q >= 0.5
                fn += l == 1 and q < 0.5
    model.train()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f05": round(1.25 * prec * rec / max(0.25 * prec + rec, 1e-9), 4),
            "called_1": {k: f"{called[k]}/{n[k]}" for k in sorted(n)}}


def main():
    random.seed(10)
    torch.manual_seed(10)
    train, dev = load("train"), load("dev")
    print(len(train), "train rows,", len(dev), "dev, on", device, flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
    sched = get_linear_schedule_with_warmup(opt, steps // 20, steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")  # fp16: T4s have no bf16
    best, began = -1.0, time.time()
    for epoch in range(EPOCHS):
        for step, (ids, mask, lab, _) in enumerate(batches(train, True)):
            with torch.autocast(device, enabled=device == "cuda"):
                loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()
            if step % 300 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f} {time.time() - began:.0f}s", flush=True)
        report = evaluate(model, dev)
        print(f"epoch {epoch} dev", json.dumps(report), flush=True)
        if report["f05"] > best:
            best = report["f05"]
            model.save_pretrained(OUT)
            tok.save_pretrained(OUT)
            json.dump({"epoch": epoch, **report}, open(f"{OUT}/dev_report.json", "w"), indent=1)
            print("kept epoch", epoch, flush=True)
    print("DONE", f"{time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
