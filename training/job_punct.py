"""Run-on model (plan C): distilroberta-base (Apache 2.0) learns which mark follows each word (none, comma, full stop,
question mark) from nitpicky_data/punct_restore.py's windows. Runs on a GPU in fp16 (training/launch_push.py punct), or on
the test machine as a smoke test: PUNCT_BASE=hf-internal-testing/tiny-random-roberta PUNCT_LIMIT=200 python training/job_punct.py
"""
import glob
import json
import os
import random
import time

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

DATA = os.path.dirname(next(iter(glob.glob("/input/**/dev.jsonl", recursive=True)), "data/punct/dev.jsonl"))
OUT = "/output/punct-model" if os.path.exists("/output") else "data/punct/model-smoke"
LABELS = ["O", "COMMA", "PERIOD", "QUESTION"]
BASE = os.environ.get("PUNCT_BASE", "distilroberta-base")
LIMIT = int(os.environ.get("PUNCT_LIMIT", "0")) or None
EPOCHS, BATCH, LR, MAX_LEN = int(os.environ.get("PUNCT_EPOCHS", "3")), 32, 5e-5, 192
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(BASE, add_prefix_space=True)


def load(name):
    rows = [json.loads(line) for line in open(f"{DATA}/{name}.jsonl", encoding="utf-8")][:LIMIT]
    enc = tok([r["words"] for r in rows], is_split_into_words=True, truncation=True, max_length=MAX_LEN)
    out = []
    for i, r in enumerate(rows):
        prev, lab = None, []
        for w in enc.word_ids(i):  # the label sits on each word's first piece
            lab.append(-100 if w is None or w == prev else LABELS.index(r["labels"][w]))
            prev = w
        out.append((enc["input_ids"][i], lab))
    return out


def batches(items, shuffle):
    order = list(range(len(items)))
    if shuffle:
        random.shuffle(order)
    for s in range(0, len(order), BATCH):
        chunk = [items[k] for k in order[s:s + BATCH]]
        n = max(len(ids) for ids, _ in chunk)
        ids = torch.tensor([ids + [tok.pad_token_id] * (n - len(ids)) for ids, _ in chunk])
        lab = torch.tensor([lab + [-100] * (n - len(lab)) for _, lab in chunk])
        yield ids.to(device), (ids != tok.pad_token_id).long().to(device), lab.to(device)


def evaluate(model, dev):
    model.eval()
    tp, fp, fn = [0] * 4, [0] * 4, [0] * 4
    with torch.no_grad():
        for ids, mask, lab in batches(dev, False):
            with torch.autocast(device, enabled=device == "cuda"):
                pred = model(input_ids=ids, attention_mask=mask).logits.argmax(-1)
            keep = lab != -100
            for c in range(1, 4):
                tp[c] += ((pred == c) & (lab == c) & keep).sum().item()
                fp[c] += ((pred == c) & (lab != c) & keep).sum().item()
                fn[c] += ((pred != c) & (lab == c) & keep).sum().item()
    model.train()
    report = {}
    for c in range(1, 4):
        p, r = tp[c] / max(tp[c] + fp[c], 1), tp[c] / max(tp[c] + fn[c], 1)
        report[LABELS[c]] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(p + r, 1e-9), 4)}
    return report


def main():
    random.seed(30)
    torch.manual_seed(30)
    train, dev = load("train"), load("dev")
    print(len(train), "train windows,", len(dev), "dev, on", device, flush=True)
    model = AutoModelForTokenClassification.from_pretrained(BASE, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
                                                            label2id={l: k for k, l in enumerate(LABELS)}, ignore_mismatched_sizes=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
    sched = get_linear_schedule_with_warmup(opt, steps // 20, steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")  # fp16: T4s have no bf16
    best, began = -1.0, time.time()
    for epoch in range(EPOCHS):
        for step, (ids, mask, lab) in enumerate(batches(train, True)):
            with torch.autocast(device, enabled=device == "cuda"):
                loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()
            if step % 500 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f} {time.time() - began:.0f}s", flush=True)
        report = evaluate(model, dev)
        mean = sum(v["f1"] for v in report.values()) / 3
        print(f"epoch {epoch} dev", json.dumps(report), f"mean F1 {mean:.4f}", flush=True)
        if mean > best:
            best = mean
            model.save_pretrained(OUT)
            tok.save_pretrained(OUT)
            json.dump({"epoch": epoch, "dev": report, "mean_f1": mean}, open(f"{OUT}/dev_report.json", "w"), indent=1)
            print("kept epoch", epoch, flush=True)
    print("DONE", f"{time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
