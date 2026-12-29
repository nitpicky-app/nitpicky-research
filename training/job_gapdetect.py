"""MC8 missing-word gap detector: a copy of RWD1's trainer (training/job_realword.py), distilroberta-base fine-tuned for token
classification. At each word's first piece: 1 = a word is missing right after this word, 0 = not; words in a row's "ignore" list get -100
(the only change besides the paths and the head's name). Data: nitpicky_data/mc8.py (data/mc8/{train,dev}.jsonl). fp16. The environment
variables keep RWD1's names (RW_*) so training/launch_realword.py's route sets them unchanged.

Laptop smoke test: RW_LIMIT=200 RW_EPOCHS=1 python training/job_gapdetect.py
"""
import glob
import json
import os
import random
import re
import time

import torch

ON_JOB = os.path.exists("/output")
LIMIT = int(os.environ.get("RW_LIMIT", "0")) or None
EPOCHS = float(os.environ.get("RW_EPOCHS", "1"))
find = lambda pattern, default: next(iter(glob.glob(f"/input/**/{pattern}", recursive=True)), default)
DATA = os.environ.get("RW_DATA") or (os.path.dirname(find("meta.json", "data/mc8/meta.json")) if ON_JOB else "data/mc8")
OUT = os.environ.get("RW_OUT") or ("/output/gap-head" if ON_JOB else "data/mc8/head-smoke")  # RW_*: the GPU machine
BASE = "distilroberta-base"
LETTERS = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
device = "cuda" if torch.cuda.is_available() else "cpu"


def encode(tok, rows):
    """input ids and labels: 1 at the first piece of a slip word, 0 at the first piece of any other word, else -100."""
    out = []
    for r in rows:
        enc = tok(r["text"], truncation=True, max_length=160, return_offsets_mapping=True)
        starts = {m.start() for m in LETTERS.finditer(r["text"])}
        slips = {s for s, _ in r["slips"]}
        ignore = {s for s, _ in r.get("ignore", [])}
        labels = []
        for a, b in enc["offset_mapping"]:
            s = a + 1 if b > a and r["text"][a:a + 1] == " " else a  # RoBERTa offsets may include the leading space
            labels.append(-100 if s in ignore else int(s in slips) if b > a and s in starts else -100)
        out.append((enc["input_ids"], labels))
    return out


def batches(data, size, shuffle, pad):
    order = list(range(len(data)))
    if shuffle:
        random.shuffle(order)
    for s in range(0, len(order), size):
        chunk = [data[i] for i in order[s:s + size]]
        n = max(len(x) for x, _ in chunk)
        ids = torch.full((len(chunk), n), pad)
        lab = torch.full((len(chunk), n), -100)
        for i, (x, y) in enumerate(chunk):
            ids[i, :len(x)], lab[i, :len(y)] = torch.tensor(x), torch.tensor(y)
        yield ids.to(device), (ids != pad).long().to(device), lab.to(device)


def evaluate(model, data, pad):
    model.eval()
    hits = []
    with torch.no_grad():
        for ids, att, lab in batches(data, 128, False, pad):
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                p = model(input_ids=ids, attention_mask=att).logits.float().softmax(-1)[..., 1]
            sel = lab != -100
            hits += list(zip(p[sel].tolist(), lab[sel].tolist()))
    pos = sum(y for _, y in hits)
    report = {}
    for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        fired = [y for p, y in hits if p >= t]
        report[t] = {"fired": len(fired), "right": sum(fired), "precision": sum(fired) / max(len(fired), 1), "recall": sum(fired) / max(pos, 1)}
    return {"words": len(hits), "slips": pos, "by_threshold": report}


def main():
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(11)
    torch.manual_seed(11)
    rows = {k: [json.loads(l) for l in open(f"{DATA}/{k}.jsonl", encoding="utf-8")][:LIMIT] for k in ("train", "dev")}
    tok = AutoTokenizer.from_pretrained(BASE)
    data = {k: encode(tok, v) for k, v in rows.items()}
    print(f"encoded: train {len(data['train'])}, dev {len(data['dev'])}", flush=True)
    model = AutoModelForTokenClassification.from_pretrained(BASE, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    size = 32
    steps = int(len(data["train"]) / size * EPOCHS)
    sched = get_linear_schedule_with_warmup(opt, steps // 20, steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    began, step = time.time(), 0
    while step < steps:
        model.train()
        for ids, att, lab in batches(data["train"], size, True, tok.pad_token_id):
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 1000 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - began:.0f}s", flush=True)
            if step >= steps:
                break
    report = evaluate(model, data["dev"], tok.pad_token_id)
    print(json.dumps(report, indent=1), flush=True)
    os.makedirs(OUT, exist_ok=True)
    model.half().save_pretrained(OUT)
    tok.save_pretrained(OUT)
    json.dump({"base": BASE, "steps": steps, "seconds": time.time() - began, "dev": report}, open(f"{OUT}/head.json", "w"), indent=1)
    print("DONE", f"{time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
