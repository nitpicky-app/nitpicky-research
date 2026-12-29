"""EV11b insert head on a GPU: distilroberta-base fine-tuned for token classification. At each word's first piece it
predicts the small word missing right before that word (one of the ~80 classes in meta.json) or "none" (label 0).
Data: nitpicky_data/insert_data.py (data/insert/{train,dev}.jsonl). fp16 (T4: no bf16). Writes /output/insert-head
(model in fp16 + tokenizer + head.json with the internal dev's precision/recall by threshold).

Laptop smoke test: INS_LIMIT=200 INS_EPOCHS=1 python training/job_insert.py
"""
import glob
import json
import os
import random
import re
import time

import torch

ON_JOB = os.path.exists("/output")
LIMIT = int(os.environ.get("INS_LIMIT", "0")) or None
EPOCHS = float(os.environ.get("INS_EPOCHS", "1"))
find = lambda pattern, default: next(iter(glob.glob(f"/input/**/{pattern}", recursive=True)), default)
DATA = os.path.dirname(find("meta.json", "data/insert/meta.json")) if ON_JOB else "data/insert"
OUT = "/output/insert-head" if ON_JOB else "data/insert/head-smoke"
BASE = "distilroberta-base"
LETTERS = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
device = "cuda" if torch.cuda.is_available() else "cpu"


def encode(tok, rows, classes):
    """input ids and labels: at a token that starts a word, the class of the word inserted before it (0 = none); else -100."""
    idx = {w: i + 1 for i, w in enumerate(classes)}
    out = []
    for r in rows:
        enc = tok(r["text"], truncation=True, max_length=128, return_offsets_mapping=True)
        starts = {m.start() for m in LETTERS.finditer(r["text"])}
        ins = {o: idx[w] for o, w in r["ins"]}
        labels = []
        for a, b in enc["offset_mapping"]:
            # RoBERTa's offsets include a leading space on word-initial pieces; the word starts at a or a + 1
            s = a + 1 if b > a and r["text"][a:a + 1] == " " else a
            labels.append(ins.get(s, 0) if b > a and s in starts else -100)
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
    """Per gap: P(best class) and whether it is right; precision/recall of "insert" by threshold."""
    model.eval()
    hits = []
    with torch.no_grad():
        for ids, att, lab in batches(data, 128, False, pad):
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                p = model(input_ids=ids, attention_mask=att).logits.float().softmax(-1)
            sel = lab != -100
            best = p[..., 1:].max(-1)
            hits += list(zip(best.values[sel].tolist(), (best.indices[sel] + 1).tolist(), lab[sel].tolist()))
    pos = sum(y > 0 for _, _, y in hits)
    report = {}
    for t in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98):
        fired = [(c, y) for p, c, y in hits if p >= t]
        right = sum(c == y for c, y in fired)
        report[t] = {"fired": len(fired), "right": right, "false on none gaps": sum(y == 0 for _, y in fired),
                     "precision": right / max(len(fired), 1), "recall": right / max(pos, 1)}
    return {"gaps": len(hits), "inserts": pos, "by_threshold": report}


def main():
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(11)
    torch.manual_seed(11)
    meta = json.load(open(f"{DATA}/meta.json"))
    classes = meta["classes"]
    rows = {k: [json.loads(l) for l in open(f"{DATA}/{k}.jsonl", encoding="utf-8")][:LIMIT] for k in ("train", "dev")}
    tok = AutoTokenizer.from_pretrained(BASE)
    data = {k: encode(tok, v, classes) for k, v in rows.items()}
    print(f"encoded: train {len(data['train'])}, dev {len(data['dev'])}", flush=True)
    model = AutoModelForTokenClassification.from_pretrained(BASE, num_labels=len(classes) + 1).to(device)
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
    json.dump({"classes": classes, "base": BASE, "steps": steps, "seconds": time.time() - began, "dev": report}, open(f"{OUT}/head.json", "w"), indent=1)
    print("DONE", f"{time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
