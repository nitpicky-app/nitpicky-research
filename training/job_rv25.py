"""RV25 on a GPU: fine-tune the gate's NLI cross-encoder (MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli, MIT) into a
meaning-slip checker. Input (original, rewrite); score = P(entailment) from the kept 3-way head; loss = binary cross-entropy on it
(faithful -> 1, slip -> 0). 2 epochs, lr 1e-5, batch 16, max 384 tokens, 6% warmup, fp16 autocast (T4 has no bf16), seed 25.
The epoch kept = higher validation recall at 5% validation false flags; its 5% threshold is saved (rv25-train.json) and fixed.
Reads the private dataset your-name/nitpicky-rv25-data (rv25-train.jsonl, rv25-val.jsonl). Writes /output/rv25-meaning/.
"""
import glob
import json
import os
import random
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "protobuf"], check=False)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

BASE = os.environ.get("RV25_BASE", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
OUT = "/output/rv25-meaning"
EPOCHS, LR, BATCH, MAX_LEN, SEED = 2, 1e-5, 16, 384, 25
DATA = os.path.dirname(glob.glob("/input/**/rv25-train.jsonl", recursive=True)[0])
load = lambda name: [json.loads(l) for l in open(f"{DATA}/{name}", encoding="utf-8")]
train, val = load("rv25-train.jsonl"), load("rv25-val.jsonl")
random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSequenceClassification.from_pretrained(BASE, dtype=torch.float32).cuda()  # fp32 master weights; the checkpoint loads as fp16
assert model.config.id2label[0].lower().startswith("entail"), model.config.id2label


def batches(rows, size, shuffle):
    order = list(range(len(rows)))
    if shuffle:
        random.shuffle(order)
    for k in range(0, len(order), size):
        part = [rows[i] for i in order[k:k + size]]
        enc = tok([r["a"] for r in part], [r["b"] for r in part], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        yield {k: v.cuda() for k, v in enc.items()}, torch.tensor([float(r["label"]) for r in part]).cuda(), part


def p_faithful(rows):
    model.eval()
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for enc, _, _ in batches(rows, 64, False):
            out += model(**enc).logits.float().softmax(-1)[:, 0].tolist()
    model.train()
    return np.asarray(out)


def val_report():
    sc = np.asarray(p_faithful(val))
    lab = np.asarray([r["label"] for r in val])
    faithful = np.sort(sc[lab == 1])
    t = float(faithful[int(np.floor(0.05 * len(faithful)))])  # rv_meaning.operating_point: flag when score < t
    flag = sc < t
    kinds = sorted({r["kind"] for r in val if r["label"] == 0})
    return {"threshold_val_5pct": t, "recall": float(flag[lab == 0].mean()), "false_flags": float(flag[lab == 1].mean()),
            "by_kind": {k: round(float(np.mean([f for f, r in zip(flag, val) if r["kind"] == k])), 3) for k in kinds}}


opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps = EPOCHS * -(-len(train) // BATCH)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler("cuda")
history = [{"epoch": 0, **val_report()}]
print("start", history[-1], flush=True)
best = -1.0
began = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    losses = []
    for step, (enc, y, _) in enumerate(batches(train, BATCH, True)):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**enc).logits
        logp = logits.float().log_softmax(-1)  # loss in fp32
        log_ent = logp[:, 0]
        log_not = torch.log1p(-log_ent.exp().clamp(max=1 - 1e-6))
        loss = -(y * log_ent + (1 - y) * log_not).mean()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(loss.item())
        if step % 200 == 0:
            print(f"epoch {epoch} step {step} loss {np.mean(losses[-200:]):.4f} {time.time() - began:.0f}s", flush=True)
    history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **val_report()})
    print(history[-1], flush=True)
    if history[-1]["recall"] > best:
        best = history[-1]["recall"]
        model.save_pretrained(OUT, safe_serialization=True)
        tok.save_pretrained(OUT)
        kept = history[-1]
json.dump({"base": BASE, "epochs": EPOCHS, "lr": LR, "batch": BATCH, "max_len": MAX_LEN, "seed": SEED, "train_rows": len(train),
           "val_rows": len(val), "kept_epoch": kept["epoch"], "threshold_val_5pct": kept["threshold_val_5pct"], "history": history,
           "minutes": (time.time() - began) / 60}, open(f"{OUT}/rv25-train.json", "w"), indent=1)
print("DONE", kept, flush=True)
