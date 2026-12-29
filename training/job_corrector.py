"""The corrector on a GPU: distilroberta-base with its language-model head, fine-tuned to read the text with the
wrong word in it and give, at each word's first piece, the first piece of the word it should be (nearly always its own). Data: nitpicky_data/reword_rows.py
(data/corrector/{train,dev}.jsonl). fp16 (T4: no bf16). Writes /output/corrector-head (model in fp16 + tokenizer + head.json with the dev results by margin).

Laptop smoke test: CR_LIMIT=200 CR_EPOCHS=1 python training/job_corrector.py
"""
import glob
import json
import os
import random
import re
import time

import torch

ON_JOB = os.path.exists("/output")
LIMIT = int(os.environ.get("CR_LIMIT", "0")) or None
EPOCHS = float(os.environ.get("CR_EPOCHS", "2"))
SEED = int(os.environ.get("CR_SEED", "11"))
find = lambda pattern, default: next(iter(glob.glob(f"/input/**/{pattern}", recursive=True)), default)
DATA = os.environ.get("CR_DATA") or (os.path.dirname(find("meta.json", "data/corrector/meta.json")) if ON_JOB else "data/corrector")
OUT = os.environ.get("CR_OUT") or ("/output/corrector-head" if ON_JOB else "data/corrector/head-smoke")
BASE = "distilroberta-base"
FIX_WEIGHT = 5.0  # a word to fix counts as this many words to keep
MAX_LEN = 224     # two sentences before and the row's own
LETTERS = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
device = "cuda" if torch.cuda.is_available() else "cpu"


def encode(tok, rows):
    """(input ids, labels, is this a fix): at each word's first piece the first piece of the right word, else -100. A fix that shares its first piece with the typed
    word can't be told apart there and is left out of the loss."""
    out, lost = [], 0
    for r in rows:
        enc = tok(r["text"], truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
        starts = {m.start() for m in LETTERS.finditer(r["text"])}
        fixes = {s: w for s, _, w in r["fixes"]}
        ids, labels, fix = enc["input_ids"], [], []
        for i, (a, b) in enumerate(enc["offset_mapping"]):
            spaced = b > a and r["text"][a:a + 1] == " "
            s = a + 1 if spaced else a
            lead = spaced or tok.convert_ids_to_tokens(ids[i]).startswith("Ġ")
            if not (b > a and s in starts):
                labels.append(-100), fix.append(False)
            elif s in fixes:
                want = tok((" " if lead else "") + fixes[s], add_special_tokens=False)["input_ids"][0]
                lost += want == ids[i]
                labels.append(-100 if want == ids[i] else want), fix.append(want != ids[i])
            else:
                labels.append(ids[i]), fix.append(False)
        out.append((ids, labels, fix))
    print(f"{sum(sum(f) for *_, f in out)} fixes to learn, {lost} share their first piece with the typed word", flush=True)
    return out


def batches(data, size, shuffle, pad):
    """Batches of rows of like length (sorted within blocks of 50 batches)."""
    order = list(range(len(data)))
    if shuffle:
        random.shuffle(order)
    order = [i for b in range(0, len(order), size * 50) for i in sorted(order[b:b + size * 50], key=lambda i: len(data[i][0]))]
    starts = list(range(0, len(order), size))
    if shuffle:
        random.shuffle(starts)
    for s in starts:
        chunk = [data[i] for i in order[s:s + size]]
        n = max(len(x) for x, *_ in chunk)
        ids = torch.full((len(chunk), n), pad)
        lab, fix = torch.full((len(chunk), n), -100), torch.zeros((len(chunk), n), dtype=torch.bool)
        for i, (x, y, f) in enumerate(chunk):
            ids[i, :len(x)], lab[i, :len(y)], fix[i, :len(f)] = torch.tensor(x), torch.tensor(y), torch.tensor(f)
        yield ids.to(device), (ids != pad).long().to(device), lab.to(device), fix.to(device)


def logits_at(model, ids, att, at):
    """The language-model head only where it is needed (50,265 words wide)."""
    hidden = model.roberta(input_ids=ids, attention_mask=att).last_hidden_state
    return model.lm_head(hidden[at])


def evaluate(model, data, pad):
    """By margin t: how many words the best other word beats the typed one by t or more, and how many of those are the right fix."""
    model.eval()
    hits = []
    with torch.no_grad():
        for ids, att, lab, fix in batches(data, 64, False, pad):
            at = lab != -100
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                p = logits_at(model, ids, att, at)
            p = p.float().log_softmax(-1)
            own = p.gather(1, ids[at][:, None])[:, 0]
            best, word = p.scatter(1, ids[at][:, None], -99.0).max(-1)
            hits += list(zip((best - own).tolist(), (word == lab[at]).tolist(), fix[at].tolist()))
    pos = sum(f for *_, f in hits)
    report = {}
    for t in (-2, 0, 1, 2, 3, 4, 6):
        fired = [(r, f) for m, r, f in hits if m >= t]
        good = sum(r and f for r, f in fired)
        report[t] = {"fired": len(fired), "right": good, "precision": good / max(len(fired), 1), "recall": good / max(pos, 1)}
    return {"words": len(hits), "fixes": pos, "by_margin": report}


def main():
    from transformers import AutoModelForMaskedLM, AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(SEED)
    torch.manual_seed(SEED)
    rows = {k: [json.loads(x) for x in open(f"{DATA}/{k}.jsonl", encoding="utf-8")][:LIMIT] for k in ("train", "dev")}
    tok = AutoTokenizer.from_pretrained(BASE)
    data = {k: encode(tok, v) for k, v in rows.items()}
    print(f"encoded: train {len(data['train'])}, dev {len(data['dev'])} on {device}", flush=True)
    model = AutoModelForMaskedLM.from_pretrained(BASE).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    size = 32
    steps = max(1, int(len(data["train"]) / size * EPOCHS))
    sched = get_linear_schedule_with_warmup(opt, steps // 20, steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    began, step = time.time(), 0
    while step < steps:
        model.train()
        for ids, att, lab, fix in batches(data["train"], size, True, tok.pad_token_id):
            at = lab != -100
            if not at.any():
                continue
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                out = logits_at(model, ids, att, at)
            each = torch.nn.functional.cross_entropy(out.float(), lab[at], reduction="none")
            w = torch.where(fix[at], FIX_WEIGHT, 1.0)
            loss = (each * w).sum() / w.sum()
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
    json.dump({"base": BASE, "steps": steps, "seed": SEED, "seconds": time.time() - began, "dev": report}, open(f"{OUT}/head.json", "w"), indent=1)
    print("DONE", f"{time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
