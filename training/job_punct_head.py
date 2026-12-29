"""Punctuation head on a GPU: the browser model (debertabase-g8-best) stays frozen; a small head reads its
last hidden layer at each word's first piece and predicts the mark after the word (none, comma, full stop, question mark), from the
same windows as the separate run-on model (nitpicky_data/punct_restore.py), so dev scores compare directly with it.

Writes /output/punct-head/{head.pt,head.json}. Laptop smoke test: PH_LIMIT=50 python training/job_punct_head.py
"""
import glob
import json
import os
import subprocess
import sys
import time

ON_JOB = os.path.exists("/output")
if ON_JOB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.22.1", "sentencepiece", "protobuf",
                    "git+https://github.com/gotutiyan/gector"], check=True)

import torch  # noqa: E402

LABELS = ["O", "COMMA", "PERIOD", "QUESTION"]
LIMIT = int(os.environ.get("PH_LIMIT", "0")) or None
TRAIN_WINDOWS = int(os.environ.get("PH_TRAIN", "45000"))
MAX_WORDS = 60  # the browser model reads 80 pieces
find = lambda pattern, default: next(iter(glob.glob(f"/input/**/{pattern}", recursive=True)), default)
DATA = os.path.dirname(find("punct/dev.jsonl", "") or find("dev.jsonl", "data/punct/dev.jsonl")) if ON_JOB else "data/punct"
MODEL = os.path.dirname(find("debertabase-g8-best/config.json", "data/job-gector/out/debertabase-g8-best/config.json"))
OUT = "/output/punct-head" if ON_JOB else "data/punct/head-smoke"
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    import gector.modeling
    from gector.modeling import GECToR, GECToRConfig
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    load = gector.modeling.AutoModel.from_pretrained  # its constructor fetches the base encoder; the checkpoint holds every weight
    gector.modeling.AutoModel.from_pretrained = lambda name, **kw: AutoModel.from_config(AutoConfig.from_pretrained(name), **kw)
    try:
        model = GECToR.from_pretrained(MODEL).eval().to(device)
    finally:
        gector.modeling.AutoModel.from_pretrained = load
    return model, AutoTokenizer.from_pretrained(MODEL), GECToRConfig.from_pretrained(MODEL)


def features(model, tok, cfg, rows, batch=64):
    """Per word: the frozen model's last hidden layer at its first piece (fp16 to save memory), and its label."""
    xs, ys = [], []
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        enc = tok([["$START"] + r["words"] for r in chunk], return_tensors="pt", max_length=80, padding="longest", truncation=True,
                  is_split_into_words=True, add_special_tokens=not cfg.is_official_model)
        with torch.no_grad():  # fp32: DeBERTa v1 overflows in fp16
            hidden = model.bert(enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).last_hidden_state
        for i, r in enumerate(chunk):
            seen = set()
            for j, w in enumerate(enc.word_ids(i)):
                if w is None or w == 0 or w in seen:
                    continue
                seen.add(w)
                xs.append(hidden[i, j].half().cpu())
                ys.append(LABELS.index(r["labels"][w - 1]))
        if s % (batch * 100) == 0:
            print(f"features {s}/{len(rows)}", flush=True)
    return torch.stack(xs), torch.tensor(ys)


def main():
    load = lambda name, n: [r for r in (json.loads(line) for line in open(f"{DATA}/{name}.jsonl", encoding="utf-8")) if len(r["words"]) <= MAX_WORDS][:n]
    rows = {"train": load("train", LIMIT or TRAIN_WINDOWS), "dev": load("dev", LIMIT)}
    if os.path.exists(f"{DATA}/casual_train.jsonl") and os.environ.get("PH_CASUAL", "1") == "1":  # Casual run-ons
        rows["train"] += load("casual_train", LIMIT)
        rows["casual_dev"] = load("casual_dev", LIMIT)
    model, tok, cfg = load_model()
    began = time.time()
    data = {k: features(model, tok, cfg, v) for k, v in rows.items()}
    print(f"features done in {time.time() - began:.0f}s: train {len(data['train'][1])} words, dev {len(data['dev'][1])}", flush=True)
    head = torch.nn.Sequential(torch.nn.Linear(data["train"][0].shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.1),
                               torch.nn.Linear(256, len(LABELS))).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    x, y = data["train"][0].to(device), data["train"][1].to(device)
    devs = {k: (v[0].to(device).float(), v[1].to(device)) for k, v in data.items() if k != "train"}
    best, report = -1, None
    for epoch in range(int(os.environ.get("PH_EPOCHS", "8"))):
        head.train()
        order = torch.randperm(len(y), device=device)
        for s in range(0, len(y), 1024):
            b = order[s:s + 1024]
            loss = torch.nn.functional.cross_entropy(head(x[b].float()), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        reps = {}
        for name, (dx, dy) in devs.items():
            with torch.no_grad():
                pred = head(dx).argmax(-1)
            rep = {}
            for c in range(1, 4):
                tp = ((pred == c) & (dy == c)).sum().item()
                p, r = tp / max((pred == c).sum().item(), 1), tp / max((dy == c).sum().item(), 1)
                rep[LABELS[c]] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(p + r, 1e-9), 4)}
            reps[name] = rep
            print(f"epoch {epoch} {name} {json.dumps(rep)}", flush=True)
        rep = reps
        mean = sum(v["f1"] for r_ in reps.values() for v in r_.values()) / (3 * len(reps))
        print(f"epoch {epoch} loss {loss.item():.4f} mean F1 {mean:.4f}", flush=True)
        if mean > best:
            best, report = mean, rep
            os.makedirs(OUT, exist_ok=True)
            torch.save(head.state_dict(), f"{OUT}/head.pt")
    json.dump({"labels": LABELS, "dev": report, "mean_f1": best, "model": "debertabase-g8-best", "max_words": MAX_WORDS},
              open(f"{OUT}/head.json", "w"), indent=1)
    print("DONE", f"{time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
