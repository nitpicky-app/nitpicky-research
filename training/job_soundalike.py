"""Sound-alike head on a GPU: the browser model (debertabase-g8-best) stays frozen; each example's word is
read once from its last hidden layer at the word's first piece, and a small head (768 -> 256 -> members) learns which member of the
word's confusion set belongs there (nitpicky_data/soundalike.py). The browser model's own grammar output can't change.

Per set, a threshold is picked on dev so that at most 0.5% of correctly used words would be flagged; recall at that threshold is
reported. Writes /output/soundalike-head/{head.pt,head.json}.

Laptop smoke test: SA_LIMIT=300 python training/job_soundalike.py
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

LIMIT = int(os.environ.get("SA_LIMIT", "0")) or None
HEAD = os.environ.get("HEAD_NAME", "soundalike")  # G18b: "possessive" trains the possessive head on the same recipe
find = lambda pattern, default: next(iter(glob.glob(f"/input/**/{pattern}", recursive=True)), default)
DATA = os.path.dirname(find(f"{HEAD}/dev.jsonl", f"data/{HEAD}/dev.jsonl")) if ON_JOB else f"data/{HEAD}"
if ON_JOB and not os.path.exists(f"{DATA}/dev.jsonl"):
    DATA = os.path.dirname(find("dev.jsonl", ""))
MODEL = os.path.dirname(find("debertabase-g8-best/config.json", "data/job-gector/out/debertabase-g8-best/config.json"))
OUT = f"/output/{HEAD}-head" if ON_JOB else f"data/{HEAD}/head-smoke"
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


def features(model, tok, cfg, rows, batch=128):
    """The frozen model's last hidden layer at each example's word (its first piece), as the tagger sees the sentence."""
    feats, keep = [], []
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        enc = tok([["$START"] + r["tokens"] for r in chunk], return_tensors="pt", max_length=80, padding="longest", truncation=True,
                  is_split_into_words=True, add_special_tokens=not cfg.is_official_model)
        with torch.no_grad():  # fp32: DeBERTa v1 overflows in fp16
            hidden = model.bert(enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).last_hidden_state
        for i, r in enumerate(chunk):
            ids = enc.word_ids(i)
            j = next((j for j, w in enumerate(ids) if w == r["pos"] + 1), None)  # +1 for $START
            if j is not None:
                feats.append(hidden[i, j].float().cpu())
                keep.append(r)
        if s % (batch * 200) == 0:
            print(f"features {s}/{len(rows)}", flush=True)
    return torch.stack(feats), keep


def main():
    meta = json.load(open(f"{DATA}/meta.json"))
    members, sets = meta["members"], meta["sets"]
    rows = {k: [json.loads(line) for line in open(f"{DATA}/{k}.jsonl", encoding="utf-8")][:LIMIT] for k in ("train", "dev")}
    model, tok, cfg = load_model()
    began = time.time()
    data = {k: features(model, tok, cfg, v) for k, v in rows.items()}
    print(f"features done in {time.time() - began:.0f}s: train {len(data['train'][1])}, dev {len(data['dev'][1])}", flush=True)
    mask = torch.full((len(sets), len(members)), float("-inf"))
    for k, s in enumerate(sets):
        mask[k, s] = 0.0
    tensors = {k: (x.to(device), torch.tensor([r["label"] for r in rs], device=device), torch.tensor([r["set"] for r in rs], device=device),
                   torch.tensor([r["shown"] for r in rs], device=device)) for k, (x, rs) in data.items()}
    mask = mask.to(device)
    head = torch.nn.Sequential(torch.nn.Linear(tensors["train"][0].shape[1], 256), torch.nn.GELU(),
                               torch.nn.Dropout(0.1), torch.nn.Linear(256, len(members))).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    x, y, st, _ = tensors["train"]
    for epoch in range(int(os.environ.get("SA_EPOCHS", "12"))):
        head.train()
        order = torch.randperm(len(y), device=device)
        for s in range(0, len(y), 256):
            b = order[s:s + 256]
            loss = torch.nn.functional.cross_entropy(head(x[b]) + mask[st[b]], y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            dx, dy, dst, _ = tensors["dev"]
            acc = ((head(dx) + mask[dst]).argmax(-1) == dy).float().mean().item()
        print(f"epoch {epoch} loss {loss.item():.4f} dev accuracy {acc:.4f}", flush=True)
    # Per set: the lowest threshold on "a different member belongs here" that flags at most 0.5% of correctly used words.
    with torch.no_grad():
        dx, dy, dst, dshown = tensors["dev"]
        probs = torch.softmax(head(dx) + mask[dst], -1)
    thresholds, report = {}, {}
    for k, s in enumerate(sets):
        sel = dst == k
        if sel.sum() == 0:
            continue
        p, y_, shown = probs[sel], dy[sel], dshown[sel]
        best = p.max(-1)
        flag_member, flag_p = best.indices, best.values
        correct_use = shown == y_
        chosen = 1.01
        for t in [x / 100 for x in range(50, 100)] + [0.995, 0.999]:
            flagged = (flag_member != shown) & (flag_p >= t)
            if (flagged & correct_use).float().sum() / max(correct_use.sum(), 1) <= 0.005:
                chosen = t
                break
        flagged = (flag_member != shown) & (flag_p >= chosen)
        fixed = (flagged & ~correct_use & (flag_member == y_)).sum().item()
        report[" / ".join(" ".join(members[m]) for m in s)] = {
            "threshold": chosen, "slips caught and fixed": f"{fixed}/{int((~correct_use).sum())}",
            "false alarms on correct use": f"{int((flagged & correct_use).sum())}/{int(correct_use.sum())}",
            "wrong fix": int((flagged & ~correct_use & (flag_member != y_)).sum())}
        thresholds[k] = chosen
    print(json.dumps(report, indent=1), flush=True)
    os.makedirs(OUT, exist_ok=True)
    torch.save(head.state_dict(), f"{OUT}/head.pt")
    json.dump({"members": members, "sets": sets, "thresholds": thresholds, "report": report, "model": "debertabase-g8-best"},
              open(f"{OUT}/head.json", "w"), indent=1)
    print("DONE", f"{time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
