"""The article/preposition slot head on a GPU. SE2's encoder (debertabase-se2-best) stays frozen (fp32: DeBERTa v1
overflows in fp16) and reads each sentence as the tagger does ("$START" + words, 80 pieces). Two small heads learn on its last
hidden layer (nitpicky_model/ap_head.py has the same shapes):
  slot  at each V_AP word's first piece: which V_AP member belongs there ("" = delete)
  gap   at each gap before a word (both neighbours' first pieces): which V_FW word is missing there ("" = none)
Data: nitpicky_data/ap1.py (data/ap1/{train,dev}.jsonl, meta.json). Thresholds are calibrated afterwards on the test machine
(nitpicky_eval/ap1.py calibrate). Writes /output/ap-head/{head.pt,head.json} after every epoch.

Laptop smoke test: AP_LIMIT=300 AP_EPOCHS=1 python training/job_ap_head.py
"""
import glob
import json
import os
import random
import subprocess
import sys
import time

ON_JOB = os.path.exists("/output")
if ON_JOB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.22.1", "sentencepiece", "protobuf",
                    "git+https://github.com/gotutiyan/gector"], check=True)

import torch  # noqa: E402

LIMIT = int(os.environ.get("AP_LIMIT", "0")) or None
EPOCHS = int(os.environ.get("AP_EPOCHS", "2"))
BATCH = 64
find = lambda pattern, default: next(iter(glob.glob(f"/input/**/{pattern}", recursive=True)), default)
DATA = os.path.dirname(find("ap1-meta.json", "")) if ON_JOB else "data/ap1"
PREFIX = "ap1-" if ON_JOB else ""  # the dataset's file names (your-name/nitpicky-ap-data)
MODEL = os.path.dirname(find("nitpicky-se2-out/config.json", find("debertabase-se2-best/config.json", ""))) if ON_JOB else \
    "data/job-gector/out/debertabase-se2-best"
OUT = "/output/ap-head" if ON_JOB else "data/ap1/head-smoke"
device = "cuda" if torch.cuda.is_available() else "cpu"


def heads(n_gap, n_slot, dim=768):
    mlp = lambda i, o: torch.nn.Sequential(torch.nn.Linear(i, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, o))
    return torch.nn.ModuleDict({"gap": mlp(2 * dim, n_gap), "slot": mlp(dim, n_slot)})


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


def batch_tensors(model, tok, cfg, rows, gap_idx, slot_idx, ap):
    """Hidden states, then (gap features, gap labels, slot features, slot labels, slot shown) for the batch."""
    enc = tok([["$START"] + r["tokens"] for r in rows], return_tensors="pt", max_length=80, padding="longest", truncation=True,
              is_split_into_words=True, add_special_tokens=not cfg.is_official_model)
    with torch.no_grad():
        hidden = model.bert(enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).last_hidden_state
    gl, gr, gy, sp, sy, ss = [], [], [], [], [], []
    for i, r in enumerate(rows):
        first = {}
        for j, w in enumerate(enc.word_ids(i)):
            if w is not None and w not in first:
                first[w] = j
        toks = r["tokens"]
        for j in range(1, len(toks)):
            if j + 1 in first and toks[j][:1].isalpha():
                gl.append((i, first[j]))
                gr.append((i, first[j + 1]))
                gy.append(gap_idx[r["gap"].get(str(j), "")])
        for j, t in enumerate(toks):
            if j + 1 in first and t.lower() in ap:
                sp.append((i, first[j + 1]))
                sy.append(slot_idx[r["slot"].get(str(j), t.lower())])
                ss.append(slot_idx[t.lower()])
    pick = lambda ix: hidden[[a for a, _ in ix], [b for _, b in ix]] if ix else hidden.new_zeros((0, hidden.shape[-1]))
    t = lambda v: torch.tensor(v, dtype=torch.long, device=device)
    return torch.cat([pick(gl), pick(gr)], -1), t(gy), pick(sp), t(sy), t(ss)


def batches(rows, rng):
    """Batches of similar length (less padding), in random order."""
    order = sorted(range(len(rows)), key=lambda k: (len(rows[k]["tokens"]), rng.random()))
    out = [order[s:s + BATCH] for s in range(0, len(order), BATCH)]
    rng.shuffle(out)
    return out


def main():
    meta = json.load(open(f"{DATA}/{PREFIX}meta.json", encoding="utf-8"))
    gap_classes, slot_classes = meta["gap_classes"], meta["slot_classes"]
    gap_idx, slot_idx = {w: k for k, w in enumerate(gap_classes)}, {w: k for k, w in enumerate(slot_classes)}
    ap = set(slot_classes) - {""}
    rows = {k: [json.loads(line) for line in open(f"{DATA}/{PREFIX}{k}.jsonl", encoding="utf-8")][:LIMIT] for k in ("train", "dev")}
    model, tok, cfg = load_model()
    head = heads(len(gap_classes), len(slot_classes)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    rng = random.Random(1133)
    steps = EPOCHS * ((len(rows["train"]) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * max(0.02, 1 - s / steps))
    began, report = time.time(), {}
    for epoch in range(EPOCHS):
        head.train()
        for n, b in enumerate(batches(rows["train"], rng)):
            gx, gy, sx, sy, _ = batch_tensors(model, tok, cfg, [rows["train"][k] for k in b], gap_idx, slot_idx, ap)
            loss = torch.nn.functional.cross_entropy(head["gap"](gx), gy)
            if len(sy):
                loss = loss + torch.nn.functional.cross_entropy(head["slot"](sx), sy)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if n % 500 == 0:
                print(f"epoch {epoch} batch {n} loss {loss.item():.4f} ({time.time() - began:.0f} s)", flush=True)
        head.eval()
        gp, gt, spp, st, ssh = [], [], [], [], []
        with torch.no_grad():
            for b in batches(rows["dev"], rng):
                gx, gy, sx, sy, ss = batch_tensors(model, tok, cfg, [rows["dev"][k] for k in b], gap_idx, slot_idx, ap)
                gp.append(torch.softmax(head["gap"](gx), -1).cpu())
                gt.append(gy.cpu())
                spp.append(torch.softmax(head["slot"](sx), -1).cpu())
                st.append(sy.cpu())
                ssh.append(ss.cpu())
        gp, gt, spp, st, ssh = (torch.cat(x) for x in (gp, gt, spp, st, ssh))
        rep = {}
        for name, p, y, shown in (("gap", gp, gt, torch.zeros_like(gt)), ("slot", spp, st, ssh)):
            best = p.max(-1)
            for th in (0.5, 0.7, 0.9, 0.97):
                flag = (best.indices != shown) & (best.values >= th)
                right = flag & (best.indices == y)
                errors = int((y != shown).sum())
                rep[f"{name} @{th}"] = {"precision": round(int(right.sum()) / max(int(flag.sum()), 1), 4),
                                        "recall": round(int(right.sum()) / max(errors, 1), 4), "flags": int(flag.sum()),
                                        "false alarms on correct": int((flag & (y == shown)).sum()), "errors": errors,
                                        "slots": len(y)}
        report[f"epoch {epoch}"] = rep
        print(json.dumps(rep, indent=1), flush=True)
        os.makedirs(OUT, exist_ok=True)
        torch.save(head.state_dict(), f"{OUT}/head.pt")
        json.dump({"gap_classes": gap_classes, "slot_classes": slot_classes, "model": "debertabase-se2-best", "epochs": epoch + 1,
                   "train_rows": len(rows["train"]), "dev_report": report, "thresholds": {}, "seconds": round(time.time() - began)},
                  open(f"{OUT}/head.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("DONE", f"{time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
