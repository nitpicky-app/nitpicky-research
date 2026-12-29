"""RV26 on two GPUs: gate rv1's meaning and style checks on the ReST candidates (rw1's models and its sentence-level
meaning rule, on the GPU), the usable ones ranked (least change, then higher style), then the RV25d verifier (Gemma 4 31B-it, bnb
4-bit, RV25c's prompt and P(CHANGED) scoring from training/job_rv25c.py, flag when P(CHANGED) > 0.0331) over them in rank order.
Reads the private dataset your-name/nitpicky-rv26-verify:
  cands.jsonl   {id, src, src_sents, cands: [{out, change, out_sents, grammar_added}]}, inputs in a random order (seed 26); the
                laptop already applied rewrite.passes, the template tag and the 10% floor, and computed grammar_added (GECToR)
  calib.jsonl   {id, src, out, p_gpu}: A-mid dev pairs the GPU scored in RV25d, re-scored here first (flag agreement)
  nli/, style/  rw1's DeBERTa-v3-base MNLI/FEVER/ANLI and StyleDistance
Per input the usable candidates are verified in rank order until one is not flagged; scoring stops at DEADLINE_H of kernel time.
Writes /output/ranked.jsonl, verify.jsonl {id, k, p_changed, answer_token}, calib.jsonl, verify-meta.json. fp16 compute
for the 31B (T4 has no bf16; NaN on calibration items -> fp32 compute); the checks run in fp32.
"""
MEANING_MIN, STYLE_MIN = 0.5, 0.8  # nitpicky_eval/rw1.py
REPO, THRESHOLD, DEADLINE_H = "unsloth/gemma-4-31B-it-unsloth-bnb-4bit", 0.0331, 6.0


def rank(cands):
    """The usable candidates (meaning >= 0.5, style >= 0.8, no added grammar errors), least change first, ties by higher style."""
    ok = [c for c in cands if c["meaning"] >= MEANING_MIN and c["style"] >= STYLE_MIN and c["grammar_added"] <= 0]
    return sorted(ok, key=lambda c: (c["change"], -c["style"], c["out"]))


def main():
    import collections
    import glob
    import json
    import os
    import time
    began = time.time()
    data = os.environ.get("RV26V_DATA") or os.path.dirname(glob.glob("/input/**/cands.jsonl", recursive=True)[0])
    odir = os.environ.get("RV26V_OUT", "/output")  # RS2b: the same code on GPU (RV26V_*: data dir, out dir, GPU memory, hours)
    deadline_h = float(os.environ.get("RV26V_HOURS", DEADLINE_H))
    src = open(f"{data}/job_rv25c.py", encoding="utf-8").read().replace("__PAIRS__", repr("[]"), 1).replace("__ONLY__", "")
    ns = {"__name__": "rv25c"}
    exec(src[:src.index('if __name__ == "__main__":')], ns)  # pip install, ASK, prompts(), score(): RV25c/d's prompt and scoring
    torch, prompts = ns["torch"], ns["prompts"]
    from transformers import (AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer,
                              BitsAndBytesConfig)
    read = lambda p: [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
    items, calib = read(f"{data}/cands.jsonl"), read(f"{data}/calib.jsonl")
    meta = {"repo": REPO, "threshold": THRESHOLD}

    # ---- gate rv1's meaning (weakest sentence, both ways) and style (StyleDistance cosine), as rw1.meaning / rw1.style
    nli_dir = os.environ.get("RV26V_NLI") or os.path.dirname(glob.glob(f"{data}/**/nli/config.json", recursive=True)[0])
    style_dir = os.environ.get("RV26V_STYLE") or os.path.dirname(glob.glob(f"{data}/**/style/config.json", recursive=True)[0])
    tok, nli = AutoTokenizer.from_pretrained(nli_dir), AutoModelForSequenceClassification.from_pretrained(nli_dir).cuda().eval()
    jobs = []  # (item index, cand index, premise, hypothesis)
    for i, r in enumerate(items):
        for j, c in enumerate(r["cands"]):
            for premise, sents, text in ((r["src"], c["out_sents"], c["out"]), (c["out"], r["src_sents"], r["src"])):
                jobs += [(i, j, premise, h) for h in (sents or [text])]
    order = sorted(range(len(jobs)), key=lambda k: len(jobs[k][2]) + len(jobs[k][3]))
    worst = collections.defaultdict(lambda: 1.0)
    with torch.inference_mode():
        for s in range(0, len(order), 64):
            part = [jobs[k] for k in order[s:s + 64]]
            enc = tok([p for _, _, p, _ in part], [h for _, _, _, h in part], truncation=True, max_length=512, padding=True,
                      return_tensors="pt").to("cuda")
            for (i, j, _, _), p in zip(part, nli(**enc).logits.softmax(-1)[:, 0].tolist()):  # label 0 = entailment
                worst[i, j] = min(worst[i, j], p)
    del nli
    stok, smodel = AutoTokenizer.from_pretrained(style_dir), AutoModel.from_pretrained(style_dir).cuda().eval()
    texts = sorted({t for r in items for t in [r["src"], *(c["out"] for c in r["cands"])]}, key=len)
    emb = {}
    with torch.inference_mode():
        for s in range(0, len(texts), 64):
            enc = stok(texts[s:s + 64], truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
            h, m = smodel(**enc).last_hidden_state, enc["attention_mask"].unsqueeze(-1).float()
            for t, v in zip(texts[s:s + 64], (h * m).sum(1) / m.sum(1)):
                emb[t] = v
    del smodel
    torch.cuda.empty_cache()
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(emb[a][None], emb[b][None])[0])
    ranked = []
    for i, r in enumerate(items):
        cands = [{**c, "meaning": worst[i, j], "style": cos(r["src"], c["out"])} for j, c in enumerate(r["cands"])]
        ranked.append({"id": r["id"], "src": r["src"], "all": len(cands), "cands": [
            {k: c[k] for k in ("out", "change", "meaning", "style", "grammar_added")} for c in rank(cands)]})
    with open(f"{odir}/ranked.jsonl", "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ranked))
    meta.update(nli_pairs=len(jobs), checks_s=time.time() - began, with_usable=sum(bool(r["cands"]) for r in ranked),
                usable=sum(len(r["cands"]) for r in ranked), candidates=sum(r["all"] for r in ranked))
    print("checks", meta, flush=True)

    # ---- the RV25d verifier
    tok = AutoTokenizer.from_pretrained(REPO)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("CHANGED", "SAME")]

    def load(compute):
        kw = dict(device_map="auto", dtype=compute, max_memory={0: os.environ["RV26V_MEM"]} if os.environ.get("RV26V_MEM") else {0: "11GiB", 1: "14GiB"},
                  quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute))
        try:
            model = AutoModelForCausalLM.from_pretrained(REPO, **kw).eval()
        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(REPO, **kw).eval()
        for m in model.modules():  # a pre-quantized checkpoint keeps its own config's compute dtype (bf16): set it
            if hasattr(m, "compute_dtype"):
                m.compute_dtype = compute
        return model

    def score(model, texts):
        """RV25c's score() with logits for the last position only (the full 262k-word logits of every position ran a T4 out of
        memory); the same P(CHANGED) renormalized over the two answers' first tokens."""
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        pair = torch.log_softmax(logits[:, ids], dim=-1).exp()
        return [(float(q[0]), int(t) in ids) for q, t in zip(pair, logits.argmax(-1))]

    def run(model, pairs, batch=8):
        texts = prompts(REPO, tok, pairs)
        out = []
        for s in range(0, len(texts), batch):
            out += score(model, texts[s:s + batch])
        return out

    compute = torch.float16
    model = load(compute)
    if not all(p == p for p, _ in run(model, [{"src": c["src"], "out": c["out"]} for c in calib[:8]])):
        del model
        torch.cuda.empty_cache()
        compute = torch.float32
        model = load(compute)
    meta["compute"], meta["load_done_h"] = str(compute), (time.time() - began) / 3600
    t0 = time.time()
    got = run(model, [{"src": c["src"], "out": c["out"]} for c in calib])
    meta["calib_s_per_item"] = (time.time() - t0) / len(calib)
    with open(f"{odir}/calib.jsonl", "w", encoding="utf-8") as f:
        f.write("".join(json.dumps({"id": c["id"], "p_t4": p, "p_gpu": c["p_gpu"], "answer_token": a}) + "\n" for c, (p, a) in zip(calib, got)))
    both = [(p > THRESHOLD, c["p_gpu"] > THRESHOLD) for c, (p, _) in zip(calib, got)]
    meta["calib"] = {"items": len(both), "flag_agree": sum(a == b for a, b in both) / len(both), "flagged_gpu": sum(b for _, b in both),
                     "flagged_t4": sum(a for a, _ in both), "both": sum(a and b for a, b in both)}
    print("calibration", meta, flush=True)

    byid = {r["id"]: r for r in ranked}
    queue = collections.deque((r["id"], 0) for r in ranked if r["cands"])  # random input order; a fallback goes to the front
    done, t0 = 0, time.time()
    with open(f"{odir}/verify.jsonl", "a", encoding="utf-8") as f:
        while queue and time.time() - began < deadline_h * 3600:
            part = [queue.popleft() for _ in range(min(8, len(queue)))]
            res = run(model, [{"src": byid[i]["src"], "out": byid[i]["cands"][k]["out"]} for i, k in part])
            for (i, k), (p, a) in zip(part, res):
                f.write(json.dumps({"id": i, "k": k, "p_changed": p, "answer_token": a}) + "\n")
                if p > THRESHOLD and k + 1 < len(byid[i]["cands"]):
                    queue.appendleft((i, k + 1))
            f.flush()
            done += len(part)
            if done % 400 < 8:
                print(f"{done} verified, {len(queue)} jobs left, {(time.time() - t0) / done:.2f} s/item", flush=True)
    meta.update(verified=done, s_per_item=(time.time() - t0) / max(1, done), jobs_left=len(queue), hours=(time.time() - began) / 3600)
    json.dump(meta, open(f"{odir}/verify-meta.json", "w"), indent=1)
    print("DONE", meta, flush=True)


if __name__ == "__main__":
    main()
