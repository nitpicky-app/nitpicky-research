"""RV8-RV11 on a GPU (data worker). Run by training/launch_rv.py, which copies in the inputs from
nitpicky_data/rv_data.py, nitpicky_data/rv_filters.py, training/run_state.py and the RW2b adapter. Phases, each resumable and written
as it goes:

  C first, then A, B, D:
  A  checks-inputs.jsonl  -> checks.outputs.jsonl    aligned NLI both ways (DeBERTa-v3-base MNLI/FEVER/ANLI, fp32) + StyleDistance
  B  student-inputs.jsonl -> student.outputs.jsonl   the RW2b student (Qwen3-1.7B + LoRA, bf16): greedy + SAMPLES at T 0.7 / top-p 0.8 / top-k 20
  C  degrade-inputs.jsonl -> degrade.outputs.jsonl   Gemma 4 12B-it (Apache 2.0) makes each human passage less clear (rv_data.DEGRADE_ASK)
  D  the same checks on B's samples and C's degradations -> student.checks.jsonl, degrade.checks.jsonl
Then DONE. MAX_MINUTES stops phase C early (what is written comes back).
"""
import json
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

from rv_filters import aligned_pairs, aligned_score, clean_output

NLI = os.environ.get("NLI", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")  # the test machine's data/models/rw1 copies, from the same repos
STYLE = os.environ.get("STYLE", "StyleDistance/styledistance")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # cpu: the test machine smoke test only
os.environ.setdefault("TASK", "rewrite")  # run_state.prompt: the rewriter's prompt
DEGRADER = os.environ.get("DEGRADER", "google/gemma-4-12B-it")
STUDENT_BASE, ADAPTER = "Qwen/Qwen3-1.7B", "Qwen3-1.7B-rw2x6-adapter"
SAMPLES = int(os.environ.get("SAMPLES", "5"))
MAX_MINUTES = float(os.environ.get("MAX_MINUTES", "70"))
T0 = time.time()
STALL_SECONDS = 180  # a generate() call has twice hung with the GPU idle: the watchdog exits, the runner restarts
_beat = {"t": time.time(), "on": False}


def beat(on=True):
    _beat.update(t=time.time(), on=on)


def watchdog():
    import threading

    def run():
        while True:
            time.sleep(10)
            if _beat["on"] and time.time() - _beat["t"] > STALL_SECONDS:
                print(f"[{(time.time() - T0) / 60:.1f} min] STALLED for {STALL_SECONDS} s: exiting for a restart", flush=True)
                os._exit(3)
    threading.Thread(target=run, daemon=True).start()


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")] if os.path.exists(path) else []


def log(*a):
    print(f"[{(time.time() - T0) / 60:.1f} min]", *a, flush=True)


def free():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- checks (A, D)

_spacy = None


@__import__("functools").lru_cache(maxsize=None)  # each text is split up to four times by aligned_pairs
def split(text):
    global _spacy
    if _spacy is None:
        import spacy
        _spacy = spacy.load("en_core_web_sm")  # what errant.load("en") loads on the test machine (rw1.sentences)
    return tuple(s.text.strip() for s in _spacy(text).sents if s.text.strip())


def checks(items, out_path):
    """items: [{id, src, out}] -> rows {id, meaning_aligned, meaning_rw1, style} (meaning_rw1 = RW1's whole-passage-premise score)."""
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    done = {r["id"] for r in read(out_path)}
    items = [it for it in items if it["id"] not in done and it["out"]]
    if not items:
        return
    log(f"checks: {len(items)} items -> {out_path}")
    pairs = {it["id"]: aligned_pairs(it["src"], it["out"], split) for it in items}
    flat = [(i, k, p, h) for i, ps in pairs.items() for k, (p, h, _, _) in enumerate(ps)]
    log(f"checks: {len(flat)} NLI pairs")
    tok = AutoTokenizer.from_pretrained(NLI)
    model = AutoModelForSequenceClassification.from_pretrained(NLI).to(DEVICE).eval()
    ent = model.config.label2id.get("entailment", 0)
    order = sorted(range(len(flat)), key=lambda j: len(flat[j][2]) + len(flat[j][3]))
    probs = [0.0] * len(flat)
    with torch.inference_mode():
        for s in range(0, len(order), 128):
            idx = order[s:s + 128]
            enc = tok([flat[j][2] for j in idx], [flat[j][3] for j in idx], truncation=True, max_length=512, padding=True,
                      return_tensors="pt").to(DEVICE)
            for j, p in zip(idx, model(**enc).logits.float().softmax(-1)[:, ent].tolist()):
                probs[j] = p
    by_item = {}
    for (i, k, _, _), p in zip(flat, probs):
        by_item.setdefault(i, {})[k] = p
    del model
    free()
    stok = AutoTokenizer.from_pretrained(STYLE)
    smodel = AutoModel.from_pretrained(STYLE).to(DEVICE).eval()

    def embed(texts):
        vecs = []
        with torch.inference_mode():
            for s in range(0, len(texts), 64):
                enc = stok(texts[s:s + 64], truncation=True, max_length=512, padding=True, return_tensors="pt").to(DEVICE)
                h = smodel(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                vecs.append(((h * m).sum(1) / m.sum(1)).float().cpu())
        return torch.cat(vecs)
    style = torch.nn.functional.cosine_similarity(embed([it["src"] for it in items]), embed([it["out"] for it in items])).tolist()
    del smodel
    free()
    with open(out_path, "a", encoding="utf-8") as f:
        for it, st in zip(items, style):
            ps = pairs[it["id"]]
            got = [by_item[it["id"]][k] for k in range(len(ps))]
            # RW1's meaning: whole-passage premise only (the first premise of each hypothesis)
            rw1 = min(p for (prem, _, d, _), p in zip(ps, got) if prem == (it["src"] if d == "fwd" else it["out"]))
            f.write(json.dumps({"id": it["id"], "meaning_aligned": aligned_score(ps, got), "meaning_rw1": rw1, "style": st}) + "\n")
    log(f"checks: done {out_path}")


# ---------------------------------------------------------------- B: the student's samples

def student():
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from run_state import prompt
    rows = read("student-inputs.jsonl")
    done = {r["i"] for r in read("student.outputs.jsonl")}
    rows = [r for r in rows if r["i"] not in done]
    if not rows:
        return
    tok = AutoTokenizer.from_pretrained(STUDENT_BASE)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(STUDENT_BASE, dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(model, ADAPTER).eval()
    asked = {r["i"]: prompt(r["text"]) for r in rows}
    lengths = {i: len(tok(a).input_ids) for i, a in asked.items()}
    order = sorted(asked, key=lambda i: -lengths[i])
    log(f"student: {len(order)} passages, greedy + {SAMPLES} samples; e.g. {asked[order[-1]]!r}")
    beat()
    first = lambda t: (t.strip().splitlines() or [""])[0].strip()
    with open("student.outputs.jsonl", "a", encoding="utf-8") as f:
        for s in range(0, len(order), 32):
            chunk = order[s:s + 32]
            enc = tok([asked[i] for i in chunk], return_tensors="pt", padding=True).to("cuda")
            budget = int(max(lengths[i] for i in chunk) * 1.5) + 20
            with torch.inference_mode():
                g = model.generate(**enc, max_new_tokens=budget, do_sample=False, pad_token_id=tok.pad_token_id)
                torch.manual_seed(s)
                x = model.generate(**enc, max_new_tokens=budget, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                   num_return_sequences=SAMPLES, pad_token_id=tok.pad_token_id)
            beat()
            greedy = tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            sampled = tok.batch_decode(x[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            for n, i in enumerate(chunk):
                f.write(json.dumps({"i": i, "greedy": first(greedy[n]),
                                    "samples": [first(t) for t in sampled[n * SAMPLES:(n + 1) * SAMPLES]]}, ensure_ascii=False) + "\n")
            f.flush()
            if s % 640 == 0:
                log(f"student: {s + len(chunk)}/{len(order)}")
    del model
    free()
    beat(False)


# ---------------------------------------------------------------- C: degradations

def degrade():
    from transformers import AutoTokenizer
    rows = read("degrade-inputs.jsonl")
    done = {r["i"] for r in read("degrade.outputs.jsonl")}
    rows = [r for r in rows if r["i"] not in done]
    if not rows:
        return
    tok = AutoTokenizer.from_pretrained(DEGRADER)
    tok.padding_side = "left"
    kwargs = {"dtype": torch.bfloat16, "device_map": {"": 0}}
    if os.environ.get("DEGRADER_4BIT") == "1":  # RV9 round 2 on a 24 GB card
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(DEGRADER, **kwargs).eval()
    except (ValueError, KeyError):  # multimodal checkpoints without a causal-LM mapping
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(DEGRADER, **kwargs).eval()
    asked = {r["i"]: tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) for r in rows}
    lengths = {i: len(tok(a, add_special_tokens=False).input_ids) for i, a in asked.items()}
    src_len = {r["i"]: len(tok(r["text"], add_special_tokens=False).input_ids) for r in rows}
    order = sorted(asked, key=lambda i: -lengths[i])
    log(f"degrade: {len(order)} passages with {DEGRADER}; e.g. {asked[order[-1]][-400:]!r}")
    size, s = int(os.environ.get("DEGRADE_BATCH", "24")), 0
    beat()
    with open("degrade.outputs.jsonl", "a", encoding="utf-8") as f:
        while s < len(order):
            chunk = order[s:s + size]
            enc = tok([asked[i] for i in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            try:
                with torch.inference_mode():
                    ids = model.generate(**enc, max_new_tokens=int(max(src_len[i] for i in chunk) * 1.7) + 40, do_sample=True,
                                         temperature=0.8, top_p=0.95, top_k=64, pad_token_id=tok.pad_token_id)
            except torch.OutOfMemoryError:
                del enc
                free()
                size = max(1, size // 2)
                log(f"degrade: out of memory; {size} a batch now")
                continue
            texts = tok.batch_decode(ids[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            beat()
            for i, t in zip(chunk, texts):
                f.write(json.dumps({"i": i, "out": t.strip()}, ensure_ascii=False) + "\n")
            f.flush()
            if s == 0:
                log("degrade: first outputs:", [t.strip()[:200] for t in texts[:2]])
            s += len(chunk)
            if (s // size) % 25 == 0 or s >= len(order):
                log(f"degrade: {s}/{len(order)}")
            if (time.time() - T0) / 60 > MAX_MINUTES:
                log(f"degrade: over {MAX_MINUTES} min; stopping at {s}/{len(order)}")
                break
    del model
    free()
    beat(False)


def main():
    log("GPU", torch.cuda.get_device_name(0))
    watchdog()
    degrade()  # first, so a broken degrader shows in the log within minutes
    checks([{"id": f"{r['set']}:{r['k']}", "src": r["src"], "out": r["out"]} for r in read("checks-inputs.jsonl")], "checks.outputs.jsonl")
    student()
    src = {r["i"]: r["text"] for r in read("student-inputs.jsonl")}
    items = []
    for r in read("student.outputs.jsonl"):
        for k, out in enumerate([r["greedy"]] + r["samples"]):
            items.append({"id": f"{r['i']}:{k}", "src": src[r["i"]], "out": out})
    checks(items, "student.checks.jsonl")
    src = {r["i"]: r["text"] for r in read("degrade-inputs.jsonl")}
    # the training pair is degraded -> original, so the degraded side is the source
    checks([{"id": str(r["i"]), "src": r["out"], "out": src[r["i"]]} for r in read("degrade.outputs.jsonl")], "degrade.checks.jsonl")
    open("DONE", "w").close()
    log("DONE")


if __name__ == "__main__":
    main()
