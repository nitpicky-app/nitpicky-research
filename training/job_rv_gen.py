"""RV1 baselines on a GPU: the rewriter adapters rewrite the 500 dev passages as they were scored in RW2b/RW3
(4-bit NF4 base + LoRA, raw prompt, greedy), plus one sample at RW5's retry sampling (T 0.7, top-p 0.8, top-k 20, seed 14).
The 4B's GGUF does not load on the test machine's llama.cpp (build 12144: 'ssm_beta' missing), so this is its only dev score; the 1.7B
here is the like-with-like GPU baseline for candidates scored from GPU outputs. fp16 compute (T4 has no bf16).
Reads the private dataset your-name/nitpicky-rv-eval (dev.jsonl + both adapters). Writes /output/<name>.<key>.dev.jsonl.
"""
import glob
import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57", "peft", "accelerate", "bitsandbytes"], check=False)
import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

DATA = os.path.dirname(glob.glob("/input/**/dev.jsonl", recursive=True)[0])
PROMPT = "Rewrite this text so it reads more clearly, in the writer's own voice: {}\nRewritten:"  # training/run_state.REWRITE_PROMPT
MODELS = [("nitpicky-rewriter-4b-gpu", "Qwen/Qwen3.5-4B", "Qwen3.5-4B-adapter"),
          ("nitpicky-rewriter-1.7b-gpu", "Qwen/Qwen3-1.7B", "Qwen3-1.7B-rw2x6-adapter")]
rows = [json.loads(l) for l in open(f"{DATA}/dev.jsonl", encoding="utf-8")]


def load(repo, adapter):
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    kw = {"dtype": torch.float16, "device_map": {"": 0}, "quantization_config": quant}
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, **kw)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(repo, **kw)
    tok = AutoTokenizer.from_pretrained(repo)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok, PeftModel.from_pretrained(model, f"{DATA}/{adapter}").eval()


def generate(tok, model, texts, sample, batch=16):
    order = sorted(range(len(texts)), key=lambda k: -len(texts[k]))
    out = {}
    for s in range(0, len(order), batch):
        chunk = order[s:s + batch]
        enc = tok([PROMPT.format(texts[k]) for k in chunk], return_tensors="pt", padding=True).to(model.device)
        budget = min(400, int(max(len(tok(texts[k]).input_ids) for k in chunk) * 1.5) + 20)
        decoding = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20) if sample else dict(do_sample=False)
        began = time.time()
        with torch.inference_mode():
            ids = model.generate(**enc, max_new_tokens=budget, pad_token_id=tok.pad_token_id, use_cache=True, **decoding)
        took = (time.time() - began) / len(chunk)
        for j, k in enumerate(chunk):
            text = tok.decode(ids[j, enc.input_ids.shape[1]:], skip_special_tokens=True)
            out[k] = ((text.strip().splitlines() or [""])[0].strip(), took)
    return out


for name, repo, adapter in MODELS:
    tok, model = load(repo, adapter)
    for key, sample in (("first", False), ("s14", True)):
        torch.manual_seed(14)
        began = time.time()
        got = generate(tok, model, [r["text"] for r in rows], sample)
        with open(f"/output/{name}.{key}.dev.jsonl", "w", encoding="utf-8") as f:
            for k, r in enumerate(rows):
                f.write(json.dumps({"id": r["id"], "out": got[k][0], "s_gpu": got[k][1]}, ensure_ascii=False) + "\n")
        empty = sum(not got[k][0] for k in got)
        print(f"{name} {key}: {len(rows)} in {time.time() - began:.0f}s, {empty} empty", flush=True)
    del model
    torch.cuda.empty_cache()
print("DONE")
