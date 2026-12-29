"""RV25c on two GPUs (and RV25d on GPU): open instruct models (Apache-2.0, ungated, thinking off) as a
meaning verifier. Score = P(CHANGED) renormalized over the first tokens of the two answers, from one forward pass (greedy = the
larger one). Pairs (passage id, original, rewrite: A-mid's dev outputs; no labels, never the test half) are pasted in by
nitpicky_eval/rv25b.py. Writes RV25_OUT (one row per pair and model; a model already in it is skipped) and RV25_LAT.
RV25d environment: RV25_MODELS=name=repo:fp16|nf4|nf4bf16|prequant,...  RV25_THINK=name (that model again, thinking on, 256 tokens).
"""
import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate", "bitsandbytes"], check=False)
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

PAIRS = json.loads(__PAIRS__)
# fp16 over both T4s; Qwen3.5-9B in fp16 ran GPU 1 out of memory in v1 (layers spilled to the CPU), so NF4 from the start
MODELS = [("qwen35-4b", "Qwen/Qwen3.5-4B", "fp16"), ("gemma4-e4b", "google/gemma-4-E4B-it", "fp16"), ("qwen35-9b", "Qwen/Qwen3.5-9B", "nf4")]
if os.environ.get("RV25_MODELS"):  # RV25d
    MODELS = [(n, *r.rsplit(":", 1)) for n, r in (m.split("=", 1) for m in os.environ["RV25_MODELS"].split(","))]
ONLY = "__ONLY__"  # rv25b push fills in one model's name to run only it, or "" for all
THINK, BUDGET = os.environ.get("RV25_THINK", ""), 256
OUT, LAT = os.environ.get("RV25_OUT", "/output/rv25c.jsonl"), os.environ.get("RV25_LAT", "/output/rv25c-latency.json")
ASK = """Original:
<<<{src}>>>

Rewrite:
<<<{out}>>>

Does the rewrite change any claim of the original? A claim changes when the rewrite alters a fact, name, number, date or time; who did what to whom; the tense or when something happened; how certain or strong a statement is (may vs will, seems vs is, tried vs did, helped cause vs caused); scope (some vs all, only, also, both); negation; who said or reported it; or when it drops or adds information, or swaps a word for one that means something else (quit vs was fired). Changes of wording, style, grammar, punctuation or sentence order that keep every claim are SAME.
Answer SAME or CHANGED."""


def load(repo, precision):
    """fp16; nf4 (fp32 compute, T4); nf4bf16 (bf16 compute, GPU); prequant (a checkpoint saved in bnb 4-bit, bf16 compute)."""
    if precision.startswith("nf4"):
        kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                         bnb_4bit_compute_dtype=torch.bfloat16 if precision == "nf4bf16" else torch.float32)}
    else:
        kw = {"dtype": torch.bfloat16 if precision == "prequant" else torch.float16}
    try:
        return AutoModelForCausalLM.from_pretrained(repo, device_map="auto", **kw).eval()
    except (ValueError, KeyError):  # multimodal checkpoints without a causal-LM mapping
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(repo, device_map="auto", **kw).eval()


def prompts(repo, tok, pairs, think=False):
    msgs = [[{"role": "user", "content": ASK.format(src=p["src"], out=p["out"])}] for p in pairs]
    if tok.chat_template:
        return [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=think) for m in msgs]
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(repo)
    return [proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": m[0]["content"]}]}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=think) for m in msgs]


def score(tok, model, texts, ids):
    """[(P(CHANGED), next token is one of the two answers)] for a batch."""
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        logits = model(**enc).logits[:, -1, :].float()
    pair = torch.log_softmax(logits[:, ids], dim=-1).exp()
    top = logits.argmax(-1)
    return [(float(p[0]), int(t) in ids) for p, t in zip(pair, top)]


def close_thought(prompt, gen):
    """The prompt + reasoning, closed where the model did not close it, so the next token is the answer (Qwen <think>...</think>,
    Gemma 4 <|channel>...<channel|>); no reasoning at all = the prompt as it is."""
    for close, after in (("</think>", "\n\n"), ("<channel|>", "")):
        if close in gen:
            return prompt + gen[:gen.index(close) + len(close)] + after
    if "<think>" in prompt[-40:] + gen:
        return prompt + gen + "\n</think>\n\n"
    return prompt + gen + "<channel|>" if "<|channel>" in gen else prompt


def thought(tok, model, texts, batch=16):
    """RV25d thinking on: each prompt plus up to BUDGET greedy tokens of reasoning, closed by close_thought."""
    done = []
    for s in range(0, len(texts), batch):
        enc = tok(texts[s:s + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=BUDGET, do_sample=False, pad_token_id=tok.pad_token_id)
        for t, g in zip(texts[s:s + batch], gen[:, enc["input_ids"].shape[1]:]):
            g = g.tolist()
            g = g[:next((i for i, x in enumerate(g) if x in (tok.eos_token_id, tok.pad_token_id)), len(g))]
            done.append(close_thought(t, tok.decode(g, skip_special_tokens=False)))
        print("thinking", min(s + batch, len(texts)), "/", len(texts), flush=True)
    return done


if __name__ == "__main__":
    have = {json.loads(line)["model"] for line in open(OUT, encoding="utf-8")} if os.path.exists(OUT) else set()
    out = open(OUT, "a", encoding="utf-8")
    latency = json.load(open(LAT)) if os.path.exists(LAT) else {}
    for name, repo, precision in MODELS:
        think_due = name == THINK and f"{name}-think" not in have
        if (ONLY and name != ONLY) or (name in have and not think_due):
            continue
        began = time.time()
        if os.environ.get("RV25_MODEL_DIR"):  # RV25d disk: each model in its own folder, only this one kept (a thinking rerun reuses it);
            from huggingface_hub import snapshot_download  # the hub cache shares blobs, so deleting models--* frees nothing (RV24)
            root = os.environ["RV25_MODEL_DIR"]
            for d in (os.listdir(root) if os.path.isdir(root) else []):
                if d != repo.replace("/", "--"):
                    subprocess.run(["rm", "-rf", os.path.join(root, d), os.path.expanduser("~/.cache/huggingface")], check=False)
            repo = snapshot_download(repo, local_dir=os.path.join(root, repo.replace("/", "--")),
                                     allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
            print(name, f"downloaded in {time.time() - began:.0f}s", flush=True)
        tok = AutoTokenizer.from_pretrained(repo)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("CHANGED", "SAME")]
        assert ids[0] != ids[1], ids
        texts = prompts(repo, tok, PAIRS)
        print(name, "prompt tail", repr(texts[0][-80:]), flush=True)
        model = load(repo, precision)
        if precision == "fp16" and not all(p == p for p, _ in score(tok, model, texts[:4], ids)):  # NaN in fp16: NF4, fp32 compute
            del model
            torch.cuda.empty_cache()
            precision, model = "nf4", load(repo, "nf4")
        print(name, precision, f"loaded in {time.time() - began:.0f}s", flush=True)
        if name not in have:
            order = sorted(range(len(PAIRS)), key=lambda k: -len(texts[k]))
            got = {}
            for s in range(0, len(order), 8):
                part = order[s:s + 8]
                for k, r in zip(part, score(tok, model, [texts[k] for k in part], ids)):
                    got[k] = r
            for k, p in enumerate(PAIRS):
                out.write(json.dumps({"id": p["id"], "model": name, "p_changed": got[k][0], "answer_token": got[k][1], "precision": precision}) + "\n")
            out.flush()
            ms = []
            for k in range(51):  # batch 1, as a desktop verifier would run it; the first is warm-up
                torch.cuda.synchronize()
                t = time.perf_counter()
                score(tok, model, [texts[k]], ids)
                torch.cuda.synchronize()
                ms.append((time.perf_counter() - t) * 1000)
            ms = sorted(ms[1:])
            latency[name] = {"median_ms": ms[len(ms) // 2], "p90_ms": ms[int(len(ms) * 0.9)], "precision": precision,
                             "prompt_tokens_median": sorted(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)[len(texts) // 2]}
            print(name, latency[name], f"done in {time.time() - began:.0f}s", flush=True)
            json.dump(latency, open(LAT, "w"), indent=1)
        if think_due:  # reported only
            t0 = time.time()
            thinking = thought(tok, model, prompts(repo, tok, PAIRS, think=True))
            print(name, "thinking tail", repr(thinking[0][-200:]), flush=True)
            for k in range(0, len(PAIRS), 8):
                for p, r in zip(PAIRS[k:k + 8], score(tok, model, thinking[k:k + 8], ids)):
                    out.write(json.dumps({"id": p["id"], "model": f"{name}-think", "p_changed": r[0], "answer_token": r[1],
                                          "precision": precision}) + "\n")
            out.flush()
            latency[f"{name}-think"] = {"s_per_item_batch16": (time.time() - t0) / len(PAIRS), "budget": BUDGET, "precision": precision}
            json.dump(latency, open(LAT, "w"), indent=1)
        del model
        torch.cuda.empty_cache()
    out.close()
    open("DONE", "w").close()  # RV25d: the the GPU machine poll's end marker
    print("DONE")
