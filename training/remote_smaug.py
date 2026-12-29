"""RW2 on a GPU: Smaug-Humanizer (Apache 2.0) rewrites every passage SAMPLES times with its card's sampling, for the
rewriter's training pairs. The test machine then keeps the best sample that passes every RW1 check (nitpicky_data/rw2_data.py).

Run by training/launch_generate.py --rw2, which copies inputs.jsonl (rows {i, prompt}, the prompt already formatted on the test machine) and
this file as generate.py. Writes smaug.outputs.jsonl ({i, k, out} per sample, as it goes), then DONE.
"""
import json
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from transformers import AutoTokenizer

REPO = os.environ.get("SMAUG_REPO", "abacusai/Smaug-Humanizer")  # another repo only for the test machine smoke test
SAMPLES = int(os.environ.get("SAMPLES", "2"))
MAX_MINUTES = float(os.environ.get("MAX_MINUTES", "75"))  # stops a slow machine; what's written so far still comes back
OUT = "smaug.outputs.jsonl"


def load():
    kwargs = {"dtype": torch.bfloat16, "device_map": {"": 0}} if torch.cuda.is_available() else {}
    try:
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_pretrained(REPO, **kwargs).eval()
    except (ValueError, KeyError):  # multimodal checkpoints without a causal-LM mapping
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(REPO, **kwargs).eval()


def main():
    rows = [json.loads(line) for line in open("inputs.jsonl", encoding="utf-8")]
    done = {json.loads(line)["i"] for line in open(OUT, encoding="utf-8")} if os.path.exists(OUT) else set()
    tok = AutoTokenizer.from_pretrained(REPO)
    tok.padding_side = "left"
    model = load()
    # The chat template writes <bos> itself, so the text is tokenized without adding special tokens again.
    asked = {r["i"]: tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) for r in rows}
    lengths = {i: len(tok(a, add_special_tokens=False).input_ids) for i, a in asked.items()}
    order = sorted((r["i"] for r in rows if r["i"] not in done), key=lambda i: -lengths[i])
    print(f"{len(order)} of {len(rows)} passages to rewrite x{SAMPLES} on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}; e.g. {asked[order[0]][:300]!r}", flush=True)
    size, start, t0 = 12, 0, time.time()
    with open(OUT, "a", encoding="utf-8") as f:
        while start < len(order):
            chunk = order[start:start + size]
            enc = tok([asked[i] for i in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            try:
                with torch.inference_mode():
                    ids = model.generate(**enc, do_sample=True, temperature=1.0, top_p=0.95, top_k=64, num_return_sequences=SAMPLES,
                                         max_new_tokens=int(max(lengths[i] for i in chunk) * 1.3) + 40, stop_strings=["<end_of_turn>"],
                                         tokenizer=tok, pad_token_id=tok.pad_token_id)
            except torch.OutOfMemoryError:
                del enc
                torch.cuda.empty_cache()
                if size == 1:
                    raise
                size = max(1, size // 2)
                print(f"out of memory; {size} passages a batch now", flush=True)
                continue
            texts = tok.batch_decode(ids[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            for n, text in enumerate(texts):  # generate returns each prompt's samples next to each other
                text = text.split("<end_of_turn>")[0]
                f.write(json.dumps({"i": chunk[n // SAMPLES], "k": n % SAMPLES, "out": " ".join(text.split())}, ensure_ascii=False) + "\n")
            f.flush()
            start += len(chunk)
            minutes = (time.time() - t0) / 60
            if start // size % 20 == 0 or start >= len(order):
                print(f"{start}/{len(order)} passages, {minutes:.1f} of ~{minutes * len(order) / start:.0f} min", flush=True)
            if minutes > MAX_MINUTES:
                print(f"Over {MAX_MINUTES:.0f} minutes; stopping with {start} of {len(order)} done", flush=True)
                break
    open("DONE", "w").close()


if __name__ == "__main__":
    main()
