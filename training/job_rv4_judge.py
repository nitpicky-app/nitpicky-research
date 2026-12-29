"""RV4 on two GPUs: two open judges from families other than the rewriters' (Qwen) and Gemma: Phi-4 (14B, MIT, 4-bit)
and OLMo-3-7B-Instruct (Apache 2.0, fp16). Each pair is judged in both orders, reason first, then one JSON line with separate axes and
a three-way overall verdict that includes "the original is best". Pairs are pasted in by nitpicky_eval/rv_pages.py at push time.
Writes /output/judgments.jsonl (one row per pair, judge and order).
"""
import json
import re
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57", "accelerate", "bitsandbytes"], check=False)
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

PAIRS = json.loads(r'''__PAIRS__''')
JUDGES = [("phi-4", "microsoft/phi-4", "2db69c1c3e91a05d2c64a3185acfbaf36f744e25", True, 0),
          ("olmo-3-7b", "allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc", True, 1)]  # fp16 ran a T4 out of memory
ONLY = "__ONLY__"  # rv_pages fills in one judge's name to rerun only it, or "" for both
ASK = """You are judging two rewrites of a passage someone wrote. A good rewrite reads more clearly while keeping the writer's meaning and their own voice: their tone, register and word choices. Leaving the passage as it is can be the best choice.

Original:
<<<{src}>>>

Rewrite A:
<<<{a}>>>

Rewrite B:
<<<{b}>>>

First write two to four sentences of reasoning. Then, on the last line, give your verdicts as one JSON object with exactly these keys:
"meaning": which rewrites keep the original's meaning: "both", "A", "B" or "neither";
"voice": which still sounds more like the original writer: "A", "B" or "same";
"clarity": which reads more clearly: "A", "B" or "same";
"ai_sound": which sounds more like AI-written text: "A", "B" or "neither";
"overall": "A", "B", or "original" if neither rewrite improves on the original."""
out = open("/output/judgments.jsonl", "w", encoding="utf-8")
for name, repo, rev, four_bit, gpu in JUDGES:
    if ONLY and name != ONLY:
        continue
    kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")} if four_bit else {"torch_dtype": torch.float16}
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, device_map={"": gpu}, **kw).eval()
    jobs = [(p, order) for p in PAIRS for order in ("xy", "yx")]
    for k in range(0, len(jobs), 8):
        batch = jobs[k:k + 8]
        texts = [tok.apply_chat_template([{"role": "user", "content": ASK.format(src=p["src"], a=p["x"] if o == "xy" else p["y"],
                                                                                  b=p["y"] if o == "xy" else p["x"])}],
                                         tokenize=False, add_generation_prompt=True) for p, o in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=450, do_sample=False, pad_token_id=tok.pad_token_id)
        for (p, o), g in zip(batch, gen[:, enc["input_ids"].shape[1]:]):
            reply = tok.decode(g, skip_special_tokens=True)
            found = re.findall(r"\{[^{}]*\}", reply)
            verdict = None
            for js in reversed(found):
                try:
                    verdict = json.loads(js)
                    break
                except ValueError:
                    continue
            out.write(json.dumps({"id": p["id"], "judge": name, "order": o, "verdict": verdict, "reply": reply}) + "\n")
            out.flush()
        print(name, k + len(batch), "/", len(jobs), flush=True)
    del model
    torch.cuda.empty_cache()
out.close()
print("DONE")
