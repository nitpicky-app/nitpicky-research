"""L3 on a GPU: Grammarly research's UL2-20B and LLaMA-2-13B-FT (Pillars of GEC) correct tokenized sentences.

Run by training/launch_generate.py --teachers, which copies in inputs.jsonl ({"i", "text"}: tokenized text) and tar_fetch.py:
    MODE=check TEACHERS=ul2,llama python generate.py    -> <teacher>.<variant>.outputs.jsonl for every variant, report.json
    MODE=label TEACHERS=ul2:nf4,llama:nf4:plain python generate.py   -> <teacher>.<variant>.outputs.jsonl for the given variants
Variants: the quantization (nf4 or int8) and, for LLaMA, the prompt template (G19's two; the 13B's own is not published).
Weights come from Grammarly research's public S3, only the shard files (tar_fetch.py: ranged reads of the uncompressed tars).
Both were trained on tokenized text with no prefix (their train_config_with_overwrites.json) and answer in tokens. Greedy decoding.
"""
import json
import os
import subprocess
import sys
import time

S3 = "https://grammarly-nlp-data-public.s3.amazonaws.com"
LLAMA_PROMPTS = {"plain": "Rewrite the following text to make it grammatically correct.\n{}\nResult:",
                 "inst": "[INST] Rewrite the following text to make it grammatically correct.\n{} [/INST] Result:"}
SMALL = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model",
         "tokenizer.model", "added_tokens.json", "pytorch_model.bin.index.json"]
ARCHIVES = {"ul2": ("ul2-20b", "-of-00016.bin"), "llama": ("llama13b", "-of-00011.bin")}  # shards only: llama13b's 26 GB single file is skipped


def llama_prompt(text, template):
    return LLAMA_PROMPTS[template].format(text)


def parse_llama(reply):
    """The first line of the answer, without a leading "Result:" the model may repeat."""
    line = (reply.strip().split("\n") or [""])[0].strip()
    return line[len("Result:"):].strip() if line.startswith("Result:") else line


def fetch(teacher):
    name, shard = ARCHIVES[teacher]
    folder = f"big/{name}"
    if not os.path.exists(f"{folder}/.done"):
        subprocess.run([sys.executable, "tar_fetch.py", f"{S3}/{name}.tar", "big", shard, *SMALL], check=True)
        open(f"{folder}/.done", "w").close()
    return folder


def load(teacher, quant):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig
    folder = fetch(teacher)
    q = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16) if quant == "nf4"
         else BitsAndBytesConfig(load_in_8bit=True))
    tok = AutoTokenizer.from_pretrained(folder)
    cls = AutoModelForSeq2SeqLM if teacher == "ul2" else AutoModelForCausalLM
    model = cls.from_pretrained(folder, quantization_config=q, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True).eval()
    if teacher == "llama":
        tok.padding_side, tok.pad_token = "left", tok.unk_token
    return tok, model


def correct(teacher, tok, model, texts, template=None, budget=6000):
    """Greedy answers, longest first, batches of about `budget` input tokens, halved on running out of memory."""
    import torch
    lengths = [len(tok(t).input_ids) for t in texts]
    order = sorted(range(len(texts)), key=lambda k: -lengths[k])
    out, start = {}, 0
    while start < len(order):
        chunk = order[start:start + max(1, min(64, budget // (lengths[order[start]] + 30)))]
        prompts = [llama_prompt(texts[k], template) if teacher == "llama" else texts[k] for k in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        try:
            with torch.inference_mode():
                ids = model.generate(**enc, max_new_tokens=min(200, int(lengths[chunk[0]] * 1.5) + 20), do_sample=False, num_beams=1,
                                     pad_token_id=tok.pad_token_id)
        except torch.OutOfMemoryError:
            del enc
            torch.cuda.empty_cache()
            if budget < 300:
                raise
            budget //= 2
            continue
        # clean_up_tokenization_spaces off: it joined " ," and " n't" (T1), and the answer must stay in tokens
        replies = tok.batch_decode(ids[:, enc.input_ids.shape[1]:] if teacher == "llama" else ids, skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)
        for k, reply in zip(chunk, replies):
            text = parse_llama(reply) if teacher == "llama" else reply.strip()
            out[k] = " ".join(text.split()) or texts[k]
        start += len(chunk)
    return out


def main():
    rows = [json.loads(line) for line in open("inputs.jsonl", encoding="utf-8")]
    mode = os.environ.get("MODE", "check")
    report = json.load(open("report.json")) if os.path.exists("report.json") else {}
    for spec in os.environ["TEACHERS"].split(","):
        teacher, *rest = spec.split(":")
        quants = [rest[0]] if rest else ["nf4", "int8"]  # a list mutated below: int8 is dropped once nf4 passes
        templates = [rest[1]] if len(rest) > 1 else (list(LLAMA_PROMPTS) if teacher == "llama" else [None])
        for quant in quants:
            began = time.time()
            tok, model = load(teacher, quant)
            loaded = time.time() - began
            print(f"{teacher} {quant}: loaded in {loaded:.0f}s", flush=True)
            for template in templates:
                variant = "-".join(x for x in (teacher, quant, template) if x)
                t0 = time.time()
                outs = correct(teacher, tok, model, [r["text"] for r in rows], template)
                seconds = (time.time() - t0) / len(rows)
                with open(f"{variant}.outputs.jsonl", "w", encoding="utf-8") as f:
                    for k, r in enumerate(rows):
                        f.write(json.dumps({"i": r["i"], "out": outs[k]}, ensure_ascii=False) + "\n")
                ref = f"ref_{teacher}"  # check rows carry each teacher's released output on the same sentence
                same = [" ".join(outs[k].split()) == " ".join(r[ref].split()) for k, r in enumerate(rows) if ref in r]
                report[variant] = {"seconds_per_sentence": seconds, "load_seconds": loaded, "rows": len(rows), "mode": mode,
                                   "same_as_released": sum(same) / len(same) if same else None}
                json.dump(report, open("report.json", "w"), indent=1)
                print(f"{variant}: {len(rows)} sentences, {seconds:.3f} s each, same as released {report[variant]['same_as_released']}", flush=True)
            del model
            # check mode: int8 is tried only if nf4 missed the bar (T1: 85% the same as Grammarly's released outputs)
            best = max((v.get("same_as_released") or 0) for k, v in report.items() if k.startswith(f"{teacher}-{quant}"))
            if mode == "check" and quant == "nf4" and best >= 0.85:
                del quants[1:]  # in place: the for loop is iterating this list
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
    if os.environ.get("EXPORT"):  # L3 T2: the 12B corrects the same pool in raw text (raw.jsonl), as scored (remote_llm.export)
        import remote_llm
        remote_llm.export(os.environ["MODEL_12B"], os.environ["EXPORT"], [json.loads(l) for l in open("raw.jsonl", encoding="utf-8")])
    open("DONE", "w").close()


if __name__ == "__main__":
    main()
