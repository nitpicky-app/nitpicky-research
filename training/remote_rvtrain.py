"""RV12/RV13 (and later RV-steps) on a GPU: train Qwen3-1.7B adapters with remote_llm.run (RW2b's recipe), then
rewrite the 500 dev passages with each candidate and the RW2b baseline adapter in the same way on the same machine (like with like).

Run as generate.py by training/launch_rvtrain.py, next to remote_llm.py, run_state.py, the train files and dev.jsonl:

    TASK=rewrite MODELS=Qwen/Qwen3-1.7B TRAINS=rv12,rv13 GENS='rw2b=Qwen3-1.7B-rw2x6-adapter:,rv12=Qwen3-1.7B-rv12-adapter:mid,...' \
        python generate.py

PASSES (default 4): shuffled copies of each train file, RW2b's recipe. GENS: name=adapter:amount (amount '' = no Change line). Each gets greedy ('first') and RW5's retry sampling (T 0.7, top-p 0.8,
top-k 20) with seeds 14, 15, 16 -> <name>.<key>.dev.jsonl rows {id, out, s_gpu}; a key ending in 'c' (firstc, s14c)
adds dev_context.jsonl's context. KEYS overrides the keys (e.g. 'first').
PREF=name=sft_adapter:pairs.jsonl: RV15's preference round (prefer()). CTXARM=name=adapter:amount: greedy on ctxarm.jsonl with and without its context -> <name>.ctx.jsonl / <name>.noctx.jsonl.
GGUF=adapter,adapter: each merged and converted (GGUF_TYPE, default Q8_0). Writes DONE at the end; finished files are skipped on a rerun.
RV24 (decode only): PROMPTED=name=org/repo:bf16|nf4[:t5],... open models asked ASK in their own chat template (thinking off), or
CoEdIT's 'Make this text clearer: ' (t5); greedy + seed-14 retry sampling, MAX_NEW new tokens for every system (it caps GENS too).
REST=name=adapter:amount:inputs.jsonl+k (+ REST_SHARD=i/n): RV26's k samples per input, see rest().
FORCE=name=adapter:amount:s14+s15+...: extra samples with FORCE_SAMPLING (T 0.9, top-p 0.95), decoded like GENS.
"""
import json
import os
import random
import time

import torch

import remote_llm as R
from run_state import prompt

SAMPLING = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
FORCE_SAMPLING = dict(do_sample=True, temperature=0.9, top_p=0.95, top_k=0)  # the force option's samples; top_k 0 = off
ASK = ("Rewrite the text below so it reads more clearly. Keep the writer's meaning, voice and register, and change only what helps. "
       "Output only the rewritten text.\n\nText:\n{}")
COEDIT = "Make this text clearer: {}"
read = lambda path: [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def specs(value):
    """'a=x:mid,b=y:,c=z:low:first:org/m' -> [(a, x, 'mid', '', ''), (b, y, '', '', ''), (c, z, 'low', 'first', 'org/m')];
    keys '' = KEYS, repo '' = MODELS"""
    out = []
    for item in filter(None, (value or "").split(",")):
        name, rest = item.split("=", 1)
        adapter, amount, keys, repo = (rest.split(":") + ["", "", ""])[:4]
        out.append((name, adapter, amount, keys, repo))
    return out


def load(repo, adapter):
    from peft import PeftModel
    tok = R.tokenizer(repo)
    # as remote_llm.export scores a trained adapter: the 4-bit base prepared as in training, the adapter on top
    model = PeftModel.from_pretrained(R.ready(R.base_model(repo, quantized=R.QUANTIZE)), adapter).eval()
    return tok, model


def generate(tok, model, texts, contexts, amount, sample, batch=32, sampling=SAMPLING, instructions=None):
    asked = [prompt(t, c, amount, i) for t, c, i in zip(texts, contexts, instructions or [""] * len(texts))]
    order = sorted(range(len(texts)), key=lambda k: -len(asked[k]))
    out = {}
    for s in range(0, len(order), batch):
        chunk = order[s:s + batch]
        enc = tok([asked[k] for k in chunk], return_tensors="pt", padding=True).to(model.device)
        budget = int(os.environ["MAX_NEW"]) if os.environ.get("MAX_NEW") else min(400, int(max(len(tok(texts[k]).input_ids) for k in chunk) * 1.5) + 20)
        began = time.time()
        with torch.inference_mode():
            ids = model.generate(**enc, max_new_tokens=budget, pad_token_id=tok.pad_token_id, use_cache=True,
                                 **(sampling if sample else dict(do_sample=False)))
        took = (time.time() - began) / len(chunk)
        for j, k in enumerate(chunk):
            text = tok.decode(ids[j, enc.input_ids.shape[1]:], skip_special_tokens=True)
            out[k] = ((text.strip().splitlines() or [""])[0].strip(), took)
    return out


def write(path, rows):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.replace(path + ".tmp", path)


def gens(repo, half="dev", env=None, sampling=SAMPLING):
    """GENS' decodes of the dev half (GENS_TEST: of test.jsonl, RV23's sealed decodes -> <name>.<key>.test.jsonl), for the adapters
    that exist (run once before training, so the baseline's decodes and any bug in generation come in the first minutes, and once after)."""
    if half == "test" and not os.path.exists("test.jsonl"):
        return
    rows = read(f"{half}.jsonl")
    context = {r["id"]: r["context"] for r in read("dev_context.jsonl")} if half == "dev" and os.path.exists("dev_context.jsonl") else {}
    for name, adapter, amount, keys, base in specs(os.environ.get(env or ("GENS" if half == "dev" else "GENS_TEST"))):
        keys = [k for k in (keys or os.environ.get("KEYS", "first,s14,s15,s16")).replace("+", ",").split(",") if k]
        todo = [k for k in keys if not os.path.exists(f"{name}.{k}.{half}.jsonl")]
        if not todo or not os.path.exists(adapter):  # not trained (yet, or its training stopped)
            continue
        tok, model = load(base or repo, adapter)
        for key in todo:
            plain = key.removesuffix("c")  # 'firstc', 's14c': with dev_context.jsonl's neighbour sentences (RV13's context arm)
            ctx = [context.get(r["id"], "") for r in rows] if plain != key else [""] * len(rows)
            torch.manual_seed(int(plain[1:]) if plain != "first" else 0)
            began = time.time()
            got = generate(tok, model, [r["text"] for r in rows], ctx, amount, plain != "first", sampling=sampling)
            write(f"{name}.{key}.{half}.jsonl", [{"id": r["id"], "out": got[k][0], "s_gpu": got[k][1]} for k, r in enumerate(rows)])
            print(f"{name} {key}: {len(rows)} in {time.time() - began:.0f}s, {sum(not v[0] for v in got.values())} empty", flush=True)
        del model
        torch.cuda.empty_cache()


def gens28(repo):
    """RV28: GENS28=name=adapter:amount:keys -> <name>.<mode>.<key>.rv28.jsonl rows {id, out, s_gpu} on rv28dev.jsonl, mode 'ins' = each
    passage under its own instruction, 'clr' = every passage as the default "clearer" (paired); decoded as gens() does."""
    if not os.path.exists("rv28dev.jsonl"):
        return
    rows = read("rv28dev.jsonl")
    for name, adapter, amount, keys, base in specs(os.environ.get("GENS28")):
        keys = [k for k in (keys or "first,s14").replace("+", ",").split(",") if k]
        todo = [(m, k) for m in ("ins", "clr") for k in keys if not os.path.exists(f"{name}.{m}.{k}.rv28.jsonl")]
        if not todo or not os.path.exists(adapter):
            continue
        tok, model = load(base or repo, adapter)
        for mode, key in todo:
            torch.manual_seed(14 if key == "s14" else 0)
            began = time.time()
            asked = [r["instruction"] if mode == "ins" else "" for r in rows]
            got = generate(tok, model, [r["text"] for r in rows], [""] * len(rows), amount, key != "first", instructions=asked)
            write(f"{name}.{mode}.{key}.rv28.jsonl", [{"id": r["id"], "out": got[k][0], "s_gpu": got[k][1]} for k, r in enumerate(rows)])
            print(f"{name} {mode} {key}: {len(rows)} in {time.time() - began:.0f}s, {sum(not v[0] for v in got.values())} empty", flush=True)
        del model
        torch.cuda.empty_cache()


def rest(repo):
    """RV26 ReST samples: REST=name=adapter:amount:inputs.jsonl+k -> <name>.rest<i>.jsonl rows {id, outs: [k samples]} at SAMPLING,
    for shard i of REST_SHARD=i/n (inputs by position). Appended per batch, so a rerun or a stop at REST_DEADLINE (unix time) keeps
    what is done and skips it."""
    i, n = map(int, os.environ.get("REST_SHARD", "0/1").split("/"))
    deadline = float(os.environ.get("REST_DEADLINE", "inf"))
    for name, adapter, amount, rest_args, base in specs(os.environ.get("REST")):
        inputs, k = rest_args.split("+") if "+" in rest_args else (rest_args, "6")
        k, path = int(k), f"{name}.rest{i}.jsonl"
        done = {r["id"] for r in read(path)} if os.path.exists(path) else set()
        rows = [r for j, r in enumerate(read(inputs)) if j % n == i and r["id"] not in done]
        if not rows:
            continue
        tok, model = load(base or repo, adapter)
        asked = [prompt(r["text"], "", amount) for r in rows]
        order = sorted(range(len(rows)), key=lambda j: -len(asked[j]))
        torch.manual_seed(26 + i)
        began, batch = time.time(), int(os.environ.get("REST_BATCH", 16))
        for s in range(0, len(order), batch):
            if time.time() > deadline:
                print(f"{name} shard {i}: deadline, stopped after {s} of {len(order)}", flush=True)
                break
            chunk = order[s:s + batch]
            enc = tok([asked[j] for j in chunk], return_tensors="pt", padding=True).to(model.device)
            budget = min(400, int(max(len(tok(rows[j]["text"]).input_ids) for j in chunk) * 1.5) + 20)  # generate()'s budget
            with torch.inference_mode():
                ids = model.generate(**enc, max_new_tokens=budget, pad_token_id=tok.pad_token_id, use_cache=True,
                                     num_return_sequences=k, **SAMPLING)
            texts = [(t.strip().splitlines() or [""])[0].strip() for t in tok.batch_decode(ids[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]
            with open(path, "a", encoding="utf-8") as f:  # generate returns a prompt's k samples next to each other
                f.write("".join(json.dumps({"id": rows[j]["id"], "outs": texts[m * k:(m + 1) * k]}, ensure_ascii=False) + "\n" for m, j in enumerate(chunk)))
            if s // batch % 20 == 0:
                print(f"{name} shard {i}: {s + len(chunk)}/{len(order)} in {time.time() - began:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


def ready_work(repo):
    """Everything whose adapter exists and isn't done yet: GENS decodes, the CTXARM context arm, GGUF exports. Run before any
    training (the baseline's decodes, so a generation bug shows in the first minutes) and after each training run."""
    gens(repo)
    gens(repo, "test")
    gens28(repo)
    for name, adapter, amount, _, base in specs(os.environ.get("CTXARM")):
        if os.path.exists(f"{name}.noctx.jsonl") or not os.path.exists(adapter):
            continue
        arm = read("ctxarm.jsonl")
        tok, model = load(base or repo, adapter)
        for key, ctx in (("ctx", [r["context"] for r in arm]), ("noctx", [""] * len(arm))):
            got = generate(tok, model, [r["text"] for r in arm], ctx, amount, False)
            write(f"{name}.{key}.jsonl", [{"id": r["id"], "out": got[k][0]} for k, r in enumerate(arm)])
            print(f"{name} context arm {key}: {len(arm)} done", flush=True)
        del model
        torch.cuda.empty_cache()
    for item in filter(None, os.environ.get("GGUF", "").split(",")):
        adapter, _, base = item.partition("@")  # adapter@org/base when it isn't MODELS' base
        name = adapter.removesuffix("-adapter")
        kind = os.environ.setdefault("GGUF_TYPE", "Q8_0")
        if os.path.exists(adapter) and not os.path.exists(f"{name}.{kind}.gguf"):
            R.to_gguf(base or repo, adapter, name)


def chat_prompts(repo, tok, texts):
    """ASK in the model's own chat template, one user turn, thinking off (templates without the switch ignore it)."""
    if tok.chat_template:
        return [tok.apply_chat_template([{"role": "user", "content": ASK.format(t)}], tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False) for t in texts]
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(repo)
    return [proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": ASK.format(t)}]}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False) for t in texts]


def reply(tok, ids, stops):
    """The answer as a user would see it: cut at the first stop token, reasoning blocks and special tokens removed, whitespace
    joined. A preamble or added quotes stay: the model said them."""
    import re
    ids = ids.tolist()
    ids = ids[:next((i for i, t in enumerate(ids) if t in stops), len(ids))]
    text = tok.decode(ids, skip_special_tokens=False)
    text = re.sub(r"^\s*<\|channel>.*?<channel\|>", "", re.sub(r"<think>.*?</think>", "", text, flags=re.S), flags=re.S)
    for special in tok.all_special_tokens:
        text = text.replace(special, "")
    return " ".join(text.split())


def chat_generate(tok, model, asked, sample, t5, stops, batch=64):
    """{index: (reply, seconds per passage)}, longest prompts first; a batch that runs out of GPU memory is split in two."""
    order = sorted(range(len(asked)), key=lambda k: -len(asked[k]))
    out = {}

    def run(chunk):
        enc = tok([asked[k] for k in chunk], return_tensors="pt", padding=True, add_special_tokens=t5).to(model.device)
        began = time.time()
        try:
            with torch.inference_mode():
                ids = model.generate(**enc, max_new_tokens=int(os.environ.get("MAX_NEW", 256)), pad_token_id=tok.pad_token_id,
                                     use_cache=True, repetition_penalty=1.0, **({} if t5 else {"tokenizer": tok}), **(SAMPLING if sample else dict(do_sample=False, temperature=None, top_p=None, top_k=None)))
        except torch.cuda.OutOfMemoryError:
            if len(chunk) == 1:
                raise
            torch.cuda.empty_cache()
            run(chunk[:len(chunk) // 2])
            run(chunk[len(chunk) // 2:])
            return
        took = (time.time() - began) / len(chunk)
        for j, k in enumerate(chunk):
            text = " ".join(tok.decode(ids[j], skip_special_tokens=True).split()) if t5 else reply(tok, ids[j, enc.input_ids.shape[1]:], stops)
            out[k] = (text, took)
    for s in range(0, len(order), batch):
        run(order[s:s + batch])
    return out


def prompted():
    """RV24: PROMPTED=name=org/repo:bf16|nf4[:t5] -> <name>.{first,s14}.dev.jsonl. The next model downloads while one decodes; each
    model's cache is deleted after it (disk). A model that fails to load or decode is logged and skipped."""
    import gc
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    items = [(n, *(rest.split(":") + [""])[:3]) for n, rest in (i.split("=", 1) for i in filter(None, os.environ.get("PROMPTED", "").split(",")))]
    items = [it for it in items if not os.path.exists(f"{it[0]}.s14.dev.jsonl")]
    rows = read("dev.jsonl")
    # its own folder per model: the hub cache now keeps blobs in a shared folder, so deleting models--* freed nothing (RV24)
    fetch = lambda repo: snapshot_download(repo, local_dir=f"/workspace/models/{repo.replace('/', '--')}", allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
                                           ignore_patterns=["consolidated*"])
    pool = ThreadPoolExecutor(1)
    ahead = {it[1]: pool.submit(fetch, it[1]) for it in items[:1]}
    for n, (name, repo, precision, kind) in enumerate(items):
        if n + 1 < len(items):
            ahead[items[n + 1][1]] = pool.submit(fetch, items[n + 1][1])
        try:
            began = time.time()
            path = ahead[repo].result()
            print(f"{name}: {repo} downloaded (waited {time.time() - began:.0f}s)", flush=True)
            t5 = kind == "t5"
            tok = AutoTokenizer.from_pretrained(path, **({"fix_mistral_regex": True} if "mistral" in repo.lower() else {}))
            if t5:
                model = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}).eval()
                asked = [COEDIT.format(r["text"]) for r in rows]
            else:
                tok.padding_side = "left"
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token
                model = R.base_model(path, quantized=precision == "nf4").eval()
                asked = chat_prompts(path, tok, [r["text"] for r in rows])
            eos = model.generation_config.eos_token_id
            stops = {*(eos if isinstance(eos, list) else [eos]), tok.eos_token_id, tok.pad_token_id} - {None}
            print(f"{name}: {precision} on {torch.cuda.get_device_name(0)}, {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB; "
                  f"prompt tail {asked[0][-100:]!r}", flush=True)
            for key in ("first", "s14"):
                if os.path.exists(f"{name}.{key}.dev.jsonl"):
                    continue
                torch.manual_seed(14 if key == "s14" else 0)
                began = time.time()
                import faulthandler
                faulthandler.dump_traceback_later(300, exit=True)  # RV24: two decodes stalled at 100% CPU, GPU idle; dump and stop
                got = chat_generate(tok, model, asked, key != "first", t5, stops)
                faulthandler.cancel_dump_traceback_later()
                write(f"{name}.{key}.dev.jsonl", [{"id": r["id"], "out": got[k][0], "s_gpu": got[k][1], "precision": precision}
                                                  for k, r in enumerate(rows)])
                print(f"{name} {key}: {len(rows)} in {time.time() - began:.0f}s, {sum(not v[0] for v in got.values())} empty; "
                      f"e.g. {got[0][0][:160]!r}", flush=True)
            del model
        except Exception as error:  # one broken model must not stop the queue
            print(f"{name}: {repo} FAILED: {type(error).__name__}: {str(error)[:300]}", flush=True)
        gc.collect(), torch.cuda.empty_cache()
        shutil.rmtree(f"/workspace/models/{repo.replace('/', '--')}", ignore_errors=True)


def prefer(repo):
    """RV15: PREF=name=sft_adapter:pairs.jsonl -> <name>-adapter, one epoch of SimPO + NLL (CPO-SimPO; reference-free, on mean token
    log-probabilities) from the SFT adapter. SIMPO_BETA (2.0), SIMPO_GAMMA (1.0), PREF_NLL (1.0), PREF_LR (1e-5)."""
    from peft import PeftModel
    from dpo_core import train as pref_train
    for name, adapter, pairs, _, base in specs(os.environ.get("PREF")):
        if os.path.exists(f"{name}-adapter") or not os.path.exists(adapter):
            continue
        tok = R.tokenizer(base or repo)
        model = PeftModel.from_pretrained(R.ready(R.base_model(base or repo, quantized=R.QUANTIZE)), adapter, is_trainable=True)
        params = [p for p in model.parameters() if p.requires_grad]
        rows = read(pairs)
        began = time.time()
        stats = pref_train(model, params, tok, R.encode, rows, beta=float(os.environ.get("SIMPO_BETA", 2.0)),
                           lr=float(os.environ.get("PREF_LR", 1e-5)), warmup=None, log=lambda m: print(f"{name} {m}", flush=True),
                           nll=float(os.environ.get("PREF_NLL", 1.0)), simpo_gamma=float(os.environ.get("SIMPO_GAMMA", 1.0)))
        print(f"{name}: SimPO {stats} on {len(rows)} pairs in {(time.time() - began) / 60:.1f} min", flush=True)
        model.save_pretrained(f"{name}-adapter")
        del model, params
        torch.cuda.empty_cache()


def dpo(repo):
    """RS2: DPOPREF=name=sft_adapter:pairs.jsonl -> <name>-adapter, one epoch of sigmoid DPO + the SFT (RPO) term from the SFT
    adapter (the reference is that adapter before any update), dpo_core.train. DPO_BETA (0.3), DPO_LR (5e-6), DPO_NLL (1.0).
    DPO_WAIT: seconds to wait for the pairs file to appear (RS2b)."""
    from peft import PeftModel
    from dpo_core import train as pref_train
    for name, adapter, pairs, _, base in specs(os.environ.get("DPOPREF")):
        if os.path.exists(f"{name}-adapter") or not os.path.exists(adapter):
            continue
        for _ in range(int(os.environ.get("DPO_WAIT", 0)) // 10):  # RS2b: the pairs are copied in while the earlier decodes run (mv'd into place when whole)
            if os.path.exists(pairs):
                break
            time.sleep(10)
        if not os.path.exists(pairs):
            continue
        tok = R.tokenizer(base or repo)
        model = PeftModel.from_pretrained(R.ready(R.base_model(base or repo, quantized=R.QUANTIZE)), adapter, is_trainable=True)
        params = [p for p in model.parameters() if p.requires_grad]
        rows = read(pairs)
        began = time.time()
        stats = pref_train(model, params, tok, R.encode, rows, beta=float(os.environ.get("DPO_BETA", 0.3)), lr=float(os.environ.get("DPO_LR", 5e-6)),
                           warmup=None, log=lambda m: print(f"{name} {m}", flush=True), nll=float(os.environ.get("DPO_NLL", 1.0)))
        print(f"{name}: DPO {stats} on {len(rows)} pairs in {(time.time() - began) / 60:.1f} min", flush=True)
        model.save_pretrained(f"{name}-adapter")
        del model, params
        torch.cuda.empty_cache()


def kto(repo):
    """RV23: KTOPREF=name=sft_adapter:rows.jsonl -> <name>-adapter, one epoch of KTO (dpo_core.train_kto) from the SFT adapter; rows
    {input, target, desirable, amount}. KTO_BETA (0.1), KTO_WU (0.6), KTO_LR (1e-5)."""
    from peft import PeftModel
    from dpo_core import train_kto
    for name, adapter, rows_file, _, base in specs(os.environ.get("KTOPREF")):
        if os.path.exists(f"{name}-adapter") or not os.path.exists(adapter):
            continue
        tok = R.tokenizer(base or repo)
        model = PeftModel.from_pretrained(R.ready(R.base_model(base or repo, quantized=R.QUANTIZE)), adapter, is_trainable=True)
        params = [p for p in model.parameters() if p.requires_grad]
        rows = read(rows_file)
        began = time.time()
        stats = train_kto(model, params, tok, R.encode, rows, beta=float(os.environ.get("KTO_BETA", 0.1)), lr=float(os.environ.get("KTO_LR", 1e-5)),
                          w_u=float(os.environ.get("KTO_WU", 0.6)), log=lambda m: print(f"{name} {m}", flush=True))
        print(f"{name}: KTO {stats} on {len(rows)} rows in {(time.time() - began) / 60:.1f} min", flush=True)
        model.save_pretrained(f"{name}-adapter")
        del model, params
        torch.cuda.empty_cache()


def main():
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1)  # kill -USR1 <pid> prints every thread's stack to gen.log (a stuck job, RV24)
    repo = os.environ.get("MODELS", "Qwen/Qwen3-1.7B")
    rest(repo)
    ready_work(repo)
    prompted()
    gens(repo, env="FORCE", sampling=FORCE_SAMPLING)  # after the comparison: it matters less if the cap cuts the queue
    for item in filter(None, os.environ.get("TRAINS", "").split(",")):
        data, _, base = item.partition("@")  # RV16: rv13@Qwen/Qwen3.5-2B trains another base on the same file
        base = base or repo
        if os.path.exists(f"{base.split('/')[1]}-{data}-adapter"):
            continue
        train, dev = read(f"{data}.train.jsonl"), read(f"{data}.dev.jsonl")
        # RW2b's passes: shuffled copies of the file, one schedule; dev loss at half and full picks the adapter
        seed = int(os.environ.get(f"SEED_{data}", 0))  # RV23: a second seed changes the row order and the LoRA start
        train = [r for p in range(int(os.environ.get("PASSES", "4"))) for r in random.Random(p + 1000 * seed).sample(train, len(train))]
        print(data, len(train), "train,", len(dev), "dev on", torch.cuda.get_device_name(0), "seed", seed, flush=True)
        torch.manual_seed(seed)
        check = [{"benchmark": "check", "i": 0, "text": dev[0]["input"]}]
        try:
            R.run(base, train, dev, check, tag=data)
        except (SystemExit, Exception) as error:  # a slow or broken base must not stop the rest of the queue
            print(f"{base} {data}: training stopped: {error}", flush=True)
        import gc
        gc.collect(), torch.cuda.empty_cache()
        ready_work(repo)
    prefer(repo)  # after the SFT runs: a preference round may start from one of them
    ready_work(repo)
    dpo(repo)
    ready_work(repo)
    kto(repo)
    ready_work(repo)
    open("DONE", "w").close()


if __name__ == "__main__":
    main()
