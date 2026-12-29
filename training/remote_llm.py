"""L1 on a GPU: fine-tune base LLMs with QLoRA on the same pairs, then correct the six tuning sets with each.

Run by training/launch_generate.py --llm, which copies in <TRAIN>.train.jsonl, <TRAIN>.dev.jsonl, inputs.jsonl and this file as generate.py:

    MODELS=Qwen/Qwen3.5-9B-Base,google/gemma-4-12B TRAIN=bakeoff python generate.py

Per model, the same recipe: 4-bit NF4 base (bf16 compute), LoRA r=16 / alpha 32 on every linear layer of the language model, one epoch,
batch 32 (8 x 4), lr 2e-4 with 30 warm-up steps and linear decay. Loss only on the corrected sentence. Dev loss on 500 held-out W&I
pairs at half and full epoch; the better adapter corrects the sentences (greedy). Writes <name>.outputs.jsonl as it goes, then DONE.
"""
import json
import math
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation; set before torch loads
import random
import time

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from run_state import prompt  # copied next to this file; L7: rows and inputs may carry a "context" (no context: L1's prompt exactly)

SKIP = ("vision", "visual", "audio", "embed", "lm_head", "multi_modal", "mm_projector")
# 8 x 4 (was 16 x 2): Qwen3.5's 248k-word vocabulary made one long batch's logits and their gradients run a GPU out of memory.
BATCH, LR, WARMUP, MAX_TOKENS = int(os.environ.get("TRAIN_BATCH", 8)), 2e-4, 30, 320
ACCUM = 32 // BATCH  # RS4: TRAIN_BATCH=4 -> 4 x 8 for a bigger model; the effective batch stays 32 (default 8 x 4, as every run so far)
QUANTIZE = os.environ.get("QUANTIZE", "1") != "0"  # B2: QUANTIZE=0 trains small models on the bf16 base (4-bit costs them more)
MAX_TRAIN_MINUTES = float(os.environ.get("MAX_TRAIN_MINUTES", "45"))  # per model; stops a slow machine instead of paying for it
DTYPE = torch.float16 if os.environ.get("FP16") == "1" else torch.bfloat16  # RV26: FP16=1 on a GPU (no bf16), with a loss scaler


STAGE2_ROWS = int(os.environ.get("STAGE2_ROWS", 0))  # The last rows are a second stage at LR / 4
REP_PENALTIES = [float(x) for x in os.environ.get("REP_PENALTIES", "").split(",") if x]  # Extra greedy passes, one per penalty


def stage_split(rows, stage2_rows):
    """(stage 1 rows, stage 2 rows): the last stage2_rows rows are stage 2."""
    cut = len(rows) - stage2_rows if stage2_rows else len(rows)
    return rows[:cut], rows[cut:]


def lr_factor(s, steps, s1):
    """The learning rate's multiplier at step s: warm-up then linear decay to 0 over stage 1 (steps 0..s1-1, or all steps when s1 is 0);
    stage 2 (s1..steps-1) warms up again to a quarter of the peak and decays to 0."""
    if not s1 or s < s1:
        end = s1 or steps
        return min(1.0, (s + 1) / WARMUP) * max(0.0, (end - s) / end)
    return 0.25 * min(1.0, (s - s1 + 1) / WARMUP) * max(0.0, (steps - s) / (steps - s1))


def push(paths, repo, api=None, tries=5, wait=30):
    """Each folder or file goes to the PRIVATE repo from the box before any copy-back.
    The token is read once from the root-only .hf_token and deleted, never printed. Appends 'ok <path>' or 'failed <path>' to HF_STATUS."""
    global _hf
    if "_hf" not in globals():
        token = open(".hf_token").read().strip()
        os.remove(".hf_token")
        if api is None:
            from huggingface_hub import HfApi
            api = lambda t: HfApi(token=t)
        _hf = api(token)
        _hf.create_repo(repo, private=True, exist_ok=True)
    for path in paths:
        for attempt in range(tries):
            try:
                if os.path.isdir(path):
                    _hf.upload_folder(folder_path=path, path_in_repo=path, repo_id=repo, commit_message=path)
                else:
                    _hf.upload_file(path_or_fileobj=path, path_in_repo=path, repo_id=repo, commit_message=path)
                result = "ok"
                break
            except Exception as e:  # resumes: files already uploaded are skipped by hash
                print(f"HF upload of {path}, try {attempt + 1}/{tries} failed: {type(e).__name__}", flush=True)
                result = "failed"
                time.sleep(wait)
        with open("HF_STATUS", "a") as f:
            f.write(f"{result} {path}\n")


def tokenizer(repo):
    tok = AutoTokenizer.from_pretrained(repo)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def base_model(repo, quantized=True):
    """The base model on the GPU: 4-bit NF4 for training and scoring, or bf16 for merging an adapter into it."""
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=DTYPE)
    kwargs = {"dtype": DTYPE, "device_map": {"": 0}, **({"quantization_config": quant} if quantized else {})}
    try:
        return AutoModelForCausalLM.from_pretrained(repo, **kwargs)
    except (ValueError, KeyError):  # multimodal checkpoints without a causal-LM mapping
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(repo, **kwargs)


def ready(model):
    """As trained and scored: QLoRA's preparation on the 4-bit base, or (QUANTIZE=0, B2's small models) checkpointing on the bf16 one."""
    if QUANTIZE:
        return prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def load(repo):
    tok, model = tokenizer(repo), base_model(repo, quantized=QUANTIZE)
    model = ready(model)
    names = [n for n, m in model.named_modules() if type(m).__name__ in ("Linear4bit", "Linear") and not any(s in n.lower() for s in SKIP)]
    print(f"{repo}: LoRA on {len(names)} linear layers, e.g. {names[:3]}", flush=True)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=names, task_type="CAUSAL_LM"))
    return tok, model


def encode(tok, row):
    asked = tok(prompt(row["input"], row.get("context", ""), row.get("amount", ""), row.get("instruction", ""))).input_ids  # RV28: rows may carry an instruction
    answer = tok(" " + row["target"], add_special_tokens=False).input_ids + [tok.eos_token_id]
    return asked + answer, [-100] * len(asked) + answer


def answer_weights(tok, row, ids, labels, weight):
    """L5 arm 2b: per-token loss weights for one row, the answer's changed tokens at `weight` (run_state.edit_weights)."""
    from run_state import edit_weights
    answer = [t for t, l in zip(ids, labels) if l != -100]
    src = tok(" " + row["input"], add_special_tokens=False).input_ids
    return [0.0] * (len(ids) - len(answer)) + edit_weights(src, answer, weight)


def batches(tok, rows, size, weight=1.0):
    """(ids, labels, mask, weights): weights is None unless an edit weight is set (the plain loss path stays as it was)."""
    for start in range(0, len(rows), size):
        chunk = rows[start:start + size]
        enc = [encode(tok, r) for r in chunk]
        width = max(len(ids) for ids, _ in enc)
        # Padded on the right: a recurrent layer (Qwen3.5's linear attention) would carry left padding into its state.
        ids = torch.tensor([i + [tok.pad_token_id] * (width - len(i)) for i, _ in enc])
        labels = torch.tensor([l + [-100] * (width - len(l)) for _, l in enc])
        mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in enc])
        w = None
        if weight != 1.0:
            w = torch.tensor([answer_weights(tok, r, i, l, weight) + [0.0] * (width - len(i)) for r, (i, l) in zip(chunk, enc)]).cuda()
        yield ids.cuda(), labels.cuda(), mask.cuda(), w


def contexts(rows):
    return [r.get("context", "") for r in rows]


def dev_loss(tok, model, dev):
    model.eval()
    total = n = 0
    with torch.no_grad():
        for ids, labels, mask, _ in batches(tok, dev, BATCH):
            total += model(input_ids=ids, attention_mask=mask, labels=labels).loss.item()
            n += 1
    model.train()
    return total / n


def correct(tok, model, texts, budget=4000, contexts=None, samples=0, repetition_penalty=None):
    """Greedy corrections, longest first, in batches of about `budget` prompt tokens; on running out of memory the budget halves and
    the batch is retried (Gemma 4's 262k-word scores for 48 long prompts filled a GPU). contexts: one per text (L7), or none.
    samples=n (S4): n plain samples at temperature 1.0 instead (top-k, top-p off). Returns {index: text}, or {index: [n texts]}."""
    model.eval()
    contexts = contexts or [""] * len(texts)
    asked = [prompt(t, c) for t, c in zip(texts, contexts)]
    lengths = [len(tok(a).input_ids) for a in asked]
    # The answer budget comes from the context-free prompt, so with no context it is L1's exactly (the longest prompt in the batch)
    plain = [len(tok(prompt(t)).input_ids) for t in texts] if any(contexts) else lengths
    order = sorted(range(len(texts)), key=lambda k: -lengths[k])
    out, start = {}, 0
    decoding = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, num_return_sequences=samples) if samples else dict(do_sample=False)
    if repetition_penalty is not None:
        decoding["repetition_penalty"] = repetition_penalty
    while start < len(order):
        chunk = order[start:start + max(1, min(64, budget // max(1, samples) // lengths[order[start]]))]
        enc = tok([asked[k] for k in chunk], return_tensors="pt", padding=True).to(model.device)
        try:
            with torch.inference_mode():
                ids = model.generate(**enc, max_new_tokens=min(400, int(max(plain[k] for k in chunk) * 1.5) + 20), **decoding,
                                     pad_token_id=tok.pad_token_id, use_cache=True)  # gradient-checkpointing setup turns the cache off
        except torch.OutOfMemoryError:
            del enc
            torch.cuda.empty_cache()
            if budget < 250:
                raise
            budget //= 2
            print(f"out of memory at {len(chunk)} sentences; budget now {budget} tokens", flush=True)
            continue
        lines = [(t.strip().splitlines() or [""])[0].strip() for t in tok.batch_decode(ids[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]
        for j, k in enumerate(chunk):  # generate returns a prompt's samples next to each other
            out[k] = lines[j * samples:(j + 1) * samples] if samples else lines[j]
        start += len(chunk)
    return out


def run(repo, train, dev, inputs, tag=None):
    name = repo.split("/")[1] + (f"-{tag}" if tag else "")  # tag: the TRAIN name when one run trains several (L3 T2)
    began = time.time()
    tok, model = load(repo)
    first = inputs[:1] + [r for r in inputs if r.get("context")][:1] or inputs[:2]  # L7: one with context too, so its path fails early
    print(f"{name}: loaded in {time.time() - began:.0f}s; check run:", correct(tok, model, [r["text"] for r in first], contexts=contexts(first)), flush=True)
    train = [r for r in train if len(encode(tok, {**r, "context": ""})[0]) <= MAX_TOKENS]  # L7: the same rows as without context
    steps = math.ceil(len(train) / (BATCH * ACCUM))
    params = [p for p in model.parameters() if p.requires_grad]
    lr = float(os.environ.get("LR_PEAK", LR))  # L5: the second stage peaks at half of stage 1's
    weight = dict((k, float(v)) for k, v in (x.split(":") for x in os.environ.get("EDIT_WEIGHTS", "").split(",") if x)).get(tag or "", 1.0)
    if os.environ.get("INIT_FROM") and not os.path.exists(f"{name}-ckpt/state.pt"):  # L5: start from another run's adapter
        set_peft_model_state_dict(model, torch.load(os.environ["INIT_FROM"], map_location="cuda", weights_only=False)["adapter"])
        print(f"{name}: adapter initialized from {os.environ['INIT_FROM']}; lr {lr:.1e}, edit weight {weight}", flush=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=DTYPE == torch.float16)  # disabled (bf16): every call below is a no-op pass-through
    first, _ = stage_split(train, STAGE2_ROWS)
    s1 = math.ceil(len(first) / (BATCH * ACCUM)) if STAGE2_ROWS else 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, steps, s1))
    # L4 (long runs): SAVE_EVERY_ROWS saves adapter, optimizer and scheduler to <name>-ckpt/state.pt and a rerun resumes from it;
    # GATE_ROWS corrects BEA dev once at that point (<name>.gate.outputs.jsonl) while training goes on; a STOP file ends the run.
    save_every = int(os.environ.get("SAVE_EVERY_ROWS", 0)) // (BATCH * ACCUM)
    gate_rows, ckpt = int(os.environ.get("GATE_ROWS", 0)), f"{name}-ckpt"
    start = 0
    from run_state import check_resume  # copied next to this file by launch_generate
    state = torch.load(f"{ckpt}/state.pt", map_location="cuda", weights_only=False) if os.path.exists(f"{ckpt}/state.pt") else None
    # a RESUME or an anneal with no checkpoint, or one from a different data set, raises instead of silently starting over
    check_resume(state, steps, len(train), wanted=bool(os.environ.get("RESUME_EXPECTED") or os.environ.get("ANNEAL_STEPS")))
    if state is not None:
        set_peft_model_state_dict(model, state["adapter"])
        opt.load_state_dict(state["opt"]), sched.load_state_dict(state["sched"])
        start = state["step"]
        print(f"{name}: resumed from step {start} of {steps}", flush=True)
    # L4b: ANNEAL_STEPS decays the learning rate from its resumed value to 0 over that many steps, then corrects BEA dev
    # (<name>.anneal.outputs.jsonl) and ends: a fair look at a mid-run checkpoint (the L4 gate compared one at half the peak rate).
    anneal = int(os.environ.get("ANNEAL_STEPS", 0))
    if anneal:
        lr0 = sched.get_last_lr()[0]
        for g in opt.param_groups:
            g["lr"] = g["initial_lr"] = lr0  # LambdaLR keeps an existing initial_lr, so set it to where the decay starts
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - (s + 1) / anneal))
        print(f"{name}: annealing from lr {lr0:.2e} over {anneal} steps from step {start}", flush=True)
    die_at = int(os.environ.get("SMOKE_DIE_AT", 0))
    model.train()
    best, best_loss, step, t0, seen = None, float("inf"), start, time.time(), 0
    evals = (steps,) if save_every else (steps // 2, steps)
    for n, (ids, labels, mask, w) in enumerate(batches(tok, train[start * BATCH * ACCUM:], BATCH, weight), start * ACCUM + 1):
        if w is None:
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / ACCUM
        else:  # edit-weighted: the same mean over answer tokens, with changed tokens counted `weight` times
            logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
            tgt, ww = labels[:, 1:], w[:, 1:]
            nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="none")
            valid = (tgt.reshape(-1) != -100).float()
            loss = (nll * ww.reshape(-1) * valid).sum() / valid.sum() / ACCUM
            del logits
        scaler.scale(loss).backward()
        seen += int(mask.sum())
        if n % ACCUM and n * BATCH < len(train):
            continue
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt), scaler.update(), sched.step(), opt.zero_grad(set_to_none=True)
        step += 1
        minutes = (time.time() - t0) / 60
        if step % 20 == 0:
            done = step - start
            print(f"{name} step {step}/{steps} loss={loss.item() * ACCUM:.4f} {seen / (time.time() - t0):.0f} tok/s, "
                  f"{minutes:.1f} of ~{minutes * (steps - start) / done:.0f} min", flush=True)
            if done == 40 and minutes * (steps - start) / done > MAX_TRAIN_MINUTES:
                raise SystemExit(f"{name}: training would take ~{minutes * (steps - start) / done:.0f} min, over {MAX_TRAIN_MINUTES:.0f}. Stopped.")
            if os.path.exists("STOP"):
                print(f"{name}: STOP at step {step}", flush=True)
                return
        if anneal and step >= start + anneal:
            rows = [r for r in inputs if r["benchmark"] == "bea19-dev"]
            outs = correct(tok, model, [r["text"] for r in rows], contexts=contexts(rows))
            with open(f"{name}.anneal.outputs.jsonl", "w", encoding="utf-8") as f:
                f.write("".join(json.dumps({"benchmark": r["benchmark"], "i": r["i"], "out": outs[k], "s": 0.0}, ensure_ascii=False) + chr(10)
                                for k, r in enumerate(rows)))
            print(f"{name}: annealed to step {step}; BEA dev corrected", flush=True)
            return
        if save_every and step % save_every == 0 and step < steps and not anneal:
            os.makedirs(ckpt, exist_ok=True)
            torch.save({"adapter": get_peft_model_state_dict(model), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                        "steps": steps, "rows": len(train)},
                       f"{ckpt}/state.pt.tmp")
            os.replace(f"{ckpt}/state.pt.tmp", f"{ckpt}/state.pt")  # never a half-written checkpoint
            print(f"{name}: saved step {step}", flush=True)
        if die_at and step == die_at:
            raise RuntimeError(f"smoke: dying at step {step}")
        if gate_rows and step * BATCH * ACCUM >= gate_rows and not os.path.exists(f"{name}.gate.outputs.jsonl"):
            gate = [r for r in inputs if r["benchmark"] == "bea19-dev"]
            outs = correct(tok, model, [r["text"] for r in gate], contexts=contexts(gate))
            with open(f"{name}.gate.outputs.jsonl.tmp", "w", encoding="utf-8") as f:
                for k, r in enumerate(gate):
                    f.write(json.dumps({"benchmark": r["benchmark"], "i": r["i"], "out": outs[k], "s": 0.0}, ensure_ascii=False) + "\n")
            os.replace(f"{name}.gate.outputs.jsonl.tmp", f"{name}.gate.outputs.jsonl")
            print(f"{name}: gate outputs written at step {step} ({step * BATCH * ACCUM} rows)", flush=True)
            model.train()
        if step in evals:
            d = dev_loss(tok, model, dev)
            print(f"{name} dev loss at step {step}: {d:.4f}", flush=True)
            if os.environ.get("SAVE_EVALS"):  # RV28: keep each checkpoint (50% and 100% of the epoch) next to the picked adapter
                model.save_pretrained(f"{name}-step{step}-adapter")
            if d < best_loss:
                best_loss, best = d, {k: v.detach().clone() for k, v in get_peft_model_state_dict(model).items()}
                kept = step
    set_peft_model_state_dict(model, best)
    model.save_pretrained(f"{name}-adapter")  # copied back, so a failure later can't lose the training
    del opt, params
    torch.cuda.empty_cache()
    print(f"{name}: kept the adapter from step {kept} (dev loss {best_loss:.4f}); training took {(time.time() - t0) / 60:.1f} min", flush=True)
    t1 = time.time()
    outs = correct(tok, model, [r["text"] for r in inputs], contexts=contexts(inputs))
    seconds = (time.time() - t1) / len(inputs)
    with open(f"{name}.outputs.jsonl", "w", encoding="utf-8") as f:
        for k, r in enumerate(inputs):
            f.write(json.dumps({"benchmark": r["benchmark"], "i": r["i"], "out": outs[k], "s": seconds}, ensure_ascii=False) + "\n")
    rp_sets = [b for b in os.environ.get("REP_SETS", "").split(",") if b]  # Only the selection sets (all inputs when unset)
    rp_rows = [r for r in inputs if not rp_sets or r["benchmark"] in rp_sets]
    for rp in REP_PENALTIES:  # The same greedy pass at other repetition penalties, one file each
        outs_rp = correct(tok, model, [r["text"] for r in rp_rows], contexts=contexts(rp_rows), repetition_penalty=rp)
        with open(f"{name}.rp{rp:g}.outputs.jsonl", "w", encoding="utf-8") as f:
            f.write("".join(json.dumps({"benchmark": r["benchmark"], "i": r["i"], "out": outs_rp[k], "s": 0.0}, ensure_ascii=False) + chr(10)
                            for k, r in enumerate(rp_rows)))
        print(f"{name}: repetition penalty {rp:g} pass written", flush=True)
    for share in [float(x) for x in os.environ.get("MIX_INIT", "").split(",") if x]:  # this stage's adapter averaged with the one it started from
        init = torch.load(os.environ["INIT_FROM"], map_location="cuda", weights_only=False)["adapter"]
        assert init.keys() == best.keys(), "the two adapters do not match"
        set_peft_model_state_dict(model, {k: share * v + (1 - share) * init[k].to(v.dtype) for k, v in best.items()})
        mixed = correct(tok, model, [r["text"] for r in inputs], contexts=contexts(inputs))
        with open(f"{name}.mix{round(share * 100)}.outputs.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"benchmark": r["benchmark"], "i": r["i"], "out": mixed[k], "s": seconds}, ensure_ascii=False) + "\n" for k, r in enumerate(inputs))
        print(f"{name}: {share:g} mix with the starting adapter written", flush=True)
    two = [b for b in os.environ.get("TWO_PASS", "").split(",") if b]
    if two:  # L5: correct the corrections once more
        again = [(k, r) for k, r in enumerate(inputs) if r["benchmark"] in two]
        outs2 = correct(tok, model, [outs[k] for k, _ in again], contexts=contexts([r for _, r in again]))
        with open(f"{name}.pass2.outputs.jsonl", "w", encoding="utf-8") as f:
            f.write("".join(json.dumps({"benchmark": r["benchmark"], "i": r["i"], "out": outs2[j], "s": 0.0}, ensure_ascii=False) + chr(10)
                            for j, (k, r) in enumerate(again)))
        print(f"{name}: second pass on {len(again)} sentences", flush=True)
    with open("report.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"model": repo, "rows": len(train), "steps": steps, "kept_step": kept, "dev_loss": best_loss,
                            "train_minutes": (t1 - t0) / 60, "seconds_per_sentence": seconds}) + "\n")
    print(f"{name}: {len(inputs)} sentences in {time.time() - t1:.0f}s ({seconds:.3f} s each)", flush=True)
    del model
    torch.cuda.empty_cache()


def answer_logprobs(tok, model, texts, outs, size=16):
    """How sure the model is of each piece it wrote, for an edit cutoff: {index: [[piece, log probability], ...]} for the changed answers only, from one
    forward pass over prompt + answer."""
    changed = sorted((k for k in range(len(texts)) if outs[k] and outs[k] != texts[k]), key=lambda k: -len(texts[k]))
    found = {}
    with torch.inference_mode():
        for s in range(0, len(changed), size):
            chunk = changed[s:s + size]
            enc = [encode(tok, {"input": texts[k], "target": outs[k]}) for k in chunk]
            width = max(len(i) for i, _ in enc)
            ids = torch.tensor([i + [tok.pad_token_id] * (width - len(i)) for i, _ in enc]).to(model.device)
            mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in enc]).to(model.device)
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            for j, (k, (i, labels)) in enumerate(zip(chunk, enc)):
                first = next(n for n, l in enumerate(labels) if l != -100)
                at = ids[j, first:len(i)]
                lp = torch.log_softmax(logits[j, first - 1:len(i) - 1].float(), dim=-1).gather(1, at[:, None])[:, 0].tolist()
                found[k] = [[tok.decode([t]), round(v, 4)] for t, v in zip(at.tolist(), lp)]
            del logits
    return found


def write_samples(path, tok, model, inputs, n):
    """S4: per input {benchmark, i, greedy, samples: [n]}, one benchmark at a time in input order, appended as each finishes (a run
    stopped at its cost cap keeps the benchmarks already done)."""
    print("samples: generation_config", model.generation_config.to_diff_dict(), flush=True)  # nothing else may reshape the sampling
    groups = {}
    for r in inputs:
        groups.setdefault(r["benchmark"], []).append(r)
    for bench, rows in groups.items():
        t0 = time.time()
        texts = [r["text"] for r in rows]
        greedy = correct(tok, model, texts, contexts=contexts(rows))
        torch.manual_seed(0)
        sampled = correct(tok, model, texts, contexts=contexts(rows), samples=n)
        with open(path, "a", encoding="utf-8") as f:
            f.write("".join(json.dumps({"benchmark": bench, "i": r["i"], "greedy": greedy[k], "samples": sampled[k]}, ensure_ascii=False) + chr(10)
                            for k, r in enumerate(rows)))
        print(f"samples: {bench}, {len(rows)} sentences in {time.time() - t0:.0f}s", flush=True)


def export(repo, adapter, inputs):
    """EXPORT=<adapter folder>: the trained adapter on the 4-bit base (as scored) corrects inputs.jsonl (the BEA-2019 test), then the
    adapter is merged into the bf16 base and converted with llama.cpp to <name>.Q4_K_M.gguf, for Ollama and llama.cpp."""
    import subprocess
    from peft import PeftModel
    name = repo.split("/")[1]
    tok = tokenizer(repo)
    # As scored: run() calls prepare_model_for_kbit_training, which casts the norms, embeddings and output layer to fp32; the first
    # export skipped it, so its BEA-2019 test corrections came from a bf16 stream.
    model = PeftModel.from_pretrained(ready(base_model(repo, quantized=QUANTIZE)), adapter)
    if os.environ.get("SAMPLES"):  # S4: greedy plus n samples per input, no GGUF
        write_samples(f"{name}-samples.outputs.jsonl", tok, model, inputs, int(os.environ["SAMPLES"]))
        import shutil
        shutil.rmtree(adapter)  # the test machine's own copy: copy_back must not spend time sending it back
        return
    blends = sorted(f for f in os.listdir(adapter) if f.startswith("blend")) if os.environ.get("LOGPROBS") else []  # other weights for the same adapter
    for weights in [None, *blends]:
        if weights:
            from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(f"{adapter}/{weights}"))
        t0 = time.time()
        outs = correct(tok, model, [r["text"] for r in inputs], contexts=contexts(inputs))
        lps = answer_logprobs(tok, model, [r["text"] for r in inputs], outs) if os.environ.get("LOGPROBS") else {}
        with open(f"{name}-{weights.split('.')[0] if weights else 'export'}.outputs.jsonl", "w", encoding="utf-8") as f:
            for k, r in enumerate(inputs):
                f.write(json.dumps({"benchmark": r["benchmark"], "i": r["i"], "out": outs[k], "s": (time.time() - t0) / len(inputs),
                                    **({"lp": lps[k]} if k in lps else {})}, ensure_ascii=False) + "\n")
        print(f"{name}: {weights or adapter} done", flush=True)
    print(f"{name}: {len(inputs)} sentences in {time.time() - t0:.0f}s with the 4-bit base", flush=True)
    del model
    torch.cuda.empty_cache()
    if os.environ.get("NO_GGUF"):  # corrections only
        return
    to_gguf(repo, adapter, name, inputs[0]["text"])


def to_gguf(repo, adapter, name, check_text="She dont like it."):
    """The adapter merged into the bf16 base and converted with llama.cpp to <name>.<GGUF_TYPE>.gguf (export's second half; RV12/RV13
    call it alone)."""
    import subprocess
    from peft import PeftModel
    tok = tokenizer(repo)
    merged = PeftModel.from_pretrained(base_model(repo, quantized=False), adapter).merge_and_unload()
    print(f"{name}: merged in bf16; check run:", correct(tok, merged, [check_text, "She dont like it."]), flush=True)
    merged.save_pretrained("merged", safe_serialization=True)
    tok.save_pretrained("merged")
    del merged
    torch.cuda.empty_cache()
    run = lambda cmd: subprocess.run(cmd, shell=True, check=True)
    run("([ -d llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp) && pip install -q ./llama.cpp/gguf-py")
    run(f"python llama.cpp/convert_hf_to_gguf.py merged --outtype bf16 --outfile {name}.bf16.gguf")
    run("(command -v cmake > /dev/null || pip install -q cmake) && cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF > /dev/null && cmake --build llama.cpp/build --target llama-quantize -j 16 > /dev/null")
    kind = os.environ.get("GGUF_TYPE", "Q4_K_M")  # RW4: Q8_0 for the 1.7B rewriter, like the other small rewrite GGUFs
    run(f"llama.cpp/build/bin/llama-quantize {name}.bf16.gguf {name}.{kind}.gguf {kind} && rm {name}.bf16.gguf && rm -r merged")
    print(f"{name}: {name}.{kind}.gguf written", flush=True)


def dpo(repo, adapter, pairs, inputs):
    """DPO (training/dpo_core.py) on the SFT adapter in `adapter`, on the 4-bit base as trained; pairs {input, chosen,
    rejected}. Saves <name>-dpo-adapter, then corrects inputs.jsonl into <name>.outputs.jsonl."""
    from peft import PeftModel
    from dpo_core import train as dpo_train
    name = repo.split("/")[1]
    tok = tokenizer(repo)
    model = PeftModel.from_pretrained(ready(base_model(repo, quantized=QUANTIZE)), adapter, is_trainable=True)
    params = [p for p in model.parameters() if p.requires_grad]
    beta, lr = float(os.environ.get("DPO_BETA", 0.1)), float(os.environ.get("DPO_LR", 2e-5))
    pairs = pairs[:int(os.environ.get("DPO_PAIRS", len(pairs)))]  # L12b: fewer pairs, a gentler round
    # S5 (EPO + RPO): token weights, margin, NLL on chosen, warm-up a tenth of the steps; unset = L12's plain DPO exactly
    epo = {k: float(os.environ.get(e, d)) for k, e, d in (("pivot", "EPO_PIVOT", 1), ("edit", "EPO_EDIT", 1), ("gap", "EPO_MARGIN", 0),
                                                         ("nll", "DPO_NLL", 0))}
    warmup = None if os.environ.get("EPO_PIVOT") else 10
    print(f"{name}: DPO from {adapter}, {len(pairs)} pairs, beta {beta}, lr {lr}, {epo}, {sum(p.numel() for p in params)} trainable", flush=True)
    print(f"{name}: check run:", correct(tok, model, ["She go home.", inputs[0]["text"]]), flush=True)
    t0 = time.time()
    stats = dpo_train(model, params, tok, encode, pairs, beta=beta, lr=lr, warmup=warmup, log=lambda s: print(f"{name} {s}", flush=True), **epo)
    print(f"{name}: DPO {stats} in {(time.time() - t0) / 60:.1f} min", flush=True)
    model.save_pretrained(f"{name}-dpo-adapter")
    t1 = time.time()
    outs = correct(tok, model, [r["text"] for r in inputs], contexts=contexts(inputs))
    with open(f"{name}.outputs.jsonl", "w", encoding="utf-8") as f:
        for k, r in enumerate(inputs):
            f.write(json.dumps({"benchmark": r["benchmark"], "i": r["i"], "out": outs[k], "s": (time.time() - t1) / len(inputs)}, ensure_ascii=False) + chr(10))
    print(f"{name}: {len(inputs)} sentences in {time.time() - t1:.0f}s", flush=True)


def main():
    read = lambda path: [json.loads(line) for line in open(path, encoding="utf-8")]
    inputs = read("inputs.jsonl")
    if os.environ.get("DPO"):  # L12: the preference round from an SFT adapter, then the inputs corrected
        dpo(os.environ["MODELS"], os.environ["DPO"], read(f"{os.environ['TRAIN']}.train.jsonl"), inputs)
        open("DONE", "w").close()
        return
    if os.environ.get("EXPORT"):
        export(os.environ["MODELS"], os.environ["EXPORT"], inputs)
        open("DONE", "w").close()
        return
    if os.environ.get("SMOKE_RESUME"):  # L4: prove save and resume on this machine before the long run (2 saves, a death, a resume)
        smoke_train, smoke_dev = read(f"{os.environ['TRAIN']}.train.jsonl")[:256], read(f"{os.environ['TRAIN']}.dev.jsonl")[:16]
        env = {"SAVE_EVERY_ROWS": "64", "GATE_ROWS": "0"}
        old_env = {k: os.environ.get(k) for k in (*env, "SMOKE_DIE_AT")}
        os.environ.update(env)
        os.environ["SMOKE_DIE_AT"] = "4"
        try:
            run(os.environ["MODELS"], smoke_train, smoke_dev, inputs[:4], tag="smoke")
            raise SystemExit("smoke: the run should have died at step 4")
        except RuntimeError as e:
            print(e, flush=True)
        import gc
        gc.collect(), torch.cuda.empty_cache()  # the dead run's model must not stay on the GPU
        os.environ["SMOKE_DIE_AT"] = "0"
        run(os.environ["MODELS"], smoke_train, smoke_dev, inputs[:4], tag="smoke")
        assert "resumed from step 4" in open("gen.log", encoding="utf-8").read(), "smoke: no resume"
        print("SMOKE RESUME OK", flush=True)
        import shutil
        shutil.rmtree("gemma-4-12B-smoke-ckpt", ignore_errors=True), shutil.rmtree("gemma-4-12B-smoke-adapter", ignore_errors=True)
        for f in ("gemma-4-12B-smoke.outputs.jsonl", "report.jsonl"):
            if os.path.exists(f):
                os.remove(f)
        for k, v in old_env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    if os.environ.get("BASELINE"):  # Today's 12B adapter on REALEC dev and casual-real dev first (<name>-export.outputs.jsonl; NO_GGUF=1)
        export(os.environ["MODELS"], os.environ["BASELINE"], [r for r in inputs if r["benchmark"] in ("realec-dev", "casual-real-dev")])
        import shutil
        shutil.rmtree(os.environ["BASELINE"])  # the test machine has it: copy_back must not send it back
    datas = os.environ.get("TRAIN", "bakeoff").split(",")
    for data in datas:
        train, dev = read(f"{data}.train.jsonl"), read(f"{data}.dev.jsonl")
        print(data, len(train), "train,", len(dev), "dev,", len(inputs), "inputs on", torch.cuda.get_device_name(0), flush=True)
        for repo in os.environ["MODELS"].split(","):
            seed = int(os.environ.get("SEED", "0"))  # L10: another seed changes the LoRA start AND the row order; 0 is every run so far
            random.seed(seed), torch.manual_seed(seed)
            from run_state import seeded_order
            run(repo, seeded_order(train, seed), dev, inputs, tag=data if len(datas) > 1 else None)
            name = repo.split("/")[1] + (f"-{data}" if len(datas) > 1 else "")
            hf = os.environ.get("HF_REPO")  # The adapter, then the GGUF, to the private repo before the test machine copies anything
            if hf:
                import glob  # the corrections and the log too: the test machine may be closed when the job ends
                push([f"{name}-adapter", *sorted(glob.glob("*.outputs.jsonl")), "report.jsonl", "gen.log"], hf)
            if os.environ.get("GGUF_AFTER"):
                to_gguf(repo, f"{name}-adapter", name)
                if hf:
                    push([f"{name}.{os.environ.get('GGUF_TYPE', 'Q4_K_M')}.gguf"], hf)
    open("DONE", "w").close()


if __name__ == "__main__":
    main()
