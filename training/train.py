"""Fine-tune the base model with LoRA on a GPU or a GPU, then publish the adapter and a GGUF to a private repo.

Reads `<format>.{train,dev}.jsonl` from this file's folder. Rerunning resumes from
the last checkpoint on Hugging Face, so a dead session loses at most SAVE_STEPS steps.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one T4; with two, Trainer wraps the model in DataParallel
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less memory lost to fragmentation

# Both Apache 2.0. The larger one's weights take about 6.8 GB of the T4's 15 GB at 32-bit, and 4B would need all of it.
BASES = {"0.6b": ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
         "1.7b": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1")}
BASE, REVISION = BASES["0.6b"]
# Every optimizer step sees 16 examples. 1.7B ran out of memory at 8 in one go, so it splits them into two rounds of 4,
# and gives up some speed to recompute layers rather than hold them all in memory.
EXAMPLES_PER_STEP = 16
TRAINING_MEMORY = {
    "0.6b": {"per_device_train_batch_size": 8, "per_device_eval_batch_size": 8},
    "1.7b": {"per_device_train_batch_size": 4, "per_device_eval_batch_size": 4, "gradient_checkpointing": True,
             "gradient_checkpointing_kwargs": {"use_reentrant": False}},
}
# A card with this much memory holds the whole step in one go. It's the same 16 examples a step, so runs stay comparable.
ROOMY_GPU_GB = 20
# A GPU sat at 24% use with one CPU core at 100%, so batches are prepared in background workers. This shouldn't change what the model learns.
ROOMY_MEMORY = {"0.6b": {"per_device_train_batch_size": 16, "per_device_eval_batch_size": 16, "dataloader_num_workers": 4},
                "1.7b": {"per_device_train_batch_size": 16, "per_device_eval_batch_size": 16, "dataloader_num_workers": 4, "gradient_checkpointing": True,
                         "gradient_checkpointing_kwargs": {"use_reentrant": False}}}
CONVERTER = Path("llama.cpp/convert_hf_to_gguf.py")
MAX_TOKENS = 256
SAVE_STEPS = 250
# A checkpoint is about 240 MB, and old ones still count against Hugging Face's private storage. At 250 steps a fast GPU saves every 26 seconds.
ROOMY_EVAL_STEPS = 1000
ROOMY_SAVE_STEPS = 15 * ROOMY_EVAL_STEPS  # about 27 minutes on an GPU. A shorter run saves only at the end.
MAX_DEV_EXAMPLES = 500  # dev loss runs every SAVE_STEPS, so a full dev set would slow large runs down


def encode(tok, row):
    prompt = tok(row["prompt"], add_special_tokens=False)["input_ids"]
    completion = tok(row["completion"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return {"input_ids": prompt + completion, "labels": [-100] * len(prompt) + completion}


def pad(rows, pad_id):
    width = max(len(r["input_ids"]) for r in rows)
    extra = lambda r: width - len(r["input_ids"])
    return {"input_ids": [r["input_ids"] + [pad_id] * extra(r) for r in rows],
            "labels": [r["labels"] + [-100] * extra(r) for r in rows],
            "attention_mask": [[1] * len(r["input_ids"]) + [0] * extra(r) for r in rows]}


def load(path, tok):
    rows = [encode(tok, json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]
    kept = [r for r in rows if len(r["input_ids"]) <= MAX_TOKENS]  # truncating would teach cut-off corrections
    print(f"{path.name}: {len(kept)} examples, dropped {len(rows) - len(kept)} over {MAX_TOKENS} tokens", flush=True)
    return kept


def require_gpu():
    """Fail before training, not after it."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("No GPU.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    torch.zeros(1).cuda()  # a P100 fails here with "no kernel image": current PyTorch doesn't support it
    if not CONVERTER.exists():
        raise SystemExit(f"{CONVERTER} is missing. Run the notebook's setup cell.")


def memory_settings(size, gpu_gb):
    return (ROOMY_MEMORY if gpu_gb >= ROOMY_GPU_GB else TRAINING_MEMORY)[size]


def base_model(size="0.6b"):
    import torch
    from transformers import AutoModelForCausalLM

    # fp16 scales gradients, which fails on 16-bit weights and bf16 isn't available on a T4, so load 32-bit.
    # Both sizes fit on the T4 that way, so 4-bit loading isn't needed.
    repo, revision = BASES[size]
    return AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.float32)


def lora(model, r):
    from peft import LoraConfig, get_peft_model

    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=r, lora_alpha=2 * r, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    return model


def whole(model):
    model.config.use_cache = False
    print(f"trainable params: {sum(p.numel() for p in model.parameters()):,} (every weight)", flush=True)
    return model


def continue_from(model, repo):
    """A LoRA adapter from an earlier run, to train further: a final stage on new data at a lower learning rate."""
    from peft import PeftModel

    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, repo, is_trainable=True)
    model.print_trainable_parameters()
    return model


def precision():
    """bf16 needs no gradient scaling and is faster, but a T4 doesn't have it."""
    import torch

    return {"bf16": True} if torch.cuda.is_bf16_supported() else {"fp16": True}


def training_args(out, repo, smoke, save_steps=SAVE_STEPS, push=True, **settings):
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=str(out),
        max_steps=20 if smoke else -1,
        warmup_steps=2 if smoke else 50,
        **precision(),
        seed=13,
        logging_steps=5 if smoke else 25,
        eval_strategy="steps",
        eval_steps=10 if smoke else min(save_steps, ROOMY_EVAL_STEPS),
        save_strategy="steps",
        save_steps=10 if smoke else save_steps,
        save_total_limit=1,
        # The first run's dev loss bottomed out at epoch 1 of 3, then rose by half. A resumed run that lost
        # its local best checkpoint keeps its final weights instead.
        load_best_model_at_end=True,
        push_to_hub=push,
        hub_model_id=repo,
        hub_private_repo=True,
        hub_strategy="checkpoint",  # keeps the latest checkpoint in the repo's last-checkpoint folder
        label_names=["labels"],  # Trainer can't infer this through the LoRA wrapper
        remove_unused_columns=False,
        report_to="none",
        **settings,
    )


def train_and_publish(trainer, api, repo, out, tok, samples, gguf_name, full=False):
    """Train or resume, then upload the adapter and a GGUF of the merged model. A fully fine-tuned model uploads only its GGUF."""
    import torch
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    resume = None
    if not full and any(f.startswith("last-checkpoint/") for f in api.list_repo_files(repo)):
        snapshot_download(repo, allow_patterns="last-checkpoint/*", local_dir=out)
        resume = str(out / "last-checkpoint")
        print("Resuming from", resume, flush=True)
    trainer.train(resume_from_checkpoint=resume)
    print(trainer.evaluate(), flush=True)
    if not full:
        try:
            trainer.push_to_hub(commit_message="adapter")
        except HfHubHTTPError as error:  # still build the GGUF, so the finished model can be rescued from the machine
            print("Uploading the adapter failed:", error, flush=True)

    merged = (trainer.model if full else trainer.model.merge_and_unload()).eval()
    merged.save_pretrained(out / "merged")
    tok.save_pretrained(out / "merged")

    # A look at real output before anyone waits on a full benchmark.
    for row in samples:
        enc = tok(row["prompt"], add_special_tokens=False, return_tensors="pt").to(merged.device)
        with torch.inference_mode():
            ids = merged.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        print(repr(row["input"]), "\n  ->", repr(tok.decode(ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)), flush=True)

    gguf = out / gguf_name
    subprocess.run([sys.executable, str(CONVERTER), str(out / "merged"), "--outtype", "q8_0", "--outfile", str(gguf)], check=True)
    api.upload_file(path_or_fileobj=str(gguf), path_in_repo=gguf.name, repo_id=repo)
    shutil.rmtree(out)  # about 3 GB a run, and the GPU machine's disk fills up after a few
    print(f"Done. Download {gguf.name} from https://huggingface.co/{repo}/tree/main", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--format", required=True, choices=["rewrite", "edits"])
    ap.add_argument("--run", required=True, help="tag for this run; a new tag starts fresh, the same tag resumes")
    ap.add_argument("--epochs", type=int, default=2, help="the checkpoint with the lowest dev loss is the one kept")
    ap.add_argument("--base", default="0.6b", choices=BASES, help="which size of base model to fine-tune")
    ap.add_argument("--smoke", action="store_true", help="20 steps on a few examples, to test the whole path")
    ap.add_argument("--data", help="which training set to use, such as rewrite-mix; the default is the format's name")
    ap.add_argument("--init-from", help="continue from this earlier run's adapter, such as nitpicky-0.6b-rewrite-full")
    ap.add_argument("--lr", type=float, default=2e-4)
    # Every weight trains, not a LoRA adapter. Checkpoints of about 7 GB stay on the machine, since Hugging Face's private storage is limited.
    ap.add_argument("--full-finetune", action="store_true", help="train every weight; use a learning rate around 1e-5 to 5e-5")
    args = ap.parse_args()

    import torch
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer, Trainer

    require_gpu()
    api = HfApi()
    repo = f"{api.whoami()['name']}/nitpicky-{args.base}-{args.format}-{args.run}" + ("-smoke" if args.smoke else "")
    api.create_repo(repo, private=True, exist_ok=True)
    out = Path("runs") / repo.split("/")[1]

    tok = AutoTokenizer.from_pretrained(BASES[args.base][0], revision=BASES[args.base][1])
    data = Path(__file__).parent
    name = args.data or args.format
    train = load(data / f"{name}.train.jsonl", tok)
    dev = load(data / f"{name}.dev.jsonl", tok)[:MAX_DEV_EXAMPLES]
    if args.smoke:
        train, dev = train[:64], dev[:16]

    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    memory = memory_settings(args.base, gpu_gb)
    print("Settings:", memory, precision(), flush=True)
    trainer = Trainer(
        model=whole(base_model(args.base)) if args.full_finetune else continue_from(base_model(args.base), f"{api.whoami()['name']}/{args.init_from}") if args.init_from else lora(base_model(args.base), 32),
        processing_class=tok,
        train_dataset=train,
        eval_dataset=dev,
        data_collator=lambda rows: {k: torch.tensor(v) for k, v in pad(rows, tok.pad_token_id).items()},
        args=training_args(out, repo, args.smoke, save_steps=ROOMY_SAVE_STEPS if gpu_gb >= ROOMY_GPU_GB else SAVE_STEPS, push=not args.full_finetune, **memory, learning_rate=args.lr, num_train_epochs=args.epochs,
                           gradient_accumulation_steps=EXAMPLES_PER_STEP // memory["per_device_train_batch_size"]),
    )
    samples = [json.loads(line) for line in (data / f"{name}.dev.jsonl").read_text(encoding="utf-8").splitlines()[:8]]
    name = f"nitpicky-{args.format}-{args.run}" if args.base == "0.6b" else f"nitpicky-{args.base}-{args.format}-{args.run}"
    train_and_publish(trainer, api, repo, out, tok, samples, f"{name}.Q8_0.gguf", full=args.full_finetune)


if __name__ == "__main__":
    main()
