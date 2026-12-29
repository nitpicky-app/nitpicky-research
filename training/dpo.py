"""Preference round: teach the fine-tuned model to prefer a minimal fix over an AI-polished rewrite.

Chosen is the human-written target. Rejected is the same sentence rewritten by a larger
Apache 2.0 model told to sound polished; it only ever serves as what not to do. Rerunning with the same --run resumes.
"""
import argparse
import json
import os
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train import BASE, MAX_TOKENS, REVISION, base_model, encode, lora, pad, require_gpu, train_and_publish, training_args

POLISHER = "Qwen/Qwen3-1.7B"  # Apache 2.0, which puts no limit on training with its outputs
POLISHER_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
POLISH_INSTRUCTION = ("Rewrite this sentence so it sounds polished, sophisticated and professional, with elegant "
                      "vocabulary and a formal tone. Reply with only the rewritten sentence.")
FINE_TUNED = "nitpicky-0.6b-rewrite-best"  # the Hugging Face repo with the model to improve
BETA = 0.1  # how strongly the preference pulls against staying close to the fine-tuned model


def usable_rejection(chosen, polished):
    """A rejection teaches nothing unless it's clearly a rewrite of the sentence, and not a failed reply."""
    if not polished or "\n" in polished:
        return False
    a, b = chosen.split(), polished.split()
    return SequenceMatcher(None, a, b, autojunk=False).ratio() <= 0.9 and 0.5 * len(a) <= len(b) <= 2 * len(a)


def sequence_log_probs(model, batch):
    """Each sequence's total log probability of its labeled tokens."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    picked = logits.log_softmax(-1).gather(2, labels.clamp(min=0).unsqueeze(2)).squeeze(2)
    return (picked * (labels != -100)).sum(1)


def dpo_loss(model_scores, reference_scores, beta=BETA):
    """Batches alternate chosen, rejected."""
    import torch

    gain = model_scores - reference_scores
    return -torch.nn.functional.logsigmoid(beta * (gain[::2] - gain[1::2])).mean()


def polish(rows, max_new_tokens=128):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(POLISHER, revision=POLISHER_REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(POLISHER, revision=POLISHER_REVISION, dtype=torch.float16).cuda().eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input"]))
    out = [""] * len(rows)
    for start in range(0, len(order), 32):
        batch = order[start:start + 32]
        prompts = [tok.apply_chat_template([{"role": "user", "content": f"{rows[i].get('instruction', POLISH_INSTRUCTION)}\n\n{rows[i]['input']}"}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for i in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, pad_token_id=tok.pad_token_id)
        for i, text in zip(batch, tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            out[i] = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip().strip('"')
        print(f"polished {start + len(batch)}/{len(order)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def make_pairs(data, smoke):
    read = lambda name: [json.loads(line) for line in (data / name).read_text(encoding="utf-8").splitlines()]
    train, dev = read("dpo.train.jsonl"), read("rewrite.dev.jsonl")[:250]
    if smoke:
        train, dev = train[:64], dev[:16]
    rows = [{**r, "split": "train"} for r in train] + [{**r, "split": "dev"} for r in dev]
    polished = polish(rows)
    pairs = [{"split": r["split"], "prompt": r["prompt"], "input": r["input"], "chosen": r["target"], "rejected": p}
             for r, p in zip(rows, polished) if usable_rejection(r["target"], p)]
    print(f"{len(pairs)} of {len(rows)} polished rewrites usable", flush=True)
    for p in pairs[:6]:
        print(repr(p["chosen"]), "\n  rejected:", repr(p["rejected"]), flush=True)
    if len(pairs) < 0.5 * len(rows):
        raise SystemExit("Too few usable rejections. Look at the examples above before training on them.")
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="tag for this run; a new tag starts fresh, the same tag resumes")
    ap.add_argument("--smoke", action="store_true", help="20 steps on a few examples, to test the whole path")
    args = ap.parse_args()

    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from peft import PeftModel
    from transformers import AutoTokenizer, Trainer

    require_gpu()
    api = HfApi()
    user = api.whoami()["name"]
    repo = f"{user}/nitpicky-0.6b-dpo-{args.run}" + ("-smoke" if args.smoke else "")
    api.create_repo(repo, private=True, exist_ok=True)
    out = Path("runs") / repo.split("/")[1]
    out.mkdir(parents=True, exist_ok=True)

    # Kept with the run, so a resumed run trains on the same pairs.
    if "pairs.jsonl" in api.list_repo_files(repo):
        pairs = [json.loads(line) for line in Path(hf_hub_download(repo, "pairs.jsonl")).read_text(encoding="utf-8").splitlines()]
    else:
        pairs = make_pairs(Path(__file__).parent, args.smoke)
        (out / "pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
        api.upload_file(path_or_fileobj=str(out / "pairs.jsonl"), path_in_repo="pairs.jsonl", repo_id=repo)

    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)

    def encoded(split):
        rows = [{"chosen": encode(tok, {"prompt": p["prompt"], "completion": f" {p['chosen']}"}),
                 "rejected": encode(tok, {"prompt": p["prompt"], "completion": f" {p['rejected']}"})}
                for p in pairs if p["split"] == split]
        kept = [r for r in rows if max(len(r["chosen"]["input_ids"]), len(r["rejected"]["input_ids"])) <= MAX_TOKENS]
        print(f"{split}: {len(kept)} pairs, dropped {len(rows) - len(kept)} over {MAX_TOKENS} tokens", flush=True)
        return kept

    class PreferenceTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            scores = sequence_log_probs(model, inputs)
            with torch.no_grad(), self.accelerator.unwrap_model(model).disable_adapter():
                reference = sequence_log_probs(model, inputs)  # the fine-tuned model, before this round's changes
            loss = dpo_loss(scores, reference)
            return (loss, {}) if return_outputs else loss

    fine_tuned = PeftModel.from_pretrained(base_model(), f"{user}/{FINE_TUNED}").merge_and_unload()
    trainer = PreferenceTrainer(
        model=lora(fine_tuned, 16),
        processing_class=tok,
        train_dataset=encoded("train"),
        eval_dataset=encoded("dev"),
        data_collator=lambda rows: {k: torch.tensor(v) for k, v in
                                    pad([r[side] for r in rows for side in ("chosen", "rejected")], tok.pad_token_id).items()},
        args=training_args(out, repo, args.smoke, per_device_train_batch_size=4, per_device_eval_batch_size=4,
                           gradient_accumulation_steps=2, learning_rate=5e-5, num_train_epochs=1),
    )
    samples = [p for p in pairs if p["split"] == "dev"][:8]
    train_and_publish(trainer, api, repo, out, tok, samples, f"nitpicky-dpo-{args.run}.Q8_0.gguf")


if __name__ == "__main__":
    main()
