"""Rewrite mode: learn to turn an LLM's rewrite back into the human text it came from.

The target is always the human original, and the LLM's version is only ever the input, so the model
learns to move text toward how people write and never toward how an LLM writes. Rerunning with the same --run resumes.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dpo import polish, usable_rejection
from gates import negation_changed, problems
from train import BASES, EXAMPLES_PER_STEP, TRAINING_MEMORY, base_model, encode, lora, pad, require_gpu, train_and_publish, training_args

# Three kinds of LLM voice, so the model doesn't only learn to undo one of them.
INSTRUCTIONS = [
    "Rewrite this text so it sounds polished, sophisticated and professional. Keep every fact, number, name and quote, and keep it about the same length. Reply with only the rewritten text.",
    "Paraphrase this text in your own words. Keep every fact, number, name and quote, and keep it about the same length. Reply with only the paraphrase.",
    "Rewrite this text to be clear, engaging and well organized, with smooth transitions. Keep every fact, number, name and quote, and keep it about the same length. Reply with only the rewritten text.",
]
CHATTY = re.compile(r"(?:here(?:'s| is)|sure\b|certainly\b|of course\b|rewritten\b|paraphrase\b)", re.I)
MAX_TOKENS = 336  # a 90-word passage, its LLM version at up to 1.4 times the length, and the prompt
MIN_USABLE = 0.2  # fewer than this means the LLM's rewrites or the gates are off, which is cheaper to find out now


def usable_pair(human, rewritten):
    """A real rewrite of the passage that keeps its facts, so the model isn't taught to invent or restore them."""
    # The smoke test's Qwen turned "Not for fourteen years had he..." into "For fourteen years, he had...". A dropped pair costs little.
    return (usable_rejection(human, rewritten) and not problems(human, rewritten) and not negation_changed(human, rewritten)
            and not CHATTY.match(rewritten))


def make_pairs(data, smoke):
    rows = [json.loads(line) for line in (data / "reword.source.jsonl").read_text(encoding="utf-8").splitlines()]
    if smoke:  # the longest ones, so a memory problem shows up here and not hours into the real run
        rows.sort(key=lambda r: -len(r["text"]))
        rows = [r for r in rows if r["split"] == "train"][:64] + [r for r in rows if r["split"] == "dev"][:16]
    for i, row in enumerate(rows):
        row.update(input=row["text"], instruction=INSTRUCTIONS[i % len(INSTRUCTIONS)])
    rewritten = polish(rows, max_new_tokens=256)
    pairs = [{"split": r["split"], "source": r["source"], "doc": r["doc"], **({"author": r["author"]} if "author" in r else {}), "input": out,
              "target": r["text"], "prompt": r["template"].format(out)} for r, out in zip(rows, rewritten) if usable_pair(r["text"], out)]
    print(f"{len(pairs)} of {len(rows)} rewrites usable", flush=True)
    for pair in pairs[:6]:
        print("HUMAN:", pair["target"], "\n  LLM:", pair["input"], flush=True)
    if len(pairs) < MIN_USABLE * len(rows):
        raise SystemExit("Too few usable rewrites. Look at the examples above before training on them.")
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="tag for this run; a new tag starts fresh, the same tag resumes")
    ap.add_argument("--base", default="1.7b", choices=BASES)
    ap.add_argument("--epochs", type=int, default=2, help="the checkpoint with the lowest dev loss is the one kept")
    ap.add_argument("--smoke", action="store_true", help="20 steps on the longest examples, to test the whole path")
    args = ap.parse_args()

    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer, Trainer

    require_gpu()
    api = HfApi()
    repo = f"{api.whoami()['name']}/nitpicky-{args.base}-reword-{args.run}" + ("-smoke" if args.smoke else "")
    api.create_repo(repo, private=True, exist_ok=True)
    out = Path("runs") / repo.split("/")[1]
    out.mkdir(parents=True, exist_ok=True)

    # Kept with the run, so a resumed run trains on the same pairs, and the test split can be scored later.
    if "pairs.jsonl" in api.list_repo_files(repo):
        pairs = [json.loads(line) for line in Path(hf_hub_download(repo, "pairs.jsonl")).read_text(encoding="utf-8").splitlines()]
    else:
        pairs = make_pairs(Path(__file__).parent, args.smoke)
        (out / "pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
        api.upload_file(path_or_fileobj=str(out / "pairs.jsonl"), path_in_repo="pairs.jsonl", repo_id=repo)

    repo_id, revision = BASES[args.base]
    tok = AutoTokenizer.from_pretrained(repo_id, revision=revision)

    def encoded(split):
        rows = [encode(tok, {"prompt": p["prompt"], "completion": f" {p['target']}"}) for p in pairs if p["split"] == split]
        kept = [r for r in rows if len(r["input_ids"]) <= MAX_TOKENS]
        print(f"{split}: {len(kept)} examples, dropped {len(rows) - len(kept)} over {MAX_TOKENS} tokens", flush=True)
        return kept

    memory = TRAINING_MEMORY[args.base]
    trainer = Trainer(
        model=lora(base_model(args.base), 32),
        processing_class=tok,
        train_dataset=encoded("train"),
        eval_dataset=encoded("dev"),
        data_collator=lambda rows: {k: torch.tensor(v) for k, v in pad(rows, tok.pad_token_id).items()},
        args=training_args(out, repo, args.smoke, **memory, learning_rate=2e-4, num_train_epochs=args.epochs,
                           gradient_accumulation_steps=EXAMPLES_PER_STEP // memory["per_device_train_batch_size"]),
    )
    samples = [p for p in pairs if p["split"] == "dev"][:8]
    train_and_publish(trainer, api, repo, out, tok, samples, f"nitpicky-{args.base}-reword-{args.run}.Q8_0.gguf")


if __name__ == "__main__":
    main()
