"""The force-rewrite DPO round, start to finish in one kernel (two GPUs, fp16, nobody watching). Plan and how to read the result:
our notes.

  1. gen    RS2b samples 3 rewrites at "Change: mid" and 3 at "Change: high" for each pool input (clunky: teach "change more"; clear: teach restraint)
  2. pairs  every candidate through the project's automatic checks (force_dpo_checks: rewrite.passes + NLI meaning + StyleDistance); chosen = a clearly
            changed candidate that passes, rejected = a barely changed one (type B), the source itself (C), one that fails meaning (F), or, on clear
            text, an over-edit (O)
  3. train  DPO LoRA continued from RS2b (RS2b's recipe: beta 0.3, SFT term 1.0, pairs 4 x accum 2), two variants in parallel: A (lr 5e-6, 1 pass),
            B (lr 1e-5, 2 passes)
  4. eval   RS2b, A and B decode eval_sets/rewrite-clunky (150) and the 920-passage RS2b dev set, greedy and seed 14, at Change: mid
  5. verdict the BARS below (written before anything runs; copied to bars.json first), results.json + verdict.md, adapters, merged model

ROUND 2 (FORCE_DPO_ROUND=2, the default now that round 1 is done; =1 reproduces round 1): the same five phases, started from round 1's winner A instead of
RS2b, with faithfulness as the focus. gen: A samples 4 + 4 rewrites per input. pairs: chosen = a clearly changed candidate that passes a STRICTER meaning
check (NLI both ways >= 0.7, the hard checks, and the RS1 slip guards: numbers, negation, certainty, tense, names, quantifiers, attribution);
rejected = mostly (S) a candidate of the same sentence changed by a similar amount that changes the meaning (fails NLI 0.5, a slip guard or a hard check),
and for at most 30% of the pairs a barely changed one (B / C), plus round 1's over-edit-on-clear-text pairs (O). train: A3 (lr 3e-6) and A5 (lr 5e-6), one
pass, continued from A (the DPO reference is A). eval: RS2b, A, A3, A5. verdict: round 2's bars (BARS below).

ROUND 3 (FORCE_DPO_ROUND=3, the default now): started from round 2's A3, on inputs no round has used, a third of them with quoted words inside other text.
The writer's quoted words are put back after every rewrite (gates.restore_quotes), in the samples and for every system in eval, as the app would do it. pairs:
round 2's, plus (Q) the same rewrite with the quote changed against the quote put back, at most 15%. train: B5 (lr 5e-6) and B10 (lr 1e-5), one pass.
eval: RS2b, A3, B5, B10 on a FRESH dev set (920 passages from documents no round or training file has seen). verdict: round 3's bars; A3 itself can win.

Everything lands in /output/out and, when the HF_TOKEN secret is attached, in the private repo REPO (checkpointed after every phase and every
20 minutes while sampling; a restarted session restores from it). Phases skip what is already done. FORCE_DPO_DRY=1 runs the whole thing on a tiny
random model on the CPU (the test machine's dry run); FORCE_DPO_DATA / FORCE_DPO_OUT point at the data and output folders there.
"""
import glob
import json
import os
import random
import shutil
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

T0 = time.time()
DRY = os.environ.get("FORCE_DPO_DRY") == "1"
os.environ.setdefault("TASK", "rewrite")  # run_state.prompt: the rewriter's prompt
os.environ.setdefault("FP16", "1")  # T4: no bf16
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HERE = Path(os.path.abspath(__file__)).parent
DATA = Path(os.environ["FORCE_DPO_DATA"]) if os.environ.get("FORCE_DPO_DATA") else Path((glob.glob("/input/**/force_dpo_checks.py", recursive=True) or [str(HERE / "x")])[0]).parent
OUT = Path(os.environ.get("FORCE_DPO_OUT") or "/output/out")
sys.path[:0] = [str(DATA), str(HERE)]

BASE = "Qwen/Qwen3.5-2B"
ROUND = int(os.environ.get("FORCE_DPO_ROUND", "3"))
REPO = os.environ.get("FORCE_DPO_REPO", f"nitpicky-app/rewriter-force-dpo{ROUND}")
REPO_FALLBACK = f"your-hf-name/rewriter-force-dpo{ROUND}"
START = {1: "RS2b", 2: "A", 3: "A3"}[ROUND]  # the policy that samples and that training continues from (round 2: round 1's winner, adapters/A in the dataset)
AMOUNT = "mid"  # the app's default prompt: the model must change more under the line it is already asked with
SAMPLING = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)  # the app's retry samples
FORCE_SAMPLING = dict(do_sample=True, temperature=0.9, top_p=0.95, top_k=0)  # "Change: high" samples (FORCE's)
K = 3 if ROUND == 1 else 4  # samples per amount per input
GEN_SEQS = 48  # sequences per forward pass while sampling (K x batch)
# RS2b's DPO: beta 0.3, nll 1.0, lr 5e-6, one epoch. Round 2: the same, continued from A, at two learning rates
VARIANTS = {1: {"A": dict(lr=5e-6, passes=1), "B": dict(lr=1e-5, passes=2)}, 2: {"A3": dict(lr=3e-6, passes=1), "A5": dict(lr=5e-6, passes=1)},
            3: {"B5": dict(lr=5e-6, passes=1), "B10": dict(lr=1e-5, passes=1)}}[ROUND]
SYSTEMS = {1: ("RS2b",), 2: ("RS2b", "A"), 3: ("RS2b", "A3")}[ROUND] + tuple(VARIANTS)  # decoded and scored; only VARIANTS can win (round 3: A3 too)
DEV_FILE = "dev3.jsonl" if ROUND == 3 else "dev920.jsonl"
BETA, NLL = 0.3, 1.0
GEN_HOURS, DEADLINE_HOURS = 3.2, 10.0  # sampling stops after this; no later phase starts after the deadline
# Pair rules 
GOOD_CHANGE = (0.20, 0.65)  # a chosen rewrite on clunky text changes this share of the words
CLEAR_CHANGE = (0.10, 0.30)  # ... on clear text (restraint pairs)
OVER_EDIT = 0.45
BARELY = 0.10  # rewrite.NEARLY_UNCHANGED
C_MAX, O_MAX = 0.20, 0.30  # shares of all pairs: source-as-rejected, restraint pairs
FAITHFUL_NLI = 0.7  # round 2: a chosen candidate's NLI (both ways, weakest sentence); round 1 used 0.5
SLIP_NLI = 0.5  # round 2: below this a candidate changes the meaning (so does any slip guard or hard check)
MATCH_CHANGE = 0.25  # round 2: a meaning-changing rejected candidate differs from the chosen one's change by at most this share of the words
BARELY_MAX = 0.30  # round 2: B + C (barely changed or the source) at most this share of all pairs
QUOTE_MAX = 0.15  # round 3: Q (only the quote differs) at most this share of all pairs
MIN_PAIRS = 40 if DRY else 800  # fewer than this: the round stops and says why

# THE BARS: written before anything runs (bars.json is saved first); both must hold, for greedy ("first") and for seed 14.
BARS = {
    "clunky_barely_changed": "the share of rewrite-clunky (150) the model leaves barely changed (under 10% of words) is at most HALF of RS2b's",
    "dev_usable": "usable on the 920-passage RS2b dev set is at most 2.0 points below RS2b's (usable = rewrite.passes + NLI meaning >= 0.5 + StyleDistance >= 0.8, no grammar-added check)",
    "pick": "the winner is the first of A, B that meets both bars; none: FAILED, everything still pushed",
}
if ROUND == 2:
    BARS = {
        "clunky_barely_changed": "the share of rewrite-clunky (150) the model leaves barely changed (under 10% of words) is at most HALF of RS2b's (keeps A's gain)",
        "dev_usable": "usable on the 920-passage RS2b dev set is at most 2.0 points below RS2b's (usable = rewrite.passes + NLI meaning >= 0.5 + StyleDistance >= 0.8, no grammar-added check)",
        "dev_meaning_fail": "the share of the 920 dev outputs whose NLI meaning score (both ways, weakest sentence) is under 0.5 is no higher than RS2b's",
        "dev_hard_fail": "the share of the 920 dev outputs failing a hard check (numbers, names, quotes, length, negation, AI words / patterns / style tells, template tags) is no higher than RS2b's",
        "pick": "the winner is the first of A3, A5 that meets all four bars, for greedy and for seed 14; none: FAILED, everything still pushed. A (round 1) is decoded for reference and cannot win",
        "then": "outside this run: the same blind 4-Sonnet slip check against RS2b with the rule frozen in the plan (run by the coordinator with the owner's OK)",
    }
if ROUND == 3:
    BARS = {
        "clunky_barely_changed": "the share of rewrite-clunky (150) the model leaves barely changed (under 10% of words) is at most HALF of RS2b's",
        "dev_usable": "usable on the 920 fresh dev passages is at most 2.0 points below RS2b's",
        "dev_meaning_fail": "the share of those 920 whose NLI meaning score (both ways, weakest sentence) is under 0.5 is at most 1.0 point above RS2b's, and not significantly higher (McNemar on the same passages, p < 0.05)",
        "dev_hard_fail": "the same for the share failing a hard check (numbers, names, quotes, length, negation, AI words / patterns / style tells, template tags)",
        "pick": "among A3, B5, B10 meeting every bar for greedy and for seed 14, the one with the fewest dev meaning + hard failures over both; none: FAILED",
        "quotes": "every system's output, RS2b's too, has the writer's quoted words put back (gates.restore_quotes) before scoring",
        "then": "outside this run: the blind Sonnet slip check against RS2b with the rule frozen in the plan, with the owner's OK; nothing ships without it",
    }
USABLE_DROP, HALF = 0.02, 0.5
FAIL_RISE, FAIL_P = 0.01, 0.05  # round 3: the room on the meaning-fail and hard-fail shares

read = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
log_file = None


def log(*a):
    line = f"[{(time.time() - T0) / 60:6.1f} min] " + " ".join(str(x) for x in a)
    print(line, flush=True)


def write_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    Path(str(path) + ".tmp").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    os.replace(str(path) + ".tmp", path)


# ------------------------------------------------------------------------------------------------ Hugging Face

_api, _api_asked = None, 0.0


def hf():
    """(HfApi, repo id) when the HF_TOKEN secret (or env) is there, else None: the results then stay in the kernel's output."""
    global _api, REPO, _api_asked
    if _api:
        return _api
    if _api is False and time.time() - _api_asked < 300:  # no token yet: look again every 5 minutes (a secret attached to the running notebook is picked up)
        return None
    _api_asked = time.time()
    token, why = os.environ.get("HF_TOKEN"), "env HF_TOKEN not set"
    if not token:
        try:
            from job_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as e:
            token, why = None, f"job_secrets: {type(e).__name__}: {str(e)[:120]}"
    if not token or DRY:
        _api = False
        log(f"SECRET HF_TOKEN: NOT SEEN ({why}): results stay in /output/out (the kernel's output)" if not DRY else "dry run: no Hugging Face")
        return None
    log("SECRET HF_TOKEN: seen")
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    for repo in (REPO, REPO_FALLBACK):
        try:
            api.create_repo(repo, private=True, exist_ok=True)
            REPO = repo
            break
        except Exception as e:
            log("could not create", repo, type(e).__name__)
    else:
        _api = False
        return None
    _api = (api, REPO)
    log("Hugging Face repo:", REPO, "(private)")
    return _api


def checkpoint(why, folder=None, path_in_repo=""):
    """Push OUT (or one folder) to the private repo; never raises, so a network blip cannot stop the run."""
    got = hf()
    if not got:
        return
    api, repo = got
    try:
        api.upload_folder(repo_id=repo, folder_path=str(folder or OUT), path_in_repo=path_in_repo, commit_message=f"checkpoint: {why}",
                          ignore_patterns=["merged/*", "*.tmp", "__pycache__/*"] if folder is None else None)
        log("checkpoint pushed:", why)
    except Exception as e:
        log("checkpoint failed:", why, type(e).__name__, str(e)[:200])


def restore():
    """A restarted session picks up what the last one pushed (or, with no Hugging Face, what was put in the dataset's resume/ folder)."""
    for f in sorted(Path(DATA).glob("resume/*")):
        if not (OUT / f.name).exists():
            shutil.copy(f, OUT / f.name)
            log("resumed from the dataset:", f.name)
    got = hf()
    if not got or (OUT / "bars.json").exists():
        return
    api, repo = got
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, local_dir=str(OUT), token=api.token, ignore_patterns=["merged/*"])
        log("restored from", repo, sorted(os.listdir(OUT)))
    except Exception as e:
        log("nothing to restore:", type(e).__name__)


# ------------------------------------------------------------------------------------------------ model loading (the only GPU / peft code)

def encode(tok, row):
    """remote_llm.encode, without importing it: the prompt, then the answer and the end token (loss on the answer only)."""
    from run_state import prompt
    asked = tok(prompt(row["input"], row.get("context", ""), row.get("amount", ""), row.get("instruction", ""))).input_ids
    answer = tok(" " + row["target"], add_special_tokens=False).input_ids + [tok.eos_token_id]
    return asked + answer, [-100] * len(asked) + answer


def device():
    import torch
    return "cuda" if torch.cuda.is_available() and not DRY else "cpu"


def tiny(tok):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                        num_key_value_heads=2, max_position_embeddings=1024))


def adapter_dir(name):
    if name == "RS2b":
        return DATA / "adapters" / "RS2b-adapter"
    if name == "A" and ROUND == 2:  # round 1's winner, shipped in the dataset
        return DATA / "adapters" / "A"
    if name == "A3" and ROUND == 3:  # round 2's, shipped in the dataset
        return DATA / "adapters" / "A3"
    return OUT / "adapters" / name


def load_policy(name, trainable=False):
    """(tokenizer, model) for RS2b or a variant: the 4-bit NF4 base prepared as in training with the LoRA adapter on top (remote_rvtrain.load /
    dpo()). Dry run: a tiny random Llama on the CPU, the 'adapter' being its saved weights."""
    import torch
    if DRY:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.environ["FORCE_DPO_TOKENIZER"])
        tok.padding_side = "left"
        tok.pad_token = tok.pad_token or tok.eos_token
        model = tiny(tok)
        state = OUT / "adapters" / f"{name}.pt"
        if state.exists():
            model.load_state_dict(torch.load(state))
        return tok, model.train(trainable).eval() if not trainable else model.train()
    import remote_llm as R
    from peft import PeftModel
    tok = R.tokenizer(BASE)
    for attempt in range(4):  # two GPU workers loading at once race on the hub-kernels sigstore cache (FileExistsError -> TUFError): wait and retry
        try:
            base = R.base_model(BASE, quantized=R.QUANTIZE)
            break
        except Exception as e:
            if attempt == 3 or "TUF" not in type(e).__name__ + str(e):
                raise
            log("model load hit the sigstore cache race, retrying:", type(e).__name__)
            time.sleep(15 * (attempt + 1))
    model = PeftModel.from_pretrained(R.ready(base), str(adapter_dir(name)), is_trainable=trainable)
    return tok, (model if trainable else model.eval())


def save_policy(name, model):
    import torch
    (OUT / "adapters").mkdir(parents=True, exist_ok=True)
    if DRY:
        torch.save(model.state_dict(), OUT / "adapters" / f"{name}.pt")
    else:
        model.save_pretrained(str(OUT / "adapters" / name))


def merge_and_save(name):
    """The adapter merged into the fp16 base (not the 4-bit one) and saved for use with llama.cpp's converter."""
    if DRY:
        log("dry run: no merge")
        return None
    import torch
    from peft import PeftModel
    import remote_llm as R
    tok = R.tokenizer(BASE)
    merged = PeftModel.from_pretrained(R.base_model(BASE, quantized=False), str(adapter_dir(name))).merge_and_unload()
    path = OUT / "merged"
    merged.save_pretrained(str(path), safe_serialization=True)
    tok.save_pretrained(str(path))
    del merged
    torch.cuda.empty_cache()
    return path


# ------------------------------------------------------------------------------------------------ decoding

def decode_texts(tok, model, texts, amount, sampling, k=1, batch=16, seed=None, on_batch=None, stop_at=float("inf")):
    """k rewrites per text ([[out, ...], ...] in input order), longest prompts first within a window; sampling None = greedy. on_batch(indices, outs)
    is called as each batch finishes (the sampling phase appends its file there); decoding stops at `stop_at` (unix time)."""
    import torch
    from run_state import prompt
    asked = [prompt(t, "", amount) for t in texts]
    out = [None] * len(texts)
    if seed is not None:
        torch.manual_seed(seed)
    dev = device()
    for w in range(0, len(texts), batch * 4):
        window = sorted(range(w, min(w + batch * 4, len(texts))), key=lambda j: -len(asked[j]))
        for s in range(0, len(window), batch):
            if time.time() > stop_at:
                return out
            chunk = window[s:s + batch]
            enc = tok([asked[j] for j in chunk], return_tensors="pt", padding=True).to(dev)
            budget = int(os.environ["MAX_NEW"]) if os.environ.get("MAX_NEW") else min(400, int(max(len(tok(texts[j]).input_ids) for j in chunk) * 1.5) + 20)
            with torch.inference_mode():
                ids = model.generate(**enc, max_new_tokens=budget, pad_token_id=tok.pad_token_id, use_cache=True,
                                     **({**sampling, "num_return_sequences": k} if sampling else dict(do_sample=False)))
            texts_out = [(t.strip().splitlines() or [""])[0].strip() for t in tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
            per = k if sampling else 1
            for n, j in enumerate(chunk):
                out[j] = texts_out[n * per:(n + 1) * per]
            if on_batch:
                on_batch(chunk, [out[j] for j in chunk])
    return out


def pool_rows():
    rows = [{**r, "group": "clunky"} for r in read(DATA / "pool_clunky.jsonl")] + [{**r, "group": "clear"} for r in read(DATA / "pool_clear.jsonl")]
    if DRY:
        rows = [r for r in rows if r["group"] == "clunky"][:8] + [r for r in rows if r["group"] == "clear"][:4]
    random.Random(7).shuffle(rows)  # a stopped run has seen both groups
    return rows


def worker_gen(i, n):
    rows = [r for j, r in enumerate(pool_rows()) if j % n == i]
    path = OUT / f"gen.{i}.jsonl"
    done = {r["id"] for r in read(path)} if path.exists() else set()
    rows = [r for r in rows if r["id"] not in done]
    tok, model = load_policy(START)
    stop_at = T0 + GEN_HOURS * 3600
    began = time.time()
    count = [0]
    for start in range(0, len(rows), 64):
        part = rows[start:start + 64]
        texts = [r["text"] for r in part]
        got = {}
        for amount, sampling in ((AMOUNT, SAMPLING), ("high", FORCE_SAMPLING)):
            got[amount] = decode_texts(tok, model, texts, amount, sampling, k=K, batch=GEN_SEQS // K, seed=26 + i + start, stop_at=stop_at)
        with open(path, "a", encoding="utf-8") as f:
            for j, r in enumerate(part):
                if got[AMOUNT][j] is None or got["high"][j] is None:
                    continue
                f.write(json.dumps({"id": r["id"], "group": r["group"], "text": r["text"], "mid": got[AMOUNT][j], "high": got["high"][j]}, ensure_ascii=False) + "\n")
                count[0] += 1
        log(f"gen shard {i}: {start + len(part)}/{len(rows)} in {time.time() - began:.0f}s")
        if time.time() > stop_at:
            log(f"gen shard {i}: time limit, stopped")
            break


def worker_eval(name):
    from gates import restore_quotes
    sets = {"dev": DATA / DEV_FILE, "clunky": DATA / "clunky150.jsonl"}
    tok, model = load_policy(name)
    for key, sampling, seed in (("first", None, None), ("s14", SAMPLING, 14)):
        for sname, path in sets.items():
            target = OUT / f"eval.{name}.{sname}.{key}.jsonl"
            if target.exists():
                continue
            rows = read(path)[:(6 if DRY else None)]
            began = time.time()
            got = decode_texts(tok, model, [r["text"] for r in rows], AMOUNT, sampling, k=1, batch=32, seed=seed)
            write_jsonl(target, [{"id": r["id"], "out": restore_quotes(r["text"], g[0]), "raw": g[0]} if ROUND == 3 else {"id": r["id"], "out": g[0]} for r, g in zip(rows, got)])
            log(f"eval {name} {sname} {key}: {len(rows)} in {time.time() - began:.0f}s, {sum(not g[0] for g in got)} empty")


def worker_train(name):
    import torch
    import dpo_core
    cfg = VARIANTS[name]
    if (OUT / "adapters" / (name if not DRY else f"{name}.pt")).exists():
        return
    pairs = read(OUT / "pairs.jsonl")[:(8 if DRY else None)]  # a 150k-word vocabulary makes the tiny model's CPU steps slow
    rows = [r for p in range(cfg["passes"]) for r in random.Random(p).sample(pairs, len(pairs))]
    tok, model = load_policy(START, trainable=True)  # the DPO reference is the model as it starts (dpo_core.train): RS2b in round 1, A in round 2
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # GradScaler cannot unscale fp16 gradients: the LoRA weights train in fp32 under fp16 compute
    scaler = torch.amp.GradScaler("cuda") if device() == "cuda" else None  # fp16 compute: LoRA weights are fp32, grads are scaled
    began = time.time()
    stats = dpo_core.train(model, params, tok, encode, rows, beta=BETA, lr=cfg["lr"], warmup=None, nll=NLL, device=device(),
                           log=lambda m: log(f"train {name}: {m}"), scaler=scaler)
    log(f"train {name}: DPO {stats} on {len(rows)} pair-passes in {(time.time() - began) / 60:.1f} min")
    write_json(f"train.{name}.json", {"stats": stats, "pairs": len(pairs), "pair_passes": len(rows), **cfg, "beta": BETA, "nll": NLL})
    save_policy(name, model)


# ------------------------------------------------------------------------------------------------ pairs (pure; tested on synthetic candidates)

def build_pairs(row, cands):
    """The pairs of one input. row: {id, text, group}; cands: [{out, changed, meaning, style, passes, hard}] (all candidates, deduplicated, none empty).
    A candidate 'is good' when it passes the checks, keeps the meaning (>= 0.5) and the voice (>= 0.8) and changes a clear share of the words."""
    src = row["text"]
    meaning_ok = lambda c: c["meaning"] >= 0.5 and c["style"] >= 0.8
    pairs = []
    mk = lambda kind, chosen, rejected: {"input": src, "chosen": chosen["out"], "rejected": rejected["out"], "amount": AMOUNT, "id": row["id"], "type": kind,
                                         "group": row["group"], "change_chosen": round(chosen["changed"], 3), "change_rejected": round(rejected["changed"], 3)}
    if row["group"] == "clunky":
        good = [c for c in cands if c["passes"] and meaning_ok(c) and GOOD_CHANGE[0] <= c["changed"] <= GOOD_CHANGE[1]]
        if not good:
            return []
        chosen = max(good, key=lambda c: c["meaning"] * c["style"] + c["changed"])
        barely = [c for c in cands if c["changed"] < BARELY and not c["hard"]]
        pairs.append(mk("B", chosen, min(barely, key=lambda c: c["changed"])) if barely else mk("C", chosen, {"out": src, "changed": 0.0}))
        bad = [c for c in cands if c["changed"] >= 0.15 and c["meaning"] < 0.3]
        if bad:
            pairs.append(mk("F", chosen, min(bad, key=lambda c: abs(c["changed"] - chosen["changed"]))))
    else:
        good = [c for c in cands if c["passes"] and meaning_ok(c) and CLEAR_CHANGE[0] <= c["changed"] <= CLEAR_CHANGE[1]]
        over = [c for c in cands if c["changed"] > OVER_EDIT or (c["changed"] >= 0.15 and c["meaning"] < 0.3)]
        if good and over:
            pairs.append(mk("O", max(good, key=lambda c: c["meaning"] * c["style"]), max(over, key=lambda c: c["changed"])))
    return pairs


def build_pairs2(row, cands):
    """Round 2: the pairs of one input. cands as build_pairs plus `flags` (slip_guard.flags). Faithfulness first: a chosen candidate passes the checks, has
    NLI >= FAITHFUL_NLI both ways, StyleDistance >= 0.8 and no slip-guard flag. On clunky text the rejected side is mostly (S) a candidate of the same
    sentence that changes the meaning (NLI < SLIP_NLI, a slip guard or a hard check fires) and changes the text by a similar amount, so the model learns
    'faithful', not 'timid'; only an input without one gets a barely changed rejected side (B, or the source as C). Clear text: round 1's restraint pairs (O)."""
    src = row["text"]
    faithful = lambda c: c["passes"] and c["meaning"] >= FAITHFUL_NLI and c["style"] >= 0.8 and not c["flags"]
    slipped = lambda c: c["meaning"] < SLIP_NLI or bool(c["flags"]) or c["hard"]
    mk = lambda kind, chosen, rejected: {"input": src, "chosen": chosen["out"], "rejected": rejected["out"], "amount": AMOUNT, "id": row["id"], "type": kind,
                                         "group": row["group"], "change_chosen": round(chosen["changed"], 3), "change_rejected": round(rejected["changed"], 3),
                                         "rejected_flags": rejected.get("flags", [])}
    if row["group"] == "clunky":
        good = [c for c in cands if faithful(c) and GOOD_CHANGE[0] <= c["changed"] <= GOOD_CHANGE[1]]
        if not good:
            return []
        chosen = max(good, key=lambda c: c["meaning"] * c["style"] + 0.5 * c["changed"])
        near = sorted((c for c in cands if c["changed"] >= 0.15 and slipped(c) and abs(c["changed"] - chosen["changed"]) <= MATCH_CHANGE),
                      key=lambda c: abs(c["changed"] - chosen["changed"]))
        if near:
            return [mk("S", chosen, c) for c in near[:2]]
        barely = [c for c in cands if c["changed"] < BARELY and not c["hard"]]
        return [mk("B", chosen, min(barely, key=lambda c: c["changed"])) if barely else mk("C", chosen, {"out": src, "changed": 0.0})]
    good = [c for c in cands if faithful(c) and CLEAR_CHANGE[0] <= c["changed"] <= CLEAR_CHANGE[1]]
    over = [c for c in cands if c["changed"] > OVER_EDIT or (c["changed"] >= 0.15 and (c["meaning"] < SLIP_NLI or c["flags"]))]
    return [mk("O", max(good, key=lambda c: c["meaning"] * c["style"]), max(over, key=lambda c: c["changed"]))] if good and over else []


def build_pairs3(row, cands):
    """Round 3: round 2's pairs, where a candidate that only went wrong inside a quote (it has `restored`, the same text with the quote put back) is
    the rejected side of a pair of its own (Q) against that restored text, when that one is good enough to be chosen."""
    broken = [c for c in cands if c.get("restored")]
    pairs = build_pairs2(row, [c for c in cands if not c.get("restored")])
    by_out = {c["out"]: c for c in cands if not c.get("restored")}
    lo, hi = GOOD_CHANGE if row["group"] == "clunky" else CLEAR_CHANGE
    good = [(g, c) for c in broken if (g := by_out.get(c["restored"])) and g["passes"] and g["meaning"] >= FAITHFUL_NLI and g["style"] >= 0.8 and not g["flags"]
            and lo <= g["changed"] <= hi]
    if not good:
        return pairs
    g, c = max(good, key=lambda x: x[0]["meaning"] * x[0]["style"])
    return [{"input": row["text"], "chosen": g["out"], "rejected": c["out"], "amount": AMOUNT, "id": row["id"], "type": "Q", "group": row["group"],
             "change_chosen": round(g["changed"], 3), "change_rejected": round(c["changed"], 3), "rejected_flags": c.get("flags", [])}] + pairs[:1]


PAIR_RULES = {1: ((("C",), C_MAX), (("O",), O_MAX)), 2: ((("B", "C"), BARELY_MAX), (("O",), O_MAX)), 3: ((("B", "C"), BARELY_MAX), (("O",), O_MAX), (("Q",), QUOTE_MAX))}


def cap_pairs(pairs, seed=61, rules=None):
    """Round 1: C (the source as rejected) at most C_MAX and O (restraint) at most O_MAX of the whole, by a seeded cut, never padded. Round 2: B + C
    (barely changed) at most BARELY_MAX, O at most O_MAX."""
    rng = random.Random(seed)
    pairs = sorted(pairs, key=lambda p: (p["id"], p["type"], p.get("rejected", "")))
    for kinds, share in rules or PAIR_RULES[ROUND]:
        others = sum(p["type"] not in kinds for p in pairs)
        limit = int(share / (1 - share) * others)
        of = [p for p in pairs if p["type"] in kinds]
        if len(of) > limit:
            drop = {id(p) for p in rng.sample(of, len(of) - limit)}
            pairs = [p for p in pairs if id(p) not in drop]
    return pairs


def slipped_count(cands):
    return sum(c["changed"] >= 0.15 and (c["meaning"] < SLIP_NLI or bool(c["flags"]) or c["hard"]) for c in cands)


def make_pairs():
    from force_dpo_checks import Meaning, changed, hard_fail, passes
    from gates import restore_quotes
    from slip_guard import flags
    rows = [r for f in sorted(glob.glob(str(OUT / "gen.*.jsonl"))) for r in read(f)]
    log("sampled inputs:", len(rows), {g: sum(r["group"] == g for r in rows) for g in ("clunky", "clear")})
    meaning = Meaning(str(next(Path(DATA).glob("**/DeBERTa-v3-base-mnli-fever-anli"))), str(next(Path(DATA).glob("**/styledistance"))), device=device())
    todo = []
    for r in rows:
        r["cands"] = sorted({o for o in r["mid"] + r["high"] if o.strip() and o.strip() != r["text"].strip()})
        r["restored"] = {o: fixed for o in r["cands"] if (fixed := restore_quotes(r["text"], o)) != o} if ROUND == 3 else {}
        r["cands"] = sorted({*r["cands"], *(o for o in r["restored"].values() if o.strip() != r["text"].strip())})
        todo += [(r["text"], o) for o in r["cands"]]
        r["has_copy"] = any(o.strip() == r["text"].strip() for o in r["mid"] + r["high"])
    scored = {}
    log("scoring", len(todo), "candidates")
    for s in range(0, len(todo), 512):
        part = todo[s:s + 512]
        scored.update(zip(part, meaning.checks(part)))
        if (s // 512) % 10 == 0:
            log(f"scored {s + len(part)}/{len(todo)}")
    pairs, stats = [], {"inputs": len(rows), "candidates": len(todo)}
    for r in rows:
        cands = [{"out": o, "changed": changed(r["text"], o), **scored[(r["text"], o)], "passes": passes(r["text"], o), "hard": hard_fail(r["text"], o),
                  "flags": flags(r["text"], o), **({"restored": r["restored"][o]} if o in r["restored"] else {})} for o in r["cands"]]
        r["barely_candidates"] = sum(c["changed"] < BARELY for c in cands) + int(r["has_copy"])
        r["slipped_candidates"] = slipped_count(cands)
        pairs += {1: build_pairs, 2: build_pairs2, 3: build_pairs3}[ROUND](r, cands)
    stats["pairs_before_caps"] = len(pairs)
    pairs = cap_pairs(pairs)
    if DRY and len(pairs) < MIN_PAIRS:  # a random tiny model writes nothing that passes: stand-in pairs so the training phase is exercised
        pairs += [{"input": r["text"], "chosen": r["text"] + " indeed", "rejected": r["text"], "amount": AMOUNT, "id": r["id"], "type": "B", "group": r["group"],
                   "change_chosen": 0.2, "change_rejected": 0.0} for r in rows * 6][:MIN_PAIRS]
    per = lambda f: {str(k): sum(f(p) == k for p in pairs) for k in sorted({f(p) for p in pairs}, key=str)}
    mean = lambda xs: sum(xs) / max(len(xs), 1)
    stats.update(pairs=len(pairs), by_type=per(lambda p: p["type"]), by_group=per(lambda p: p["group"]), mean_change_chosen=mean([p["change_chosen"] for p in pairs]),
                 mean_change_rejected=mean([p["change_rejected"] for p in pairs]), inputs_with_pairs=len({p["id"] for p in pairs}),
                 clunky_inputs_with_a_barely_changed_candidate=mean([r["barely_candidates"] > 0 for r in rows if r["group"] == "clunky"]),
                 clunky_inputs_with_a_meaning_changing_candidate=mean([r["slipped_candidates"] > 0 for r in rows if r["group"] == "clunky"]),
                 barely_share_of_pairs=mean([p["type"] in ("B", "C") for p in pairs]), meaning_changing_rejected_share=mean([p["type"] == "S" for p in pairs]),
                 mean_changed_all_candidates=mean([changed(r["text"], o) for r in rows for o in r["cands"]]))
    write_json("pairs.report.json", stats)
    log("pairs:", stats)
    del meaning
    if len(pairs) < MIN_PAIRS:
        raise SystemExit(f"only {len(pairs)} pairs (need {MIN_PAIRS}): see pairs.report.json")
    random.Random(3).shuffle(pairs)
    write_jsonl(OUT / "pairs.jsonl", pairs)
    return pairs


# ------------------------------------------------------------------------------------------------ scoring and the verdict

def summarize(name, meaning):
    from force_dpo_checks import added_style_tells, added_tells, changed, hard_fail, usable
    out = {}
    for sname, path in (("dev", DATA / DEV_FILE), ("clunky", DATA / "clunky150.jsonl")):
        src = {r["id"]: r for r in read(path)}
        for key in ("first", "s14"):
            f = OUT / f"eval.{name}.{sname}.{key}.jsonl"
            if not f.exists():
                continue
            got = read(f)
            pairs = [(src[g["id"]]["text"], g["out"]) for g in got]
            cs = meaning.checks(pairs)
            per = []
            for g, (s, o), c in zip(got, pairs, cs):
                ch = changed(s, o)
                per.append({"id": g["id"], "slice": src[g["id"]].get("slice", src[g["id"]].get("kind", "")), "changed": ch, "barely": ch < BARELY, "usable": usable(s, o, c),
                            "meaning_fail": c["meaning"] < 0.5, "style_fail": c["style"] < 0.8, "hard_fail": hard_fail(s, o), "empty": not o.strip(),
                            "over_edit": ch > 0.4 and src[g["id"]].get("slice") == "already_clear"})
            n = len(per)
            share = lambda k: sum(bool(p[k]) for p in per) / max(n, 1)
            out[f"{sname}.{key}"] = {"n": n, "usable": share("usable"), "barely_changed": share("barely"), "mean_changed": sum(p["changed"] for p in per) / max(n, 1),
                                     "meaning_fail": share("meaning_fail"), "style_fail": share("style_fail"), "hard_fail": share("hard_fail"), "empty": share("empty"),
                                     **({f"{k}_ids": [p["id"] for p in per if p[k]] for k in ("meaning_fail", "hard_fail")} if ROUND == 3 else {}),
                                     "over_edit_clear": sum(p["over_edit"] for p in per) / max(sum(p["slice"] == "already_clear" for p in per), 1)}
            write_json(f"score.{name}.{sname}.{key}.json", per)
    return out


def mcnemar(a, b):
    """Two-sided exact McNemar p for a and b discordant passages."""
    from math import comb
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n) if n else 1.0


def verdict(systems, rnd=ROUND):
    """Round 1: the first of A, B meeting both bars. Round 2: the first of A3, A5 meeting all four (the dev meaning-fail and hard-fail shares no higher
    than RS2b's as well), for greedy and seed 14. Round 3: those two shares may be up to FAIL_RISE above RS2b's if McNemar sees no real rise, and of the
    systems meeting every bar the one with the fewest failures wins."""
    base = systems["RS2b"]
    names = {1: ("A", "B"), 2: ("A3", "A5"), 3: ("A3", "B5", "B10")}[rnd]
    results = {}
    for name in names:
        s = systems.get(name)
        if not s:
            continue
        checks = {}
        for key in ("first", "s14"):
            nb, bb = s[f"clunky.{key}"]["barely_changed"], base[f"clunky.{key}"]["barely_changed"]
            checks[f"clunky_barely_{key}"] = {"new": nb, "base": bb, "limit": bb * HALF, "ok": nb <= bb * HALF + 1e-9}
            nu, bu = s[f"dev.{key}"]["usable"], base[f"dev.{key}"]["usable"]
            checks[f"dev_usable_{key}"] = {"new": nu, "base": bu, "limit": bu - USABLE_DROP, "ok": nu >= bu - USABLE_DROP - 1e-9}
            for m in ("meaning_fail", "hard_fail") if rnd == 2 else ():
                nm, bm = s[f"dev.{key}"][m], base[f"dev.{key}"][m]
                checks[f"dev_{m}_{key}"] = {"new": nm, "base": bm, "limit": bm, "ok": nm <= bm + 1e-9}
            for m in ("meaning_fail", "hard_fail") if rnd == 3 else ():
                new, old = s[f"dev.{key}"], base[f"dev.{key}"]
                a, b = set(new[f"{m}_ids"]), set(old[f"{m}_ids"])
                p = mcnemar(len(a - b), len(b - a))
                checks[f"dev_{m}_{key}"] = {"new": new[m], "base": old[m], "limit": old[m] + FAIL_RISE, "worse": len(a - b), "better": len(b - a), "p": p,
                                            "ok": new[m] <= old[m] + FAIL_RISE + 1e-9 and not (len(a) > len(b) and p < FAIL_P)}
        results[name] = {"checks": checks, "passed": all(c["ok"] for c in checks.values())}
    passed = [n for n in names if results.get(n, {}).get("passed")]
    if rnd == 3:
        passed.sort(key=lambda n: sum(systems[n][f"dev.{key}"][m] for key in ("first", "s14") for m in ("meaning_fail", "hard_fail")))
    winner = passed[0] if passed else None
    worst = (lambda n: systems[n]["clunky.first"]["barely_changed"]) if rnd == 1 else (lambda n: systems[n]["dev.first"]["meaning_fail"] + systems[n]["dev.first"]["hard_fail"])
    fallback = min(results, key=worst) if results else None  # none met the bars: the least bad one is kept for the record
    return {"status": "PASSED" if winner else "FAILED", "winner": winner or fallback, "bars_met": winner is not None, "variants": results}


def verdict_md(v, systems, report):
    fmt = lambda x: f"{100 * x:.1f}%"
    lines = [f"# rewriter-force-dpo{ROUND}: {v['status']}", "",
             "Bars (written before the run), each for greedy and for seed 14: " + "; ".join(t for k, t in BARS.items() if k not in ("pick", "then", "quotes")) + ".", "",
             f"Model pushed as the main one: **{v['winner']}** ({'bars met' if v['bars_met'] else 'bars NOT met; kept for the record, do not ship'}).", "",
             "| System | clunky barely (greedy / s14) | clunky mean changed | clunky usable | dev usable (greedy / s14) | dev meaning-fail (greedy / s14) | dev hard-fail (greedy / s14) | dev over-edit on clear |",
             "|---|---|---|---|---|---|---|---|"]
    for name, s in systems.items():
        lines.append(f"| {name} | {fmt(s['clunky.first']['barely_changed'])} / {fmt(s['clunky.s14']['barely_changed'])} | {fmt(s['clunky.first']['mean_changed'])} | "
                     f"{fmt(s['clunky.first']['usable'])} | {fmt(s['dev.first']['usable'])} / {fmt(s['dev.s14']['usable'])} | "
                     f"{fmt(s['dev.first']['meaning_fail'])} / {fmt(s['dev.s14']['meaning_fail'])} | {fmt(s['dev.first']['hard_fail'])} / {fmt(s['dev.s14']['hard_fail'])} | "
                     f"{fmt(s['dev.first']['over_edit_clear'])} |")
    lines += ["", f"Pairs: {report.get('pairs')} ({report.get('by_type')}), from {report.get('inputs_with_pairs')} inputs. Automatic checks only; no human or judge read these outputs.", ""]
    for name, r in v["variants"].items():
        lines.append(f"- {name}: " + "; ".join(f"{k} {'ok' if c['ok'] else 'MISS'} ({fmt(c['new'])} vs limit {fmt(c['limit'])})" for k, c in r["checks"].items()))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ the run

def gpus():
    if DRY:
        return 1
    import torch
    return max(1, torch.cuda.device_count())


def run_workers(jobs):
    """jobs: [(args)], at most one per GPU at a time; each is this file run with those args and CUDA_VISIBLE_DEVICES set."""
    n = gpus()
    running, queue = {}, list(jobs)
    while queue or running:
        for g in range(n):
            if g not in running and queue:
                args = queue.pop(0)
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "FORCE_DPO_DATA": str(DATA), "FORCE_DPO_OUT": str(OUT)}
                running[g] = (subprocess.Popen([sys.executable, os.path.abspath(__file__), *map(str, args)], env=env), args)
                log("started", args, "on GPU", g)
        time.sleep(10)
        if hf() and int(time.time() - T0) % 1200 < 11:
            checkpoint("progress")
        for g, (proc, args) in list(running.items()):
            if proc.poll() is not None:
                log("finished", args, "exit", proc.returncode)
                if proc.returncode:
                    raise SystemExit(f"worker {args} failed with exit code {proc.returncode}")
                del running[g]


def past_deadline():
    return time.time() - T0 > DEADLINE_HOURS * 3600


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    restore()
    if not (OUT / "bars.json").exists():
        write_json("bars.json", {"bars": BARS, "written": time.strftime("%Y-%m-%d %H:%M:%S"), "usable_drop": USABLE_DROP, "half": HALF,
                                 "pair_rules": dict(good_change=GOOD_CHANGE, clear_change=CLEAR_CHANGE, over_edit=OVER_EDIT, barely=BARELY, c_max=C_MAX, o_max=O_MAX),
                                 "variants": VARIANTS, "beta": BETA, "nll": NLL, "base": BASE, "k_per_amount": K, "round": ROUND, "start": START,
                                 **({"round2_and_3": dict(faithful_nli=FAITHFUL_NLI, slip_nli=SLIP_NLI, match_change=MATCH_CHANGE, barely_max=BARELY_MAX, quote_max=QUOTE_MAX, fail_rise=FAIL_RISE, fail_p=FAIL_P, dev=DEV_FILE)} if ROUND > 1 else {})})
    log(f"ROUND {ROUND}: start from {START}, variants {VARIANTS}, systems {SYSTEMS}")
    log("bars written:", json.dumps(BARS))
    n = gpus()
    if not (OUT / "pairs.jsonl").exists():
        run_workers([("gen", i, n) for i in range(n)])
        checkpoint("sampling done")
        make_pairs()
        checkpoint("pairs")
    pairs_report = json.loads((OUT / "pairs.report.json").read_text(encoding="utf-8"))
    if not past_deadline():
        run_workers([("train", v) for v in VARIANTS])
        checkpoint("adapters")
    if not past_deadline():
        run_workers([("eval", name) for name in SYSTEMS])
        checkpoint("decodes")
    from force_dpo_checks import Meaning
    meaning = Meaning(str(next(Path(DATA).glob("**/DeBERTa-v3-base-mnli-fever-anli"))), str(next(Path(DATA).glob("**/styledistance"))), device=device())
    systems = {name: summarize(name, meaning) for name in SYSTEMS if (OUT / f"eval.{name}.clunky.s14.jsonl").exists()}
    v = verdict(systems)
    write_json("results.json", {"verdict": v, "systems": systems, "pairs": pairs_report, "bars": BARS, "minutes": (time.time() - T0) / 60})
    (OUT / "verdict.md").write_text(verdict_md(v, systems, pairs_report), encoding="utf-8")
    (OUT / ("PASSED" if v["status"] == "PASSED" else "FAILED")).write_text(v["status"] + "\n")
    log(verdict_md(v, systems, pairs_report))
    checkpoint(f"verdict {v['status']}")
    if v["winner"] and not DRY:
        merged = merge_and_save(v["winner"])
        if merged:
            checkpoint("merged model (" + v["status"] + ")", folder=merged, path_in_repo="merged")
    log("DONE", v["status"])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    try:
        if cmd == "gen":
            worker_gen(int(sys.argv[2]), int(sys.argv[3]))
        elif cmd == "train":
            worker_train(sys.argv[2])
        elif cmd == "eval":
            worker_eval(sys.argv[2])
        else:
            main()
    except BaseException as e:
        if cmd == "main":
            (OUT / "ERROR.txt").write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")
            checkpoint("ERROR " + type(e).__name__)
        raise
