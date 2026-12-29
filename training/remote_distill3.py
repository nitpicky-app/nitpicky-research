"""Runs on a GPU (sent by training/launch_generate.py --distill3): G19, bigger teachers for the browser student.

1. Probe every candidate teacher on the two tuning sets (cweb-tune, gmeg-wiki-dev) and on style + casual text that must stay
   unchanged (voice.txt, casual.txt): G7's four (three round-4 taggers + T5-large), plus GECToR-2024, T5-11B and Chat-LLaMa-2-7B-FT
   (Grammarly research's Pillars of GEC; weights fetched from their public tars with ranged requests, only the files needed),
   plus our G15 tagger (kept: CoNLL +1.7). A teacher whose own tuning F0.5 is under 0.25 is dropped as broken.
2. Score votes (G7's four always in, plus every subset of the new ones, k near half) on the tuning sets. Keep only votes that change
   style + casual text no more than G7's vote + 0.5 points, and whose projected pool labelling fits MAX_LABEL_HOURS. Best mean F0.5 wins.
3. Label the 350,000-sentence pool with that vote, train the DeBERTa-base student with G7's recipe (job_student.py, mixed, seed 10),
   and upload the student, the labels and the probe report to the private dataset your-name/nitpicky-gector-student3.
Env: MAX_LABEL_HOURS (default 4), SMOKE=1 (tiny local run, no big teachers, no upload), SKIP=names to leave out,
PROBE_ONLY=1 (G19b: stop after the vote choice; each teacher's probe outputs saved to probe.outputs.jsonl, so later vote choices
need no machine).
"""
import gc
import glob
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher

SMOKE = bool(os.environ.get("SMOKE"))
PROBE_ONLY = bool(os.environ.get("PROBE_ONLY"))
SKIP = set(filter(None, os.environ.get("SKIP", "").split(",")))
MAX_LABEL_HOURS = float(os.environ.get("MAX_LABEL_HOURS", 4))
S3 = "https://grammarly-nlp-data-public.s3.amazonaws.com"
env = {**os.environ, "INPUT_ROOT": ".", "OUT": ".", "WORK": ".", "NO_INSTALL": "1", "STUDENT_NAME": "debertabase-distill3", "NO_DONE": "1"}
TOKEN = ""
if os.path.exists(".token"):
    with open(".token", encoding="utf-8") as f:
        TOKEN = f.read().strip()
    os.remove(".token")
job_env = {**env, "JOB_API_TOKEN": TOKEN}
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:.0f} min]", *a, flush=True)


def job_download(dataset, folder):
    if os.path.isdir(folder) or SMOKE:
        return
    subprocess.run([sys.executable, "-m", "dataset_tool", "datasets", "download", dataset, "-p", folder], env=job_env, check=True)
    for archive in glob.glob(f"{folder}/*.zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
        os.remove(archive)
    for archive in glob.glob(f"{folder}/**/*.tar", recursive=True):
        with tarfile.open(archive) as t:
            t.extractall(os.path.dirname(archive))
        os.remove(archive)


job_download("your-name/nitpicky-gector-teachers", "teachers")
if "g15" not in SKIP:
    try:
        job_download("your-name/nitpicky-gector-g15", "g15")
    except Exception as e:  # G15 is optional
        log("G15 not downloaded:", e)
        SKIP.add("g15")

import errant  # noqa: E402
import spacy  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, ".")
from tagger import Tagger  # noqa: E402

nlp = spacy.load("en_core_web_sm")
annotate = errant.load("en", nlp)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
pool = [json.loads(line) for line in open("pool.jsonl", encoding="utf-8")]
inputs = [json.loads(line) for line in open("inputs.jsonl", encoding="utf-8")]
TUNE = ("cweb-tune", "gmeg-wiki-dev")
tune_rows = {b: [r for r in inputs if r["benchmark"] == b] for b in TUNE}
style = [line.rstrip("\n") for f in ("voice.txt", "casual.txt") for line in open(f, encoding="utf-8")]
if SMOKE:
    pool, style = pool[:40], style[:30]
    tune_rows = {b: rows[:60] for b, rows in tune_rows.items()}
probe = [r["text"] for b in TUNE for r in tune_rows[b]] + style
log(f"{len(pool)} pool, {len(probe)} probe sentences ({len(style)} style + casual) on", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU")


TEACHER_ROOT = os.environ.get("TEACHER_ROOT", "teachers")  # the smoke test points at the test machine's copies


def find(pattern, root=None):
    root = root or TEACHER_ROOT
    return glob.glob(f"{root}/**/{pattern}", recursive=True)[0]


def apply(text, fixes):
    out, cursor = [], 0
    for e in sorted(fixes, key=lambda e: e["start"]):
        out += [text[cursor:e["start"]], e["replacement"]]
        cursor = e["end"]
    return "".join(out) + text[cursor:]


def detok(s):
    """nitpicky_eval.baselines.detok: T5 cLang-8 writes tokenized text."""
    parts = re.split(r'\s*"\s*', s)
    s = "".join(f' "{p}" ' if i % 2 else p for i, p in enumerate(parts)).strip() if len(parts) % 2 else s
    s = re.sub(r"\s+([.,;:!?%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{])\s+", r"\1", s)
    return re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", s).strip()


# nitpicky_eval.blind.respace: a tokenized output's edits put back into the source's own spacing.
TOK, CLOSE = re.compile(r"\w+|[^\w\s]"), ",.!?;:%)]"


def tidy(text):
    text = re.sub(r" (?=[,.!?;:%)\]])|(?<=[(\[$]) ", "", text)
    text = re.sub(r" (?=n't\b|'(?:s|re|ve|ll|d|m)\b)", "", text)
    return re.sub(r"(?<=\w) - (?=\w)", "-", text)


def respace(src, out):
    a, b = list(TOK.finditer(src)), list(TOK.finditer(out))
    res, pos = "", 0
    for op, i1, i2, j1, j2 in SequenceMatcher(None, [m.group() for m in a], [m.group() for m in b], autojunk=False).get_opcodes():
        if op == "equal":
            res, pos = res + src[pos:a[i2 - 1].end()], a[i2 - 1].end()
            continue
        start = a[i1].start() if i1 < len(a) else len(src)
        gap = src[pos:start]
        new = tidy(out[b[j1].start():b[j2 - 1].end()]) if j2 > j1 else ""
        if new and new[0] in CLOSE:
            gap = ""
        if i2 > i1:
            res, pos = res + (gap + new if new else ""), a[i2 - 1].end()
        else:
            res, pos = res + gap + new + (" " if new and new[-1] not in "([" and start < len(src) and src[start:start + 1] not in CLOSE
                                           and (gap or new[0] in CLOSE) else ""), start
    return res + src[pos:]


tokenized = lambda text: " ".join(t.text for t in nlp.tokenizer(text) if not t.is_space)


# ---- the teachers: each is load() -> run(texts) -> outputs in the source's spacing

def tagger_teacher(path):
    def load():
        t = Tagger(path, "verb-form-vocab.txt", device=DEVICE, nlp=nlp)
        return lambda texts: [apply(x, e) for x, e in zip(texts, t.correct(texts, keep_confidence=0.0, min_error_prob=0.6, iterations=2, batch_size=256))]
    return load


def t5_large():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ.get("T5", "gotutiyan/gec-t5-large-clang8"))
    m = AutoModelForSeq2SeqLM.from_pretrained(os.environ.get("T5", "gotutiyan/gec-t5-large-clang8"), dtype=torch.bfloat16).to(DEVICE).eval()
    return seq2seq(tok, m, beams=3, batch=128, prep=lambda x: x, post=lambda src, out: detok(out))


def seq2seq(tok, m, beams, batch, prep, post, max_len=128):
    def run(texts):
        order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
        outs = [None] * len(texts)

        def step(idx):  # out of GPU memory on a long batch: halve it and go on, down to one sentence (as llama7b)
            try:
                enc = tok([prep(texts[k]) for k in idx], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(DEVICE)
                with torch.inference_mode():
                    ids = m.generate(**enc, max_length=max_len, num_beams=beams, do_sample=False)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(idx) == 1:
                    outs[idx[0]] = texts[idx[0]]
                    return
                step(idx[:len(idx) // 2])
                step(idx[len(idx) // 2:])
                return
            for k, out in zip(idx, tok.batch_decode(ids, skip_special_tokens=True)):
                outs[k] = post(texts[k], out)
        for s in range(0, len(order), batch):
            step(order[s:s + batch])
        return outs
    return run


def fetch_tar(name, wanted):
    folder = f"big/{name}"
    if not os.path.exists(f"{folder}/.done"):
        subprocess.run([sys.executable, "tar_fetch.py", f"{S3}/{name}.tar", "big", *wanted], check=True)
        open(f"{folder}/.done", "w").close()
    return folder


def t5_11b():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    folder = fetch_tar("T5-11B", ["pytorch_model.bin", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                                  "special_tokens_map.json"])
    tok = AutoTokenizer.from_pretrained(folder)
    # The file is a 45 GB fp32 pickle: loading it needs more RAM than that (G19's 31 GB machine failed; G19b rents 100+ GB).
    m = AutoModelForSeq2SeqLM.from_pretrained(folder, dtype=torch.bfloat16, device_map=DEVICE).eval()
    # Trained on tokenized BEA text with no prefix, greedy, 128 tokens (its train_config_with_overwrites.json). 128 heads of 128 per
    # layer: the attention cache is ~0.4 GB a sentence at full length, so batches of 16 (halved on out-of-memory).
    return seq2seq(tok, m, beams=1, batch=16, prep=tokenized, post=lambda src, out: respace(src, out))


LLAMA_PROMPTS = {"plain": "Rewrite the following text to make it grammatically correct.\n{}\nResult:",
                 "inst": "[INST] Rewrite the following text to make it grammatically correct.\n{} [/INST] Result:"}


def llama7b(prompt=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    folder = fetch_tar("llama7b", ["llama7b/pytorch_model.bin", "config.json", "generation_config.json", "tokenizer.json", "tokenizer.model",
                                   "tokenizer_config.json", "special_tokens_map.json"])
    if os.path.exists(f"{folder}/pytorch_model.bin.index.json"):
        os.remove(f"{folder}/pytorch_model.bin.index.json")  # the consolidated file, not the training shards
    tok = AutoTokenizer.from_pretrained(folder)
    tok.padding_side, tok.pad_token = "left", tok.unk_token
    m = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, device_map=DEVICE).eval()

    def run(texts, template=None):
        template = template or LLAMA_PROMPTS[prompt or LLAMA["prompt"]]
        order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
        outs = [None] * len(texts)
        def batch(idx):  # out of GPU memory on a long batch: halve it and go on, down to one sentence
            try:
                enc = tok([template.format(tokenized(texts[k])) for k in idx], return_tensors="pt", padding=True).to(DEVICE)
                n = enc["input_ids"].shape[1]
                with torch.inference_mode():
                    ids = m.generate(**enc, max_new_tokens=min(200, int(n * 0.9) + 16), do_sample=False, pad_token_id=tok.pad_token_id)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(idx) == 1:
                    outs[idx[0]] = texts[idx[0]]
                    return
                batch(idx[:len(idx) // 2])
                batch(idx[len(idx) // 2:])
                return
            for k, out in zip(idx, tok.batch_decode(ids[:, n:], skip_special_tokens=True)):
                out = out.strip().split("\n")[0].strip()
                outs[k] = respace(texts[k], out) if out else texts[k]
        for s in range(0, len(order), 48):
            batch(order[s:s + 48])
        return outs
    return run


LLAMA = {"prompt": "plain"}


def gector2024():
    import importlib

    import gector.modeling
    from gector.modeling import GECToR
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    path = "gector-2024-roberta-large.th"
    if not os.path.exists(path):
        subprocess.run(["curl", "-s", "-o", path, f"{S3}/GECToR-2024/{path}"], check=True)
    run_mod = importlib.import_module("gector.predict")
    load = gector.modeling.AutoModel.from_pretrained
    gector.modeling.AutoModel.from_pretrained = lambda n, **kw: AutoModel.from_config(AutoConfig.from_pretrained(n), **kw)
    try:
        model = GECToR.from_official_pretrained(path, special_tokens_fix=1, transformer_model="roberta-large", vocab_path="output_vocabulary").eval()
    finally:
        gector.modeling.AutoModel.from_pretrained = load
    model = model.to(DEVICE)
    tok = AutoTokenizer.from_pretrained("roberta-large", add_prefix_space=True)
    tok.add_special_tokens({"additional_special_tokens": ["$START"]})
    model.config.max_length = 80
    encode, decode = run_mod.load_verb_dict("verb-form-vocab.txt")

    def run(texts):
        toks = [tokenized(x) for x in texts]
        outs = []
        for s in range(0, len(toks), 20_000):
            with torch.inference_mode():
                outs += run_mod.predict(model, tok, toks[s:s + 20_000], encode, decode, keep_confidence=0.1, min_error_prob=0.65,
                                        batch_size=128, n_iteration=5)
        return [x if t == o else respace(x, o) for x, t, o in zip(texts, toks, outs)]
    return run


TEACHERS = {"deberta": tagger_teacher(os.path.dirname(find("deberta-web3hw-best/config.json"))),
            "roberta": tagger_teacher(os.path.dirname(find("roberta-web3h-best/config.json"))),
            "xlnet": tagger_teacher(os.path.dirname(find("xlnet-web3h-best/config.json"))),
            "t5": t5_large}
BASE4 = ("deberta", "roberta", "xlnet", "t5")
EXTRA = {"g24": gector2024, "t5xl": t5_11b, "llama": llama7b}
if "g15" not in SKIP:
    found = glob.glob("g15/**/config.json", recursive=True)  # the dataset holds the checkpoint's files at its top level
    if found:
        EXTRA["g15"] = tagger_teacher(os.path.dirname(found[0]))
    else:
        log("G15 checkpoint not found; left out")
if SMOKE:
    EXTRA = {k: v for k, v in EXTRA.items() if k in ("g24",)}
EXTRA = {k: v for k, v in EXTRA.items() if k not in SKIP}


# ---- votes and scores (as remote_distill2.py)

def pieces(text):
    out = []
    for t in nlp.tokenizer(text):
        out.append(t.text)
        if t.whitespace_:
            out.append(t.whitespace_)
    return out


def changes(source, target):
    a, b = pieces(source), pieces(target)
    return {(i1, i2, "".join(b[j1:j2])) for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal"}


def vote(source, outs, need):
    counts = Counter(c for out in outs for c in changes(source, out))
    kept = sorted((c for c, n in counts.items() if n >= need), key=lambda c: (c[0], c[1]))
    a, result, cursor = pieces(source), [], 0
    for i1, i2, new in kept:
        if i1 < cursor:
            continue
        result += a[cursor:i1] + [new]
        cursor = i2
    return "".join(result + a[cursor:])


NOOP = "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0"


def tune_score(bench, outs):
    srcs = [b.split("\n")[0][2:] for b in open(f"{bench}.m2", encoding="utf-8").read().strip().split("\n\n")][:len(outs)]
    blocks = []
    for src, row, hyp in zip(srcs, tune_rows[bench], outs):
        hyp = " ".join(hyp.split())
        unchanged = hyp == " ".join(row["text"].split())
        cor = annotate.parse(src if unchanged else hyp, not unchanged)
        text = " ".join(t.text for t in cor)
        edits = [NOOP] if text == src else [e.to_m2() for e in annotate.annotate(annotate.parse(src), cor)]
        blocks.append("\n".join([f"S {src}", *edits]))
    with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8") as f:
        f.write("\n\n".join(blocks) + "\n\n")
    ref = f"{bench}.m2"
    if len(outs) < len(tune_rows[bench]) or SMOKE:  # a partial run (LLaMA's prompt pick, the smoke test) against the same partial gold
        with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8") as r:
            r.write("\n\n".join(open(ref, encoding="utf-8").read().strip().split("\n\n")[:len(outs)]) + "\n\n")
        ref = r.name
    out = subprocess.run([sys.executable, "-m", "errant.commands.compare_m2", "-hyp", f.name, "-ref", ref, "-cs"],
                         capture_output=True, encoding="utf-8", check=True).stdout
    return float(out.strip().split("\n")[-2].split("\t")[-1])


norm = lambda s: " ".join(s.split())


def judge(outs_by_member, members, need):
    """Mean tuning F0.5 and the share of style + casual sentences changed, for a vote over probe outputs."""
    n_tune = len(probe) - len(style)
    voted = [vote(probe[k], [outs_by_member[m][k] for m in members], need) for k in range(len(probe))]
    f, start = [], 0
    for bench in TUNE:
        n = len(tune_rows[bench])
        f.append(tune_score(bench, voted[start:start + n]))
        start += n
    changed = sum(norm(o) != norm(s) for s, o in zip(probe[n_tune:], voted[n_tune:])) / max(len(style), 1)
    return f, changed


# ---- 1. probe
outputs, speed, report = {}, {}, {"teachers": {}, "votes": {}}
for name, load in {**TEACHERS, **EXTRA}.items():
    try:
        began = time.time()
        run = load()
        loaded = time.time()
        if name == "llama":  # pick its prompt on 300 tuning sentences first
            sample = [r["text"] for r in tune_rows[TUNE[0]][:300]]
            scores = {p: tune_score(TUNE[0], run(sample, LLAMA_PROMPTS[p])) for p in LLAMA_PROMPTS}
            log("llama prompts on 300 cweb-tune sentences:", scores)
            best = max(scores, key=scores.get)
            LLAMA["prompt"] = best
            log("llama prompt:", best)
            loaded = time.time()
        outputs[name] = run(probe)
        speed[name] = (time.time() - loaded) / len(probe)
        f, changed = judge(outputs, [name], 1)
        report["teachers"][name] = {"cweb-tune": f[0], "gmeg-wiki-dev": f[1], "style+casual changed": changed,
                                    "s_per_sentence": speed[name], "load_s": loaded - began}
        log(f"teacher {name}: cweb-tune {f[0]:.4f}, gmeg {f[1]:.4f}, style+casual changed {changed:.1%}, {speed[name] * 1000:.1f} ms/sentence")
        if name in EXTRA and (f[0] + f[1]) / 2 < 0.25:
            log(f"  {name} dropped: its own tuning F0.5 is too low to be a working teacher")
            del outputs[name]
        del run
        gc.collect()  # seq2seq's recursive step() is a reference cycle: without this T5-11B stayed on the GPU and LLaMA ran out of memory (G19b)
    except Exception as e:
        log(f"teacher {name} failed: {e!r}")
        report["teachers"][name] = {"failed": repr(e)}
        if name in BASE4:
            raise
    torch.cuda.empty_cache()
json.dump(report, open("probe_report.json", "w"), indent=1)

# ---- 2. choose the vote
extras = [k for k in EXTRA if k in outputs]
candidates = []
for r in range(len(extras) + 1):
    for subset in itertools.combinations(extras, r):
        members = BASE4 + subset
        n = len(members)
        for need in sorted({max(2, n // 2), max(2, (n + 1) // 2)}):
            candidates.append((members, need))
results = {}
for members, need in candidates:
    f, changed = judge(outputs, members, need)
    hours = sum(speed[m] for m in members if m not in BASE4) * len(pool) / 3600
    label = f"{'+'.join(members)} {need} of {len(members)}"
    results[label] = {"members": members, "need": need, "f": f, "mean": sum(f) / 2, "changed": changed, "extra_hours": hours}
    log(f"vote {label}: cweb-tune {f[0]:.4f}, gmeg {f[1]:.4f}, mean {sum(f) / 2:.4f}, style+casual changed {changed:.1%}, new teachers {hours:.1f} h")
g7 = results[f"{'+'.join(BASE4)} 2 of 4"]
allowed = {k: v for k, v in results.items() if v["changed"] <= g7["changed"] + 0.005 and v["extra_hours"] <= MAX_LABEL_HOURS}
best = max(allowed, key=lambda k: allowed[k]["mean"])
report["votes"], report["chosen"], report["g7"] = results, best, f"{'+'.join(BASE4)} 2 of 4"
json.dump(report, open("probe_report.json", "w"), indent=1)
log(f"chosen: {best} (mean {allowed[best]['mean']:.4f} vs G7's {g7['mean']:.4f}; style+casual {allowed[best]['changed']:.1%} vs {g7['changed']:.1%})")
members, need = allowed[best]["members"], allowed[best]["need"]
if PROBE_ONLY:
    with open("probe.outputs.jsonl", "w", encoding="utf-8") as f:
        for k, text in enumerate(probe):
            f.write(json.dumps({"i": k, "input": text, **{m: outputs[m][k] for m in outputs}}, ensure_ascii=False) + "\n")
    open("KEPT", "w").close()
    open("DONE", "w").close()
    log("probe only: stopped after the vote choice")
    sys.exit(0)

# ---- 3. label the pool and train the student
pool_texts = [r["text"] for r in pool]
pool_outs = {}
for name in members:
    began = time.time()
    run = ({**TEACHERS, **EXTRA}[name])()
    pool_outs[name] = []
    for s in range(0, len(pool_texts), 20_000):
        pool_outs[name] += run(pool_texts[s:s + 20_000])
        log(f"{name}: {len(pool_outs[name])}/{len(pool_texts)} in {time.time() - began:.0f}s")
    del run
    gc.collect()
    torch.cuda.empty_cache()
changed = 0
with open("labels.jsonl", "w", encoding="utf-8") as f:
    for k, r in enumerate(pool):
        target = vote(r["text"], [pool_outs[m][k] for m in members], need)
        changed += target != r["text"]
        f.write(json.dumps({"i": r["i"], "source": r["source"], "input": r["text"], "target": target}, ensure_ascii=False) + "\n")
log(f"labels.jsonl: {len(pool)} sentences, {changed} changed by the vote ({changed / max(len(pool), 1):.1%})")
del pool_outs
shutil.rmtree("big", ignore_errors=True)  # room on the disk for training

if SMOKE:
    open("DONE", "w").close()
    sys.exit(0)
subprocess.run([sys.executable, "job_student.py"], env=env, check=True)
kept = open("KEPT", encoding="utf-8").read().split()[0]
os.makedirs("upload/student", exist_ok=True)
for f in glob.glob(f"{kept}/*"):
    if not os.path.basename(f).startswith("model.safetensors.part") and not f.endswith("parts.sha256"):
        shutil.copy(f, "upload/student/")
with open("upload/student/model.safetensors", "wb") as out:
    for part in sorted(glob.glob(f"{kept}/model.safetensors.part*")):
        with open(part, "rb") as p:
            shutil.copyfileobj(p, out)
for f in ("labels.jsonl", "probe_report.json"):
    shutil.copy(f, f"upload/{f}")
json.dump({"title": "nitpicky gector student3", "id": "your-name/nitpicky-gector-student3", "licenses": [{"name": "other"}]},
          open("upload/dataset-metadata.json", "w"))
began = time.time()
subprocess.run([sys.executable, "-m", "dataset_tool", "datasets", "create", "-p", "upload", "--dir-mode", "tar", "-q"], env=job_env, check=True)
log(f"student, labels and probe report uploaded to the GPU machine in {time.time() - began:.0f}s (kept {kept})")
open("KEPT", "w").close()
open("DONE", "w").close()
