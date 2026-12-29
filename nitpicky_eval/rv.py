"""Score rewriters on the new 500-passage dev half and decide by the pass rule.

  python -m nitpicky_eval.rv gen MODEL [--key first|sNN] [--ban] [--chunk N]   laptop llama.cpp, resumable (MODEL from rewrite.MODELS)
  python -m nitpicky_eval.rv import NAME FILE        outputs made elsewhere: rows {"id", "out", "s"?} (or {"out"} in dev order)
  python -m nitpicky_eval.rv retry1 BASE NEW SAMPLE   RW5's one retry: SAMPLE's answer where BASE's fails rewrite.passes
  python -m nitpicky_eval.rv bestof NEW RUN RUN ...   RV5: candidates that pass rewrite.passes, picked by MBR (chrF)
  python -m nitpicky_eval.rv score NAME ...           the gate's checks and the guards -> runs/rv/NAME.dev.score.json
  python -m nitpicky_eval.rv compare NEW OLD [--decoding] [--noninferior]   the pass rule's verdict

Runs live in runs/rv/NAME.dev.jsonl. The test half (data/rv/test.jsonl) is read once, at adoption (RV22): pass --half test
--adoption to any command, and only then.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from training.gates import negation_changed, problems

from .baselines import clean_reply, free_port
from .rewrite import AI_PATTERNS, MODELS, NEARLY_UNCHANGED, added_style_tells, passes
from .voice import added_tells

SET = Path("data/rv")
RUNS = Path("runs/rv")
OVER_EDIT = 0.4  # words changed on an "already clear" passage beyond the largest human revision our data keeps (sources.MAX_REVISION_CHANGE)
# RV7: the 1.7B as Q4_K_M, requantized from the shipped Q8_0 (llama-quantize --allow-requantize; no f16 copy is kept)
MODELS["nitpicky-rewriter-1.7b-q4"] = {**MODELS["nitpicky-rewriter-1.7b"], "path": "data/models/nitpicky-rewriter-1.7b.Q4_K_M-from-Q8.gguf"}
GATE = "rv1"  # rw1.usable as of RW1b; RV2 may replace the meaning checker


def rows(half="dev", adoption=False):
    if half == "test" and not adoption:
        raise SystemExit("the test half is read once, at adoption (RV22): pass --adoption")
    found = [json.loads(l) for l in (SET / f"{half}.jsonl").read_text(encoding="utf-8").splitlines()]
    if os.environ.get("RV_IDS") and half == "dev":  # RS2-adopt: only these passage ids (a JSON list); unset = every passage, as always
        keep = set(json.loads(Path(os.environ["RV_IDS"]).read_text()))
        found = [r for r in found if r["id"] in keep]
    return found


def run_path(name, half="dev"):
    return RUNS / f"{name}.{half}.jsonl"


def load(name, half="dev"):
    found = {r["id"]: r for r in map(json.loads, run_path(name, half).read_text(encoding="utf-8").splitlines())}
    return found


def save(name, half, items):
    RUNS.mkdir(parents=True, exist_ok=True)
    run_path(name, half).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8", newline="\n")


def changed(src, out):
    return Levenshtein.distance(src.split(), out.split()) / max(len(src.split()), 1)


PAST = re.compile(r"\b(?:was|were|had|did)\b", re.I)
PRESENT = re.compile(r"\b(?:is|are|am|has|have|does|do)\b", re.I)


def tense_shift(src, out):
    """RV2's gap (every meaning checker misses was -> is): past auxiliaries fall while present ones rise, or the reverse.
    Reported only, not in the gate: the in-product checks (training/gates.py) must stay in step with the extension."""
    past = len(PAST.findall(out)) - len(PAST.findall(src))
    return past * (len(PRESENT.findall(out)) - len(PRESENT.findall(src))) < 0


def ai_tone(src, out):
    """Any AI tone the rewrite adds beyond the writer's: the tell words, sentence habits, and RW1b's words, hedges and punctuation."""
    return bool(added_tells(src, out) or len(AI_PATTERNS.findall(out)) > len(AI_PATTERNS.findall(src)) or added_style_tells(src, out))


# ---------------------------------------------------------------- generation (laptop llama.cpp, CPU)

def server_bin():
    """LLAMA_SERVER = a given llama-server binary (RV23 check (a): the portable data/llama-b12855/llama-server.exe, since build
    12144 on PATH cannot load Qwen3.5); unset = the one on PATH, as before."""
    given = os.environ.get("LLAMA_SERVER")
    return os.path.abspath(given) if given else shutil.which("llama-server")  # Windows CreateProcess misses relative a/b paths


def server_build():
    """The build number the binary reports (`--version`: "version: ... (build 12855, commit ...)")."""
    found = subprocess.run([server_bin(), "--version"], capture_output=True, text=True)
    return int(re.search(r"build (\d+)", found.stdout + found.stderr)[1])


@contextmanager
def serve(path, parallel=4):
    port = free_port()
    # --device none: the Vulkan build gives wrong results on the GPU even with -ngl 0 (memory: vulkan-device-none).
    server = subprocess.Popen([server_bin(), "-m", path, "--port", str(port), "-t", "12", "--device", "none",
                               "--parallel", str(parallel), "-c", str(2048 * parallel), "--reasoning-format", "none"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"

    def post(route, body):
        req = urllib.request.Request(base + route, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.load(resp)
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(base + "/health", timeout=5)
                break
            except OSError:
                if server.poll() is not None:
                    raise SystemExit(f"llama-server exited with code {server.returncode}")
                time.sleep(1)
        yield post
    finally:
        server.kill()
        server.wait()


def sampling(cfg, key):
    """'first': the model's own settings (greedy for our fine-tunes). 'sNN': RW5's retry sampling with seed NN."""
    if key == "first":
        return cfg.get("sampling", {"temperature": 0, "top_k": 1, "repeat_penalty": 1.0})
    seed = int(key[1:])
    return {**cfg.get("retry_sampling", {"temperature": 0.7, "top_p": 0.8, "top_k": 20}), "seed": seed}


def ask(post, cfg, text, samp):
    if "format" in cfg:
        from nitpicky_model.edits import PROMPTS
        out = post("/completion", {**samp, "prompt": PROMPTS[cfg["format"]].format(text), "n_predict": max(64, len(text)), "stop": ["\n"]})["content"]
    else:
        system = [{"role": "system", "content": cfg["system"]}] if "system" in cfg else []
        out = post("/v1/chat/completions", {**samp, "max_tokens": max(64, len(text)), "chat_template_kwargs": {"enable_thinking": False},
                                            "messages": [*system, {"role": "user", "content": cfg.get("user", "{}").format(text)}]}
                   )["choices"][0]["message"]["content"]
    return clean_reply(out).strip()


def first_violation(src, out):
    """RV6: (start, end) of the first piece of added AI tone: the earliest end e at which out[:e] already fails ai_tone, and the
    start of the word, phrase or mark that ends there."""
    from .rewrite import _ADDED_PUNCT, _STYLE_RE
    from .voice import _TELL_RE
    if not ai_tone(src, out):
        return None
    lo, hi = 1, len(out)  # counts only rise as the prefix grows, so bisect for the first failing end
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (mid + 1, hi) if not ai_tone(src, out[:mid]) else (lo, mid)
    end, start = lo, lo - 1
    for pattern in (_TELL_RE, _STYLE_RE, AI_PATTERNS, _ADDED_PUNCT):
        for m in pattern.finditer(out[:end]):
            if m.end() == end:
                start = min(start, m.start())
    return start, end


def ask_banned(post, cfg, text, max_backtracks=4, sample=None):
    """RV6, Antislop-style: decode greedily; when the output adds AI tone, back up to the token that began it, forbid that token
    at that one position (a one-token step with logit_bias false), then decode on freely. Up to max_backtracks times."""
    from nitpicky_model.edits import PROMPTS
    prompt = PROMPTS[cfg["format"]].format(text)
    prompt_tokens = post("/tokenize", {"content": prompt})["tokens"]
    samp = {**(sample or sampling(cfg, "first")), "stop": ["\n"], "return_tokens": True}  # sample: FORCE's sampler instead of greedy
    budget = max(64, len(text))
    bans, prefix, backtracks = {}, [], 0  # bans: position after the prompt -> tokens forbidden there
    while True:
        if bans.get(len(prefix)):
            step = post("/completion", {**samp, "prompt": prompt_tokens + prefix, "n_predict": 1,
                                        "logit_bias": [[t, False] for t in bans[len(prefix)]]})
            if not step.get("tokens"):
                break
            prefix = prefix + step["tokens"]
        reply = post("/completion", {**samp, "prompt": prompt_tokens + prefix, "n_predict": max(1, budget - len(prefix))})
        tokens = prefix + reply.get("tokens", [])
        # the text from the reply's content, not by detokenizing every token: that would spell out the end-of-turn token
        out = clean_reply((post("/detokenize", {"tokens": prefix})["content"] if prefix else "") + reply["content"])
        hit = first_violation(text, out.strip())
        if hit is None or backtracks == max_backtracks:
            break
        lead = len(out) - len(out.lstrip())
        keep = out[:hit[0] + lead].rstrip()  # the text before the offending word, without its trailing space
        mine = post("/tokenize", {"content": prompt + keep})["tokens"]
        k = next((i for i, (x, y) in enumerate(zip(prompt_tokens + tokens, mine)) if x != y), len(mine))
        if k < len(prompt_tokens) or k >= len(prompt_tokens) + len(tokens):
            break  # the offending text can't be isolated as a token after the prompt
        pos = k - len(prompt_tokens)
        bans.setdefault(pos, []).append(tokens[pos])
        prefix = tokens[:pos]
        backtracks += 1
    return out.strip(), backtracks


def gen(model, key="first", ban=False, chunk=None, half="dev", adoption=False):
    cfg = MODELS[model]
    name = f"{model}.{'ban' if ban else key}"
    data = rows(half, adoption)
    done = load(name, half) if run_path(name, half).exists() else {}
    todo = [r for r in data if r["id"] not in done][:chunk]
    if todo:
        samp = sampling(cfg, key)

        def one(r):
            began = time.perf_counter()
            out, backtracks = ask_banned(post, cfg, r["text"]) if ban else (ask(post, cfg, r["text"], samp), None)
            return {"id": r["id"], "out": out, "s": time.perf_counter() - began, **({"backtracks": backtracks} if ban else {})}
        with serve(cfg["path"]) as post, ThreadPoolExecutor(4) as pool, open(run_path(name, half), "a", encoding="utf-8", newline="\n") as f:
            for item in pool.map(one, todo):
                done[item["id"]] = item
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()
    print(f"{name}: {len(done)}/{len(data)} done", flush=True)
    return len(done) == len(data)


# ---------------------------------------------------------------- systems built from runs

def retry1(base, new, sample, half="dev", adoption=False):
    """RW5 S2 as shipped: where the first try fails rewrite.passes, the retry sample is shown if it passes; time of both counts."""
    first, again = load(base, half), load(sample, half)
    out = []
    for r in rows(half, adoption):
        a = first[r["id"]]
        if passes(r["text"], a["out"]):
            out.append({**a, "tries": 1})
        else:
            b = again[r["id"]]
            out.append({"id": r["id"], "out": b["out"] if passes(r["text"], b["out"]) else a["out"], "s": a["s"] + b["s"], "tries": 2})
    save(new, half, out)


def chrf(hyp, ref, n=6, beta=2.0):
    """chrF (Popovic 2015): character n-gram F-beta, n = 1..6, spaces removed."""
    h, r = hyp.replace(" ", ""), ref.replace(" ", "")
    prec, rec = [], []
    for k in range(1, n + 1):
        hc, rc = Counter(h[i:i + k] for i in range(len(h) - k + 1)), Counter(r[i:i + k] for i in range(len(r) - k + 1))
        if not hc or not rc:
            continue
        hit = sum((hc & rc).values())
        prec.append(hit / sum(hc.values())), rec.append(hit / sum(rc.values()))
    if not prec:
        return 0.0
    p, q = sum(prec) / len(prec), sum(rec) / len(rec)
    return (1 + beta ** 2) * p * q / (beta ** 2 * p + q) if p + q else 0.0


def slip_flags(src, out):
    """The small words that carry the meaning and differ between the two: training/slip_guard.flags, in the same order."""
    from training.gates import names_in

    from .rv25b import GUARDS
    return [k for k in ("numbers", "negation", "certainty", "tense", "quantifiers", "attribution") if GUARDS[k](src, out)] + (
        ["names"] if Counter(names_in(src)) != Counter(names_in(out)) else [])


def mbr_pick(src, cands):
    """RV5: among the candidates that pass rewrite.passes, the one most like the others and the source (chrF consensus).
    None pass: the first candidate (the greedy try), as the one-retry product does. The candidates with no slip flag go
    first; when every one is flagged, all compete (R1)."""
    ok = [c for c in cands if passes(src, c)]
    if not ok:
        return cands[0]
    ok = [c for c in ok if not slip_flags(src, c)] or ok
    if len(ok) == 1:
        return ok[0]
    score = lambda c: sum(chrf(c, o) for o in ok if o is not c) / (len(ok) - 1) + chrf(c, src)
    return max(ok, key=score)


def bestof(new, names, half="dev", adoption=False):
    runs = [load(n, half) for n in names]
    out = []
    for r in rows(half, adoption):
        cands = [run[r["id"]] for run in runs]
        pick = mbr_pick(r["text"], [c["out"] for c in cands])
        out.append({"id": r["id"], "out": pick, "s": sum(c["s"] for c in cands), "tries": len(cands)})
    save(new, half, out)


def import_outputs(name, path, half="dev", adoption=False):
    data = rows(half, adoption)
    got = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if "id" not in got[0]:
        assert len(got) == len(data), (len(got), len(data))
        got = [{"id": r["id"], **g} for r, g in zip(data, got)]
    byid = {g["id"]: g for g in got}
    save(name, half, [{"id": r["id"], "out": byid[r["id"]]["out"].strip(), "s": byid[r["id"]].get("s", float("nan"))} for r in data])


# ---------------------------------------------------------------- the gate and the guards

CACHE = RUNS / "checks.jsonl"


def _key(src, out):
    return hashlib.sha1(f"{src}\x00{out}".encode()).hexdigest()


def checks(pairs):
    """rw1's meaning / style / grammar checks plus RV2's aligned meaning and RV3's register features, cached by (source, output)."""
    from . import rw1
    from .rv_meaning import aligned
    from .rv_register import drift_features
    cache = {}
    if CACHE.exists():
        cache = {c["k"]: c for c in map(json.loads, CACHE.read_text(encoding="utf-8").splitlines())}
    todo = list({_key(s, o): (s, o) for s, o in pairs if _key(s, o) not in cache}.items())
    for start in range(0, len(todo), 200):
        part = todo[start:start + 200]
        srcs, outs = [p[1][0] for p in part], [p[1][1] for p in part]
        found = rw1.checks(srcs, outs)
        al = aligned(srcs, outs)
        reg = drift_features(srcs, outs)
        with open(CACHE, "a", encoding="utf-8", newline="\n") as f:
            for (k, _), c, a, g in zip(part, found, al, reg):
                cache[k] = {"k": k, **c, "aligned": a, "register": g}
                f.write(json.dumps(cache[k]) + "\n")
        print(f"checked {start + len(part)}/{len(todo)}", flush=True)
    return [cache[_key(s, o)] for s, o in pairs]


def meaning_ok(c):
    from . import rw1
    from .rv_meaning import ALIGNED_MIN
    return c["meaning"] >= rw1.MEANING_MIN if GATE == "rv1" else c["aligned"] >= ALIGNED_MIN


def usable(src, out, c):
    from . import rw1
    return (passes(src, out) and not rw1.TEMPLATE_TAG.search(out) and meaning_ok(c) and c["style"] >= rw1.STYLE_MIN
            and c["grammar_added"] <= 0)


def verdicts(name, half="dev", adoption=False):
    from .rv_register import drifted
    data = rows(half, adoption)
    run = load(name, half)
    outs = [run[r["id"]]["out"] for r in data]
    found = checks([(r["text"], o) for r, o in zip(data, outs)])
    per = []
    for r, o, c in zip(data, outs, found):
        ch = changed(r["text"], o)
        per.append({"id": r["id"], "slice": r["slice"], "source": r["source"], "usable": usable(r["text"], o, c),
                    "meaning_fail": not meaning_ok(c), "drift": drifted(c["register"]), "ai_tone": ai_tone(r["text"], o),
                    "unchanged": ch < NEARLY_UNCHANGED, "over_edit": ch > OVER_EDIT, "changed": ch,
                    "style_fail": c["style"] < 0.8, "grammar_added": c["grammar_added"] > 0, "problems": problems(r["text"], o),
                    "negation": negation_changed(r["text"], o), "tense_shift": tense_shift(r["text"], o), "s": run[r["id"]].get("s"), "words": len(r["text"].split())})
    return per


def summary(per):
    share = lambda key, items=per: sum(bool(p.get(key)) for p in items) / max(len(items), 1)
    clear = [p for p in per if p["slice"] == "already_clear"]
    secs = [p["s"] / p["words"] * 100 for p in per if p["s"] is not None and not math.isnan(p["s"])]
    out = {"passages": len(per), "gate": GATE, "usable": share("usable"), "meaning_fail": share("meaning_fail"), "drift": share("drift"),
           "ai_tone": share("ai_tone"), "over_edit_clear": share("over_edit", clear), "unchanged": share("unchanged"),
           "unchanged_clear": share("unchanged", clear), "tense_shift": share("tense_shift"), "style_fail": share("style_fail"), "grammar_added": share("grammar_added"),
           "mean_changed": sum(p["changed"] for p in per) / len(per),
           "s_per_100w": sum(p["s"] for p in per if p["s"] is not None) / sum(p["words"] for p in per) * 100 if secs else None,
           "median_s_per_100w": statistics.median(secs) if secs else None}
    out["by_slice"] = {s: {k: share(k, [p for p in per if p["slice"] == s]) for k in ("usable", "meaning_fail", "drift", "ai_tone", "unchanged")}
                       for s in sorted({p["slice"] for p in per})}
    out["by_source"] = {s: share("usable", [p for p in per if p["source"] == s]) for s in sorted({p["source"] for p in per})}
    return out


def score(name, half="dev", adoption=False):
    per = verdicts(name, half, adoption)
    report = summary(per)
    (RUNS / f"{name}.{half}.score.json").write_text(json.dumps({"summary": report, "per": per}, indent=1) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------- The pass rule

def mcnemar_p(b, c):
    """Exact two-sided McNemar: binomial test of b against b + c at 0.5."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_delta(a, b, rounds=10000, seed=13):
    """Mean of a - b (passage-level 0/1) with a 95% paired-bootstrap interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    picks = np.random.default_rng(seed).integers(len(a), size=(rounds, len(a)))
    d = (a - b)[picks].mean(axis=1)
    low, high = np.percentile(d, [2.5, 97.5])
    return float((a - b).mean()), float(low), float(high)


def decide(new_per, old_per, decoding=False, noninferior=False):
    assert [p["id"] for p in new_per] == [p["id"] for p in old_per]
    un, uo = [p["usable"] for p in new_per], [p["usable"] for p in old_per]
    b = sum(x and not y for x, y in zip(un, uo))
    c = sum(y and not x for x, y in zip(un, uo))
    delta, low, high = paired_delta(un, uo)
    sn, so = summary(new_per), summary(old_per)
    guards = {"meaning_fail": sn["meaning_fail"] - so["meaning_fail"] <= 0.01 + 1e-9,
              "ai_tone": sn["ai_tone"] <= so["ai_tone"] + 1e-9,
              "over_edit_clear": sn["over_edit_clear"] - so["over_edit_clear"] <= 0.02 + 1e-9}
    from .rv_register import is_guard
    if is_guard():  # RV3: only when its proxies validated it
        guards["drift"] = sn["drift"] - so["drift"] <= 0.01 + 1e-9
    if not decoding and sn["median_s_per_100w"] and so["median_s_per_100w"]:
        guards["latency"] = sn["median_s_per_100w"] <= 1.25 * so["median_s_per_100w"]
    p = mcnemar_p(b, c)
    if noninferior:  # RV7: ship the smaller file only if it loses at most 1 point (CI lower bound >= -3)
        passed = delta >= -0.01 and low >= -0.03
    else:
        passed = delta >= 0.03 and low > 0 and p < 0.05 and all(guards.values())
    disc = (b + c) / len(un)
    return {"delta": delta, "ci": [low, high], "b_new_only": b, "c_old_only": c, "mcnemar_p": p, "discordance": disc,
            "resolution_points": 100 * math.sqrt(7.84 * disc / len(un)),  # the paired difference this n can detect (80% power)
            "guards": guards, "pass": passed,
            "new": {k: sn[k] for k in ("usable", "meaning_fail", "drift", "ai_tone", "over_edit_clear", "median_s_per_100w")},
            "old": {k: so[k] for k in ("usable", "meaning_fail", "drift", "ai_tone", "over_edit_clear", "median_s_per_100w")}}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rv", description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("gen", "import", "retry1", "bestof", "score", "compare"))
    ap.add_argument("names", nargs="+")
    ap.add_argument("--key", default="first")
    ap.add_argument("--ban", action="store_true")
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--half", default="dev", choices=("dev", "test"))
    ap.add_argument("--adoption", action="store_true", help="RV22 only: allow the test half")
    ap.add_argument("--decoding", action="store_true", help="a decoding step: the latency guard is waived")
    ap.add_argument("--noninferior", action="store_true", help="RV7: non-inferiority (delta >= -1, CI low >= -3)")
    a = ap.parse_args(argv)
    h = dict(half=a.half, adoption=a.adoption)
    if a.cmd == "gen":
        sys.exit(0 if gen(a.names[0], a.key, a.ban, a.chunk, **h) else 3)  # 3: more to do, run again
    if a.cmd == "import":
        return import_outputs(a.names[0], a.names[1], **h)
    if a.cmd == "retry1":
        return retry1(*a.names, **h)
    if a.cmd == "bestof":
        return bestof(a.names[0], a.names[1:], **h)
    if a.cmd == "score":
        for n in a.names:
            print(n, json.dumps(score(n, **h), indent=1), flush=True)
    if a.cmd == "compare":
        print(json.dumps(decide(verdicts(a.names[0], **h), verdicts(a.names[1], **h), a.decoding, a.noninferior), indent=1))


if __name__ == "__main__":
    main()


def time_ban(n=100, seed=1130):
    """RV6's latency guard: greedy and banlist alternating per passage, one request at a time, in one server session."""
    import random
    data = rows()
    ban = load("nitpicky-rewriter-1.7b.ban")
    hit = [r for r in data if ban[r["id"]].get("backtracks")]
    rest = [r for r in data if not ban[r["id"]].get("backtracks")]
    picked = hit + random.Random(seed).sample(rest, n - len(hit))
    cfg = MODELS["nitpicky-rewriter-1.7b"]
    times = {"greedy": [], "ban": []}
    with serve(cfg["path"], parallel=1) as post:
        ask(post, cfg, picked[0]["text"], sampling(cfg, "first"))  # warm-up
        for r in picked:
            words = len(r["text"].split())
            began = time.perf_counter()
            ask(post, cfg, r["text"], sampling(cfg, "first"))
            times["greedy"].append((time.perf_counter() - began) / words * 100)
            began = time.perf_counter()
            ask_banned(post, cfg, r["text"])
            times["ban"].append((time.perf_counter() - began) / words * 100)
    out = {k: statistics.median(v) for k, v in times.items()}
    out["ratio"] = out["ban"] / out["greedy"]
    out["passages"] = len(picked)
    (RUNS / "rv6-timing.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(out)
