"""RV12+: GPU decodes from training/remote_rvtrain.py into rv.py runs, the retry and best-of-4 systems built, and the frozen
rule's verdicts, like with like (every arm decoded on the same GPU by the same code).

  python -m nitpicky_eval.rvt import DIR NAME ...     DIR/NAME.{first,s14,s15,s16}.dev.jsonl -> runs rvt-NAME.{key}, .retry1, .best4
                                                      (NAME+c: the firstc/s14c... decodes -> rvt-NAMEc.*)
  python -m nitpicky_eval.rvt compare NEW OLD [--system retry1|first|best4] [--decoding]
  python -m nitpicky_eval.rvt time OLD NEW            RV23 (a): one-retry latency on 100 dev passages, ABBA, back to back
  python -m nitpicky_eval.rvt rv20 NAME [PREFIX]       RV20: top-2 alternatives and "no better version found" from 4 decodes
  python -m nitpicky_eval.rvt gen MODEL KEY [N]       rv gen on the test machine for data/models/nitpicky-rewriter-1.7b-rv*.gguf
                                                      (MODEL = file stem + -low|-mid|-high, the Change line; + -bNNNNN
                                                      = decoded on llama.cpp build NNNNN, LLAMA_SERVER=its llama-server)

Checks go to their own cache (runs/rv/checks.rvt.jsonl, seeded from rv's) so two workers never append to one file at once.
"""
import json
import os
import re
import shutil
import sys
from pathlib import Path

from . import rv

rv.CACHE = rv.RUNS / "checks.rvt.jsonl"
if not rv.CACHE.exists() and (rv.RUNS / "checks.jsonl").exists():
    shutil.copyfile(rv.RUNS / "checks.jsonl", rv.CACHE)
KEYS = ("first", "s14", "s15", "s16")


def register():
    """The RV GGUFs for rv.gen on the test machine: the trained prompt with its "Change:" line (run_state.prompt), no context."""
    from nitpicky_model.edits import PROMPTS
    from .rewrite import MODELS
    for amount in ("low", "mid", "high"):
        PROMPTS[f"voice-rewrite-{amount}"] = f"Change: {amount}\n" + PROMPTS["voice-rewrite"]
    for path in sorted([*Path("data/models").glob("nitpicky-rewriter-*-rv*.gguf"), *Path("data/models").glob("nitpicky-rewriter-2b-rs2.*.gguf"), *Path("data/models").glob("nitpicky-rewriter-2b-rs2b.*.gguf"), *Path("data/models").glob("nitpicky-rewriter-4b-rs4d.*.gguf")]):  # 1.7b-rv12/13, 2b-rv23, RS2
        name = path.name.split(".Q")[0]
        for amount in ("low", "mid", "high"):
            MODELS[f"{name}-{amount}"] = {"kind": "gguf", "path": str(path), "format": f"voice-rewrite-{amount}"}


def build_alias(model, build):
    """RV23 check (a): MODEL-bNNNNN = MODEL decoded on llama.cpp build NNNNN (LLAMA_SERVER), so its runs never overwrite the
    build-12144 ones; refuses when the server binary is another build."""
    from .rewrite import MODELS
    found = re.fullmatch(r"(.+)-b(\d+)", model)
    if model in MODELS or not found:
        return
    if int(found[2]) != build:
        raise SystemExit(f"{model} needs llama-server build {found[2]}, LLAMA_SERVER gives build {build}")
    MODELS[model] = MODELS[found[1]]


def imp(folder, name, suffix=""):
    """suffix 'c': the decodes made with dev_context.jsonl (keys firstc, s14c, ...) -> runs rvt-NAMEc.{key}."""
    have = [k for k in KEYS if (Path(folder) / f"{name}.{k}{suffix}.dev.jsonl").exists()]
    for k in have:
        rv.import_outputs(f"rvt-{name}{suffix}.{k}", Path(folder) / f"{name}.{k}{suffix}.dev.jsonl")
    name += suffix
    systems = []
    if {"first", "s14"} <= set(have):
        rv.retry1(f"rvt-{name}.first", f"rvt-{name}.retry1", f"rvt-{name}.s14")
        systems.append("retry1")
    if set(KEYS) <= set(have) and not os.environ.get("RVT_NO_BEST4"):  # RVT_NO_BEST4: skip it (slow checks on a busy laptop)
        rv.bestof(f"rvt-{name}.best4", [f"rvt-{name}.{k}" for k in KEYS])
        systems.append("best4")
    for s in ["first", *systems] if "first" in have else []:
        report = rv.score(f"rvt-{name}.{s}")
        print(name, s, {k: round(v, 3) for k, v in report.items() if isinstance(v, float)}, flush=True)


def alternatives(src, cands, k=2):
    """RV20: up to k distinct candidates that pass rewrite.passes, best MBR score first (rv.mbr_pick's score); [] = "no better
    version found" (the product shows the text as it is)."""
    ok = list(dict.fromkeys(c for c in cands if rv.passes(src, c)))
    if len(ok) < 2:
        return ok
    score = lambda c: sum(rv.chrf(c, o) for o in ok if o != c) / (len(ok) - 1) + rv.chrf(c, src)
    return sorted(ok, key=score, reverse=True)[:k]


def rv20(name, prefix="rvt-"):
    """RV20 on the dev half from one model's four decodes: how often "no better version found" fires, the share of its firings on
    the "already clear" slice (pass >= 70%), and how often a second alternative exists and is usable."""
    data = rv.rows()
    runs = [rv.load(f"{prefix}{name}.{k}") for k in KEYS]
    firings, second = [], []
    for r in data:
        alts = alternatives(r["text"], [run[r["id"]]["out"] for run in runs])
        if not alts:
            firings.append(r["slice"])
        if len(alts) == 2:
            second.append((r["text"], alts[1]))
    checks = rv.checks(second)
    usable2 = sum(rv.usable(s, o, c) for (s, o), c in zip(second, checks))
    out = {"model": name, "passages": len(data), "no_better_found": len(firings), "fired_share": len(firings) / len(data),
           "fired_on_clear": firings.count("already_clear") / max(len(firings), 1),
           "by_slice": {sl: firings.count(sl) for sl in sorted(set(firings))},
           "second_alternative": len(second), "second_usable": usable2 / max(len(second), 1)}
    out["pass"] = out["fired_on_clear"] >= 0.7
    (rv.RUNS / f"rv20-{name}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


def time_retry1(models, n=int(os.environ.get("RVT_TIME_N", 100)), seed=1130, out=os.environ.get("RVT_TIME_OUT", "rv23a-latency")):  # RS4: RVT_TIME_N=30, RVT_TIME_OUT=rs4-latency
    """RV23 check (a)'s latency, re-timed: the same n dev passages per model, models in ABBA order back to back (one server per
    pass, warm-up first, four requests at once like rv gen). Per passage: the greedy try, plus the seed-14 sample where the greedy
    try fails rewrite.passes (the one-retry system, both tries counted). Reports the median s/100 words over both passes."""
    import random
    import statistics
    import time
    from concurrent.futures import ThreadPoolExecutor
    from .rewrite import MODELS
    picked = random.Random(seed).sample(rv.rows(), n)
    secs = {m: [] for m in models}
    for m in [*models, *reversed(models)]:
        cfg = MODELS[m]

        def one(r):
            began = time.perf_counter()
            if not rv.passes(r["text"], rv.ask(post, cfg, r["text"], rv.sampling(cfg, "first"))):
                rv.ask(post, cfg, r["text"], rv.sampling(cfg, "s14"))
            return (time.perf_counter() - began) / len(r["text"].split()) * 100
        with rv.serve(cfg["path"]) as post, ThreadPoolExecutor(4) as pool:
            rv.ask(post, cfg, picked[0]["text"], rv.sampling(cfg, "first"))  # warm-up
            secs[m].append(list(pool.map(one, picked)))
            print(m, "pass median", round(statistics.median(secs[m][-1]), 2), flush=True)
    report = {"passages": n, "seed": seed, "build": rv.server_build(), "order": [*models, *reversed(models)],
              **{m: {"median_s_per_100w": statistics.median(sum(v, [])), "per_pass": [statistics.median(x) for x in v]} for m, v in secs.items()}}
    report["ratio"] = report[models[1]]["median_s_per_100w"] / report[models[0]]["median_s_per_100w"]
    (rv.RUNS / f"{out}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return report


def compare(new, old, system="retry1", decoding=False):
    out = rv.decide(rv.verdicts(f"rvt-{new}.{system}"), rv.verdicts(f"rvt-{old}.{system}"), decoding)
    print(json.dumps({"new": new, "old": old, "system": system, **out}, indent=1))
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "import":
        for n in a[2:]:
            imp(a[1], n.removesuffix("+c"), "c" if n.endswith("+c") else "")
    elif a[0] == "gen":  # rv gen for a registered RV GGUF: gen MODEL KEY
        register()
        build_alias(a[1], rv.server_build())
        chunk = int(a[3]) if len(a) > 3 else None  # gen MODEL KEY [N]: at most N passages per call (resumable)
        done = rv.gen(a[1], "first", ban=True, chunk=chunk) if a[2] == "ban" else rv.gen(a[1], a[2], chunk=chunk)  # KEY ban: RV6's banlist
        sys.exit(0 if done else 3)
    elif a[0] == "time":  # time OLD NEW: RV23 check (a)'s latency re-timing (LLAMA_SERVER + -bNNNNN names as for gen)
        register()
        for m in a[1:3]:
            build_alias(m, rv.server_build())
        time_retry1(a[1:3])
    elif a[0] == "rv20":
        rv20(a[1], a[2] if len(a) > 2 else "rvt-")
    elif a[0] == "compare":
        sysname = a[a.index("--system") + 1] if "--system" in a else "retry1"
        compare(a[1], a[2], sysname, "--decoding" in a)
