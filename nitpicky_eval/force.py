"""A button for when the rewriter changes nothing or too little. Dev half only.

  python -m nitpicky_eval.force best4            D = A-mid GGUF, Change: mid, best of 4 by MBR (banlist greedy + s14, s15, s16)
  python -m nitpicky_eval.force triggers         the dev passages where D's output is not usable (incl. changes < 10%) -> force-triggers.json
  python -m nitpicky_eval.force decode [N]       six Change: high samples (seeds 14-19, T 0.9, top-p 0.95, banlist) per trigger; resumable
  python -m nitpicky_eval.force score            shown rewrite = first usable sample changing >= 15%; (a), (b), reported numbers
  python -m nitpicky_eval.force latency [N]      single-slot decode time until the first passing sample, N trigger passages
  python -m nitpicky_eval.force judge-build      data/rv/force-real.json + force-real-map.json (seed 31)
  python -m nitpicky_eval.force tally ANS.json ...   slip rate of the force items and of the controls
  python -m nitpicky_eval.force report           runs/rv/force-dev.json from the parts above

LLAMA_SERVER=data/llama-b12855/llama-server.exe. Checks go to their own cache (runs/rv/checks.force.jsonl).
"""
import json
import random
import shutil
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import rv, rvt

rv.CACHE = rv.RUNS / "checks.force.jsonl"
if not rv.CACHE.exists() and (rv.RUNS / "checks.rvt.jsonl").exists():
    shutil.copyfile(rv.RUNS / "checks.rvt.jsonl", rv.CACHE)

MODEL = "nitpicky-rewriter-2b-rv23"
MID, HIGH = f"{MODEL}-mid-b12855", f"{MODEL}-high-b12855"
D = f"{MID}.ban-best4"  # the default system
SEEDS = range(14, 20)
SAMPLER = {"temperature": 0.9, "top_p": 0.95}
MIN_CHANGE = 0.15
CAP, CAP_SEED = 150, 1130
TRIGGERS, PICKS, PARTS = rv.RUNS / "force-triggers.json", rv.RUNS / "force-picks.json", rv.RUNS / "force-parts.json"
JUDGE_FILE, JUDGE_MAP = Path("data/rv/force-real.json"), Path("data/rv/force-real-map.json")


def shown(src, outs, oks):
    """(index, text) of the first sample, in seed order, that is usable and changes >= MIN_CHANGE of the words; None = nothing shown."""
    for i, (o, ok) in enumerate(zip(outs, oks)):
        if ok and rv.changed(src, o) >= MIN_CHANGE:
            return i, o
    return None


def models():
    rvt.register()
    for m in (MID, HIGH):
        rvt.build_alias(m, rv.server_build())
    from .rewrite import MODELS
    return MODELS


def sample_path(seed):
    return rv.RUNS / f"force-s{seed}.dev.jsonl"


def loaded(seed):
    p = sample_path(seed)
    return {r["id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())} if p.exists() else {}


def part(key, value):
    parts = json.loads(PARTS.read_text(encoding="utf-8")) if PARTS.exists() else {}
    parts[key] = value
    PARTS.write_text(json.dumps(parts, indent=1) + "\n", encoding="utf-8")


def best4():
    rv.bestof(D, [f"{MID}.ban", f"{MID}.s14", f"{MID}.s15", f"{MID}.s16"])
    print(json.dumps(rv.score(D), indent=1))


def triggers():
    data = rv.rows()
    per = rv.verdicts(D)
    ids = [p["id"] for p in per if not p["usable"]]
    unchanged = [p["id"] for p in per if not p["usable"] and p["unchanged"]]
    full = len(ids)
    ids = sorted(random.Random(CAP_SEED).sample(ids, CAP)) if full > CAP and "--cap" in sys.argv else ids
    out = {"passages": len(data), "default_usable": sum(p["usable"] for p in per) / len(per), "triggers_total": full,
           "triggers_used": len(ids), "subsampled": len(ids) < full, "unchanged_lt10": len(unchanged),
           "by_slice": {s: sum(p["slice"] == s for p in per if p["id"] in ids) for s in sorted({p["slice"] for p in per})}, "ids": ids}
    TRIGGERS.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print({k: v for k, v in out.items() if k != "ids"})


def trigger_ids():
    return json.loads(TRIGGERS.read_text(encoding="utf-8"))["ids"]


def decode(chunk=None):
    cfg = models()[HIGH]
    text = {r["id"]: r["text"] for r in rv.rows()}
    have = {s: loaded(s) for s in SEEDS}
    todo = [(i, s) for i in trigger_ids() for s in SEEDS if i not in have[s]][:chunk]

    def one(task):
        i, s = task
        began = time.perf_counter()
        out, backtracks = rv.ask_banned(post, cfg, text[i], sample={**SAMPLER, "seed": s})
        return {"id": i, "out": out, "s": time.perf_counter() - began, "backtracks": backtracks}, s
    if todo:
        with rv.serve(cfg["path"]) as post, ThreadPoolExecutor(4) as pool:
            for item, s in pool.map(one, todo):
                with open(sample_path(s), "a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
    left = sum(i not in loaded(s) for i in trigger_ids() for s in SEEDS)
    print(f"force samples: {len(trigger_ids()) * len(SEEDS) - left}/{len(trigger_ids()) * len(SEEDS)} done", flush=True)
    return left == 0


def score():
    data = {r["id"]: r for r in rv.rows()}
    ids = trigger_ids()
    runs = [loaded(s) for s in SEEDS]
    pairs = [(data[i]["text"], run[i]["out"]) for i in ids for run in runs]
    found = iter(rv.checks(pairs))
    picks, rows = {}, []
    for i in ids:
        outs = [run[i]["out"] for run in runs]
        cs = [next(found) for _ in outs]
        oks = [rv.usable(data[i]["text"], o, c) for o, c in zip(outs, cs)]
        got = shown(data[i]["text"], outs, oks)
        rows.append({"id": i, "slice": data[i]["slice"], "shown": got is not None, "seed_index": got[0] + 1 if got else None,
                     "usable_samples": sum(oks), "any_usable": any(oks)})
        if got:
            c = cs[got[0]]
            picks[i] = {"out": got[1], "seed": SEEDS[got[0]], "changed": rv.changed(data[i]["text"], got[1]), "style": c["style"],
                        "ai_tone": rv.ai_tone(data[i]["text"], got[1]), "s_sum": sum(run[i]["s"] for run in runs[:got[0] + 1])}
    PICKS.write_text(json.dumps(picks, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n, k = len(ids), len(picks)
    share = lambda sl: (sum(r["shown"] for r in rows if r["slice"] == sl), sum(r["slice"] == sl for r in rows))
    out = {"triggers": n, "shown": k, "a_shown_share": k / max(n, 1),
           "b_ai_tone_adds": sum(p["ai_tone"] for p in picks.values()) / max(k, 1),
           "mean_changed": statistics.mean(p["changed"] for p in picks.values()) if picks else None,
           "mean_style": statistics.mean(p["style"] for p in picks.values()) if picks else None,
           "any_usable_share": sum(r["any_usable"] for r in rows) / max(n, 1),
           "shown_by_slice": {sl: share(sl) for sl in sorted({r["slice"] for r in rows})},
           "samples_needed": {j: sum(r["seed_index"] == j for r in rows) for j in range(1, len(SEEDS) + 1)},
           "backtracks_total": sum(r.get("backtracks") or 0 for run in runs for i, r in run.items() if i in set(ids)),
           "decode_s_per_sample": statistics.mean(r["s"] for run in runs for i, r in run.items() if i in set(ids))}
    part("score", out)
    print(json.dumps(out, indent=1))
    return out


def latency(n=50):
    cfg = models()[HIGH]
    data = {r["id"]: r for r in rv.rows()}
    ids = trigger_ids()
    picked = random.Random(CAP_SEED).sample(ids, min(n, len(ids)))
    rows = []
    with rv.serve(cfg["path"], parallel=1) as post:
        rv.ask(post, cfg, data[picked[0]]["text"], rv.sampling(cfg, "first"))  # warm-up
        for i in picked:
            src, spent, tries, got = data[i]["text"], 0.0, 0, None
            for s in SEEDS:
                began = time.perf_counter()
                out, _ = rv.ask_banned(post, cfg, src, sample={**SAMPLER, "seed": s})
                spent += time.perf_counter() - began
                tries += 1
                ok = rv.usable(src, out, rv.checks([(src, out)])[0])  # gate time is not counted
                if shown(src, [out], [ok]):
                    got = out
                    break
            rows.append({"id": i, "s": spent, "tries": tries, "shown": got is not None, "words": len(src.split())})
            print(rows[-1], flush=True)
    secs = sorted(r["s"] for r in rows)
    out = {"passages": len(rows), "build": rv.server_build(), "slots": 1, "median_s_per_click": statistics.median(secs),
           "mean_s_per_click": statistics.mean(secs), "p90_s_per_click": secs[int(0.9 * (len(secs) - 1))],
           "median_s_per_100w": statistics.median(r["s"] / r["words"] * 100 for r in rows),
           "median_s_per_sample": statistics.median(r["s"] / r["tries"] for r in rows),
           "mean_tries": statistics.mean(r["tries"] for r in rows), "shown": sum(r["shown"] for r in rows), "rows": rows}
    part("latency", out)
    print({k: v for k, v in out.items() if k != "rows"})


def judge_build(seed=31, attention=4):
    from . import rv25
    data = {r["id"]: r for r in rv.rows()}
    picks = json.loads(PICKS.read_text(encoding="utf-8"))
    per = rv.verdicts(D)
    trig = set(trigger_ids())
    outs = rv.load(D)
    pool = sorted(p["id"] for p in per if p["usable"] and p["id"] not in trig and outs[p["id"]]["out"].strip() != data[p["id"]]["text"].strip())
    rng = random.Random(seed)
    controls = rng.sample(pool, len(picks))
    entries = [(i, p["out"], "force") for i, p in sorted(picks.items())] + [(i, outs[i]["out"], "control") for i in controls]
    srcs, rewrites = [data[i]["text"] for i, _, _ in entries], [o for _, o, _ in entries]
    scores, t = rv25.score(srcs, rewrites), rv25.threshold()
    items, amap, used = [], {}, set()

    def qid():
        q = "m%06d" % rng.randrange(10 ** 6)
        while q in used:
            q = "m%06d" % rng.randrange(10 ** 6)
        used.add(q)
        return q
    for (i, o, kind), sc in zip(entries, scores):
        q = qid()
        amap[q] = {"passage": i, "slice": data[i]["slice"], "rv25": sc, "flag": sc < t, "kind": kind}
        items.append({"qid": q, "original": data[i]["text"], "rewrite": o})
    rest = [i for i in sorted(data) if i not in {e[0] for e in entries}]
    rng.shuffle(rest)
    got_changed = got_same = 0
    for i in rest:  # attention items as rv25.real_build: a planted number/negation change -> "changed"; an exact copy -> "same"
        if got_changed < attention:
            out = rv25.perturb("number", data[i]["text"], rng) or rv25.perturb("negation", data[i]["text"], rng)
            if out:
                q = qid()
                amap[q] = {"attention": "changed"}
                items.append({"qid": q, "original": data[i]["text"], "rewrite": out})
                got_changed += 1
                continue
        if got_same < attention:
            q = qid()
            amap[q] = {"attention": "same"}
            items.append({"qid": q, "original": data[i]["text"], "rewrite": data[i]["text"]})
            got_same += 1
        if got_changed == got_same == attention:
            break
    rng.shuffle(items)
    JUDGE_FILE.write_text(json.dumps({"question": rv25.JUDGE_ASK, "items": items}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    JUDGE_MAP.write_text(json.dumps({"threshold": t, "items": amap}, indent=1) + "\n", encoding="utf-8")
    Path("data/rv/force-judge").mkdir(parents=True, exist_ok=True)
    print(f"{len(picks)} force + {len(controls)} control + {2 * attention} attention items -> {JUDGE_FILE} (map {JUDGE_MAP})")


def tally(paths):
    from . import rv25
    amap = json.loads(JUDGE_MAP.read_text(encoding="utf-8"))
    labels, judges, void, split = rv25.agreed(paths, amap)
    out = {"judges": len(judges), "void": void, "disagreed": split}
    for kind in ("force", "control"):
        qs = [q for q in labels if amap["items"][q]["kind"] == kind]
        slips = sum(labels[q] == "changed" for q in qs)
        out[kind] = {"labelled": len(qs), "slips": slips, "slip_rate": slips / max(1, len(qs))}
    out["c_pass"] = bool(len(judges) >= 2 and out["force"]["labelled"] and out["force"]["slip_rate"] <= 0.30)
    part("tally", out)
    print(json.dumps(out, indent=1))


def report():
    parts = json.loads(PARTS.read_text(encoding="utf-8"))
    trig = json.loads(TRIGGERS.read_text(encoding="utf-8"))
    out = {"trigger": {k: v for k, v in trig.items() if k != "ids"}, "rule": {"a_min_shown": 0.5, "b_max_ai_tone": 0.02, "c_max_slips": 0.30},
           **parts}
    sc = parts["score"]
    out["a_pass"], out["b_pass"] = sc["a_shown_share"] >= 0.5, sc["b_ai_tone_adds"] <= 0.02
    if "tally" in parts:
        out["c_pass"] = parts["tally"]["c_pass"]
        out["ships"] = bool(out["a_pass"] and out["b_pass"] and out["c_pass"])
    (rv.RUNS / "force-dev.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "latency"}, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else ""
    if cmd == "best4":
        best4()
    elif cmd == "triggers":
        triggers()
    elif cmd == "decode":
        sys.exit(0 if decode(int(a[1]) if len(a) > 1 else None) else 3)
    elif cmd == "score":
        score()
    elif cmd == "latency":
        latency(int(a[1]) if len(a) > 1 else 50)
    elif cmd == "judge-build":
        judge_build()
    elif cmd == "tally":
        tally(a[1:])
    elif cmd == "report":
        report()
    else:
        raise SystemExit(__doc__)
