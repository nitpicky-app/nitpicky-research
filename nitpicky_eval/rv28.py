"""RV28 instruction mode: the run (R28 trained one epoch + dev decodes), dev scoring and the blind slip judge file.

  python -m nitpicky_data.rv28 mix                   the training mix -> data/rv/rv28/mix/ (first)
  python -m nitpicky_eval.rv28 push-data             private dataset your-name/nitpicky-rv28 (code, mix, RV1 dev, RV28 dev; never a test half)
  python -m nitpicky_eval.rv28 push [MIN]            kernel your-name/nitpicky-rv28-train (MIN: training-minutes guard, default 240)
  python -m nitpicky_eval.rv28 status | fetch        fetch -> data/rv/rv28/train-out
  python -m nitpicky_eval.rv28 score [FOLDER]        dev scoring: default guard + per-instruction table -> runs/rv/rv28-dev.json
  python -m nitpicky_eval.rv28 judge-build           data/rv/rv28-real.json + rv28-real-map.json (seed 28, 8 attention items)
  python -m nitpicky_eval.rv28 tally ANS.json ...    rule (3), the slip rates -> runs/rv/rv28-slips.json
  python -m nitpicky_eval.rv28 test                  self-check
"""
import contextlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

from . import rv, rvt
from .rewrite import NEARLY_UNCHANGED, passes

rv.CACHE = rv.RUNS / "checks.rv28.jsonl"  # its own cache, seeded from RV26's (A-mid's two GPUss), so no two workers append to one file
if not rv.CACHE.exists() and (rv.RUNS / "checks.rv26.jsonl").exists():
    shutil.copyfile(rv.RUNS / "checks.rv26.jsonl", rv.CACHE)

ROOT = Path(__file__).resolve().parent.parent
WORK = Path("data/rv/rv28")
DATASET, KERNEL = "your-name/nitpicky-rv28", "your-name/nitpicky-rv28-train"
NEW, OLD = "R28", "AmidT4"
GATED = ("shorter", "simpler", "split", "flow")  # The instructions with a verdict; formal / casual are parked
PARKED = ("formal", "casual")
TASK_MIN = {"shorter": 0.70, "split": 0.70, "flow": 0.70, "simpler": 0.50, "formal": 0.50, "casual": 0.50}  # pass rule (1)
USABLE_DROP, SLIP_MARGIN, NONINFERIOR = 0.10, 0.05, -0.02  # rule (2): at most 10 points below "clearer"; (3): +5 points; default guard
JUDGE_FILE, JUDGE_MAP, JUDGE_DIR = Path("data/rv/rv28-real.json"), Path("data/rv/rv28-real-map.json"), Path("data/rv/rv28-judge")


def launch(*args):
    from training.launch_push import launch as k
    return k(*args)


def push_data():
    folder = ROOT / "data/job-push/rv28-data"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for code in ("remote_llm.py", "run_state.py", "remote_rvtrain.py", "dpo_core.py"):
        shutil.copy(ROOT / "training" / code, folder)
    shutil.copy(ROOT / "data/rv/dev.jsonl", folder / "dev.jsonl")  # RV1 dev half; the test half never leaves the test machine
    shutil.copy(ROOT / WORK / "dev.jsonl", folder / "rv28dev.jsonl")  # RV28 dev half only
    for split in ("train", "dev"):
        shutil.copy(ROOT / WORK / f"mix/rv28.{split}.jsonl", folder)
    (folder / "dataset-metadata.json").write_text(json.dumps({"title": "nitpicky rv28", "id": DATASET, "licenses": [{"name": "other"}]}),
                                                  encoding="utf-8")
    if launch("datasets", "status", DATASET) == 0:
        return launch("datasets", "version", "-p", str(folder), "-m", "rv28", "--dir-mode", "tar", "-q")
    return launch("datasets", "create", "-p", str(folder), "--dir-mode", "tar", "-q")


def push(minutes="240"):
    folder = ROOT / "data/job-push" / KERNEL.split("/")[1]
    folder.mkdir(parents=True, exist_ok=True)
    script = (ROOT / "training/job_rv28.py").read_text(encoding="utf-8")
    (folder / "job_rv28.py").write_text(script.replace("__MINUTES__", minutes), encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": KERNEL, "title": KERNEL.split("/")[1], "code_file": "job_rv28.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": []}, indent=1), encoding="utf-8")
    return launch("kernels", "push", "-p", str(folder))


def fetch():
    out = ROOT / WORK / "train-out"
    out.mkdir(parents=True, exist_ok=True)
    return launch("kernels", "output", KERNEL, "-p", str(out))


# ---------------------------------------------------------------- dev scoring

@contextlib.contextmanager
def gate_for(instruction):
    """The length floor of the product gate drops from 0.7 to 0.5 for "shorter" (training/gates reads it at call time)."""
    from training import gates
    old = gates.MIN_LENGTH
    gates.MIN_LENGTH = 0.5 if instruction == "shorter" else old
    try:
        yield
    finally:
        gates.MIN_LENGTH = old


def usable_for(instruction, src, out, c):
    """gate rv1 (rv.usable) under the instruction's gate; parked formal / casual: style bar 0.65, as pre-registered (the register
    drift they ask for is not in rv.usable)."""
    from . import rw1
    with gate_for(instruction):
        if instruction in PARKED:
            return bool(passes(src, out) and not rw1.TEMPLATE_TAG.search(out) and rv.meaning_ok(c) and c["style"] >= 0.65 and c["grammar_added"] <= 0)
        return bool(rv.usable(src, out, c))


def shown(instruction, rows, first, again):
    """The one-retry system under the instruction's gate (rv.retry1's rule): the retry where the first try fails rewrite.passes and it passes."""
    out = {}
    with gate_for(instruction):
        for r in rows:
            a, b = first[r["id"]], again[r["id"]]
            if passes(r["text"], a["out"]):
                out[r["id"]] = {"out": a["out"], "tries": 1, "s": a.get("s_gpu") or 0.0}
            else:
                out[r["id"]] = {"out": b["out"] if passes(r["text"], b["out"]) else a["out"], "tries": 2,
                                "s": (a.get("s_gpu") or 0.0) + (b.get("s_gpu") or 0.0)}
    return out


def read_run(folder, mode, key):
    path = Path(folder) / f"{NEW}.{mode}.{key}.rv28.jsonl"
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def guard(folder):
    """R28 vs A-mid by RV26's rule (1). The baseline is A-mid decoded in the SAME session as R28 (AmidV: the GPU run's
    "Amid" files renamed on fetch, like with like: same GPU, dtype and code) when the folder has it, else the
    T4 decodes of RV26 (AmidT4); with both available the T4 comparison is reported too (guard_t4)."""
    folder = Path(folder)
    rvt.imp(folder, NEW)
    new = rv.verdicts(f"rvt-{NEW}.retry1")
    out = {}
    for tag, old_name in (("same_session", "AmidV"), ("t4", OLD)):
        if old_name == "AmidV":
            if not (folder / "AmidV.first.dev.jsonl").exists():
                continue
            rvt.imp(folder, "AmidV")
        try:
            old = rv.verdicts(f"rvt-{old_name}.retry1")
        except FileNotFoundError:
            continue
        d = rv.decide(new, old)
        d["pass_noninferior"] = bool(d["delta"] >= NONINFERIOR - 1e-9 and all(d["guards"].values()))
        for k, per in (("new", new), ("old", old)):
            s = rv.summary(per)
            d[k].update({x: s[x] for x in ("mean_changed", "unchanged", "unchanged_clear", "drift")})
        out[tag] = d
    main = out.get("same_session") or out["t4"]
    return {**main, "baseline": "same_session" if "same_session" in out else "t4", "both": out}


def mean(items, key):
    return sum(x[key] for x in items) / len(items)


def table(rows, folder, limit=None):
    """Per instruction: the paired one-retry systems ("ins" = its own instruction, "clr" = default) on the passages of dev."""
    from nitpicky_data.rv28 import task_ok

    from .rv_register import formality
    by = {}
    for r in rows:
        by.setdefault(r["instruction"], []).append(r)
    out, per_passage = {}, {}
    for instruction, part in by.items():
        part = part[:limit]
        runs = {m: shown(instruction if m == "ins" else "clearer", part, read_run(folder, m, "first"), read_run(folder, m, "s14")) for m in ("ins", "clr")}
        pairs = [(r["text"], runs[m][r["id"]]["out"]) for m in runs for r in part]
        found = dict(zip(pairs, rv.checks(pairs)))
        fscore = None
        if instruction in PARKED:
            texts = list({t for p in pairs for t in p})
            fscore = dict(zip(texts, formality(texts)))
        recs = {m: [] for m in runs}
        for m in runs:
            for r in part:
                o = runs[m][r["id"]]
                c = found[(r["text"], o["out"])]
                task = bool(o["out"].strip()) and task_ok(instruction, r["text"], o["out"], (fscore[r["text"]], fscore[o["out"]]) if fscore else None)
                ch = rv.changed(r["text"], o["out"])
                recs[m].append({"id": r["id"], "usable": usable_for(instruction if m == "ins" else "clearer", r["text"], o["out"], c), "task": task,
                                "changed": ch, "unchanged": ch < NEARLY_UNCHANGED, "style": c["style"], "tries": o["tries"], "s": o["s"], "out": o["out"]})
        per_passage[instruction] = recs
        n = len(part)
        ui, uc = [x["usable"] for x in recs["ins"]], [x["usable"] for x in recs["clr"]]
        delta, lo, hi = rv.paired_delta(ui, uc)
        b, c_ = sum(x and not y for x, y in zip(ui, uc)), sum(y and not x for x, y in zip(ui, uc))
        usable_ins = [x for x in recs["ins"] if x["usable"]]
        row = {"n": n, "task_pass": mean(recs["ins"], "task"), "task_pass_clearer": mean(recs["clr"], "task"),
               "task_among_usable": sum(x["task"] for x in usable_ins) / max(len(usable_ins), 1),
               "usable": mean(recs["ins"], "usable"), "usable_clearer": mean(recs["clr"], "usable"), "delta_usable": delta, "delta_ci": [lo, hi],
               "ins_only": b, "clr_only": c_, "mcnemar_p": rv.mcnemar_p(b, c_),
               "mean_changed": mean(recs["ins"], "changed"), "mean_changed_clearer": mean(recs["clr"], "changed"),
               "unchanged": mean(recs["ins"], "unchanged"), "unchanged_clearer": mean(recs["clr"], "unchanged"),
               "style": mean(recs["ins"], "style"), "style_clearer": mean(recs["clr"], "style"),
               "s_per_passage": mean(recs["ins"], "s"), "tries2": mean(recs["ins"], "tries") - 1, "parked": instruction in PARKED}
        if instruction in TASK_MIN:
            row["rule1_task"] = bool(row["task_pass"] >= TASK_MIN[instruction] - 1e-9)
            row["rule2_usable"] = bool(delta >= -USABLE_DROP - 1e-9)
        out[instruction] = row
    return out, per_passage


def score(folder=None, limit=None):
    folder = Path(folder or WORK / "train-out")
    rows = [json.loads(l) for l in (WORK / "dev.jsonl").read_text(encoding="utf-8").splitlines()]
    out = {"default_guard": guard(folder) if (folder / f"{NEW}.first.dev.jsonl").exists() else None}
    out["instructions"], per = table(rows, folder, limit)
    (rv.RUNS / "rv28-dev-per.json").write_text(json.dumps(per, ensure_ascii=False) + "\n", encoding="utf-8")  # the judge file reads it
    pooled = [x for i in ("clearer", *GATED) for x in per[i]["clr"]]
    out["clearer_pooled_usable"] = sum(x["usable"] for x in pooled) / len(pooled)
    (rv.RUNS / "rv28-dev.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- the blind slip judge file and its tally

def judge_build(seed=28, attention=4):
    """RV28 rule (3): every usable output that differs from the input, from the four gated instructions' own runs and every
    "clearer" run (the five non-parked instructions' passages), in one file, mixed, no system names. A rewrite both runs wrote the same
    way is one item. Attention items (4 planted "changed", 4 exact copies "same") come from the parked formal / casual passages, which are
    not judged."""
    from . import rv25
    data = {r["id"]: r for r in map(json.loads, (WORK / "dev.jsonl").read_text(encoding="utf-8").splitlines())}
    per = json.loads((rv.RUNS / "rv28-dev-per.json").read_text(encoding="utf-8"))
    found = {}  # (passage, rewrite text) -> {"instruction", "modes"}
    for instruction in ("clearer", *GATED):
        for mode, recs in per[instruction].items():
            for x in recs:
                if instruction == "clearer" and mode == "ins":
                    continue  # the same run as "clr"
                if x["usable"] and x["out"].strip() != data[x["id"]]["text"].strip():
                    found.setdefault((x["id"], x["out"]), {"instruction": instruction, "modes": []})["modes"].append(mode)
    rng = random.Random(seed)
    keys = sorted(found)
    rng.shuffle(keys)
    ours, t = rv25.score([data[i]["text"] for i, _ in keys], [o for _, o in keys]), rv25.threshold()
    items, amap, used = [], {}, set()

    def qid():
        q = "m%06d" % rng.randrange(10 ** 6)
        while q in used:
            q = "m%06d" % rng.randrange(10 ** 6)
        used.add(q)
        return q
    for (i, o), sc in zip(keys, ours):
        q = qid()
        amap[q] = {"passage": i, **found[(i, o)], "slice": data[i]["source"], "rv25": sc, "flag": sc < t}
        items.append({"qid": q, "original": data[i]["text"], "rewrite": o})
    rest = sorted(i for i, r in data.items() if r["instruction"] in PARKED)
    rng.shuffle(rest)
    got_changed = got_same = 0
    for i in rest:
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
    JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    count = Counter(v["instruction"] for v in amap.values() if "instruction" in v)
    print(f"{len(keys)} real + {2 * attention} attention items -> {JUDGE_FILE} (map {JUDGE_MAP}); items by instruction {dict(count)}; "
          f"{sum(len(v['modes']) == 2 for v in amap.values() if 'modes' in v)} shared by both runs")


def rates(labels, amap):
    """{instruction: (slips, n)} for each instruction's own run ("ins") and "clearer" pooled over every passage ("clr"): an item
    counts for every mode it carries."""
    out = {}
    for q, v in labels.items():
        m = amap["items"][q]
        for mode in m["modes"]:
            key = "clearer_pooled" if mode == "clr" else m["instruction"]
            a, b = out.get(key, (0, 0))
            out[key] = (a + (v == "changed"), b + 1)
    return out


def tally(paths):
    from . import rv25
    amap = json.loads(JUDGE_MAP.read_text(encoding="utf-8"))
    labels, judges, void, split = rv25.agreed(paths, amap)
    got = rates(labels, amap)
    base = got.get("clearer_pooled", (0, 0))
    report = {"judges": len(judges), "void": void, "labelled": len(labels), "disagreed": split,
              "clearer_pooled": {"slips": base[0], "n": base[1], "rate": base[0] / max(base[1], 1)}}
    for instruction in GATED:
        x, n = got.get(instruction, (0, 0))
        rate = x / max(n, 1)
        report[instruction] = {"slips": x, "n": n, "rate": rate,
                               "rule3_pass": bool(len(judges) >= 2 and n and rate <= report["clearer_pooled"]["rate"] + SLIP_MARGIN + 1e-9)}
    (rv.RUNS / "rv28-slips.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return report


def test():
    amap = {"items": {"a": {"instruction": "split", "modes": ["ins"]}, "b": {"instruction": "split", "modes": ["ins", "clr"]},
                      "c": {"instruction": "flow", "modes": ["clr"]}, "d": {"instruction": "flow", "modes": ["ins"]}}}
    got = rates({"a": "changed", "b": "same", "c": "same", "d": "changed"}, amap)
    assert got == {"split": (1, 2), "clearer_pooled": (0, 2), "flow": (1, 1)}, got
    from training import gates
    old = gates.MIN_LENGTH
    with gate_for("shorter"):
        assert gates.MIN_LENGTH == 0.5
    assert gates.MIN_LENGTH == old
    src = "The committee decided, after a very long and rather tedious discussion, to postpone the vote until next week."
    first = {"p": {"out": src}}
    again = {"p": {"out": "The committee delayed the vote to next week after a long, tedious discussion."}}
    got = shown("clearer", [{"id": "p", "text": src}], first, again)
    assert got["p"]["tries"] == 2 and got["p"]["out"] == again["p"]["out"], got
    print("ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else ""
    if cmd == "push-data":
        sys.exit(push_data())
    elif cmd == "push":
        sys.exit(push(*a[1:2]))
    elif cmd == "status":
        sys.exit(launch("kernels", "status", KERNEL))
    elif cmd == "fetch":
        sys.exit(fetch())
    elif cmd == "score":
        score(*a[1:2])
    elif cmd == "judge-build":
        judge_build()
    elif cmd == "tally":
        tally(a[1:])
    elif cmd == "test":
        test()
    else:
        raise SystemExit(__doc__)
