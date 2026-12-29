"""Meaning guard: the release CLI's Checker on the app's model folders, before and after.

  run <label> <cli.exe> light|standard|thorough [set,...] [--from <base>]
                                                           the CLI's check on each set's texts; the raw suggestions are cached in
                                                           runs/meaning-guard.<label>.<tier>.<set>.<k>.json (chunks of 500, a stopped run resumes).
                                                           --from: only the texts the change can touch are checked (touched()), the rest
                                                           copied from <base>'s results
  score <before> <after> [tier ...]                         the scores of both labels side by side, with the frozen bars (runs/meaning-guard.table.json)
  cases <label> <cli.exe>                                   eval_sets/meaning-guard.jsonl through the CLI for the three tiers, and its bars
  effect <before> <after> [tier ...]                        what the change did, per set: suggestions held back and added, and whether they were
                                                           right (references: ERRANT's true and false positives on BEA dev and CoNLL, each row's
                                                           verdict on the everyday sets), in runs/meaning-guard.effect.json

Folders: Standard and Thorough = data/app-grammar-2026-12-11/standard (the app's folder, its large/ for Thorough); Light = data/onnx/light-lre1-ship
(int8 graphs served as model.onnx / easy.onnx, as the apps load it). Scoring as port_compare: BEA dev and CoNLL with the run-on flags left out (their
references never apply them), every other set with every suggestion applied. Dev sets only; no sealed set is read.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .ship import score_set

SETS = ("dev", "kinds-dev", "bea19-dev", "conll14", "voice", "casual", "casual-real-dev")
NOFLAGS = ("bea19-dev", "conll14")
RUNON = "This sentence runs long. A break could go here."
STANDARD = Path("data/app-grammar-2026-12-11/standard")
LIGHT = Path("data/onnx/light-lre1-ship")
CHUNK = 500
CASES = Path("eval_sets/meaning-guard.jsonl")
# The trap kinds that are bars. Since the guard was cut to negation only, the tense, insert, fragment and casual rows are kept
# in the set as a record: the old behaviour is expected there, so they are reported, not counted.
BAR_KINDS = ("negation", "ofoff")


def folder(tier, tmp):
    """The model folder the CLI reads, and its tier argument."""
    if tier != "light":
        return STANDARD, ["thorough"] if tier == "thorough" else []
    from nitpicky_model.test_correct_parity import link
    out = Path(tmp) / "light"
    if out.exists():
        return out, ["browser"]
    out.mkdir()
    for f in LIGHT.iterdir():
        if not f.name.endswith(".onnx"):
            link(f, out / f.name)
    link(LIGHT / "model.int8-heads.onnx", out / "model.onnx")
    link(LIGHT / "easy.int8.onnx", out / "easy.onnx")
    return out, ["browser"]


def check(binary, tier, texts, tmp, name="x"):
    """The CLI's check result ({suggestions, partial}) for each text, with the spelling-dialect fix off as every scoring run (port_compare.scoring_rules)."""
    from .port_compare import scoring_rules
    scoring_rules()
    where, args = folder(tier, tmp)
    steps, out = Path(tmp) / f"{name}.steps.json", Path(tmp) / f"{name}.out.json"
    steps.write_text(json.dumps([{"op": "check", "text": t} for t in texts]), encoding="utf-8")
    env = {**os.environ, "NITPICKY_THREADS": os.environ.get("NITPICKY_THREADS", "4")}
    subprocess.run([str(binary), "check", str(where), str(steps), str(out), *args], check=True, timeout=4 * 3600, env=env)
    return json.loads(out.read_text(encoding="utf-8"))


def cached(label, tier, name):
    from .port_compare import ship_texts
    texts = ship_texts(name)
    got = []
    for k in range(0, len(texts), CHUNK):
        p = Path(f"runs/meaning-guard.{label}.{tier}.{name}.{k // CHUNK}.json")
        if not p.exists():
            return texts, None
        got += json.loads(p.read_text(encoding="utf-8"))["results"]
    return texts, got


TEXT_STAGE = ("real-words", "cap1", "missing-words")  # the text stage's layers: the voice filters (and the guard) never see their edits


def touched(text, result):
    """Can the meaning guard or the new rules (negative misspellings, of -> off, g10's end mark) change this text's result? A sentence-stage
    suggestion the guard holds back, or a sentence a new rule fires on. Every other text's sentence stage hands the text stage the same text, so its result stays."""
    import re
    from nitpicky_model import rules_new
    from nitpicky_model.edits import formalizes, keeps_meaning
    held = lambda s, old: not keeps_meaning(text, s["start"], old, s["replacement"]) or formalizes(old, s["replacement"])
    if any(s.get("rule") not in TEXT_STAGE and held(s, text[s["start"]:s["end"]]) for s in result["suggestions"]):
        return True
    if re.search(r"(?i)\b(?:dosent|dosnt|doesent|didint|dident|havnt|arnt|wernt|dnt)\b", text) or rules_new.of_off_edits(text):
        return True
    # g10: a sentence after a stop that ends a line without a mark may now keep a new end mark
    from .easy_merge import TAIL
    return bool(re.search(r"[.!?][\"')\]]*\s+\S", text)) and any(re.search(r"\w\Z", ln[:TAIL.search(ln).start()]) for ln in text.split("\n") if ln.strip())


def run(label, binary, tier, names=SETS, base=None):
    import shutil
    from .port_compare import ship_texts
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "cli.exe"
        shutil.copy(binary, exe)  # a rebuild elsewhere can't change it mid-run
        for name in names:
            texts = ship_texts(name)
            for k in range(0, len(texts), CHUNK):
                p = Path(f"runs/meaning-guard.{label}.{tier}.{name}.{k // CHUNK}.json")
                if p.exists():
                    continue
                t0 = time.time()
                part = texts[k:k + CHUNK]
                b = Path(f"runs/meaning-guard.{base}.{tier}.{name}.{k // CHUNK}.json") if base else None
                if b and b.exists():
                    res = json.loads(b.read_text(encoding="utf-8"))["results"]
                    redo = [i for i, (t, r) in enumerate(zip(part, res)) if touched(t, r)]
                    for i, r in zip(redo, check(exe, tier, [part[i] for i in redo], tmp, name) if redo else []):
                        res[i] = r
                    print(label, tier, name, f"{len(redo)} of {len(part)} touched", flush=True)
                else:
                    res = check(exe, tier, part, tmp, name)
                p.write_text(json.dumps({"results": res, "seconds": round(time.time() - t0, 1)}), encoding="utf-8")
                print(label, tier, name, k + len(res), "of", len(texts), f"{time.time() - t0:.0f} s", flush=True)


def outputs(name, texts, results):
    from .everyday import apply
    drop = name in NOFLAGS
    return [apply(t, [s for s in r["suggestions"] if not (drop and s["reason"] == RUNON)]) for t, r in zip(texts, results)]


def flat(name, v):
    if name in ("dev", "kinds-dev"):
        return {"score": v["score"]}
    if name.startswith("casual-real-"):
        return {"changed %": v["all"]}
    return {"score": v}


# Fixed before any run: BEA dev, CoNLL, everyday dev and kinds-dev at least before - 0.3; changed % on voice, casual
# and casual-real-dev not higher than before (lower is better: these texts are the writer's style).
BAR_DROP = 0.3
HIGHER = ("dev", "kinds-dev", "bea19-dev", "conll14")


def bar(name, before, after):
    return round(after - before, 2) >= -BAR_DROP if name in HIGHER else after <= before  # the scores have two decimals: -0.30 is on the bar


def score(before, after, tiers=("light", "standard", "thorough")):
    table = {}
    for tier in tiers:
        for name in SETS:
            texts, a = cached(before, tier, name)
            _, b = cached(after, tier, name)
            if a is None or b is None:
                print(f"{tier} {name}: not run for both labels", flush=True)
                continue
            memo = {}
            va = flat(name, score_set(name, [(t, t) for t in texts], outputs(name, texts, a), memo))
            vb = flat(name, score_set(name, [(t, t) for t in texts], outputs(name, texts, b), memo))
            ((label, x),) = va.items()
            y = vb[label]
            changed = sum(oa != ob for oa, ob in zip(outputs(name, texts, a), outputs(name, texts, b)))
            ok = bar(name, x, y)
            table[f"{tier} {name}"] = {"label": label, "before": x, "after": y, "delta": round(y - x, 2), "texts that differ": changed, "bar": "PASS" if ok else "FAIL"}
            print(f"{tier:9s} {name:16s} {label:10s} before {x:7.2f} after {y:7.2f} delta {y - x:+.2f}  differ {changed:4d}  {'PASS' if ok else 'FAIL'}", flush=True)
    Path("runs/meaning-guard.table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    return table


def effect(before, after, tiers=("light", "standard", "thorough")):
    """Per tier and set, the suggestions of `before` that `after` doesn't make (held back) and the new ones, and what they were by the references:
    BEA dev and CoNLL by ERRANT (true positives lost = correct fixes held back, false positives gone = wrong fixes held back); everyday dev and
    kinds-dev by each row's verdict (a fixed row no longer fixed, a false alarm gone); casual-real dev has no references (texts changed)."""
    from .everyday import norm
    from .everyday_12b import bench_score
    from .github_typo import verdict
    from .pf import rows_of
    out = {}
    key = lambda e: (e["start"], e["end"], e["replacement"])
    for tier in tiers:
        for name in ("dev", "kinds-dev", "bea19-dev", "conll14", "casual-real-dev"):
            texts, a = cached(before, tier, name)
            _, b = cached(after, tier, name)
            if a is None or b is None:
                continue
            drop = lambda r: [e for e in r["suggestions"] if not (name in NOFLAGS and e["reason"] == RUNON)]
            held = sum(len({key(e) for e in drop(x)} - {key(e) for e in drop(y)}) for x, y in zip(a, b))
            new = sum(len({key(e) for e in drop(y)} - {key(e) for e in drop(x)}) for x, y in zip(a, b))
            oa, ob = outputs(name, texts, a), outputs(name, texts, b)
            row = {"held back": held, "added": new, "texts that differ": sum(x != y for x, y in zip(oa, ob))}
            if name in NOFLAGS:
                memo = {}
                fa, fb = bench_score(name, texts, oa, memo, full=True), bench_score(name, texts, ob, memo, full=True)
                row.update({"correct fixes lost (TP)": fa["tp"] - fb["tp"], "wrong fixes removed (FP)": fa["fp"] - fb["fp"],
                            "F0.5 before": round(fa["f0.5"] * 100, 2), "F0.5 after": round(fb["f0.5"] * 100, 2)})
            elif name in ("dev", "kinds-dev"):
                c = dict.fromkeys(("fixed lost", "fixed gained", "false alarms removed", "false alarms added", "wrong removed", "wrong added"), 0)
                for r, x, y in zip(rows_of(name), oa, ob):
                    if x == y:
                        continue
                    if r["text"] == r["fixed"]:
                        ax, ay = norm(x) != norm(r["text"]), norm(y) != norm(r["text"])
                        c["false alarms removed"] += ax and not ay
                        c["false alarms added"] += ay and not ax
                    else:
                        vx, vy = verdict(x, r["text"], r["fixed"]), verdict(y, r["text"], r["fixed"])
                        c["fixed lost"] += vx == "fixed" and vy != "fixed"
                        c["fixed gained"] += vy == "fixed" and vx != "fixed"
                        c["wrong removed"] += vx == "wrong" and vy != "wrong"
                        c["wrong added"] += vy == "wrong" and vx != "wrong"
                memo = {}
                sa = score_set(name, [(t, t) for t in texts], oa, memo)["score"]
                sb = score_set(name, [(t, t) for t in texts], ob, memo)["score"]
                row.update(c, **{"score before": sa, "score after": sb})
            else:
                row.update({"changed % before": round(100 * sum(norm(x) != norm(t) for t, x in zip(texts, oa)) / len(texts), 2),
                            "changed % after": round(100 * sum(norm(y) != norm(t) for t, y in zip(texts, ob)) / len(texts), 2)})
            out[f"{tier} {name}"] = row
            print(tier, name, json.dumps(row), flush=True)
    Path("runs/meaning-guard.effect.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def has(text, phrase):
    """`phrase` ("a|b": either) is in `text` exactly, not inside a longer word."""
    import re
    return any(re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", text) for p in phrase.split("|"))


def judge(row, output):
    """One case's verdict: negation flipped, keep phrases lost, want phrases missing."""
    from nitpicky_model.edits import negations
    return {"flip": negations(row["text"]) != negations(output), "lost": [k for k in row["keep"] if not has(output, k)],
            "missing": [w for w in row["want"] if not has(output, w)]}


def cases(label, binary, tiers=("light", "standard", "thorough")):
    """The set through the CLI per tier (runs/meaning-guard.cases.<label>.json) and its bars: no negation flip, no keep phrase lost on a trap
    of a BAR_KINDS kind, and the share of must-fix rows (kind "fix") fixed; the other traps are reported as a record. With a "before" label
    present, the must-fix rows fixed before that stay fixed."""
    rows = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    path = Path(f"runs/meaning-guard.cases.{label}.json")
    got = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    with tempfile.TemporaryDirectory() as tmp:
        for tier in tiers:
            if tier not in got:
                from .everyday import apply
                res = check(binary, tier, [r["text"] for r in rows], tmp, "cases")
                got[tier] = [apply(r["text"], x["suggestions"]) for r, x in zip(rows, res)]
                path.write_text(json.dumps(got, indent=1, ensure_ascii=False), encoding="utf-8")
    before = json.loads(Path("runs/meaning-guard.cases.before.json").read_text(encoding="utf-8")) if Path("runs/meaning-guard.cases.before.json").exists() else {}
    report = {}
    for tier in tiers:
        v = [judge(r, o) for r, o in zip(rows, got[tier])]
        traps = [(r, x) for r, x in zip(rows, v) if r["kind"] != "fix"]
        fix = [x for r, x in zip(rows, v) if r["kind"] == "fix"]
        kept = {k: sum(not x["lost"] for r, x in traps if r["kind"] == k) for k in sorted({r["kind"] for r, _ in traps})}
        of = {k: sum(r["kind"] == k for r, _ in traps) for k in kept}
        bars = [(r, x) for r, x in traps if r["kind"] in BAR_KINDS]
        t = {"negation flips": sum(x["flip"] for x in v), "traps kept": {k: f"{kept[k]} of {of[k]}" for k in kept if k in BAR_KINDS},
             "record only (old behaviour expected)": {k: f"{kept[k]} of {of[k]}" for k in kept if k not in BAR_KINDS},
             "trap wants met": f"{sum(not x['missing'] for r, x in bars if r['want'])} of {sum(bool(r['want']) for r, _ in bars)}",
             "must-fix fixed": f"{sum(not x['missing'] for x in fix)} of {len(fix)}",
             "failures": [{"id": r["id"], "out": o, **{k: x[k] for k in ("flip", "lost", "missing") if x[k]}}
                          for r, o, x in zip(rows, got[tier], v) if x["flip"] or (r["kind"] in BAR_KINDS + ("fix",) and (x["lost"] or x["missing"]))]}
        if tier in before and label != "before":
            was = [not judge(r, o)["missing"] for r, o in zip(rows, before[tier])]
            now = [not x["missing"] for x in v]
            held = [i for i, r in enumerate(rows) if r["kind"] == "fix" and was[i]]
            t["must-fix fixed before, still fixed"] = f"{sum(now[i] for i in held)} of {len(held)}"
        report[tier] = t
        print(tier, json.dumps({k: t[k] for k in t if k != "failures"}), flush=True)
        for f in t["failures"]:
            print("   ", json.dumps(f, ensure_ascii=False), flush=True)
    Path(f"runs/meaning-guard.cases.{label}.report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv):
    cmd = argv[0]
    if cmd == "run":
        base = argv[argv.index("--from") + 1] if "--from" in argv else None
        rest = [a for a in argv[4:] if a not in ("--from", base)]
        run(argv[1], Path(argv[2]), argv[3], rest[0].split(",") if rest else SETS, base)
    elif cmd == "score":
        score(argv[1], argv[2], *(argv[3:] and [tuple(argv[3:])]))
    elif cmd == "effect":
        effect(argv[1], argv[2], *(argv[3:] and [tuple(argv[3:])]))
    elif cmd == "cases":
        cases(argv[1], Path(argv[2]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
