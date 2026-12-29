"""Standard's main tagger retrained with the 12B's fixes of native Stack Exchange sentences as extra rows (a copy of
mw2_score.py), scored by NT1's pass rule (MW2's without the kinds clause; kinds-dev is reported only).

Reference = the consolidated Standard tier (consolidate.py, tier std: everyday_t6.adopted(), + MLM everyday_mlm.ADOPTED); NT1 = the
same tier with only the main model replaced (context model = NT1; HD1's heads on SE2's encoder, their caches shared: they read the
input sentences). Both arms' outputs are made here by the same code (runs/nt1-std.<arm>.<set>.json). MLM / detector passes: the
consolidation's caches read only, new ones in runs/nt1-mlm.json / runs/nt1-rw.json. Calls stay short (resumable).

uv run --extra models python -m nitpicky_eval.nt1_score fetch                 (after the kernel is COMPLETE)
uv run --extra models python -m nitpicky_eval.nt1_score prep <set> [seconds]   (NT1's main-tagger outputs on everyday sets)
uv run --extra models python -m nitpicky_eval.nt1_score std ref|NT1 <set>
uv run --extra models python -m nitpicky_eval.nt1_score mlm [seconds]
uv run --extra models python -m nitpicky_eval.nt1_score score                 (the rule -> runs/nt1-score.json)
uv run --extra models python -m nitpicky_eval.nt1_score test                  (once, only after ADOPTED)
"""
import json
import shutil
import sys
import time
from pathlib import Path

from . import consolidate as c
from . import everyday_t6 as t6

ARM, TAG = "NT1", ".nt1"
PATH = t6.OUT / "debertabase-nt1-best"
EVERYDAY = ("dev", "casual-real-dev", "kinds-dev")
BENCH = ("bea19-dev", "conll14", "cweb-tune", "gmeg-wiki-dev", "voice", "casual")
SETS, TESTS = EVERYDAY + BENCH, ("test", "casual-real-test")
RULE_SETS = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev")
MLM_CACHE, RW_CACHE, RESULT = Path("runs/nt1-mlm.json"), Path("runs/nt1-rw.json"), Path("runs/nt1-score.json")


def out_path(arm, name):
    return Path(f"runs/nt1-std.{arm}.{name}.json")


def adopted():
    return RESULT.exists() and json.loads(RESULT.read_text(encoding="utf-8"))["verdict"] == "ADOPTED"


def rows_of(name):
    assert name not in TESTS or adopted(), "test halves only after an ADOPTED verdict"
    from .pf import rows_of as pf_rows
    return pf_rows(name)


def register():
    name = sorted(Path("runs").glob("gector-ft-debertabase-nt1-e*.cweb-tune.progress.jsonl"))[0].name.split(".")[0]
    t6.ARMS[ARM] = ((name, PATH), t6.G25, False)
    base = t6.tag_of
    t6.tag_of = lambda arm: TAG if arm == ARM else base(arm)
    return name


def prep(name, budget=150):
    """NT1's main-tagger outputs on the reference's sentence cut (se2_score.prep), then HD1's head caches under NT1's name."""
    from . import se2_score as s2
    assert name not in TESTS or adopted()
    s2.prep(name, float(budget), path=PATH, tag=TAG)
    for kind in ("soundalike", "possessive"):
        src, dst = (Path(f"runs/{kind}-cands.everyday-{name}{t}.hd1.json") for t in (".se2", TAG))
        if src.exists() and not dst.exists():
            shutil.copy(src, dst)


def fetch():
    """The kernel's output -> data/job-nt1-out; the kept checkpoint's parts checked against parts.sha256 and joined into
    PATH; every epoch's outputs into data/job-gector/out; the kept epoch imported and its benchmark files made (baselines
    --filter), as MW2's were."""
    import hashlib
    import subprocess

    from training.launch_push import launch
    out = Path("data/job-nt1-out")
    # only what scoring needs (the whole working folder is ~1 GB of training files); files already complete are skipped
    assert launch("kernels", "output", "your-name/nitpicky-nt1-student", "-p", str(out.resolve()), "-q",
                  "--file-pattern", r"(debertabase-nt1|KEPT|\.log$)") == 0
    kept = next(out.rglob("KEPT")).read_text().split()
    assert kept == ["debertabase-nt1-best"], kept
    src = next(out.rglob("debertabase-nt1-best"))
    sums = dict(reversed(l.split()) for l in (src / "parts.sha256").read_text().splitlines())
    parts = sorted(src.glob("model.safetensors.part*"))
    assert sorted(f.name for f in parts) == sorted(sums) and all(hashlib.sha256(f.read_bytes()).hexdigest() == sums[f.name] for f in parts)
    PATH.mkdir(parents=True, exist_ok=True)
    with open(PATH / "model.safetensors", "wb") as f:
        for part in parts:
            f.write(part.read_bytes())
    for f in src.iterdir():
        if not f.name.startswith("model.safetensors"):
            shutil.copy(f, PATH)
    import re
    log = " ".join(f.read_text(encoding="utf-8", errors="replace") for f in out.rglob("*.log"))
    for f in out.rglob("debertabase-nt1-e*.outputs.jsonl"):
        shutil.copy(f, t6.OUT)
    epoch = int(re.findall(r"debertabase-nt1: kept epoch (\d)", log)[-1])  # remote_gector's choice (best mean of cweb-tune, GMEG)
    print("kept epoch:", epoch, re.findall(r"debertabase-nt1-e\d: \S+ F0.5 [\d.]+", log))
    model = f"gector-ft-debertabase-nt1-e{epoch}"
    if not Path(f"runs/{model}.cweb-tune.progress.jsonl").exists():
        from .import_outputs import main as imp
        imp([str(t6.OUT / f"debertabase-nt1-e{epoch}.outputs.jsonl"), "--model", model])
    for bench in BENCH:
        if not Path(f"runs/{model}.{bench}.filtered.json").exists():
            subprocess.run([sys.executable, "-m", "nitpicky_eval.baselines", "--model", model, "--benchmark", bench, "--filter"], check=True)
    print("fetched:", PATH, model)


ARMS = ("ref", ARM, "ref-browser", f"{ARM}-browser")  # "-browser": consolidate's tier 'browser' (adopted(browser=True), no MLM)


def setup(arm):
    """consolidate.setup('std' / 'browser') with the arm's main model (also the context model the MLM's keep knob reads); label
    probabilities of a new context model go to their own file."""
    from . import everyday_flags as ef
    base = arm.removesuffix("-browser")
    if base == ARM:
        register()
    t6.ADOPTED_ARM = ARM if base == ARM else "SE2"
    main = t6.adopted(browser=arm.endswith("-browser"))
    ef.load_labels()
    ef.LABELS = Path(f"runs/consolidate-labels.{'se2' if base == 'ref' else 'nt1'}.json")
    c.load_labels(ef.LABELS)
    return main


def budget_stop(seconds):
    """A new context model's label probabilities take longer than one short call: after `seconds` save what is done and stop
    (exit 3); the next call starts from the saved labels."""
    import os
    import threading

    from nitpicky_model import spell
    from . import everyday_flags as ef

    def stop():
        for _ in range(5):
            try:
                ef.LABELS.write_text(json.dumps(dict(spell.LABEL_CACHE)), encoding="utf-8")
                break
            except RuntimeError:  # the dict changed while copied
                continue
        print(f"budget spent: {len(spell.LABEL_CACHE)} label entries saved; run again", flush=True)
        os._exit(3)
    t = threading.Timer(seconds, stop)
    t.daemon = True
    t.start()


def std(arm, name, budget=140):
    from nitpicky_model import spell
    from . import b1
    from . import everyday_flags as ef
    from .__main__ import read_lines
    from .easy_merge import BASE
    assert arm in ARMS and (name not in TESTS or adopted())
    t0, main = time.time(), setup(arm)
    n = len(spell.LABEL_CACHE)
    budget_stop(float(budget))
    if name in EVERYDAY + TESTS:
        p = ef.prepare(rows_of(name), name + (".se2" if arm.startswith("ref") else TAG))
        pairs = list(zip(p["texts"], ef.outputs(p)))
    else:
        inputs = read_lines(Path(f"runs/{BASE}.{name}.filtered.input.txt"))
        assert read_lines(Path(f"runs/{main}.{name}.filtered.input.txt")) == inputs, name
        pairs = list(zip(inputs, b1.tier_with(main, name, inputs)))
    ef.save_labels(n)
    out_path(arm, name).write_text(json.dumps(pairs), encoding="utf-8")
    print(f"{arm} {name}: {len(pairs)} outputs, {sum(a != b for a, b in pairs)} changed, {time.time() - t0:.0f} s, SP {sorted(spell.SP)}")


def pairs_of(arm, name):
    p = out_path(arm, name)
    return [tuple(x) for x in json.loads(p.read_text(encoding="utf-8"))] if p.exists() else None


def caches():
    return {**c.read(c.MLM_CACHE), **c.read(MLM_CACHE)}, {**c.read(c.RW_CACHE), **c.read(RW_CACHE)}


def needed():
    from . import everyday_mlm as m
    return {m.key(*p): p for arm in ("ref", ARM) for s in SETS + TESTS for p in pairs_of(arm, s) or ()}


def mlm(budget=150):
    """consolidate.mlm on the pairs neither cache holds; new passes saved in this harness's files."""
    from . import everyday_mlm as m
    want, (props, rw), t0 = needed(), caches(), time.time()
    mine_p, mine_r = c.read(MLM_CACHE), c.read(RW_CACHE)
    left = [k for k in want if k not in props]
    if left:
        m.mlm()[2].set_num_threads(6)
    for i, k in enumerate(left):
        if time.time() - t0 > float(budget):
            break
        src, out = want[k]
        props[k] = mine_p[k] = m.propose(out, *m.free_spans(src, out), has_caps=any(ch.isupper() for ch in out))
        if i % 100 == 99:
            MLM_CACHE.write_text(json.dumps(mine_p), encoding="utf-8")
    MLM_CACHE.write_text(json.dumps(mine_p), encoding="utf-8")
    todo = [k for k in want if k in props and k not in rw]
    if todo and time.time() - t0 < float(budget):
        m.rw_head()[2].set_num_threads(6)
    for k in todo:
        if time.time() - t0 > float(budget):
            break
        spans = [(it["s"], it["e"]) for it in props[k]["real"] if it["cls"] == "real" and it["cands"]]
        rw[k] = mine_r[k] = {f"{s},{e}": p for (s, e), p in m.rw_probs(want[k][1], spans).items()} if spans else {}
    RW_CACHE.write_text(json.dumps(mine_r), encoding="utf-8")
    print(f"MLM {sum(k not in props for k in want)} left, detector {sum(k not in rw for k in want)} left of {len(want)} ({time.time() - t0:.0f} s)")


PARTS = Path("runs/nt1-score-parts.json")  # finished (arm, set) scores, so a short call can resume


def scores(sets, budget=130, parts=PARTS):
    """{f"{arm} {layer}": {set: score}}, or None when the budget ran out first (saved; run again)."""
    from .pf import score as pf_score
    props, rw = caches()
    done = c.read(parts)
    t0, memo = time.time(), {}
    for arm in ("ref", ARM):
        todo = [n for n in sets if f"{arm}|{n}" not in done]
        if not todo:
            continue
        setup(arm)  # the MLM's keep knob (BF1) reads the arm's main model (consolidate.score does the same for std)
        for name in todo:
            if time.time() - t0 > budget:
                parts.write_text(json.dumps(done), encoding="utf-8")
                print(f"budget spent: {len(done)} (arm, set) scores saved; run again", flush=True)
                return None
            ps, pb = pairs_of(arm, name), pairs_of(f"{arm}-browser", name)
            assert ps is not None and pb is not None, f"run std {arm} / {arm}-browser {name}"
            # CAP1 : consolidate.final's sentence-start capitals as the last step on every layer, both arms
            line = {"browser": pf_score(name, pb, c.final("browser", pb, [o for _, o in pb]), memo)}
            layers = {"standard": [o for _, o in ps], "+mlm": c.with_mlm(ps, props, rw)}
            if c.COMMAS:  # the consolidated default: CS2's comma-splice pass after the MLM
                from .cs2 import apply
                layers["+mlm+commas"] = apply(layers["+mlm"])
            line |= {layer: pf_score(name, ps, c.final("std", ps, outs), memo) for layer, outs in layers.items()}
            done[f"{arm}|{name}"] = line
            parts.write_text(json.dumps(done), encoding="utf-8")
            print(f"{arm} {name} scored ({time.time() - t0:.0f} s)", flush=True)
    res = {}
    for key, line in done.items():
        arm, name = key.split("|")
        if name in sets:
            for layer, v in line.items():
                res.setdefault(f"{arm} {layer}", {})[name] = v
    return res


def judged():
    """The rule's 'Standard + MLM' = the latest consolidated default desktop stack at scoring time."""
    return "+mlm+commas" if c.COMMAS else "+mlm"


def score():
    res = scores(SETS)
    if res is None:
        return
    for v in res.values():
        v["mean"] = round(sum(v[b] for b in RULE_SETS) / 3, 2)
    layer = judged()
    a, b = res[f"ref {layer}"], res[f"{ARM} {layer}"]
    checks = {"dev +0.5": b["dev"]["score"] >= a["dev"]["score"] + 0.5 - 1e-9,
              "mean -0.5": b["mean"] >= a["mean"] - 0.5 - 1e-9,
              "bea -1.0": b["bea19-dev"] >= a["bea19-dev"] - 1.0 - 1e-9, "conll -1.0": b["conll14"] >= a["conll14"] - 1.0 - 1e-9,
              "casual-real +1.0": b["casual-real-dev"]["all"] <= a["casual-real-dev"]["all"] + 1.0 + 1e-9,
              "fiction <= 5": b["voice"] <= 5.0 + 1e-9, "casual <= 5": b["casual"] <= 5.0 + 1e-9}
    verdict = "ADOPTED" if all(checks.values()) else "NOT ADOPTED"
    for k, v in res.items():
        print(k, json.dumps({n: (x["score"] if n in ("dev", "kinds-dev") else x) for n, x in v.items()}))
    print(f"NT1 rule on '{layer}':", checks, "->", verdict)
    RESULT.write_text(json.dumps({"config": t6.CONFIG, "judged_layer": layer, "commas": c.COMMAS, "scores": res, "checks": checks, "verdict": verdict}, indent=1), encoding="utf-8")


def test():
    path = Path("runs/nt1-test.json")
    assert adopted() and not path.exists(), "once, after an ADOPTED verdict"
    res = scores(TESTS, parts=Path("runs/nt1-test-parts.json"))
    if res is None:
        return
    print(json.dumps(res, indent=1))
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"fetch": fetch, "prep": prep, "std": std, "mlm": mlm, "score": score, "test": test}[sys.argv[1]](*sys.argv[2:])
