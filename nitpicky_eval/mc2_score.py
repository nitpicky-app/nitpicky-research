"""MC2 (delete-and-restore retrain), scored by its pass rule. A copy of nt1_score.py.

Reference = Standard as MC1 left it = the BF1 + CAP1 tier (everyday_t6.adopted() holds BF1, CAP1 and the MLM's keep 0.98 by default):
SE2 main + HD1 heads + SP1 + MLM (RWD1) + commas + CAP1. MC2 = the same tier with only the main model replaced (context model = MC2; the
heads read SE2's encoder, their caches are shared: they read the input sentences). Both arms are made here by the same code
(runs/mc2-std.<arm>.<set>.json), and the reference must reproduce everyday dev 57.08, kinds-dev missing 3.17, real-word 29.37.
DEV SETS ONLY: no test half is read (SETS has none; `rows_of` refuses them). Calls stay short (resumable).

uv run --extra models python -m nitpicky_eval.mc2_score fetch                 (after the GPU run: import the kept epoch's outputs)
uv run --extra models python -m nitpicky_eval.mc2_score prep <set> [seconds]   (MC2's main-tagger outputs on everyday sets)
uv run --extra models python -m nitpicky_eval.mc2_score std ref|MC2 <set>
uv run --extra models python -m nitpicky_eval.mc2_score mlm [seconds]
uv run --extra models python -m nitpicky_eval.mc2_score score                 (the rule -> runs/mc2-score.json)
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

from . import consolidate as c
from . import everyday_t6 as t6

# MC2_VARIANT=b scores MC2b (the stage-2 chain without stage 3): same code, the arm and every file of its own; the
# reference's files and the MLM / detector caches (keyed by sentence pair) are shared with MC2.
NAME = os.environ.get("MC2_NAME") or "mc2" + os.environ.get("MC2_VARIANT", "")  # MC2_NAME=mc9: MC9 arm T
ARM, TAG = NAME.upper(), "." + NAME
PATH = t6.OUT / f"{NAME}-best"  # training/launch_generate.py --gector-train copies the kept job here
EVERYDAY = ("dev", "casual-real-dev", "kinds-dev")
BENCH = ("bea19-dev", "conll14", "cweb-tune", "gmeg-wiki-dev", "voice", "casual")
SETS, TESTS = EVERYDAY + BENCH, ("test", "casual-real-test")  # TESTS are only here to be refused
RULE_SETS = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev")
MLM_CACHE, RW_CACHE, RESULT = Path("runs/mc2-mlm.json"), Path("runs/mc2-rw.json"), Path(f"runs/{NAME}-score.json")


def out_path(arm, name):
    return Path(f"runs/mc2-std.{arm}.{name}.json")


def rows_of(name):
    assert name not in TESTS, "dev sets only: no test half is read"
    from .pf import rows_of as pf_rows
    return pf_rows(name)


def register():
    name = sorted(Path("runs").glob(f"gector-ft-debertabase-{NAME}-e*.cweb-tune.progress.jsonl"))[0].name.split(".")[0]
    t6.ARMS[ARM] = ((name, PATH), t6.G25, False)
    base = t6.tag_of
    t6.tag_of = lambda arm: TAG if arm == ARM else base(arm)
    return name


def prep(name, budget=150):
    """MC2's main-tagger outputs on the reference's sentence cut (se2_score.prep), then HD1's head caches under MC2's name."""
    from . import se2_score as s2
    assert name not in TESTS
    s2.prep(name, float(budget), path=PATH, tag=TAG)
    for kind in ("soundalike", "possessive"):
        src, dst = (Path(f"runs/{kind}-cands.everyday-{name}{t}.hd1.json") for t in (".se2", TAG))
        if src.exists() and not dst.exists():
            shutil.copy(src, dst)


def fetch():
    """The GPU run's outputs (data/job-gector/out: mc2-e<n>.outputs.jsonl, gen.log, mc2-best/, already joined and hash-checked by
    launch_generate) -> the kept epoch imported as model gector-ft-debertabase-mc2-e<n>, its benchmark files made (baselines --filter)."""
    import re
    import subprocess
    assert (PATH / "model.safetensors").exists(), PATH
    log = (t6.OUT / "gen.log").read_text(encoding="utf-8", errors="replace")
    epoch = int(re.findall(NAME + r": kept epoch (\d)", log)[-1])  # remote_gector's choice (best mean of cweb-tune, GMEG-wiki dev)
    print("kept epoch:", epoch, re.findall(NAME + r"-e\d: \S+ F0.5 [\d.]+", log))
    model = f"gector-ft-debertabase-{NAME}-e{epoch}"
    if not Path(f"runs/{model}.cweb-tune.progress.jsonl").exists():
        from .import_outputs import main as imp
        imp([str(t6.OUT / f"{NAME}-e{epoch}.outputs.jsonl"), "--model", model])
    for bench in BENCH:
        if not Path(f"runs/{model}.{bench}.filtered.json").exists():
            subprocess.run([sys.executable, "-m", "nitpicky_eval.baselines", "--model", model, "--benchmark", bench, "--filter"], check=True)
    print("fetched:", PATH, model)


ARMS = ("ref", ARM)  # the browser tier is not part of the MC2 rule


def setup(arm):
    """consolidate.setup('std' / 'browser') with the arm's main model (also the context model the MLM's keep knob reads); label
    probabilities of a new context model go to their own file."""
    from . import everyday_flags as ef
    base = arm.removesuffix("-browser")
    if base == ARM:
        register()
    t6.ADOPTED_ARM = ARM if base == ARM else "SE2"
    main = t6.adopted(browser=arm.endswith("-browser"))
    from nitpicky_model import spell
    ef.load_labels()
    if base == ARM:
        spell.LABEL_CACHE.clear()  # ef.load_labels() just loaded the OLD context model's (G8) probabilities: wrong for a new context model
    ef.LABELS = Path(f"runs/consolidate-labels.{'se2' if base == 'ref' else NAME}.json")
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


def labels(batch=32, seconds=500):
    """Batch-fill the MC2 context model's label probabilities (spell.label_probs, one sentence at a time, takes ~1 s a sentence on the
    laptop CPU: the ~16,000 sentences the reference's cache holds would be over 4 hours, the 3-hour rule's limit) for exactly the sentences
    SE2's cache holds, in padded batches of `batch` sorted by length. Same top-64 softmax as label_probs; padding is masked, so values
    differ from the one-sentence pass only by float noise. Saved in runs/consolidate-labels.mc2.json; resumable."""
    from nitpicky_model import spell
    setup(ARM)
    t0 = time.time()
    want = list(c.read(Path("runs/consolidate-labels.se2.json")))
    todo = sorted((x for x in want if x not in spell.LABEL_CACHE), key=len)
    tagger, cfg = spell.context_model(), spell.context_model().config
    torch = tagger.torch
    torch.set_num_threads(8)
    done = 0
    for i in range(0, len(todo), int(batch)):
        if time.time() - t0 > float(seconds):
            break
        chunk = todo[i:i + int(batch)]
        words = [[list(w) for w in tagger.words(x)] for x in chunk]
        enc = tagger.tok([["$START"] + [w[0] for w in ws] for ws in words], return_tensors="pt", max_length=cfg.max_length, padding="longest", truncation=True,
                         is_split_into_words=True, add_special_tokens=not cfg.is_official_model)
        with torch.no_grad():
            lab, _ = tagger.logits(enc["input_ids"], enc["attention_mask"])
            top = lab.softmax(-1).topk(64)
        for b, (x, ws) in enumerate(zip(chunk, words)):
            first = {}
            for j, w in enumerate(enc.word_ids(b)):
                if w is not None and w > 0 and w - 1 not in first:
                    first[w - 1] = {int(k): float(q) for q, k in zip(top.values[b, j], top.indices[b, j])}
            spell.LABEL_CACHE[x] = (ws, first)
        done += len(chunk)
    ef_labels = Path(f"runs/consolidate-labels.{NAME}.json")
    ef_labels.write_text(json.dumps(spell.LABEL_CACHE), encoding="utf-8")
    print(f"{done} sentences labelled this call, {sum(x not in spell.LABEL_CACHE for x in want)} of {len(want)} left ({time.time() - t0:.0f} s)")


def std(arm, name, budget=140):
    from nitpicky_model import spell
    from . import b1
    from . import everyday_flags as ef
    from .__main__ import read_lines
    from .easy_merge import BASE
    assert arm in ARMS and name not in TESTS
    t0, main = time.time(), setup(arm)
    n = len(spell.LABEL_CACHE)
    budget_stop(float(budget))
    if name in EVERYDAY:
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
    return {m.key(*p): p for arm in ("ref", ARM) for s in SETS for p in pairs_of(arm, s) or ()}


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


PARTS = Path("runs/mc2-score-parts.json")  # finished (arm, set) scores, so a short call can resume (shared with MC2: keys carry the arm, the reference's scores are reused)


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
            ps = pairs_of(arm, name)
            assert ps is not None, f"run std {arm} {name}"
            # CAP1 : consolidate.final's sentence-start capitals as the last step on every layer, both arms
            line = {}
            layers = {"standard": [o for _, o in ps], "+mlm": c.with_mlm(ps, props, rw)}
            if c.COMMAS:  # the consolidated default: CS2's comma-splice pass after the MLM
                from .cs2 import apply
                layers["+mlm+commas"] = apply(layers["+mlm"])
            finals = {layer: c.final("std", ps, outs) for layer, outs in layers.items()}
            line |= {layer: pf_score(name, ps, outs, memo) for layer, outs in finals.items()}
            Path(f"runs/mc2-final.{arm}.{name}.json").write_text(json.dumps(finals[judged()]), encoding="utf-8")  # item-level tests read these
            done[f"{arm}|{name}"] = line
            parts.write_text(json.dumps(done), encoding="utf-8")
            print(f"{arm} {name} scored ({time.time() - t0:.0f} s)", flush=True)
    res = {}
    for key, line in done.items():
        arm, name = key.split("|")
        if name in sets and arm in ("ref", ARM):
            for layer, v in line.items():
                res.setdefault(f"{arm} {layer}", {})[name] = v
    return res


def judged():
    """The rule's 'Standard + MLM' = the latest consolidated default desktop stack at scoring time."""
    return "+mlm+commas" if c.COMMAS else "+mlm"


KINDS = (("missing", "kinds-dev"), ("realword", "dev"))  # the pass rule's tests 1-4 per kind
CHECK_ONLY = (("missing", "dev"),)  # everyday dev's missing items: reported, not a test


def tests(kind, name, arm=ARM, ref_arm="ref", p_bar=0.05):
    """The frozen tests 1-4 for one kind on one dev set, reference vs MC2, item by item (mc1.evaluate's arithmetic with no fitted setting)."""
    from .everyday_kinds import rule
    from .mc import fold_of, mcnemar
    from .mc1 import judge_one
    from .pf import rows_of
    rows = rows_of(name)
    outs = {a: json.loads(Path(f"runs/mc2-final.{a}.{name}.json").read_text(encoding="utf-8")) for a in (ref_arm, arm)}

    def stat(arm, fold=None):
        st = {"fixed": set(), "alarm": set(), "n": 0, "m": 0}
        for r, o in zip(rows, outs[arm]):
            if r["kind"] != kind or (fold is not None and fold_of(r) != fold):
                continue
            err = r["text"] != r["fixed"]
            st["n" if err else "m"] += 1
            if judge_one(o, r["text"], r["fixed"]):
                st["fixed" if err else "alarm"].add(r["id"])
        return st
    pct = lambda st: (100 * len(st["fixed"]) / st["n"], 100 * len(st["alarm"]) / st["m"])
    ref, new = stat(ref_arm), stat(arm)
    (R0, A0), (R1, A1) = pct(ref), pct(new)
    b, c_ = len(new["fixed"] - ref["fixed"]), len(ref["fixed"] - new["fixed"])
    b2, c2 = len(new["alarm"] - ref["alarm"]), len(ref["alarm"] - new["alarm"])
    folds = [round(pct(stat(arm, f))[0] - pct(stat(ref_arm, f))[0], 2) for f in (0, 1)]
    gain = (R1 - A1) - (R0 - A0)
    passes, _, bar = rule(gain, ref["n"], ref["m"], b, c_, b2, c2)
    p = mcnemar(b, c_)
    t = {f"1 R gain >= 4.0 and McNemar p < {p_bar}": R1 - R0 >= 4.0 and p < p_bar, "2 matched precision (A <= A_ref + 0.5)": A1 <= A0 + 0.5,
         "3 both folds R gain >= 2.0": min(folds) >= 2.0, f"4 kind-score gain >= bar {bar:.2f}": bool(passes)}
    return {"set": name, "kind": kind, "R_ref": round(R0, 2), "R": round(R1, 2), "A_ref": round(A0, 2), "A": round(A1, 2), "R_gain": round(R1 - R0, 2),
            "kind_score_ref": round(R0 - A0, 2), "kind_score": round(R1 - A1, 2), "kind_gain": round(gain, 2), "newly_fixed": b, "newly_lost": c_,
            "p": round(p, 4), "new_alarms": b2, "restored_alarms": c2, "fold_R_gains": folds, "bar": round(bar, 2), "items": ref["n"], "twins": ref["m"],
            "tests": t, "pass": all(t.values())}


def score():
    res = scores(SETS)
    if res is None:
        return
    for v in res.values():
        v["mean"] = round(sum(v[b] for b in RULE_SETS) / 3, 2)
    layer = judged()
    a, b = res[f"ref {layer}"], res[f"{ARM} {layer}"]
    kind = lambda r, n, k: r[n]["kinds"][k]
    assert abs(a["dev"]["score"] - 57.08) < 0.01 and abs(kind(a, "kinds-dev", "missing") - 3.17) < 0.01 and abs(kind(a, "dev", "realword") - 29.37) < 0.01, \
        ("the reference is not reproduced", a["dev"]["score"], kind(a, "kinds-dev", "missing"), kind(a, "dev", "realword"))
    out = {"layer": layer, "scores": res, "tests": {}, "info": {}}
    for k, n in KINDS:
        out["tests"][f"{k} on {n}"] = got = tests(k, n)
        print(f"{k} on {n}:", json.dumps({x: y for x, y in got.items() if x != "tests"}), [x for x, y in got["tests"].items() if not y], flush=True)
    for k, n in CHECK_ONLY + (("realword", "dev"), ("missing", "kinds-dev")):
        out["info"][f"{k} on {n}"] = {x: y for x, y in tests(k, n).items() if x != "tests"}
    kinds_pass = {k: out["tests"][f"{k} on {n}"]["pass"] for k, n in KINDS}
    cr = lambda r: r["casual-real-dev"]["all"]
    guards = {"everyday dev >= ref - 0.3": b["dev"]["score"] >= a["dev"]["score"] - 0.3 - 1e-9,
              "BEA dev >= ref - 1.0": b["bea19-dev"] >= a["bea19-dev"] - 1.0 - 1e-9,
              "CoNLL >= ref - 1.0": b["conll14"] >= a["conll14"] - 1.0 - 1e-9,
              "mean(cweb-tune, GMEG-wiki, BEA dev) >= ref - 0.5": b["mean"] >= a["mean"] - 0.5 - 1e-9,
              "casual-real dev changed <= ref + 0.5": cr(b) <= cr(a) + 0.5 + 1e-9,
              "fiction <= ref + 1.0 and <= 5.0": b["voice"] <= a["voice"] + 1.0 + 1e-9 and b["voice"] <= 5.0 + 1e-9,
              "casual style <= ref + 1.0 and <= 5.0": b["casual"] <= a["casual"] + 1.0 + 1e-9 and b["casual"] <= 5.0 + 1e-9,
              "spelling kind (everyday dev) >= ref - 1.0": kind(b, "dev", "spelling") >= kind(a, "dev", "spelling") - 1.0 - 1e-9}
    out["guards"] = guards
    out["kinds_pass"] = kinds_pass
    # the report's absolute bars, information only
    out["report_bars_info"] = {"missing kind score (kinds-dev) >= 34": kind(b, "kinds-dev", "missing"), "real-word kind score (everyday dev) >= 40": kind(b, "dev", "realword"),
                               "missing R (kinds-dev)": out["tests"]["missing on kinds-dev"]["R"], "real-word R (everyday dev)": out["tests"]["realword on dev"]["R"]}
    out["verdict"] = "PASS-DEV" if any(kinds_pass.values()) and all(guards.values()) else "FAIL"
    for key, v in res.items():
        print(key, json.dumps({n: (x["score"] if n in ("dev", "kinds-dev") else x) for n, x in v.items()}))
    print("kinds:", kinds_pass, "\nguards:", guards, "\nverdict:", out["verdict"])
    RESULT.write_text(json.dumps(out, indent=1, default=list), encoding="utf-8")


# --- the detector arm (second arm, labelled as such): the REFERENCE's Standard outputs, the same MLM pass, only the real-word detector
# replaced by the one trained on data/mc2/rwd.jsonl (RWD1's recipe, training/job_realword.py). RWD1's knobs (rw_gate 0.02, rw_hi 0.1,
# rw_t 2) stay as adopted: nothing is retuned.
RWD_HEAD, RWD_CACHE, RWD_RESULT = Path("data/mc2/rwd-head"), Path("runs/mc2-rwd-rw.json"), Path("runs/mc2-rwd-score.json")


def rwd_arm(budget=400):
    budget = float(budget)
    """Scores the detector arm on every dev set; passes the new detector must make are saved (resumable)."""
    from . import everyday_mlm as m
    from .cs2 import apply
    from .pf import score as pf_score
    props, _ = caches()
    new = c.read(RWD_CACHE)
    m.RW_HEAD = RWD_HEAD  # rw_head() reads it at its first call (fresh process)
    setup("ref")
    t0, done = time.time(), {}
    pairs = {name: pairs_of("ref", name) for name in SETS}
    assert all(v is not None for v in pairs.values()), "run std ref <set> first"
    left = [(k, p) for name in SETS for p in pairs[name] for k in [m.key(*p)] if k not in new]
    left = list({k: p for k, p in left}.items())
    if left:
        m.rw_head()[2].set_num_threads(6)
    for i, (k, (src, out)) in enumerate(left):
        if time.time() - t0 > budget:
            RWD_CACHE.write_text(json.dumps(new), encoding="utf-8")
            print(f"budget spent: {len(left) - i} detector passes left; run again", flush=True)
            return
        spans = [(it["s"], it["e"]) for it in props[k]["real"] if it["cls"] == "real" and it["cands"]]
        new[k] = {f"{s},{e}": q for (s, e), q in m.rw_probs(out, spans).items()} if spans else {}
    RWD_CACHE.write_text(json.dumps(new), encoding="utf-8")
    memo, res = {}, {}
    for name in SETS:
        ps = pairs[name]
        outs = apply(c.with_mlm(ps, props, new))  # judged layer: +mlm+commas
        finals = c.final("std", ps, outs)
        Path(f"runs/mc2-final.RWD.{name}.json").write_text(json.dumps(finals), encoding="utf-8")
        res[name] = pf_score(name, ps, finals, memo)
        print("RWD", name, json.dumps(res[name]), flush=True)
    out = {"scores": res, "tests": {}}
    for k, n in KINDS:
        got = out["tests"][f"{k} on {n}"] = tests(k, n, "RWD")
        print(f"{k} on {n}:", json.dumps({x: y for x, y in got.items() if x != "tests"}), [x for x, y in got["tests"].items() if not y], flush=True)
    RWD_RESULT.write_text(json.dumps(out, indent=1, default=list), encoding="utf-8")


if __name__ == "__main__":
    {"fetch": fetch, "prep": prep, "std": std, "mlm": mlm, "score": score, "rwd": rwd_arm, "labels": labels}[sys.argv[1]](*sys.argv[2:])
