"""The four arms scored by the pass rule (LG1's rule with Bonferroni p < 0.05 / 4). DEV SETS ONLY.

One arm = the Standard stack (+ MLM + commas + CAP1) with the arm's tagger as main tagger and context model (mc2_score, MC2_NAME=se3-s etc.), then MC8's layer on
top (as MC9 arm T / LG1), judged against the reference `runs/mc2-final.MC8.<set>.json` (mc9.ref_scores asserts it reproduces 57.01 / 4.09 / 29.37 ...).
`run` drives mc2_score's resumable steps (fetch, labels, prep, std, mlm, scores) as subprocesses, each under its own time budget, and stops after `total` seconds
(the 3-hour rule): call it again to continue.

uv run --extra models python -m nitpicky_eval.se3_score run se3-s [total_seconds]     (-> runs/se3-s-t-score.json when finished)
uv run --no-sync python -m nitpicky_eval.se3_score selftest
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

K_ARMS = 4  # All four arms run, so Bonferroni p < 0.05 / 4
P_BAR = 0.05 / K_ARMS
CHUNK = 1500  # seconds a single subprocess may take


def sh(name, *args, timeout=CHUNK + 600):
    env = {**os.environ, "MC2_NAME": name, "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, "-m", "nitpicky_eval.mc2_score" if args[0] != "own" else "nitpicky_eval.se3_score", *(args if args[0] != "own" else args[1:])],
                       env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    print(f"[{name}] {' '.join(args)} -> rc {r.returncode}: {' | '.join(t[:200] for t in tail)}", flush=True)
    return r.returncode, r.stdout


def run(name, total=9000):
    from . import mc2_score as m2  # NAME comes from the environment of THIS process too
    assert m2.NAME == name, f"set MC2_NAME={name}"
    t0 = time.time()
    left = lambda: time.time() - t0 < float(total)
    arm = name.upper()
    if not (m2.PATH / "model.safetensors").exists():
        raise SystemExit(f"{m2.PATH} missing: download the checkpoint first")
    if not list(Path("runs").glob(f"gector-ft-debertabase-{name}-e*.cweb-tune.progress.jsonl")):
        assert sh(name, "fetch")[0] == 0
    while left():  # context-model label probabilities, then the rest; each loop is one resumable call
        rc, out = sh(name, "labels", "32", str(CHUNK))
        if re.search(r" 0 of \d+ left", out):
            break
    else:
        return print("budget spent in labels; run again")
    for s in m2.EVERYDAY:
        while not Path(f"runs/everyday-tags.{s}.{name}.json").exists():
            if not left():
                return print(f"budget spent in prep {s}; run again")
            sh(name, "prep", s, str(CHUNK))
    for s in m2.SETS:
        while not (Path(f"runs/mc2-std.{arm}.{s}.json").exists() and s in done_std(name)):
            if not left():
                return print(f"budget spent in std {s}; run again")
            rc, _ = sh(name, "std", arm, s, str(CHUNK))
            if rc == 0:
                mark_std(name, s)
    while left():
        rc, out = sh(name, "mlm", str(CHUNK))
        if re.search(r"MLM 0 left, detector 0 left", out):
            break
    else:
        return print("budget spent in mlm; run again")
    while left():
        rc, out = sh(name, "own", "scores", str(CHUNK))
        if "scores done" in out:
            break
    else:
        return print("budget spent in scores; run again")
    while left():
        rc, out = sh(name, "own", "armT", str(CHUNK))
        if "verdict" in out:
            return print(out[-1500:])
    print("budget spent in MC8 pass; run again")


def done_std(name):
    p = Path(f"runs/{name}-std-done.json")
    return set(json.loads(p.read_text())) if p.exists() else set()


def mark_std(name, s):
    Path(f"runs/{name}-std-done.json").write_text(json.dumps(sorted(done_std(name) | {s})))


def scores_cmd(budget):
    from . import mc2_score as m2
    res = m2.scores(m2.SETS, float(budget))
    if res is not None:
        print("scores done")


def armT(budget=1500):
    """MC8's layer on the arm's final texts, then the rule (LG1's verdict() with the Bonferroni bar) -> runs/<name>-t-score.json."""
    from . import lg1, mc8, mc9
    from . import mc2_score as m2
    from .pf import score as pf_score
    lg1.P_BAR = P_BAR
    t_arm, t0 = m2.ARM + "T", time.time()
    cache = mc8.read(mc8.CACHE)
    for name in m2.SETS:
        outs = mc9.final(m2.ARM, name)
        for x in [x for x in dict.fromkeys(outs) if x not in cache]:
            if time.time() - t0 > float(budget):
                mc8.CACHE.write_text(json.dumps(cache), encoding="utf-8")
                return print(f"budget spent in {name}; run again")
            cache[x] = mc8.proposals(x)
        mc8.CACHE.write_text(json.dumps(cache), encoding="utf-8")
        new = [mc8.apply(x, cache[x], **mc8.ADOPTED_KW) for x in outs]
        Path(f"runs/mc2-final.{t_arm}.{name}.json").write_text(json.dumps(new), encoding="utf-8")
        print(name, "MC8 edits on the arm's texts:", sum(a != b for a, b in zip(outs, new)), flush=True)
    res_ref, memo, res_new = mc9.ref_scores(), {}, {}
    for name in m2.SETS:
        res_new[name] = pf_score(name, m2.pairs_of("ref", name), mc9.final(t_arm, name), memo)
    b, c, p, n = lg1.mcnemar_items(t_arm, mc9.REF)
    items, guards, v = lg1.verdict(res_new, res_ref, b, c, p)
    out = {"arm": m2.NAME, "p_bar": P_BAR, "scores_ref": res_ref, "scores_arm": res_new, "everyday_dev_mcnemar": {"newly_fixed": b, "newly_lost": c, "p": p, "error_items": n},
           "items": items, "guards": guards, "verdict": v}
    Path(f"runs/{m2.NAME}-t-score.json").write_text(json.dumps(out, indent=1, default=list), encoding="utf-8")
    print("McNemar b/c/p:", b, c, round(p, 5), "\nitems:", items, "\nguards:", guards, "\nverdict:", v)


def selftest():
    assert abs(P_BAR - 0.0125) < 1e-12
    assert done_std("selftest-none") == set()
    print("se3_score selftest ok")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"run": run, "scores": scores_cmd, "armT": armT, "selftest": lambda: selftest()}[cmd](*rest)
