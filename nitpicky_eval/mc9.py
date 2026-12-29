"""The two arms scored against the NEW reference (Standard + MLM + commas + CAP1 + MC8).
DEV SETS ONLY (mc2_score.SETS has no test half). Both arms, Bonferroni: McNemar p < 0.025 in test 1, everything else as MC2's frozen tests and guards.

Reference = runs/mc2-final.MC8.<set>.json (MC8's adopted setting on the reference's final texts; MC8's scoring wrote them).
Arm T = the MC9 tagger in Standard + MLM + commas + CAP1 (mc2_score with MC2_NAME=mc9 writes runs/mc2-final.MC9.<set>.json), then MC8's layer on top.
Arm D = the reference's final text (runs/mc2-final.ref.<set>.json, before MC8) plus the retrained gap detector's inserts (data/mc9/gap-head), thresholds
from `tune` (MC9 dev rows + MC2 dev rows + casual-real dev, never kinds-dev).

uv run --extra models python -m nitpicky_eval.mc9 ref                 (reproduce the new reference's numbers)
MC2_NAME=mc9 uv run --extra models python -m nitpicky_eval.mc9 armT [seconds]   (MC8 on the MC9 tagger's final texts, then the rule)
uv run --extra models python -m nitpicky_eval.mc9 fillD <set|mc2dev|mc9dev> [seconds]
uv run --extra models python -m nitpicky_eval.mc9 tuneD                (-> runs/mc9-tune.json)
uv run --extra models python -m nitpicky_eval.mc9 scoreD              (-> runs/mc9-d-score.json)
"""
import json
import os
import sys
from pathlib import Path

from . import mc2_score as m2
from . import mc8

P_BAR = 0.025
REF = "MC8"                       # runs/mc2-final.MC8.<set>.json
D_HEAD, D_CACHE, D_TIME = Path("data/mc9/gap-head"), Path("runs/mc9-cache.json"), Path("runs/mc9-time.json")
D_TUNE, D_RESULT, T_RESULT = Path("runs/mc9-tune.json"), Path("runs/mc9-d-score.json"), Path("runs/mc9-t-score.json")
MC9_DEV_ROWS = Path("data/mc9/rows.dev.jsonl")


def final(arm, name):
    return json.loads(Path(f"runs/mc2-final.{arm}.{name}.json").read_text(encoding="utf-8"))


def ref_scores():
    """The new reference scored fresh (same pf.score as every arm) and checked against the numbers MC8's scoring recorded and its rule lists."""
    from .pf import score as pf_score
    memo, res = {}, {}
    for name in m2.SETS:
        res[name] = pf_score(name, m2.pairs_of("ref", name), final(REF, name), memo)
    kind = lambda n, k: res[n]["kinds"][k]
    assert abs(res["dev"]["score"] - 57.01) < 0.01 and abs(kind("dev", "realword") - 29.37) < 0.01 and abs(kind("dev", "spelling") - 80.73) < 0.01, (res["dev"],)
    assert abs(res["bea19-dev"] - 55.82) < 0.01 and abs(res["conll14"] - 58.90) < 0.01 and abs(res["casual-real-dev"]["all"] - 25.10) < 0.01, \
        (res["bea19-dev"], res["conll14"], res["casual-real-dev"])
    assert abs(res["voice"] - 4.4) < 0.01 and abs(res["casual"] - 3.42) < 0.01
    return res


def ref():
    res = ref_scores()
    tests = {f"{k} on {n}": m2.tests(k, n, REF, ref_arm="ref") for k, n in m2.KINDS}
    mk = tests["missing on kinds-dev"]  # MC8 vs the old reference: R 22.18 -> 23.34, A 19.01 -> 19.25, kind 3.17 -> 4.09
    print("new reference, everyday dev", res["dev"]["score"], "kinds-dev missing kind score", res["kinds-dev"]["kinds"]["missing"], "real-word", res["dev"]["kinds"]["realword"])
    print("missing on kinds-dev: R", mk["R"], "A", mk["A"], "kind", mk["kind_score"])
    assert abs(mk["R"] - 23.34) < 0.01 and abs(mk["A"] - 19.25) < 0.01 and abs(mk["kind_score"] - 4.09) < 0.01, mk
    print("mean of cweb-tune / GMEG-wiki dev / BEA dev:", round(sum(res[b] for b in m2.RULE_SETS) / 3, 2))


# --- the rule's tests and guards for one candidate arm against the new reference -----------------------------------------------------

def judge(arm, res_new, res_ref, kinds, label):
    """(tests, guards, verdict) of `arm` (files runs/mc2-final.<arm>.<set>.json) against REF."""
    mean = lambda r: round(sum(r[b] for b in m2.RULE_SETS) / 3, 2)
    kind = lambda r, n, k: r[n]["kinds"][k]
    tests = {f"{k} on {n}": m2.tests(k, n, arm, ref_arm=REF, p_bar=P_BAR) for k, n in kinds}
    info = {f"{k} on {n}": {x: y for x, y in m2.tests(k, n, arm, ref_arm=REF, p_bar=P_BAR).items() if x != "tests"} for k, n in m2.KINDS + m2.CHECK_ONLY}
    cr = lambda r: r["casual-real-dev"]["all"]
    guards = {"everyday dev >= ref - 0.3": res_new["dev"]["score"] >= res_ref["dev"]["score"] - 0.3 - 1e-9,
              "BEA dev >= ref - 1.0": res_new["bea19-dev"] >= res_ref["bea19-dev"] - 1.0 - 1e-9,
              "CoNLL >= ref - 1.0": res_new["conll14"] >= res_ref["conll14"] - 1.0 - 1e-9,
              "mean(cweb-tune, GMEG-wiki, BEA dev) >= ref - 0.5": mean(res_new) >= mean(res_ref) - 0.5 - 1e-9,
              "casual-real dev changed <= ref + 0.5": cr(res_new) <= cr(res_ref) + 0.5 + 1e-9,
              "fiction <= ref + 1.0 and <= 5.0": res_new["voice"] <= res_ref["voice"] + 1.0 + 1e-9 and res_new["voice"] <= 5.0 + 1e-9,
              "casual style <= ref + 1.0 and <= 5.0": res_new["casual"] <= res_ref["casual"] + 1.0 + 1e-9 and res_new["casual"] <= 5.0 + 1e-9,
              "spelling kind (everyday dev) >= ref - 1.0": kind(res_new, "dev", "spelling") >= kind(res_ref, "dev", "spelling") - 1.0 - 1e-9}
    rw = m2.tests("realword", "dev", arm, ref_arm=REF, p_bar=P_BAR)
    floor = {"real-word R >= ref - 1.0": rw["R"] >= rw["R_ref"] - 1.0, "real-word kind score >= ref - 1.0": rw["kind_score"] >= rw["kind_score_ref"] - 1.0}
    return tests, info, guards, floor


def score_arm(arm, label, kinds, missing_only, out_path):
    from .pf import score as pf_score
    res_ref = ref_scores()
    memo, res_new = {}, {}
    for name in m2.SETS:
        res_new[name] = pf_score(name, m2.pairs_of("ref", name), final(arm, name), memo)
        print(label, name, json.dumps(res_new[name]), flush=True)
    tests, info, guards, floor = judge(arm, res_new, res_ref, kinds, label)
    for k, v in tests.items():
        print(k, json.dumps({x: y for x, y in v.items() if x != "tests"}), [x for x, y in v["tests"].items() if not y])
    kinds_pass = {k: v["pass"] for k, v in tests.items()}
    ok_floor = all(floor.values()) if missing_only else True
    verdict = "PASS-DEV" if any(kinds_pass.values()) and all(guards.values()) and ok_floor else "FAIL"
    out = {"arm": label, "p_bar": P_BAR, "scores_ref": res_ref, "scores_arm": res_new, "tests": tests, "info": info, "guards": guards, "realword_floor": floor,
           "kinds_pass": kinds_pass, "verdict": verdict}
    out_path.write_text(json.dumps(out, indent=1, default=list), encoding="utf-8")
    print("kinds:", kinds_pass, "\nguards:", guards, "\nreal-word floor:", floor, "\nverdict:", verdict)


# --- arm T: MC8's layer on the MC9 tagger's final texts ---------------------------------------------------------------------------------

def armT(budget=500):
    assert m2.NAME == "mc9", "run with MC2_NAME=mc9"
    import time
    t0 = time.time()
    cache = mc8.read(mc8.CACHE)
    for name in m2.SETS:
        outs = final(m2.ARM, name)
        todo = [o for o in dict.fromkeys(outs) if o not in cache]
        for i, o in enumerate(todo):
            if time.time() - t0 > float(budget):
                mc8.CACHE.write_text(json.dumps(cache), encoding="utf-8")
                return print(f"budget spent in {name}; run again")
            cache[o] = mc8.proposals(o)
        mc8.CACHE.write_text(json.dumps(cache), encoding="utf-8")
        new = [mc8.apply(o, cache[o], **mc8.ADOPTED_KW) for o in outs]
        Path(f"runs/mc2-final.MC9T.{name}.json").write_text(json.dumps(new), encoding="utf-8")
        print(name, "MC8 edits on the MC9 tagger's texts:", sum(a != b for a, b in zip(outs, new)), flush=True)
    score_arm("MC9T", "MC9 tagger + MC8", m2.KINDS, False, T_RESULT)


# --- arm D: the retrained gap detector in place of MC8's ---------------------------------------------------------------------------------

def use_d():
    mc8.HEAD, mc8.CACHE, mc8.TIMES = D_HEAD, D_CACHE, D_TIME


def d_texts(name):
    if name == "mc9dev":
        return [json.loads(l)["input"] for l in open(MC9_DEV_ROWS, encoding="utf-8")]
    return mc8.texts_of(name)


def fillD(name, budget=500):
    use_d()
    import time
    cache, times, t0 = mc8.read(D_CACHE), mc8.read(D_TIME), time.time()
    todo = [t for t in dict.fromkeys(d_texts(name)) if t not in cache]
    for i, t in enumerate(todo):
        if time.time() - t0 > float(budget):
            break
        s = time.time()
        cache[t] = mc8.proposals(t)
        times[t] = round(time.time() - s, 4)
        if i % 500 == 499:
            D_CACHE.write_text(json.dumps(cache), encoding="utf-8")
            D_TIME.write_text(json.dumps(times), encoding="utf-8")
    D_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    D_TIME.write_text(json.dumps(times), encoding="utf-8")
    print(f"{name}: {sum(t not in cache for t in d_texts(name))} texts left ({time.time() - t0:.0f} s)")


def tuneD():
    """MC8's grid and caps on MC9 dev rows + MC2 dev rows (items: one non-comma insertion, fixed = the target; twins: no-change rows; added alarms <= 0.30% of twins)
    and casual-real dev (changed share of the reference's final text + the detector <= the reference's (MC8) + 0.4 points). Never kinds-dev."""
    cache = mc8.read(D_CACHE)
    rows = [json.loads(l) for l in open(MC9_DEV_ROWS, encoding="utf-8")] + [json.loads(l) for f in mc8.MC2_ROWS for l in open(Path("data/mc2") / f, encoding="utf-8")]
    items = [r for r in rows if [o["op"] for o in r["ops"]] == ["delete"] and r["ops"][0]["class"] not in ("COMMA", "OTHER")]
    twins = [r for r in rows if not r["ops"]]
    src = [s for s, _ in m2.pairs_of("ref", "casual-real-dev")]
    base = mc8.texts_of("casual-real-dev")
    ref8 = final(REF, "casual-real-dev")
    ref_changed = sum(o != s for s, o in zip(src, ref8))
    table = []
    for g in mc8.GRID["g"]:
        for p in mc8.GRID["p"]:
            for d in mc8.GRID["d"]:
                fixed = sum(mc8.apply(r["input"], cache[r["input"]], g, p, d) == r["target"] for r in items)
                alarms = sum(mc8.apply(r["input"], cache[r["input"]], g, p, d) != r["input"] for r in twins)
                cr = sum(mc8.apply(o, cache[o], g, p, d) != s for s, o in zip(src, base))
                table.append({"g": g, "p": p, "d": d, "fixed": fixed, "alarms": alarms, "casual_changed": cr, "casual_over_ref": cr - ref_changed})
    ok = [t for t in table if t["alarms"] <= 0.30 / 100 * len(twins) and t["casual_over_ref"] <= 0.4 / 100 * len(src)]
    chosen = max(ok, key=lambda t: (t["fixed"], t["g"], t["p"], t["d"])) if ok else None
    out = {"items": len(items), "twins": len(twins), "casual_real": len(src), "casual_ref_changed": ref_changed, "chosen": chosen, "table": table}
    D_TUNE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "table"}, indent=1))


def scoreD():
    ch = mc8.read(D_TUNE)["chosen"]
    assert ch, "no grid point meets the caps: the arm is OFF, verdict FAIL"
    cache = mc8.read(D_CACHE)
    changed = {}
    for name in m2.SETS:
        base = mc8.texts_of(name)
        outs = [mc8.apply(o, cache[o], ch["g"], ch["p"], ch["d"]) for o in base]
        changed[name] = sum(a != b for a, b in zip(outs, base))
        Path(f"runs/mc2-final.MC9D.{name}.json").write_text(json.dumps(outs), encoding="utf-8")
        print(name, "arm D edits in", changed[name], "texts", flush=True)
    score_arm("MC9D", "MC9 detector", (("missing", "kinds-dev"),), True, D_RESULT)
    out = json.loads(D_RESULT.read_text(encoding="utf-8"))
    own = [v for n, v in mc8.read(D_TIME).items() if n in set(mc8.texts_of("kinds-dev"))][5:]
    out.update(setting=ch, texts_with_edits=changed, latency_s_per_text_kinds_dev=round(sum(own) / max(len(own), 1), 4))
    D_RESULT.write_text(json.dumps(out, indent=1, default=list), encoding="utf-8")


if __name__ == "__main__":
    {"ref": ref, "armT": armT, "fillD": fillD, "tuneD": tuneD, "scoreD": scoreD}[sys.argv[1]](*sys.argv[2:])
