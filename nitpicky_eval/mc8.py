"""The missing-word gap detector (data/mc8/head, training/job_gapdetect.py) beside Standard, scored by its pass rule. System = the reference's final text (runs/mc2-final.ref.<set>.json, the BF1 + CAP1 tier that the MC2
harness reproduces) plus MC8's inserts. DEV SETS ONLY: no test half is read (`mc2_score.rows_of` refuses them; SETS has none).

uv run --extra models python -m nitpicky_eval.mc8 fill mc2dev|<set> [seconds]   (gap probabilities + closed-class fills, cached, resumable)
uv run --extra models python -m nitpicky_eval.mc8 tune                          (grid on MC2 dev rows + casual-real dev -> runs/mc8-tune.json)
uv run --extra models python -m nitpicky_eval.mc8 score [main|rescue]           (the rule -> runs/mc8-score.json / mc8-rescue-score.json)
uv run --extra models python -m nitpicky_eval.mc8 selftest
uv run --extra models python -m nitpicky_eval.mc8 check        (the stacked layer inserts a known missing word, live)
uv run --extra models python -m nitpicky_eval.mc8 stack-test   (the two test halves, ONCE)
"""
import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

from nitpicky_model import rules

from . import everyday_mlm as m
from . import mc2_score as m2

HEAD = Path("data/mc8/head")
# MC2's deletion classes, single-piece words only (the comma is not here: MC8). "I" only in text with a capital (propose's rule).
CLOSED = tuple("the a an to of in on for at with by from about into I you he she it we they is are was were be been am have has had do does did "
               "will would can could and that but or".split())
GRID = {"g": (0.2, 0.4, 0.6, 0.8), "p": (0.05, 0.1, 0.2, 0.4), "d": (0, 3, 6, 10, 15)}
CAPS = {"main": (0.30, 0.4), "rescue": (0.15, 0.2)}  # (added alarms % of the no-change rows, casual-real added changed points)
CACHE, TIMES, TUNE = Path("runs/mc8-cache.json"), Path("runs/mc8-time.json"), Path("runs/mc8-tune.json")
MC2_ROWS = ("rows.dev.jsonl", "rows.dev.casual.jsonl")


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@lru_cache(maxsize=1)
def gap_head():
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    return AutoTokenizer.from_pretrained(HEAD), AutoModelForTokenClassification.from_pretrained(HEAD, dtype=torch.float32).eval(), torch


def proposals(text):
    """[[pos, word, gap probability, MLM log-probability of the word, neighbours' score rise]] for gaps with p >= 0.2 (the grid's lowest)."""
    words, gaps = m.free_spans(text, text)
    if not gaps:
        return []
    saved = m.rw_head, m.CLOSED  # swapped only for this call, so RWD1's detector and the MLM's own closed list in the same process stay as they were
    m.rw_head, m.CLOSED = gap_head, CLOSED
    try:
        probs = m.rw_probs(text, [l for l, _ in gaps])
        flagged = [(l, r) for l, r in gaps if probs.get(l, 0.0) >= min(GRID["g"])]
        if not flagged:
            return []
        ins = m.propose(text, words, flagged, has_caps=any(c.isupper() for c in text), real_words=[])["ins"]
    finally:
        m.rw_head, m.CLOSED = saved
    at = {r[0]: (l, r) for l, r in flagged}
    out = []
    for it in ins:
        l, r = at[it["pos"]]
        if it["w"].lower() not in (text[l[0]:l[1]].lower(), text[r[0]:r[1]].lower()):  # never a copy of a neighbour
            out.append([it["pos"], it["w"], probs[l], round(it["lp"], 4), round(it["delta"], 3)])
    return out


def apply(text, props, g, p, d):
    for pos, w, pg, lp, delta in sorted(props, reverse=True):
        if pg >= g and lp >= math.log(p) and delta >= d:
            text = text[:pos] + w + " " + text[pos:]
    return text


ADOPTED_KW = {"g": 0.8, "p": 0.4, "d": 6}  # runs/mc8-tune.json chosen.main; used in the Python Standard + MLM tier


def stack(outs):
    """The adopted layer (consolidate.MC8): MC8's inserts on a tier's final texts; proposals the cache lacks are made and saved."""
    if not rules.ON["missing-words"]:  # rule "missing-words" (the MLM's inserts too): off = no word is added
        return list(outs)
    cache = read(CACHE)
    new = {o: proposals(o) for o in dict.fromkeys(outs) if o not in cache}
    if new:
        cache.update(new)
        CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return [apply(o, cache[o], **ADOPTED_KW) for o in outs]


def stack_test():
    """ONCE: everyday test and casual-real test, tier (b) final text vs + MC8; aggregates only, no row is printed."""
    from .cap1 import ref_path
    from .easy_merge import cap_starts
    from .pf import rows_of, score as pf_score
    got, res = read(Path("runs/mc8-stack.json")), {}
    for name in ("test", "casual-real-test"):
        rows_of(name)  # checks the SHA
        pairs = [(a, cap_starts(a, b, {"i_start"})) for a, b in json.loads(ref_path("b", name).read_text(encoding="utf-8"))]
        outs = stack([o for _, o in pairs])
        memo = {}
        res[name] = {"ref": pf_score(name, pairs, [o for _, o in pairs], memo), "mc8": pf_score(name, pairs, outs, memo),
                     "texts_changed": sum(a != b for (_, a), b in zip(pairs, outs)), "texts": len(pairs)}
        print(name, json.dumps(res[name]), flush=True)
    got["test"] = res
    Path("runs/mc8-stack.json").write_text(json.dumps(got, indent=1), encoding="utf-8")


def texts_of(name):
    """The texts the system sees: MC2 dev rows' inputs, or the reference's final outputs of a dev set."""
    if name == "mc2dev":
        return [json.loads(l)["input"] for f in MC2_ROWS for l in open(Path("data/mc2") / f, encoding="utf-8")]
    assert name in m2.SETS, "dev sets only"
    return json.loads(Path(f"runs/mc2-final.ref.{name}.json").read_text(encoding="utf-8"))


def fill(name, budget=500):
    cache, times, t0 = read(CACHE), read(TIMES), time.time()
    todo = [t for t in dict.fromkeys(texts_of(name)) if t not in cache]
    for i, t in enumerate(todo):
        if time.time() - t0 > float(budget):
            break
        s = time.time()
        cache[t] = proposals(t)
        times[t] = round(time.time() - s, 4)
        if i % 500 == 499:
            CACHE.write_text(json.dumps(cache), encoding="utf-8")
            TIMES.write_text(json.dumps(times), encoding="utf-8")
    CACHE.write_text(json.dumps(cache), encoding="utf-8")
    TIMES.write_text(json.dumps(times), encoding="utf-8")
    print(f"{name}: {sum(t not in cache for t in texts_of(name))} texts left ({time.time() - t0:.0f} s)")


def tune():
    """The grid on the MC2 dev rows (fixed items, alarms on no-change rows) and casual-real dev (messages newly changed); the chosen setting
    per cap pair is written before the scoring split is read."""
    cache = read(CACHE)
    rows = [json.loads(l) for f in MC2_ROWS for l in open(Path("data/mc2") / f, encoding="utf-8")]
    items = [r for r in rows if [o["op"] for o in r["ops"]] == ["delete"] and r["ops"][0]["class"] != "COMMA"]
    twins = [r for r in rows if not r["ops"]]
    cr_src = [s for s, _ in m2.pairs_of("ref", "casual-real-dev")]
    cr_ref = texts_of("casual-real-dev")
    table = []
    for g in GRID["g"]:
        for p in GRID["p"]:
            for d in GRID["d"]:
                fixed = sum(apply(r["input"], cache[r["input"]], g, p, d) == r["target"] for r in items)
                alarms = sum(apply(r["input"], cache[r["input"]], g, p, d) != r["input"] for r in twins)
                cr = sum(o == s and apply(o, cache[o], g, p, d) != o for s, o in zip(cr_src, cr_ref))
                table.append({"g": g, "p": p, "d": d, "fixed": fixed, "alarms": alarms, "casual_added": cr})
    out = {"items": len(items), "twins": len(twins), "casual_real": len(cr_src), "table": table, "chosen": {}}
    for arm, (a_pct, c_pts) in CAPS.items():
        ok = [t for t in table if t["alarms"] <= a_pct / 100 * len(twins) and t["casual_added"] <= c_pts / 100 * len(cr_src)]
        out["chosen"][arm] = max(ok, key=lambda t: (t["fixed"], t["g"], t["p"], t["d"])) if ok else None  # none = the arm is OFF
    TUNE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "table"}, indent=1))


def score(arm="main"):
    from .pf import score as pf_score
    ch = read(TUNE)["chosen"][arm]
    assert ch, "no grid point meets the caps: the arm is OFF, verdict FAIL"
    tag = "MC8" if arm == "main" else "MC8R"
    cache, times, parts = read(CACHE), read(TIMES), read(m2.PARTS)
    layer = m2.judged()
    ref = {n: parts[f"ref|{n}"][layer] for n in m2.SETS}
    kind = lambda r, n, k: r[n]["kinds"][k]
    assert abs(ref["dev"]["score"] - 57.08) < 0.01 and abs(kind(ref, "kinds-dev", "missing") - 3.17) < 0.01 and abs(kind(ref, "dev", "realword") - 29.37) < 0.01, "reference not reproduced"
    memo, new, changed = {}, {}, {}
    for name in m2.SETS:
        outs = [apply(o, cache[o], ch["g"], ch["p"], ch["d"]) for o in texts_of(name)]
        changed[name] = sum(a != b for a, b in zip(outs, texts_of(name)))
        Path(f"runs/mc2-final.{tag}.{name}.json").write_text(json.dumps(outs), encoding="utf-8")
        new[name] = pf_score(name, m2.pairs_of("ref", name), outs, memo)
        print(name, "MC8 edits in", changed[name], "texts;", json.dumps(new[name]), flush=True)
    mean = lambda r: round(sum(r[b] for b in m2.RULE_SETS) / 3, 2)
    tests = {"missing on kinds-dev": m2.tests("missing", "kinds-dev", tag), "realword on dev": m2.tests("realword", "dev", tag)}
    info = {"missing on dev": m2.tests("missing", "dev", tag)}
    rw = tests["realword on dev"]
    cr = lambda r: r["casual-real-dev"]["all"]
    guards = {"everyday dev >= ref - 0.3": new["dev"]["score"] >= ref["dev"]["score"] - 0.3 - 1e-9,
              "BEA dev >= ref - 1.0": new["bea19-dev"] >= ref["bea19-dev"] - 1.0 - 1e-9,
              "CoNLL >= ref - 1.0": new["conll14"] >= ref["conll14"] - 1.0 - 1e-9,
              "mean(cweb-tune, GMEG-wiki, BEA dev) >= ref - 0.5": mean(new) >= mean(ref) - 0.5 - 1e-9,
              "casual-real dev changed <= ref + 0.5": cr(new) <= cr(ref) + 0.5 + 1e-9,
              "fiction <= ref + 1.0 and <= 5.0": new["voice"] <= ref["voice"] + 1.0 + 1e-9 and new["voice"] <= 5.0 + 1e-9,
              "casual style <= ref + 1.0 and <= 5.0": new["casual"] <= ref["casual"] + 1.0 + 1e-9 and new["casual"] <= 5.0 + 1e-9,
              "spelling kind (everyday dev) >= ref - 1.0": kind(new, "dev", "spelling") >= kind(ref, "dev", "spelling") - 1.0 - 1e-9}
    realword_ok = {"real-word R >= ref - 1.0": rw["R"] >= rw["R_ref"] - 1.0, "real-word kind score >= ref - 1.0": rw["kind_score"] >= rw["kind_score_ref"] - 1.0}
    own = [v for n, v in times.items() if n in set(texts_of("kinds-dev"))][5:]  # warm-up dropped
    out = {"arm": arm, "setting": ch, "scores_ref": ref, "scores_mc8": new, "texts_with_edits": changed, "tests": tests, "info": info, "guards": guards,
           "realword_not_fall": realword_ok, "latency_s_per_text_kinds_dev": round(sum(own) / max(len(own), 1), 4), "texts_timed": len(own)}
    out["verdict"] = "PASS-DEV" if tests["missing on kinds-dev"]["pass"] and all(realword_ok.values()) and all(guards.values()) else "FAIL"
    (Path("runs") / ("mc8-score.json" if arm == "main" else "mc8-rescue-score.json")).write_text(json.dumps(out, indent=1, default=list), encoding="utf-8")
    for k, v in tests.items():
        print(k, json.dumps({x: y for x, y in v.items() if x != "tests"}), [x for x, y in v["tests"].items() if not y])
    print("guards:", guards, "\nreal-word:", realword_ok, "\nlatency:", out["latency_s_per_text_kinds_dev"], "\nverdict:", out["verdict"])


def curve():
    """SUPPLEMENTARY, not the rule and never used to choose a setting (MC1's runs/mc1-curve.json analogue): every grid point alone on kinds-dev's
    missing-word kind, R and A against the reference's (the loosest points show what the detector + fill could add at any cost in alarms)."""
    from .mc1 import judge_one
    from .pf import rows_of
    cache, rows, ref = read(CACHE), rows_of("kinds-dev"), texts_of("kinds-dev")
    mk = [(r, o) for r, o in zip(rows, ref) if r["kind"] == "missing"]
    n, k = sum(r["text"] != r["fixed"] for r, _ in mk), sum(r["text"] == r["fixed"] for r, _ in mk)
    stat = lambda outs: (sum(judge_one(o, r["text"], r["fixed"]) for (r, _), o in zip(mk, outs) if r["text"] != r["fixed"]),
                         sum(judge_one(o, r["text"], r["fixed"]) for (r, _), o in zip(mk, outs) if r["text"] == r["fixed"]))
    f0, a0 = stat([o for _, o in mk])
    out = [{"setting": "reference", "R": round(100 * f0 / n, 2), "A": round(100 * a0 / k, 2)}]
    for g in GRID["g"]:
        for p in GRID["p"]:
            for d in GRID["d"]:
                f, a = stat([apply(o, cache[o], g, p, d) for _, o in mk])
                out.append({"g": g, "p": p, "d": d, "R": round(100 * f / n, 2), "A": round(100 * a / k, 2), "R_gain": round(100 * (f - f0) / n, 2), "A_gain": round(100 * (a - a0) / k, 2)})
    Path("runs/mc8-curve.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in out[:1] + sorted(out[1:], key=lambda x: -x["R_gain"])[:6]:
        print(r)


def selftest():
    assert apply("go to store", [[6, "the", 0.9, -0.5, 8.0]], 0.8, 0.4, 6) == "go to the store"
    assert apply("go to store", [[6, "the", 0.9, -0.5, 8.0]], 0.8, 0.8, 6) == "go to store"  # p_fill 0.8 > e^-0.5
    assert apply("a b c", [[2, "x", 0.9, 0, 9], [4, "y", 0.9, 0, 9]], 0.5, 0.5, 0) == "a x b y c"
    print("mc8 selftest ok")


def check():
    """The wired layer: loads the detector + MLM and inserts a missing word the frozen run restored (a MC2 dev item MC8's tuning fixed)."""
    cache = read(CACHE)
    rows = [json.loads(l) for f in MC2_ROWS for l in open(Path("data/mc2") / f, encoding="utf-8")]
    hit = next(r for r in rows if [o["op"] for o in r["ops"]] == ["delete"] and r["ops"][0]["class"] != "COMMA"
               and r["input"] in cache and apply(r["input"], cache[r["input"]], **ADOPTED_KW) == r["target"])
    assert apply(hit["input"], proposals(hit["input"]), **ADOPTED_KW) == hit["target"], hit  # live detector + MLM, not read back from the cache
    twin = next(r for r in rows if not r["ops"] and r["input"] in cache)
    assert apply(twin["input"], proposals(twin["input"]), **ADOPTED_KW) == twin["input"]
    print("mc8 check ok:", repr(hit["input"]), "->", repr(hit["target"]))


if __name__ == "__main__":
    {"fill": fill, "tune": tune, "score": score, "curve": curve, "selftest": selftest, "stack-test": stack_test, "check": check}[sys.argv[1]](*sys.argv[2:])
