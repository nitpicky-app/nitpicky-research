"""Scoring A-mid against RS2, the one mixed blind judge file and the tally. Laptop only.

  python -m nitpicky_eval.rs2 test                     self-check (no models)
  python -m nitpicky_eval.rs2 score [FOLDER]           deterministic numbers of A-mid (AmidB) and RS2 on the 920 frozen dev passages -> runs/rv/rs2-dev.json
  python -m nitpicky_eval.rs2 judge-build              data/rv/rs2-real.json + rs2-real-map.json (no system names, for the judges)
  python -m nitpicky_eval.rs2 tally sonnet=A1.json,A2.json strict=B1.json,B2.json    the pass rule per judge setup -> runs/rv/rs2-tally.json

FOLDER holds AmidB.{first,s14}.dev.jsonl and RS2.{first,s14}.dev.jsonl (both decoded in one GPU session on rs2/job/dev.jsonl: RV1 dev
500 + RV28 dev 420). The primary system is the shipped one-retry (greedy; the seed-14 sample where the first try fails rewrite.passes).
"""
import json
import os
import random
import sys
from pathlib import Path

from . import rv
from .rewrite import NEARLY_UNCHANGED, passes

ROUND = os.environ.get("RS2_ROUND", "rs2")  # "rs2b" / "rs4" / "rs4d": the same code, scoring RS2b's / RS4's session; the dev set file is the same
DEV = Path("data/rv/rs2/job/dev.jsonl")
FOLDER = Path({"rs2": "data/rv/rs2/job/out", "rs2b": "data/rv/rs2b/job2/out", "rs4": "data/rv/rs4/job/out", "rs4d": "data/rv/rs4d/job/out",
               "r4b": "data/rv/r4b/out"}[ROUND])
OUT, PER = rv.RUNS / f"{ROUND}-dev.json", rv.RUNS / f"{ROUND}-dev-per.json"
JUDGE_FILE, JUDGE_MAP, JUDGE_DIR = Path(f"data/rv/{ROUND}-real.json"), Path(f"data/rv/{ROUND}-real-map.json"), Path(f"data/rv/{ROUND}-judge")
SYSTEMS = {"A": "AmidB", "R": {"rs2": "RS2", "rs2b": "RS2b", "rs4": "RS4", "rs4d": "RS4d"}[ROUND]} if ROUND != "r4b" else {"A": "RS2b", "R": "RS4d"}
# r4b: RS2b ("A") against RS4d ("R") head to head; data/rv/r4b/out holds copies of both sessions' decodes (greedy, deterministic)  # A = A-mid (the reference), R = RS2 / RS2b / RS4 (the 4B) / RS4d (its DPO)
EXTRA = {"B": "RS4"} if ROUND == "rs4d" else {}  # RS4d: RS4 decoded in the same session, scored (rule B) but never judged here
BUCKETS = ((0, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 9.0))
bucket = lambda c: next(i for i, (a, b) in enumerate(BUCKETS) if a <= c < b)


def rows():
    return [json.loads(l) for l in DEV.read_text(encoding="utf-8").splitlines() if l.strip()]


def read_run(folder, name, key):
    return {r["id"]: r["out"].strip() for r in map(json.loads, (Path(folder) / f"{name}.{key}.dev.jsonl").read_text(encoding="utf-8").splitlines())}


def retry1(src, first, again):
    """rv.retry1's rule on one passage: the retry only where the first try fails rewrite.passes and the retry passes."""
    return first if passes(src, first) else (again if passes(src, again) else first)


def systems_out(data, folder, single=False):
    """{system: {mode: {id: output}}}: "retry1" (primary: one output per passage) and, with single=True, "first" (single try: the model
    checks run on every first try too, about double the CPU time; reported only, not in the rule)."""
    out = {}
    for s, name in {**SYSTEMS, **EXTRA}.items():
        first, again = read_run(folder, name, "first"), read_run(folder, name, "s14")
        out[s] = {"retry1": {r["id"]: retry1(r["text"], first[r["id"]], again[r["id"]]) for r in data}}
        if single:
            out[s]["first"] = first
    return out


def lite_checks(pairs):
    """The three model checks the gate needs (rw1: meaning, style, grammar_added) for each (source, output), reusing every pair any earlier
    run already checked (runs/rv/checks*.jsonl, same key as rv.checks) and caching new ones in checks.rs2lite.jsonl. rv.checks also runs
    AlignScore and the register features, which the rv1 gate does not read and which cost about as much again on the test machine."""
    from . import rw1
    cache = {}
    for path in sorted(rv.RUNS.glob("checks*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            cache.setdefault(c["k"], {x: c[x] for x in ("meaning", "style", "grammar_added")})
    todo = list({rv._key(s, o): (s, o) for s, o in pairs if rv._key(s, o) not in cache}.items())
    print(f"{len(pairs)} pairs, {len(todo)} to check", flush=True)
    for start in range(0, len(todo), 100):
        part = todo[start:start + 100]
        found = rw1.checks([p[1][0] for p in part], [p[1][1] for p in part])
        with open(rv.RUNS / "checks.rs2lite.jsonl", "a", encoding="utf-8") as f:
            for (k, _), c in zip(part, found):
                cache[k] = {x: c[x] for x in ("meaning", "style", "grammar_added")}
                f.write(json.dumps({"k": k, **cache[k]}) + chr(10))
        print(f"checked {start + len(part)}/{len(todo)}", flush=True)
    return [cache[rv._key(s, o)] for s, o in pairs]


def score(folder=None):
    from training.gates import names_in  # noqa: F401  (rs1.flags needs it; fail early)

    from .rs1 import flags
    from .voice import added_tells
    data = rows()
    outs = systems_out(data, folder or FOLDER, single=bool(os.environ.get("RS2_SINGLE")))
    pairs = sorted({(r["text"], outs[s][m][r["id"]]) for r in data for s in outs for m in outs[s]})
    found = dict(zip(pairs, lite_checks(pairs)))
    per, summary = {}, {}
    for s in outs:
        for mode in outs[s]:
            recs = []
            for r in data:
                o = outs[s][mode][r["id"]]
                c = found[(r["text"], o)]
                ch = rv.changed(r["text"], o)
                u = bool(rv.usable(r["text"], o, c))
                recs.append({"id": r["id"], "set": r["set"], "slice": r["slice"], "out": o, "usable": u, "changed": ch,
                             "unchanged": (not u) or ch < NEARLY_UNCHANGED, "copy": o.strip() == r["text"].strip(), "ai_tone": bool(rv.ai_tone(r["text"], o)),
                             "tells": bool(added_tells(r["text"], o)), "guard": flags(r["text"], o, c["meaning"]), "words": len(r["text"].split())})
            per[f"{s}.{mode}"] = recs
            us = [x for x in recs if x["usable"]]
            nw = [x for x in recs if x["slice"] == "needs_work"]
            share = lambda items, k: sum(bool(x[k]) for x in items) / max(len(items), 1)
            summary[f"{s}.{mode}"] = {
                "passages": len(recs), "usable": share(recs, "usable"), "usable_rv1_dev": share([x for x in recs if x["set"] == "rv1"], "usable"),
                "usable_rv28_dev": share([x for x in recs if x["set"] == "rv28"], "usable"),
                "mean_changed_usable": sum(x["changed"] for x in us) / max(len(us), 1), "unchanged_needs_work": share(nw, "unchanged"),
                "copy_rate": share(recs, "copy"), "ai_tone_usable": share(us, "ai_tone"), "tells_usable": share(us, "tells"),
                "guard_flagged_usable": share(us, "guard"), "usable_differing": sum(x["usable"] and not x["copy"] for x in recs),
                "by_bucket_usable": {f"{a}-{b}": sum(a <= x["changed"] < b for x in us) for a, b in BUCKETS}}
    rule = {}
    for mode in outs["A"]:
        a, r = summary[f"A.{mode}"], summary[f"R.{mode}"]
        rule[mode] = {"usable_drop_pts": round((a["usable"] - r["usable"]) * 100, 2), "usable_ok": (a["usable"] - r["usable"]) * 100 <= 1.0,
                      "changed_ratio": round(r["mean_changed_usable"] / max(a["mean_changed_usable"], 1e-9), 3),
                      "changed_ok": r["mean_changed_usable"] >= 0.9 * a["mean_changed_usable"],
                      "unchanged_needs_work_rise_pts": round((r["unchanged_needs_work"] - a["unchanged_needs_work"]) * 100, 2),
                      "unchanged_ok": (r["unchanged_needs_work"] - a["unchanged_needs_work"]) * 100 <= 2.0,
                      "ai_tone_ok": r["ai_tone_usable"] <= a["ai_tone_usable"] + 1e-9, "tells_ok": r["tells_usable"] <= a["tells_usable"] + 1e-9}
    if EXTRA:  # RS4d rule B's paired parts against RS4 (same session): usable not more than 1.0 below, changed-share ratio >= 0.9
        rule["ruleB_vs_RS4"] = {m: {"usable_drop_pts": round((summary[f"B.{m}"]["usable"] - summary[f"R.{m}"]["usable"]) * 100, 2),
                                    "usable_ok": (summary[f"B.{m}"]["usable"] - summary[f"R.{m}"]["usable"]) * 100 <= 1.0,
                                    "changed_ratio": round(summary[f"R.{m}"]["mean_changed_usable"] / max(summary[f"B.{m}"]["mean_changed_usable"], 1e-9), 3),
                                    "changed_ok": summary[f"R.{m}"]["mean_changed_usable"] >= 0.9 * summary[f"B.{m}"]["mean_changed_usable"]} for m in outs["B"]}
    res = {"passages": len(data), "summary": summary, "deterministic_rule_parts": rule,
           "rewrites_to_judge_estimate": len({(x["id"], x["out"]) for k in ("A.retry1", "R.retry1") for x in per[k] if x["usable"] and not x["copy"]})}
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    PER.write_text(json.dumps(per, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    return res


def judge_build(seed=52, attention=4):
    """One blind file: every distinct usable output that differs from its input, from either system's one-retry run, A-mid and RS2
    mixed, plus 8 attention items; the map (not for judges) says which system(s) wrote each item."""
    from . import rv25
    data = {r["id"]: r for r in rows()}
    per = json.loads(PER.read_text(encoding="utf-8"))
    found = {}
    for s in SYSTEMS:
        for x in per[f"{s}.retry1"]:
            if x["usable"] and not x["copy"]:
                found.setdefault((x["id"], x["out"]), []).append(s)
    rng = random.Random(seed)
    keys = sorted(found)
    rng.shuffle(keys)
    items, amap, used = [], {}, set()

    def qid():
        q = "m%06d" % rng.randrange(10 ** 6)
        while q in used:
            q = "m%06d" % rng.randrange(10 ** 6)
        used.add(q)
        return q
    for i, o in keys:
        q = qid()
        amap[q] = {"passage": i, "slice": data[i]["slice"], "set": data[i]["set"], "systems": found[(i, o)],
                   "kind": "shared" if len(found[(i, o)]) == 2 else f"{found[(i, o)][0]}_only"}
        items.append({"qid": q, "original": data[i]["text"], "rewrite": o})
    judged = {m["passage"] for m in amap.values()}
    rest = sorted(set(data) - judged) + sorted(judged)  # attention items from unjudged passages first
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
    JUDGE_MAP.write_text(json.dumps({"items": amap}, indent=1) + "\n", encoding="utf-8")
    JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    kinds = {k: sum(m.get("kind") == k for m in amap.values()) for k in ("shared", "A_only", "R_only")}
    print(f"{len(items)} items ({kinds}, {got_changed + got_same} attention) -> {JUDGE_FILE}; map {JUDGE_MAP}")


def tally_one(paths):
    from . import rv25
    from .rs1 import paired
    amap = json.loads(JUDGE_MAP.read_text(encoding="utf-8"))
    res = json.loads(OUT.read_text(encoding="utf-8"))
    per = json.loads(PER.read_text(encoding="utf-8"))
    items = {i["qid"]: i for i in json.loads(JUDGE_FILE.read_text(encoding="utf-8"))["items"]}
    labels, judges, void, split = rv25.agreed(paths, amap)
    by_text = {(m["passage"], items[q]["rewrite"]): q for q, m in amap["items"].items() if "passage" in m}
    shown = {s: {x["id"]: x for x in per[f"{s}.retry1"]} for s in SYSTEMS}

    def slip(s, i):  # 0 = nothing differing is shown, None = shown but not labelled (judges split), else 0 / 1
        x = shown[s][i]
        if not (x["usable"] and not x["copy"]):
            return 0
        q = by_text.get((i, x["out"]))
        return None if q not in labels else int(labels[q] == "changed")
    diffs, b, c, unl, nb, firstb = [], 0, 0, 0, 0, 0
    per_bucket = {f"{a}-{z}": {"A_slips": 0, "A_n": 0, "R_slips": 0, "R_n": 0} for a, z in BUCKETS}
    for i in shown["A"]:
        for s in SYSTEMS:
            x = shown[s][i]
            sl = slip(s, i)
            if x["usable"] and not x["copy"] and sl is not None:
                k = per_bucket[f"{BUCKETS[bucket(x['changed'])][0]}-{BUCKETS[bucket(x['changed'])][1]}"]
                k[f"{s}_n"] += 1
                k[f"{s}_slips"] += sl
        xa = shown["A"][i]
        nb += xa["usable"] and not xa["copy"]
        sa, sr = slip("A", i), slip("R", i)
        if shown["A"][i]["out"] == shown["R"][i]["out"]:
            diffs.append(0)
            continue
        if sa is None or sr is None:
            unl += 1
            diffs.append(0)
            continue
        diffs.append(sa - sr)
        b += sa > sr
        c += sa < sr
        if bucket(xa["changed"]) == 0:
            firstb += (sa > sr) - (sa < sr)
    mean, lo, hi = paired(diffs) if diffs else (0, 0, 0)
    p = rv.mcnemar_p(b, c)
    drop = (b - c) / max(nb, 1) * 100
    rate = lambda s: (lambda xs: sum(v for v in xs if v is not None) / max(sum(v is not None for v in xs), 1))(
        [slip(s, i) for i in shown[s] if shown[s][i]["usable"] and not shown[s][i]["copy"]])
    guards = res["deterministic_rule_parts"]["retry1"]
    best_p = rv.mcnemar_p(b + c, 0)
    other_buckets = (b - c) - firstb
    passed = bool(drop >= 3.0 and lo * 100 > 0 and p < 0.05 and other_buckets > 0 and all(v for k, v in guards.items() if k.endswith("_ok")))
    return {"judges": len(judges), "void": void, "split_items": split, "labelled_items": len(labels),
            "judged_items": len(by_text), "slip_rate_A_mid": rate("A"), "slip_rate_RS2": rate("R"),
            "A_mid_better": c, "RS2_better": b, "unlabelled_discordant": unl, "drop_points": round(drop, 2),
            "boot_ci_points": [round(lo * 100, 2), round(hi * 100, 2)], "mcnemar_p": p, "best_possible_p": best_p,
            "drop_outside_first_bucket": other_buckets, "by_bucket": per_bucket, "guards": guards,
            "verdict": "PASS" if passed else ("NOT DEMONSTRATED" if best_p >= 0.05 else "FAIL")}


def tally(*specs):
    """specs: "setup=ans1.json,ans2.json" per judge setup (sonnet=..., strict=...); PASS only if it passes on every setup, one only = SPLIT."""
    got = {name: tally_one(paths.split(",")) for name, paths in (s.split("=", 1) for s in specs)}
    vs = [t["verdict"] for t in got.values()]
    final = ("PASS" if all(v == "PASS" for v in vs) else "SPLIT" if "PASS" in vs else
             "NOT DEMONSTRATED" if all(v == "NOT DEMONSTRATED" for v in vs) else "FAIL")
    out = {"setups": got, "final": final}
    if ROUND == "rs4d":  # rule B's slip part: RS4d's point estimate not above RS4's judged rate (unpaired, runs/rv/rs4-tally.json)
        old = json.loads((rv.RUNS / "rs4-tally.json").read_text(encoding="utf-8"))["setups"]
        out["ruleB_slip"] = {k: {"RS4d": t["slip_rate_RS2"], "RS4": old[k]["slip_rate_RS2"], "ok": t["slip_rate_RS2"] <= old[k]["slip_rate_RS2"]}
                             for k, t in got.items() if k in old}
    (rv.RUNS / f"{ROUND}-tally.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"final": final, **{k: {x: y for x, y in t.items() if x != "by_bucket"} for k, t in got.items()}, **({"ruleB_slip": out["ruleB_slip"]} if "ruleB_slip" in out else {})}, indent=1))
    return out


def test():
    src = "The committee decided, after a very long and rather tedious discussion, to postpone the vote until next week."
    good = "The committee delayed the vote to next week after a long, tedious discussion."
    assert retry1(src, src, good) == good and retry1(src, good, src) == good
    assert retry1(src, "", "") == "" and bucket(0.1) == 0 and bucket(0.2) == 1 and bucket(0.3) == 2 and bucket(0.9) == 3
    print("rs2 eval test ok")


if __name__ == "__main__":
    {"test": test, "score": score, "judge-build": judge_build, "tally": tally}[sys.argv[1]](*sys.argv[2:])
