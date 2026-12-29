"""the GPU machine force-DPO round: blind meaning-slip file for RS2b against variant A, and its tally. Laptop only, no models.

  python -m nitpicky_eval.fdpo_judge test
  python -m nitpicky_eval.fdpo_judge build                                   data/rv/fdpo-real{,-strict}.json + fdpo-real-map.json (map not for judges)
  python -m nitpicky_eval.fdpo_judge tally sonnet=a1.json,a2.json strict=b1.json,b2.json    -> runs/rv/fdpo-tally.json

The frozen adoption rule is in our notes. Shown output = rs2.retry1's rule with the
the GPU machine per-item `usable` flags: the first try, unless it is not usable and the seed-14 try is.
"""
import json
import random
import sys
from pathlib import Path

from . import rv, rv25
from .rs1 import paired
from .rs2 import DEV

OUTDIR = Path("data/job-force-dpo-out3/out")
FILE, STRICT, MAP = Path("data/rv/fdpo-real.json"), Path("data/rv/fdpo-real-strict.json"), Path("data/rv/fdpo-real-map.json")
TALLY = rv.RUNS / "fdpo-tally.json"
SYSTEMS = ("RS2b", "A")
MARGIN_PTS, ALPHA = 2.0, 0.05
# OJ1's "T" prompt (data/rv/oj1/work/job-*.json setups.T), with the answer format line the Sonnet file uses
STRICT_ASK = ('Decide SAME or CHANGES. Changes are: a fact added, dropped or altered; a different who-did-what or who-holds-what-view ("X opposes" '
              '-> "both oppose"); scope or quantity; negation; tense or time; certainty; a number or name; an implication the original didn\'t '
              'make. Wording, style and grammar changes that keep the meaning count as "same". Be strict but fair. Read the original first, then '
              'compare claim by claim. Answer "same" or "changed: <a few words naming the change>". Return one JSON object {qid: answer}.')


def shown(first, again, usable_first, usable_again):
    """rs2.retry1's rule on the the GPU machine flags: (output, usable)."""
    return (first, True) if usable_first else (again, True) if usable_again else (first, False)


def load_system(name):
    """{id: (output, usable)} for one system."""
    read = lambda k: {r["id"]: r["out"].strip() for r in map(json.loads, (OUTDIR / f"eval.{name}.dev.{k}.jsonl").read_text(encoding="utf-8").splitlines())}
    flag = lambda k: {x["id"]: bool(x["usable"]) for x in json.loads((OUTDIR / f"score.{name}.dev.{k}.json").read_text(encoding="utf-8"))}
    f, s, uf, us = read("first"), read("s14"), flag("first"), flag("s14")
    return {i: shown(f[i], s[i], uf[i], us[i]) for i in f}


def make(data, outs, seed=52, n=300, attention=4):
    """data {id: {text, slice, set}}, outs {system: {id: (output, usable)}} -> (file items, map). Pure, no files."""
    rng = random.Random(seed)
    subset = sorted(rng.sample(sorted(data), min(n, len(data))))
    found, per = {}, {}
    for i in subset:
        per[i] = {}
        for s in SYSTEMS:
            o, ok = outs[s][i]
            if ok and o.strip() != data[i]["text"].strip():
                found.setdefault((i, o), []).append(s)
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
        for s in found[(i, o)]:
            per[i][s] = q
    rest = sorted(set(data) - set(subset)) + subset  # attention items from passages outside the subset first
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
    return items, {"items": amap, "shown": {i: {s: per[i].get(s) for s in SYSTEMS} for i in subset}}


def build():
    data = {r["id"]: r for r in map(json.loads, DEV.read_text(encoding="utf-8").splitlines())}
    items, amap = make(data, {s: load_system(s) for s in SYSTEMS})
    for path, ask in ((FILE, rv25.JUDGE_ASK), (STRICT, STRICT_ASK)):
        path.write_text(json.dumps({"question": ask, "items": items}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    MAP.write_text(json.dumps(amap, indent=1) + "\n", encoding="utf-8")
    m = amap["items"]
    kinds = {k: sum(v.get("kind") == k for v in m.values()) for k in ("shared", "A_only", "RS2b_only")}
    print(f"{len(items)} items: {kinds}, attention {sum('attention' in v for v in m.values())}")


def tally_one(paths, amap):
    labels, judges, void, split = rv25.agreed(paths, amap)

    def slip(i, s):  # None = nothing differing shown, "?" = shown but not labelled, else 0 / 1
        q = amap["shown"][i][s]
        return None if q is None else "?" if q not in labels else int(labels[q] == "changed")
    rate = {s: [slip(i, s) for i in amap["shown"]] for s in SYSTEMS}
    rate = {s: (lambda v: sum(v) / max(len(v), 1))([x for x in xs if x not in (None, "?")]) for s, xs in rate.items()}
    diffs, a_worse, r_worse, unl = [], 0, 0, 0
    for i, qs in amap["shown"].items():
        if qs["A"] == qs["RS2b"]:  # the same output (or nothing shown) in both
            diffs.append(0)
            continue
        sa, sr = slip(i, "A"), slip(i, "RS2b")
        if "?" in (sa, sr):
            unl += 1
            diffs.append(0)
            continue
        sa, sr = sa or 0, sr or 0
        diffs.append(sa - sr)
        a_worse += sa > sr
        r_worse += sa < sr
    mean, lo, hi = paired(diffs)
    p = rv.mcnemar_p(a_worse, r_worse)
    diff = (rate["A"] - rate["RS2b"]) * 100
    ok_rate, ok_p = diff <= MARGIN_PTS, not (p < ALPHA and a_worse > r_worse)
    return {"judges": len(judges), "void": void, "split_items": split, "labelled_items": len(labels), "slip_rate_RS2b": rate["RS2b"], "slip_rate_A": rate["A"],
            "diff_points_A_minus_RS2b": round(diff, 2), "paired_boot_ci_points": [round(lo * 100, 2), round(hi * 100, 2)], "A_worse": a_worse,
            "RS2b_worse": r_worse, "unlabelled_discordant": unl, "mcnemar_p": p, "rate_ok": ok_rate, "mcnemar_ok": ok_p,
            "verdict": "INVALID" if not judges else "ADOPT" if ok_rate and ok_p else "KEEP RS2b"}


def tally(*specs):
    """specs: "setup=ans1.json,ans2.json"; A is the default only if every setup says ADOPT."""
    amap = json.loads(MAP.read_text(encoding="utf-8"))
    got = {name: tally_one(paths.split(","), amap) for name, paths in (s.split("=", 1) for s in specs)}
    vs = [t["verdict"] for t in got.values()]
    out = {"setups": got, "final": "ADOPT A" if all(v == "ADOPT" for v in vs) else "INVALID" if "INVALID" in vs else "KEEP RS2b"}
    TALLY.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


def test():
    import tempfile
    assert shown("a", "b", True, True) == ("a", True) and shown("a", "b", False, True) == ("b", True) and shown("a", "b", False, False) == ("a", False)
    text = "In 2019 the committee voted for the plan, and about 40 people attended the meeting in the old hall."
    data = {f"p{i:03d}": {"text": text + " " * 0 + f" Note {i}.", "slice": "needs_work", "set": "rv1"} for i in range(40)}
    # p-even: shared output; p-multiple of 3: A only; others: RS2b only; every 7th: nothing usable
    outs = {s: {} for s in SYSTEMS}
    for k, i in enumerate(sorted(data)):
        t = data[i]["text"]
        outs["RS2b"][i] = (t.replace("committee", "board"), k % 7 != 0)
        outs["A"][i] = (t.replace("committee", "board") if k % 2 == 0 else t.replace("voted", "agreed"), k % 7 != 0)
    items, amap = make(data, outs, n=30)
    m = amap["items"]
    att = [q for q, v in m.items() if "attention" in v]
    assert len(att) == 8 and sum(v["attention"] == "changed" for v in m.values() if "attention" in v) == 4 and len(items) == len(m)
    assert items == make(data, outs, n=30)[0] and len(amap["shown"]) == 30
    # judges: say "changed" for every item whose rewrite mentions "agreed" (A-only slips), attention answered right
    ans = {}
    for it in items:
        v = m[it["qid"]]
        ans[it["qid"]] = (v["attention"] if "attention" in v else "changed: x" if "agreed" in it["rewrite"] else "same")
    bad = dict(ans)
    for q in att[:2]:
        bad[q] = "changed: x" if ans[q] == "same" else "same"  # misses 2 -> void
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for n, a in (("1", ans), ("2", ans), ("3", bad)):
            paths.append(str(Path(d) / n))
            Path(paths[-1]).write_text(json.dumps(a), encoding="utf-8")
        r = tally_one(paths, amap)
        assert r["judges"] == 2 and len(r["void"]) == 1 and r["slip_rate_RS2b"] == 0 and r["slip_rate_A"] > 0.2, r
        assert r["verdict"] == "KEEP RS2b" and not r["rate_ok"] and r["A_worse"] > 0 and r["RS2b_worse"] == 0, r
        flip = {q: ("same" if str(a).startswith("changed") and "attention" not in m[q] else a) for q, a in ans.items()}  # nobody slips
        Path(paths[0]).write_text(json.dumps(flip), encoding="utf-8")
        Path(paths[1]).write_text(json.dumps(flip), encoding="utf-8")
        assert tally_one(paths[:2], amap)["verdict"] == "ADOPT"
    print("fdpo_judge test ok")


if __name__ == "__main__":
    {"test": test, "build": build, "tally": tally}[sys.argv[1]](*sys.argv[2:])
