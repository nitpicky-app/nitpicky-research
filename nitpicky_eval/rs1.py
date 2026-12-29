"""A deterministic slip guard and the NLI score as selection features in the rewriter's
best-of-4 (Thorough) and one-retry selection. Dev half only, existing A-mid decodes only (no decoding here), laptop CPU.

  python -m nitpicky_eval.rs1 test                 self-check (no models)
  python -m nitpicky_eval.rs1 run                  six systems on the 500 dev passages -> runs/rv/rs1.json (mechanical numbers)
  python -m nitpicky_eval.rs1 judge-build          data/rv/rs1-real.json + rs1-real-map.json (no system names, for the judges)
  python -m nitpicky_eval.rs1 tally sonnet=A1.json,A2.json strict=B1.json,B2.json   the pass rule per judge setup -> runs/rv/rs1-tally.json

Systems (names only in the map): D_T best of 4 by MBR, D_R one retry; HARD_* : a flagged candidate loses to a clean one and a pool that is
all flagged shows nothing; SOFT_* : the same, but an all-flagged pool falls back to D's pick.
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from . import rv, rv25b

MODEL = "nitpicky-rewriter-2b-rv23-mid-b12855"
NAMES = ["ban", "s14", "s15", "s16"]  # the four candidates of best of 4, in the product's order
RUN_NAMES = {"ban": f"{MODEL}.ban", "s14": f"{MODEL}.s14", "s15": f"{MODEL}.s15", "s16": f"{MODEL}.s16"}
D_SAVED = f"{MODEL}.ban-best4"
JUDGE_FILE, JUDGE_MAP, JUDGE_DIR = Path("data/rv/rs1-real.json"), Path("data/rv/rs1-real-map.json"), Path("data/rv/rs1-judge")
OUT = rv.RUNS / "rs1.json"
SYSTEMS = ("D_T", "HARD_T", "SOFT_T", "HARD2_T", "D_R", "HARD_R", "SOFT_R", "HARD2_R")
PARTNER = {"HARD_T": "D_T", "SOFT_T": "D_T", "HARD2_T": "D_T", "HARD_R": "D_R", "SOFT_R": "D_R", "HARD2_R": "D_R"}
QUALIFIERS = set("particularly especially mainly mostly largely primarily specifically only just very really quite".split())  # RS1 amendment
BUCKETS = ((0, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 9.0))
NLI_MIN = 0.5  # rw1.MEANING_MIN: the frozen text's "bidirectional NLI below 0.5"


def flags(src, out, meaning=1.0, extended=False):
    """The guard's flags for one candidate (RV25b's token-multiset guards for numbers, negation and certainty, rv.tense_shift,
    gates.names_in's names, and the NLI score): a list of names, empty = clean."""
    from collections import Counter as C

    from training.gates import names_in
    found = [k for k in ("numbers", "negation", "certainty", "tense") if rv25b.GUARDS[k](src, out)]
    if C(names_in(src)) != C(names_in(out)):
        found.append("names")
    if meaning < NLI_MIN:
        found.append("nli")
    if extended:  # guard B (RS1 amendment): quantifiers, attribution, qualifiers, a dropped capitalised location phrase
        found += [k for k in ("quantifiers", "attribution") if rv25b.GUARDS[k](src, out)]
        q = lambda t: C(w.lower() for w in rv25b.tokens(t) if w.lower() in QUALIFIERS)
        if q(src) != q(out):
            found.append("qualifiers")
        place = lambda t: C(re.findall(r"(?<![A-Za-z])(?:in|at|near|from|of)\s+([A-Z][a-z]+)", t))
        if place(src) - place(out):
            found.append("location")
    return found


def pick_hard(src, cands, ok, flagged, soft_fallback=None):
    """MBR among the candidates that pass `ok` and are not flagged; none -> `soft_fallback` (SOFT) or None (HARD)."""
    pool = [c for c, g, f in zip(cands, ok, flagged) if g and not f]
    return rv.mbr_pick(src, pool) if pool else soft_fallback


def systems(src, cands, ok, flagged, flagged2=None):
    """{system: shown candidate text (before the gate) or None} for the four candidates [ban, s14, s15, s16]."""
    d_t = rv.mbr_pick(src, cands)
    d_r = cands[0] if ok[0] else (cands[1] if ok[1] else cands[0])  # rv.retry1: the retry is shown only if it passes
    clean = lambda i: ok[i] and not flagged[i]
    hard_r = cands[0] if clean(0) else (cands[1] if clean(1) else None)
    hard_t = pick_hard(src, cands, ok, flagged)
    f2 = flagged2 if flagged2 is not None else flagged
    clean2 = lambda i: ok[i] and not f2[i]
    return {"D_T": d_t, "HARD_T": hard_t, "SOFT_T": hard_t if hard_t is not None else d_t, "HARD2_T": pick_hard(src, cands, ok, f2),
            "D_R": d_r, "HARD_R": hard_r, "SOFT_R": hard_r if hard_r is not None else d_r,
            "HARD2_R": cands[0] if clean2(0) else (cands[1] if clean2(1) else None)}


def load_candidates():
    data = rv.rows()
    runs = {k: rv.load(v) for k, v in RUN_NAMES.items()}
    return data, {r["id"]: [runs[k][r["id"]]["out"] for k in NAMES] for r in data}


def run():
    from .rewrite import passes
    rv.CACHE = rv.RUNS / "checks.force.jsonl"  # rvt's checks plus force's; new pairs are appended
    data, cands = load_candidates()
    pairs = [(r["text"], o) for r in data for o in cands[r["id"]]]
    found = dict(zip(pairs, rv.checks(pairs)))
    saved = rv.load(D_SAVED)
    shown, mism = {}, 0
    for r in data:
        src, cs = r["text"], cands[r["id"]]
        ok = [passes(src, c) for c in cs]
        fl = [flags(src, c, found[(src, c)]["meaning"]) for c in cs]
        fl2 = [flags(src, c, found[(src, c)]["meaning"], extended=True) for c in cs]
        s = systems(src, cs, ok, [bool(f) for f in fl], [bool(f) for f in fl2])
        mism += s["D_T"] != saved[r["id"]]["out"]
        out = {}
        for name, text in s.items():
            c = found[(src, text)] if text is not None else None
            usable = text is not None and rv.usable(src, text, c)
            out[name] = {"out": text, "usable": usable, "shown": text if usable else None, "changed": rv.changed(src, text) if text is not None else 0.0,
                         "ai_tone": bool(text is not None and rv.ai_tone(src, text)), "flags": flags(src, text, c["meaning"], extended=True) if text is not None else []}
        shown[r["id"]] = {"slice": r["slice"], "words": len(src.split()), "cand_flags": fl, "cand_flags2": fl2, "cand_ok": ok, "systems": out}
    summary = {}
    for name in SYSTEMS:
        rs = [(v["slice"], v["systems"][name]) for v in shown.values()]
        us = [s for _, s in rs if s["usable"]]
        nw = [s for sl, s in rs if sl == "needs_work"]
        summary[name] = {
            "passages": len(rs), "usable": len(us) / len(rs), "nothing_usable": 1 - len(us) / len(rs),
            "mean_changed_shown": sum(s["changed"] for s in us) / max(len(us), 1),
            "unchanged_needs_work": sum((not s["usable"]) or s["changed"] < rv.NEARLY_UNCHANGED for s in nw) / max(len(nw), 1),
            "ai_tone_shown": sum(s["ai_tone"] for s in us) / max(len(us), 1),
            "guard_flagged_shown": sum(bool(s["flags"]) for s in us) / max(len(us), 1),
            "by_bucket_shown": {f"{a}-{b}": sum(a <= s["changed"] < b for s in us) for a, b in BUCKETS}}
    differing = [i for i, v in shown.items() if len({v["systems"][n]["shown"] for n in SYSTEMS}) > 1]
    res = {"D_T_matches_saved_best4": len(shown) - mism, "passages": len(shown), "discordant_passages": len(differing), "summary": summary,
           "cand_flag_counts": dict(Counter(f for v in shown.values() for fl in v["cand_flags"] for f in fl)),
           "pool_all_flagged": sum(all(f or not ok for f, ok in zip(v["cand_flags"], v["cand_ok"])) for v in shown.values()),
           "per": shown}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per"}, indent=1))
    return res


def judge_build(seed=31, attention=4, controls=30):
    """One blind file: every distinct shown (passage, output) of the six systems on the passages where they do not all agree, 30 controls
    where all six agree on a shown output, 8 attention items. The map (not for judges) says which systems showed each item."""
    from . import rv25
    res = json.loads(OUT.read_text(encoding="utf-8"))
    data = {r["id"]: r for r in rv.rows()}
    rng = random.Random(seed)
    items, amap, used = [], {}, set()

    def qid():
        q = "m%06d" % rng.randrange(10 ** 6)
        while q in used:
            q = "m%06d" % rng.randrange(10 ** 6)
        used.add(q)
        return q
    same = []
    for i, v in sorted(res["per"].items()):
        outs = {n: v["systems"][n]["shown"] for n in SYSTEMS}
        if len(set(outs.values())) == 1:
            if next(iter(outs.values())) is not None and outs["D_T"].strip() != data[i]["text"].strip():
                same.append(i)
            continue
        for text in sorted({o for o in outs.values() if o is not None}):
            q = qid()
            amap[q] = {"passage": i, "slice": v["slice"], "kind": "discordant", "systems": [n for n in SYSTEMS if outs[n] == text]}
            items.append({"qid": q, "original": data[i]["text"], "rewrite": text})
    for i in rng.sample(same, min(controls, len(same))):
        q = qid()
        amap[q] = {"passage": i, "slice": res["per"][i]["slice"], "kind": "control", "systems": list(SYSTEMS)}
        items.append({"qid": q, "original": data[i]["text"], "rewrite": res["per"][i]["systems"]["D_T"]["shown"]})
    rest = [i for i in sorted(data) if i not in {m["passage"] for m in amap.values()}]
    rng.shuffle(rest)
    got_changed = got_same = 0
    for i in rest:  # attention items as rv25.real_build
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
    print(f"{len(items)} items ({sum(m.get('kind') == 'discordant' for m in amap.values())} discordant, "
          f"{sum(m.get('kind') == 'control' for m in amap.values())} control, {2 * attention} attention) -> {JUDGE_FILE}; map {JUDGE_MAP}")


def paired(diffs, rounds=10000, seed=13):
    """(mean, lo, hi) of a list of per-passage differences (D slip - arm slip) by paired bootstrap, 95%."""
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    return sum(diffs) / n, means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def bucket_of(share):
    return next(n for n, (a, b) in enumerate(BUCKETS) if a <= share < b)


def tally_one(paths):
    from . import rv25
    amap = json.loads(JUDGE_MAP.read_text(encoding="utf-8"))
    res = json.loads(OUT.read_text(encoding="utf-8"))
    labels, judges, void, split = rv25.agreed(paths, amap)
    by_text = {}  # (passage, text) -> qid
    items = {i["qid"]: i for i in json.loads(JUDGE_FILE.read_text(encoding="utf-8"))["items"]}
    for q, m in amap["items"].items():
        if "passage" in m:
            by_text[(m["passage"], items[q]["rewrite"])] = q
    out = {"judges": len(judges), "void": void, "split_items": split, "arms": {}}
    controls = [q for q, m in amap["items"].items() if m.get("kind") == "control" and q in labels]
    out["control_slip_rate"] = sum(labels[q] == "changed" for q in controls) / max(len(controls), 1)
    out["control_labelled"] = len(controls)
    slip = lambda i, text: 0 if text is None else (None if (i, text) not in by_text or by_text[(i, text)] not in labels else int(labels[by_text[(i, text)]] == "changed"))
    for arm, base in PARTNER.items():
        diffs, b, c, unl, n_base = [], 0, 0, 0, 0
        drop_by = [0] * len(BUCKETS)  # net slips removed (b - c) per edit-amount bucket of D's shown output
        for i, v in res["per"].items():
            d, a = v["systems"][base]["shown"], v["systems"][arm]["shown"]
            n_base += d is not None
            if d == a:
                diffs.append(0)
                continue
            sd, sa = slip(i, d), slip(i, a)
            if sd is None or sa is None:
                unl += 1
                diffs.append(0)
                continue
            diffs.append(sd - sa)
            b += sd > sa
            c += sd < sa
            if d is not None:
                drop_by[bucket_of(v["systems"][base]["changed"])] += (sd > sa) - (sd < sa)
        mean, lo, hi = paired(diffs) if diffs else (0, 0, 0)
        scale = len(diffs) / max(n_base, 1)  # the bootstrap is over all passages; the rule's points are over the passages D shows
        ps = rv.mcnemar_p(b, c)
        s, sb = res["summary"][arm], res["summary"][base]
        # passages are 500; the rule expresses the drop over the passages where D shows an output
        drop = (b - c) / max(n_base, 1) * 100
        guards = {"usable_drop_pts": round((sb["usable"] - s["usable"]) * 100, 2), "usable_ok": (sb["usable"] - s["usable"]) * 100 <= 1.0,
                  "nothing_shown_rise_pts": round((s["nothing_usable"] - sb["nothing_usable"]) * 100, 2),
                  "nothing_ok": (s["nothing_usable"] - sb["nothing_usable"]) * 100 <= 3.0,
                  "changed_ratio": round(s["mean_changed_shown"] / max(sb["mean_changed_shown"], 1e-9), 3), "changed_ok": s["mean_changed_shown"] >= 0.9 * sb["mean_changed_shown"],
                  "unchanged_needs_work_rise_pts": round((s["unchanged_needs_work"] - sb["unchanged_needs_work"]) * 100, 2),
                  "unchanged_ok": (s["unchanged_needs_work"] - sb["unchanged_needs_work"]) * 100 <= 2.0,
                  "ai_tone_ok": s["ai_tone_shown"] <= sb["ai_tone_shown"] + 1e-9}
        # most favourable p: every discordant labelled passage in the arm's favour
        best_p = rv.mcnemar_p(b + c, 0)
        slips_d = sum(1 for i, v in res["per"].items() if v["systems"][base]["shown"] and slip(i, v["systems"][base]["shown"]) == 1)
        guards["bucket_ok"] = sum(drop_by[1:]) > 0 or drop <= 0  # (6): the drop must not come from the first bucket alone
        passed = (drop >= 3.0 and lo > 0 and ps < 0.05 and all(guards[k] for k in guards if k.endswith("_ok")))
        out["arms"][arm] = {"vs": base, "b_arm_better": b, "c_arm_worse": c, "unlabelled_discordant": unl, "drop_points": round(drop, 2),
                            "boot_ci_points": [round(lo * 100 * scale, 2), round(hi * 100 * scale, 2)], "net_slips_removed_by_bucket": dict(zip((f"{a}-{b}" for a, b in BUCKETS), drop_by)),
                            "slip_rate_by_bucket": {name: {f"{a}-{b}": (lambda xs: [sum(xs), len(xs)])([slip(i, v["systems"][name]["shown"]) for i, v in res["per"].items()
                                                    if v["systems"][name]["shown"] is not None and a <= v["systems"][name]["changed"] < b
                                                    and slip(i, v["systems"][name]["shown"]) is not None]) for a, b in BUCKETS} for name in (base, arm)}, "mcnemar_p": ps, "best_possible_p": best_p,
                            "base_labelled_slips": slips_d, "guards": guards,
                            "verdict": "PASS" if passed else ("NOT DEMONSTRATED" if best_p >= 0.05 else "FAIL")}
    return out


def tally(*specs):
    """specs: "setup=ans1.json,ans2.json" for each judge setup (e.g. sonnet=..., strict=...). Every number is reported per setup; an
    arm PASSES only if it passes on every setup, PASS on one only is SPLIT (RS1 amendment)."""
    got = {}
    for spec in specs:
        name, paths = spec.split("=", 1)
        got[name] = tally_one(paths.split(","))
    verdicts = {arm: [t["arms"][arm]["verdict"] for t in got.values()] for arm in PARTNER}
    final = {arm: ("PASS" if all(v == "PASS" for v in vs) else "SPLIT" if "PASS" in vs else
                   "NOT DEMONSTRATED" if all(v == "NOT DEMONSTRATED" for v in vs) else "FAIL") for arm, vs in verdicts.items()}
    out = {"setups": got, "final": final}
    (rv.RUNS / "rs1-tally.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"final": final, **{k: {a: {x: y for x, y in v.items() if x in ("drop_points", "boot_ci_points", "mcnemar_p", "verdict")}
                                             for a, v in t["arms"].items()} for k, t in got.items()}}, indent=1))
    return out


def calib_test(sources=("data/rv/rv25-real.json",), key="data/rv/owner-calib-key.json", answers="data/rv/owner-calib-answers.json"):
    """Our disputed items: the four marked "changed?" must be caught by guard B (three by guard A too), and
    how many of the six he judged "same" the guard flags is printed (a guard flagging everything is useless). Skipped without data/."""
    if not all(Path(x).exists() for x in (*sources, key, answers)):
        print("calibration items not on disk: skipped")
        return
    items = {i["qid"]: i for f in sources for i in json.loads(Path(f).read_text(encoding="utf-8"))["items"]}
    owner = {i["qid"]: i["owner"] for i in json.loads(Path(answers).read_text(encoding="utf-8"))["items"]}
    got = {q: flags(items[q]["original"], items[q]["rewrite"], extended=True) for q in owner}
    changed = [q for q, o in owner.items() if o.startswith("changed?")]
    assert len(changed) == 4 and all("particularly" in o or "raised" in o or "it is" in o or "declared" in o for o in (owner[q] for q in changed))
    hit = [q for q in changed if got[q]]
    assert len(hit) >= 3, {q: (owner[q], got[q]) for q in changed}  # 'declared it' -> 'was declared' (a passive) has no token cue
    assert "qualifiers" in next(got[q] for q in changed if "particularly" in owner[q])
    assert "tense" in next(got[q] for q in changed if "it is" in owner[q])
    same = [q for q, o in owner.items() if o == "same"]
    print(f"calibration: guard B flags {len(hit)}/4 of the owner's 'changed?' items and {sum(bool(got[q]) for q in same)}/{len(same)} of his 'same' items:",
          {owner[q][:30]: got[q] for q in changed}, {q: got[q] for q in same if got[q]})


def test():
    src = "The company hired 12 people in 2019 and did not expect growth."
    assert flags(src, src) == []
    assert "numbers" in flags(src, src.replace("12", "20"))
    assert "negation" in flags(src, src.replace("did not expect", "expected"))
    assert "certainty" in flags(src, src.replace("did not expect", "did not expect, and would see"))
    assert "tense" in flags("It was big and had five rooms.", "It is big and has five rooms.")
    assert "names" in flags("He met Anna in Paris with Marie.", "He met Anna in Paris with Claire.")
    assert flags(src, src, meaning=0.3) == ["nli"]
    # selection: a flagged candidate loses to a clean one; all flagged -> HARD nothing, SOFT falls back
    s = "I saw him on Monday and he was happy."
    clean, bad = "I met him on Monday and he was pleased.", "I met him on Monday and he is pleased."
    ok = [True, True, True, True]
    got = systems(s, [bad, bad, clean, bad], ok, [True, True, False, True])
    assert got["HARD_T"] == clean and got["SOFT_T"] == clean and got["HARD_R"] is None and got["SOFT_R"] == bad
    got = systems(s, [bad] * 4, ok, [True] * 4)
    assert got["HARD_T"] is None and got["SOFT_T"] == got["D_T"] == bad and got["HARD_R"] is None
    got = systems(s, [bad, clean, bad, bad], ok, [True, False, True, True])
    assert got["HARD_R"] == clean and got["D_R"] == bad  # the first try passes the gate, so one-retry shows it; the guard retries
    got = systems(s, [bad, clean, bad, bad], [False, True, True, True], [True, False, True, True])
    assert got["D_R"] == clean and got["HARD_R"] == clean
    assert "qualifiers" in flags("It matters particularly here.", "It matters here.", extended=True) and "qualifiers" not in flags("It matters particularly here.", "It matters here.")
    assert "location" in flags("He lives in Paris now.", "He lives there now.", extended=True) and flags("He lives in Paris now.", "He lives in Paris today.", extended=True) == []
    assert "attribution" in flags("Officials said it rose.", "It rose.", extended=True)
    got = systems(s, [bad, clean, bad, bad], ok, [False, False, False, False], [True, False, True, True])
    assert got["HARD_R"] == bad and got["HARD2_R"] == clean and got["HARD2_T"] == clean
    calib_test()
    m, lo, hi = paired([1, 1, 1, 1, 0, 0, 0, 0, 0, 0] * 10)
    assert abs(m - 0.4) < 1e-9 and 0.25 < lo < m < hi < 0.55
    print("rs1 test ok")


if __name__ == "__main__":
    {"test": test, "run": run, "judge-build": judge_build, "tally": tally}[sys.argv[1]](*sys.argv[2:])
