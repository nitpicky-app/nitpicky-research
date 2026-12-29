"""everyday_commas' pass with the v2 judge (data/splice/model-cs2) on top of the
consolidated tiers (nitpicky_eval/consolidate.py outputs: Standard + MLM is the reference; Standard-browser and the 12B tier are
informational). Spots (run-on model + spaCy) are cached per text in runs/cs2-props.json, judge outputs in runs/cs2-judge.json.

uv run --extra models python -m nitpicky_eval.cs2 seed                (copy cached spots from everyday_commas / kinds caches)
uv run --extra models python -m nitpicky_eval.cs2 prep [seconds]      (spots the cache lacks; resumable, time-sliced)
uv run --extra models python -m nitpicky_eval.cs2 judge               (the v2 judge on every comma spot it has not read)
uv run --extra models python -m nitpicky_eval.cs2 tune                (t_judge on everyday dev, fresh sides <= 5.0%)
uv run --extra models python -m nitpicky_eval.cs2 score <t_judge>     (every set + the pass rule -> runs/cs2.json)
uv run --extra models python -m nitpicky_eval.cs2 test <t_judge>      (after adoption only: the two test halves, once)
"""
import json
import sys
import time
from pathlib import Path

from . import everyday_commas as cm

PROPS, JUDGED, RESULT = Path("runs/cs2-props.json"), Path("runs/cs2-judge.json"), Path("runs/cs2.json")
SETS = ("dev", "kinds-dev", "casual-real-dev", "bea19-dev", "conll14", "voice", "casual")
FRESH = ("fresh-fiction", "fresh-casual")
GRID = (0.1, 0.3, 0.5, 0.7, 0.9)
OWNER = ("Thanks for your letter, it was great to hear from you.",
         "Everything went really well, the music was great and the fans were loving it.")


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def tier_pairs(tier, name):
    """[(source, output)] of a consolidated tier: 'mlm' = Standard + MLM (reference), 'browser' = Standard alone, '12b' = 12B + MLM."""
    from . import consolidate as co
    if name in FRESH:
        return [(s, s) for s in Path(f"data/splice/{name}.txt").read_text(encoding="utf-8").splitlines()]
    pairs = co.pairs_of({"mlm": "std", "browser": "std", "12b": "12b"}[tier], name)
    if pairs is None:
        return None
    if tier == "browser":
        return pairs
    return list(zip([s for s, _ in pairs], co.with_mlm(pairs, co.read(co.MLM_CACHE), co.read(co.RW_CACHE))))


def wanted(names=SETS + FRESH, tiers=("mlm", "browser", "12b")):
    out = {}
    for t in tiers:
        for n in names:
            try:
                out.update(dict.fromkeys(o for _, o in tier_pairs(t, n) or ()))
            except KeyError:  # an MLM pass the consolidation has not made yet
                print(f"{t} {n}: MLM pass missing, skipped")
    return list(out)


def seed():
    props = read(PROPS)
    for f in list(Path("runs").glob("everyday-commas.*.json")) + list(Path("runs").glob("kinds-commas.*.json")):
        if "judge" in f.name or "test" in f.name or "result" in f.name:
            continue
        got = read(f)
        props.update({k: v for k, v in got.items() if k not in props})
    PROPS.write_text(json.dumps(props), encoding="utf-8")
    want = wanted()
    print(f"{len(props)} cached; {sum(w not in props for w in want)} of {len(want)} wanted texts left")


def prep(budget=480):
    props, t0, n = read(PROPS), time.time(), 0
    left = [w for w in wanted() if w not in props]
    for w in left:
        if time.time() - t0 > float(budget):
            break
        props[w] = cm.propose(w)
        n += 1
        if n % 300 == 0:
            PROPS.write_text(json.dumps(props), encoding="utf-8")
    PROPS.write_text(json.dumps(props), encoding="utf-8")
    print(f"{n} new in {time.time() - t0:.0f} s; {len(left) - n} left")


def judge():
    props, got = read(PROPS), read(JUDGED)
    todo = {w: props[w] for w in wanted() if w in props and w not in got}
    cm.JUDGE = cm.JUDGE_CS2
    got.update(cm.judged(todo))
    got.update({w: {} for w in todo if w not in got})  # texts with no comma spot
    JUDGED.write_text(json.dumps(got), encoding="utf-8")
    print(f"{len(got)} texts judged")


def setting(t):
    return {**cm.CS2, "t_judge": float(t)}


def outputs(tier, name, c):
    pairs = tier_pairs(tier, name)
    return pairs, apply([o for _, o in pairs], c)


def changed_share(name, c):
    pairs, out = outputs("mlm", name, c)
    return 100 * sum(a != b for (_, a), b in zip(pairs, out)) / len(pairs)


def tune():
    from .pf import score
    pairs = tier_pairs("mlm", "dev")
    print("reference dev:", score("dev", pairs, [o for _, o in pairs], {}))
    rows = []
    for t in GRID:
        c = setting(t)
        fresh = [round(changed_share(n, c), 1) for n in FRESH]
        d = score("dev", pairs, outputs("mlm", "dev", c)[1], {})
        rows.append((t, d["score"], fresh))
        print(f"t_judge {t}: dev {json.dumps(d)}; fresh fiction / casual changed {fresh[0]}% / {fresh[1]}%", flush=True)
    ok = [r for r in rows if max(r[2]) <= 5.0]
    best = max(ok, key=lambda r: (r[1], r[0]))
    print("CHOSEN t_judge:", best[0])


def score_all(t, tiers=("mlm", "browser", "12b")):
    from .pf import score
    c, res = setting(t), {"t_judge": float(t)}
    for tier in tiers:
        for name in SETS + FRESH:
            pairs = tier_pairs(tier, name)
            if pairs is None:
                continue
            memo, out = {}, outputs(tier, name, c)[1]
            if name in FRESH:
                line = {"cs2": round(100 * sum(a != b for (_, a), b in zip(pairs, out)) / len(pairs), 2)}
            else:
                line = {"ref": score(name, pairs, [o for _, o in pairs], memo), "cs2": score(name, pairs, out, memo)}
            line["texts_changed"] = sum(a != b for (_, a), b in zip(pairs, out))
            res.setdefault(tier, {})[name] = line
            print(tier, name, json.dumps(line), flush=True)
    r = res["mlm"]
    checks = {
        "kinds-dev run-on +2.15": r["kinds-dev"]["cs2"]["kinds"]["runon"] - r["kinds-dev"]["ref"]["kinds"]["runon"] >= 2.15,
        "everyday dev -0.3": r["dev"]["cs2"]["score"] >= r["dev"]["ref"]["score"] - 0.3,
        "casual-real-dev +1.0 pt": r["casual-real-dev"]["cs2"]["all"] <= r["casual-real-dev"]["ref"]["all"] + 1.0,
        "BEA dev -1.0": r["bea19-dev"]["cs2"] >= r["bea19-dev"]["ref"] - 1.0,
        "CoNLL -1.0": r["conll14"]["cs2"] >= r["conll14"]["ref"] - 1.0,
        "fiction <= 5.0%": r["voice"]["cs2"] <= 5.0,
        "casual <= 5.0%": r["casual"]["cs2"] <= 5.0,
    }
    res["rule"] = {"checks": checks, "adopt": all(checks.values())}
    print("RULE:", json.dumps(checks), "->", "ADOPT" if all(checks.values()) else "NOT ADOPTED")
    res["owner"] = owner(t)
    RESULT.write_text(json.dumps(res, indent=1), encoding="utf-8")


def owner(t):
    """Our spot sentences (everyday dev rows) through each tier with CS2."""
    out = {}
    for tier in ("browser", "mlm", "12b"):
        pairs, outs = outputs(tier, "dev", setting(t))
        by = {s: o for (s, _), o in zip(pairs, outs)}
        out[tier] = [by.get(s) for s in OWNER]
        print(tier, out[tier])
    return out


def apply(outs, c=None):
    """The adopted comma pass (everyday_commas.CS2) on a tier's outputs; spots and judge outputs the caches lack are made and saved."""
    props, got = read(PROPS), read(JUDGED)
    new = {o: cm.propose(o) for o in dict.fromkeys(outs) if o not in props}
    if new:
        props.update(new)
        PROPS.write_text(json.dumps(props), encoding="utf-8")
    todo = {o: props[o] for o in dict.fromkeys(outs) if o not in got}
    if todo:
        cm.JUDGE = cm.JUDGE_CS2
        got.update(cm.judged(todo))
        got.update({o: {} for o in todo if o not in got})
        JUDGED.write_text(json.dumps(got), encoding="utf-8")
    out = []
    for o in outs:
        prop = [dict(s) for s in props[o]]
        for s in prop:
            if str(s["k"]) in got[o]:
                s["judge"], s["par"], s["cut_min"] = got[o][str(s["k"])]
        out.append(cm.apply_decisions(o, prop, c or cm.CS2))
    return out


def test(t):
    """After adoption only, ONCE: the everyday test half and casual-real-test (hashes checked by pf.rows_of), Standard + MLM vs + CS2."""
    from .pf import rows_of, score
    for name in ("test", "casual-real-test"):
        rows_of(name)  # checks the SHA
        pairs, out = outputs("mlm", name, setting(t))
        memo = {}
        line = {"ref": score(name, pairs, [o for _, o in pairs], memo), "cs2": score(name, pairs, out, memo)}
        print(name, json.dumps(line), flush=True)
        res = read(RESULT)
        res.setdefault("test", {})[name] = line
        RESULT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"seed": seed, "prep": prep, "judge": judge, "tune": tune, "score": score_all, "test": test}[sys.argv[1]](*sys.argv[2:])
