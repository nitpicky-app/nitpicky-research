"""Proper-noun capitals: easy_merge.cap_starts parts "proper" / "seasons" (spell.CAP) as the last step on each tier's
final output, on the current defaults (BF1 + CAP1). The pass rule was fixed before scoring.

Reference outputs: CAP1's cached BF1 bundle outputs (runs/cap1-ref.<tier>.<set>.json, nitpicky_eval/cap1.py) through cap_starts with
CAP1, i.e. what consolidate.final gives today; a variant runs cap_starts with its parts on the same cached outputs. Where a variant
changes no output of a set, its score is the reference's (CAP1's recorded variant A number, runs/cap1.json).

uv run --extra models python -m nitpicky_eval.cap2 score <variant> <tier> <sets>   (-> runs/cap2.json)
uv run --no-sync python -m nitpicky_eval.cap2 check                             (the pass rule)
uv run --extra models python -m nitpicky_eval.cap2 test <variant> <tier>        (ONCE, adopted variant only: the two test halves)
"""
import json
import sys
from pathlib import Path

from . import cap1
from . import consolidate as c
from .easy_merge import cap_starts

CAP1 = {"i_start"}
VARIANTS = {"V1": CAP1 | {"proper"}, "V2": CAP1 | {"proper", "seasons"}}
RESULT = Path("runs/cap2.json")


def row_counts(rows, ref, new):
    """(new fixes, new false alarms) over the changed rows."""
    from .everyday import norm
    from .github_typo import verdict
    fix = fa = 0
    for r, a, b in zip(rows, ref, new):
        if a == b:
            continue
        if r["text"] == r["fixed"]:
            was, now = norm(a) != norm(r["text"]), norm(b) != norm(r["text"])
            fix, fa = fix + (was and not now), fa + (now and not was)
        else:
            va, vb = verdict(a, r["text"], r["fixed"]), verdict(b, r["text"], r["fixed"])
            fix += vb == "fixed" and va != "fixed"
            fa += va == "fixed" and vb != "fixed" or vb == "wrong" and va != "wrong"
    return fix, fa


def score(variant, tier, sets):
    from .everyday_others import owner_fixed
    from .pf import rows_of, score as pf_score
    recorded = c.read(cap1.RESULT)["A"][tier]
    got = c.read(RESULT)
    for name in sets.split(","):
        if not cap1.ref_path(tier, name).exists():
            print(tier, name, "no reference outputs")
            continue
        raw = [tuple(p) for p in json.loads(cap1.ref_path(tier, name).read_text(encoding="utf-8"))]
        pairs = [(s, cap_starts(s, o, CAP1)) for s, o in raw]
        outs = [cap_starts(s, o, VARIANTS[variant]) for s, o in raw]
        ref = [o for _, o in pairs]
        changed = sum(a != b for a, b in zip(ref, outs))
        if changed == 0:
            line = {"ref": recorded[name]["cap"], "cap": recorded[name]["cap"], "same": True}
        else:
            memo = {}
            line = {"ref": pf_score(name, pairs, ref, memo), "cap": pf_score(name, pairs, outs, memo),
                    "cap1_recorded": recorded[name]["cap"] if name in recorded else None}  # the reference reproduces CAP1's A
            if name in ("dev", "test"):
                rs = rows_of(name)
                line["new_fixes"], line["new_false_alarms"] = row_counts(rs, ref, outs)
                if name == "dev":
                    for k, xs in (("ref", ref), ("cap", outs)):
                        line[k]["owner"] = owner_fixed({r["id"]: o for r, o in zip(rs, xs)}, rs)
        line["changed"] = changed
        line["examples"] = [[a, b] for a, b in zip(ref, outs) if a != b][:40]
        got.setdefault(variant, {}).setdefault(tier, {})[name] = line
        print(variant, tier, name, json.dumps({k: v for k, v in line.items() if k != "examples"}), flush=True)
        RESULT.write_text(json.dumps(got, indent=1), encoding="utf-8")


def check():
    """The pass rule in (a) and (b): everyday dev >= +0.2 and new false alarms <= new fixes on the changed dev rows,
    casual-real dev changed <= +0.5 point, BEA dev, CoNLL and CWEB-tune each >= -0.3, fiction and casual each <= 5.0%. Both pass:
    the higher (b) everyday dev."""
    got, passing = c.read(RESULT), {}
    for v in VARIANTS:
        fails, devs = [], {}
        for tier in "ab":
            for name in cap1.RULE_SETS:
                cell = got.get(v, {}).get(tier, {}).get(name)
                if cell is None:
                    fails.append(f"{tier}/{name} missing")
                    continue
                x, y = cap1.value(cell["cap"], name), cap1.value(cell["ref"], name)
                bad = {"dev": x < y + 0.2 or cell.get("new_false_alarms", 0) > cell.get("new_fixes", 0),
                       "casual-real-dev": x > y + 0.5, "bea19-dev": x < y - 0.3, "conll14": x < y - 0.3, "cweb-tune": x < y - 0.3,
                       "voice": x > 5.0, "casual": x > 5.0}[name]
                extra = f" fixes {cell.get('new_fixes', 0)} false alarms {cell.get('new_false_alarms', 0)}" if name == "dev" else ""
                print(v, tier, name, round(y, 2), "->", round(x, 2), extra, "FAIL" if bad else "ok")
                if bad:
                    fails.append(f"{tier}/{name}")
                if name == "dev":
                    devs[tier] = x
        print(v, "PASS" if not fails else f"FAIL {fails}")
        if not fails:
            passing[v] = devs["b"]
    best = max(passing, key=passing.get) if passing else None
    print("ADOPT:", best)
    return best


def test(variant, tier):
    """ONCE, after the dev decision, the adopted variant only: everyday test and casual-real test (pf.rows_of checks the SHAs)."""
    from .pf import rows_of
    for name in ("test", "casual-real-test"):
        if cap1.TIERS[tier][1] == "12b" and name == "casual-real-test":
            continue
        rows_of(name)
        score(variant, tier, name)


if __name__ == "__main__":
    {"score": score, "check": check, "test": test}[sys.argv[1]](*sys.argv[2:])
