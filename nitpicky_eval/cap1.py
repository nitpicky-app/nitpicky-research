"""Sentence-start capitals: easy_merge.cap_starts (spell.CAP) as the last step on each tier's final output, on BF1
defaults (nitpicky_eval/bf1.py's bundle arms). The pass rule was fixed before scoring.

Tiers (reference outputs = BF1's bundle files, through bf1's layers; cached in runs/cap1-ref.<tier>.<set>.json):
  a  Standard-browser            bundle-b, std, "standard"
  b  Standard + MLM + commas     bundle, std, "+mlm+commas"
  c  Thorough + MLM + commas     bundle, thorough, "+mlm+commas"
  d  12B + spelling + MLM + commas  bundle, 12b, "+mlm+commas"
Variants: VARIANTS (spell.CAP parts). Where a variant changes no output of a set, its score is the reference's (same outputs).

uv run --extra models python -m nitpicky_eval.cap1 ref <tier> <sets>          (reference outputs; resumable per file)
uv run --extra models python -m nitpicky_eval.cap1 score <variant> <tier> <sets>   (-> runs/cap1.json)
uv run --no-sync python -m nitpicky_eval.cap1 check                             (the pass rule)
uv run --extra models python -m nitpicky_eval.cap1 test <variant> <tier>        (ONCE, adopted variant only: the two test halves)
"""
import json
import sys
from pathlib import Path

from . import bf1
from . import consolidate as c
from .easy_merge import cap_starts

VARIANTS = {"A": {"i_start"}, "B": {"i_start", "stops"}}
TIERS = {"a": ("bundle-b", "std", "standard"), "b": ("bundle", "std", "+mlm+commas"), "c": ("bundle", "thorough", "+mlm+commas"),
         "d": ("bundle", "12b", "+mlm+commas")}
RULE_SETS = ("dev", "casual-real-dev", "bea19-dev", "conll14", "cweb-tune", "voice", "casual")
RESULT = Path("runs/cap1.json")


def ref_path(tier, name):
    return Path(f"runs/cap1-ref.{tier}.{name}.json")


def ref(tier, sets):
    """[(source, the tier's final output)] per set, as bf1.score builds its layers."""
    from . import everyday_t6 as t6
    from .cs2 import apply
    arm, std_tier, layer = TIERS[tier]
    bf1.use(arm)
    t6.adopted()
    c.load_labels(bf1.LABELS)
    props, rw = c.read(c.MLM_CACHE), c.read(c.RW_CACHE)
    for name in sets.split(","):
        if ref_path(tier, name).exists():
            print(tier, name, "done")
            continue
        pairs = c.pairs_of(std_tier, name)
        if pairs is None:
            print(tier, name, "no outputs (n/a)")
            continue
        outs = [o for _, o in pairs] if layer == "standard" else apply(c.with_mlm(pairs, props, rw))
        ref_path(tier, name).write_text(json.dumps([[s, o] for (s, _), o in zip(pairs, outs)]), encoding="utf-8")
        print(tier, name, len(outs), "outputs")


def score(variant, tier, sets):
    from .everyday_others import owner_fixed
    from .pf import rows_of, score as pf_score
    arm, std_tier, layer = TIERS[tier]
    old = c.read(bf1.RESULT)[arm][std_tier]
    got = c.read(RESULT)
    for name in sets.split(","):
        if not ref_path(tier, name).exists():
            print(tier, name, "no reference outputs")
            continue
        pairs = [tuple(p) for p in json.loads(ref_path(tier, name).read_text(encoding="utf-8"))]
        outs = [cap_starts(s, o, VARIANTS[variant]) for s, o in pairs]
        changed = sum(a != b for (_, a), b in zip(pairs, outs))
        if changed == 0:
            line = {"ref": old[name][layer], "cap": old[name][layer], "same": True}
        else:
            memo = {}
            line = {"ref": pf_score(name, pairs, [o for _, o in pairs], memo), "cap": pf_score(name, pairs, outs, memo)}
            if name == "dev":
                rs = rows_of("dev")
                for k, xs in (("ref", [o for _, o in pairs]), ("cap", outs)):
                    line[k]["owner"] = owner_fixed({r["id"]: o for r, o in zip(rs, xs)}, rs)
            if name not in ("test", "casual-real-test"):  # the harness reproduces BF1's recorded number
                line["bf1_recorded"] = old[name][layer]
        line["changed"] = changed
        line["examples"] = [[a, b] for (_, a), b in zip(pairs, outs) if a != b][:12]
        got.setdefault(variant, {}).setdefault(tier, {})[name] = line
        print(variant, tier, name, json.dumps({k: v for k, v in line.items() if k != "examples"}), flush=True)
        RESULT.write_text(json.dumps(got, indent=1), encoding="utf-8")


def value(cell, name):
    return bf1.value(cell, name)


def check():
    """The pass rule in (a) and (b): everyday dev >= +0.3, casual-real dev changed <= +0.5 point, BEA dev, CoNLL and
    CWEB-tune each >= -0.3, fiction and casual each <= 5.0%. Several pass: the highest (b) everyday dev."""
    got, passing = c.read(RESULT), {}
    for v in VARIANTS:
        fails, devs = [], {}
        for tier in "ab":
            for name in RULE_SETS:
                cell = got.get(v, {}).get(tier, {}).get(name)
                if cell is None:
                    fails.append(f"{tier}/{name} missing")
                    continue
                x, y = value(cell["cap"], name), value(cell["ref"], name)
                bad = {"dev": x < y + 0.3, "casual-real-dev": x > y + 0.5, "bea19-dev": x < y - 0.3, "conll14": x < y - 0.3,
                       "cweb-tune": x < y - 0.3, "voice": x > 5.0, "casual": x > 5.0}[name]
                print(v, tier, name, round(y, 2), "->", round(x, 2), "FAIL" if bad else "ok")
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
        if TIERS[tier][1] == "12b" and name == "casual-real-test":
            continue
        rows_of(name)
        ref(tier, name)
        score(variant, tier, name)


if __name__ == "__main__":
    {"ref": ref, "score": score, "check": check, "test": test}[sys.argv[1]](*sys.argv[2:])
