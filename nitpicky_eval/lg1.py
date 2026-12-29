"""DeBERTa-large main tagger on SE2's recipe, scored by its pass rule (one arm, plain p < 0.05). DEV SETS ONLY.

The arm = the Standard stack with the LG1 tagger as main + context model (mc2_score with MC2_NAME=lg1 writes runs/mc2-final.LG1.<set>.json),
then MC8's layer on top (as mc9 arm T). Reference = runs/mc2-final.MC8.<set>.json (mc9.ref_scores asserts it reproduces 57.01 / 4.09 / 29.37 ...).

MC2_NAME=lg1 uv run --extra models python -m nitpicky_eval.mc2_score fetch | labels | prep <set> | std LG1 <set> | mlm | score
MC2_NAME=lg1 uv run --extra models python -m nitpicky_eval.lg1 armT [seconds]     (MC8 on the LG1 texts, then the rule -> runs/lg1-score.json)
uv run --no-sync python -m nitpicky_eval.lg1 selftest
"""
import json
import sys
from pathlib import Path

from . import mc2_score as m2
from . import mc9

ARM = "LG1T"  # runs/mc2-final.LG1T.<set>.json: the LG1 tagger's final texts + MC8's layer
RESULT = Path("runs/lg1-score.json")
P_BAR = 0.05  # one arm: no Bonferroni


def verdict(res_new, res_ref, b, c, p):
    """PASS-DEV per LG1: item 1 (everyday dev >= ref + 1.0 and McNemar p < 0.05 on the error items), item 2 (the two kind scores >= ref), item 3 (MC9's guards)."""
    kind = lambda r, n, k: r[n]["kinds"][k]
    mean = lambda r: round(sum(r[x] for x in m2.RULE_SETS) / 3, 2)
    cr = lambda r: r["casual-real-dev"]["all"]
    e = 1e-9
    items = {"1 everyday dev >= ref + 1.0": res_new["dev"]["score"] >= res_ref["dev"]["score"] + 1.0 - e,
             f"1 McNemar p < {P_BAR}": p < P_BAR and b > c,
             "2 kinds-dev missing kind score >= ref": kind(res_new, "kinds-dev", "missing") >= kind(res_ref, "kinds-dev", "missing") - e,
             "2 everyday dev real-word kind score >= ref": kind(res_new, "dev", "realword") >= kind(res_ref, "dev", "realword") - e}
    guards = {"BEA dev >= ref - 1.0": res_new["bea19-dev"] >= res_ref["bea19-dev"] - 1.0 - e,
              "CoNLL >= ref - 1.0": res_new["conll14"] >= res_ref["conll14"] - 1.0 - e,
              "mean(cweb-tune, GMEG-wiki, BEA dev) >= ref - 0.5": mean(res_new) >= mean(res_ref) - 0.5 - e,
              "casual-real dev changed <= ref + 0.5": cr(res_new) <= cr(res_ref) + 0.5 + e,
              "fiction <= ref + 1.0 and <= 5.0": res_new["voice"] <= res_ref["voice"] + 1.0 + e and res_new["voice"] <= 5.0 + e,
              "casual style <= ref + 1.0 and <= 5.0": res_new["casual"] <= res_ref["casual"] + 1.0 + e and res_new["casual"] <= 5.0 + e,
              "spelling kind (everyday dev) >= ref - 1.0": kind(res_new, "dev", "spelling") >= kind(res_ref, "dev", "spelling") - 1.0 - e}
    return items, guards, ("PASS-DEV" if all(items.values()) and all(guards.values()) else "FAIL")


def mcnemar_items(new, ref):
    """b = error items of everyday dev fixed by the arm and not by the reference, c = the reverse (mc2_score.tests' arithmetic over every kind)."""
    from .mc1 import judge_one
    from .pf import rows_of
    rows = rows_of("dev")
    o = {a: json.loads(Path(f"runs/mc2-final.{a}.dev.json").read_text(encoding="utf-8")) for a in (new, ref)}
    fixed = {a: {r["id"] for r, t in zip(rows, o[a]) if r["text"] != r["fixed"] and judge_one(t, r["text"], r["fixed"])} for a in o}
    b, c = len(fixed[new] - fixed[ref]), len(fixed[ref] - fixed[new])
    from .mc import mcnemar
    return b, c, mcnemar(b, c), sum(r["text"] != r["fixed"] for r in rows)


def armT(budget=500):
    assert m2.NAME == "lg1", "run with MC2_NAME=lg1"
    import time

    from . import mc8
    from .pf import score as pf_score
    t0 = time.time()
    cache = mc8.read(mc8.CACHE)
    for name in m2.SETS:
        outs = mc9.final(m2.ARM, name)
        todo = [x for x in dict.fromkeys(outs) if x not in cache]
        for x in todo:
            if time.time() - t0 > float(budget):
                mc8.CACHE.write_text(json.dumps(cache), encoding="utf-8")
                return print(f"budget spent in {name}; run again")
            cache[x] = mc8.proposals(x)
        mc8.CACHE.write_text(json.dumps(cache), encoding="utf-8")
        new = [mc8.apply(x, cache[x], **mc8.ADOPTED_KW) for x in outs]
        Path(f"runs/mc2-final.{ARM}.{name}.json").write_text(json.dumps(new), encoding="utf-8")
        print(name, "MC8 edits on the LG1 tagger's texts:", sum(a != b for a, b in zip(outs, new)), flush=True)
    res_ref, memo, res_new = mc9.ref_scores(), {}, {}
    for name in m2.SETS:
        res_new[name] = pf_score(name, m2.pairs_of("ref", name), mc9.final(ARM, name), memo)
        print("LG1", name, json.dumps(res_new[name]), flush=True)
    b, c, p, n = mcnemar_items(ARM, mc9.REF)
    items, guards, v = verdict(res_new, res_ref, b, c, p)
    out = {"p_bar": P_BAR, "scores_ref": res_ref, "scores_arm": res_new, "everyday_dev_mcnemar": {"newly_fixed": b, "newly_lost": c, "p": p, "error_items": n},
           "items": items, "guards": guards, "verdict": v}
    RESULT.write_text(json.dumps(out, indent=1, default=list), encoding="utf-8")
    print("McNemar b/c/p:", b, c, round(p, 4), "\nitems:", items, "\nguards:", guards, "\nverdict:", v)


def selftest():
    ref = {"dev": {"score": 57.0, "kinds": {"missing": 0, "realword": 29.0, "spelling": 80.0}}, "kinds-dev": {"kinds": {"missing": 4.0}}, "bea19-dev": 55.0, "conll14": 58.0,
           "cweb-tune": 50.0, "gmeg-wiki-dev": 60.0, "casual-real-dev": {"all": 25.0}, "voice": 4.0, "casual": 3.0}
    new = json.loads(json.dumps(ref))
    new["dev"]["score"] = 58.2
    assert verdict(new, ref, 30, 8, 0.001)[2] == "PASS-DEV"
    assert verdict(new, ref, 30, 8, 0.06)[2] == "FAIL"          # p over the bar
    new["dev"]["score"] = 57.9
    assert verdict(new, ref, 30, 8, 0.001)[2] == "FAIL"         # under +1.0
    new["dev"]["score"] = 58.2
    new["kinds-dev"] = {"kinds": {"missing": 3.9}}
    assert verdict(new, ref, 30, 8, 0.001)[2] == "FAIL"         # missing kind below the reference
    new["kinds-dev"] = {"kinds": {"missing": 4.0}}
    new["voice"] = 5.1
    assert verdict(new, ref, 30, 8, 0.001)[2] == "FAIL"         # style guard
    print("lg1 selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1] == "selftest" else {"armT": armT}[sys.argv[1]](*sys.argv[2:])
