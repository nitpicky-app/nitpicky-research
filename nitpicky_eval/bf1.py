"""Four fixes on the consolidated tiers (nitpicky_eval/consolidate.py), each behind a
named setting, scored alone against the consolidated reference and then as a bundle. The pass rule was fixed before scoring.

Arms (consolidate.ARM suffix on the output files; the reference is the consolidated files themselves):
  case      spell.BF {agree_case}      fix 1: "were you able" -> "where" (easy_merge.agree)
  rerank    spell.BF {keep_rerank}     fix 2: "denigy" -> "density" (spell.channel_pick)
  sp0 / sp1-<part>                     fix 3: the browser tier's spelling-precision setting (Standard alone)
  keep      MLM knob keep = KEEP       fix 4: the MLM on web text (everyday_mlm.apply_decisions); Standard outputs are the reference's
  bundle    the adopted fixes together (desktop tiers); bundle-b: the browser tier's own (fix 3's setting); cap1 / cap1-b: those + CAP1

uv run --extra models python -m nitpicky_eval.bf1 std <arm> <tier> <set>      (Standard outputs; resumable per file)
uv run --extra models python -m nitpicky_eval.bf1 mlm <arm> [seconds]         (MLM + detector passes the arm's outputs need)
uv run --extra models python -m nitpicky_eval.bf1 score <arm> <tier> <sets>   (-> runs/bf1.json)
uv run --extra models python -m nitpicky_eval.bf1 spot <arm> <out.tsv>        (consolidate.spot on the arm)
"""
import json
import sys
from pathlib import Path

from . import consolidate as c

KEEP = 0.98  # fix 4's threshold, chosen on everyday dev + casual-real dev
SP1 = ("common", "vowelless", "foreign_text")
NL = chr(10)
RESULT, LABELS = Path("runs/bf1.json"), Path("runs/bf1-labels.se2.json")
BUNDLE = {"BF": {"agree_case", "keep_rerank", "rerank_order"}, "knobs": {"keep": KEEP}}  # the adopted fixes
BROWSER_SP = {"vowelless", "foreign_text"}  # fix 3: SP1 minus "common"
CAP1 = {"i_start"}  # CAP1, variant A (spell.CAP1)


def arm(name):
    """(file suffix, spell overrides, MLM knobs) for an arm. "<sp arm>+fix": that SP setting with fixes 1 and 2 on (informational)."""
    if name.endswith("+fix"):
        suffix, over, _ = arm(name[:-4])
        return suffix + "+fix", {**over, "BF": {"agree_case", "keep_rerank"}}, {}
    if name == "ref":
        return "", {}, {}
    if name == "case":
        return ".bf-case", {"BF": {"agree_case"}}, {}
    if name == "rerank":
        return ".bf-rerank", {"BF": {"keep_rerank"}}, {}
    if name == "rerank2":  # the retry: reorders sure fixes only
        return ".bf-rerank2", {"BF": {"keep_rerank", "rerank_order"}}, {}
    if name == "keep":
        return "", {}, {"keep": KEEP}
    if name in ("sp0", "sp1"):
        return f".bf-{name}", {"SP": set() if name == "sp0" else set(SP1)}, {}
    if name.startswith("sp1-"):
        assert name[4:] in SP1, name
        return f".bf-{name}", {"SP": set(SP1) - {name[4:]}}, {}
    if name == "bundle":
        return ".bf1", {"BF": BUNDLE["BF"]}, BUNDLE["knobs"]
    if name == "bundle-b":
        return ".bf1b", {"BF": BUNDLE["BF"], "SP": BROWSER_SP}, {}
    if name in ("cap1", "cap1-b"):  # The bundles' outputs + sentence-start capitals as the last step
        suffix, over, knobs = arm("bundle" + name[4:])
        return suffix, {**over, "CAP": CAP1}, knobs
    raise KeyError(name)


def use(name):
    """Every arm is relative to the pre-BF1 reference: spell.BF empty and the MLM's keep off unless the arm sets them (since BF1's
    adoption the defaults hold them; likewise spell.CAP, the last step, since CAP1)."""
    suffix, over, knobs = arm(name)
    c.ARM, c.OVERRIDE, c.KNOBS = suffix, {"BF": set(), "CAP": set(), **over}, {"keep": None, **knobs}
    c.LABELS_OUT = LABELS


def std(name, tier, set_name):
    use(name)
    if c.std_path(tier, set_name).exists():
        print(name, tier, set_name, "done")
        return
    c.std(tier, set_name)


def mlm(name, budget=480):
    use(name)
    c.mlm(budget)


def score(name, tier, sets):
    """Standard and + MLM for the arm on sets; the context model (keep reads it) is Standard's main."""
    from nitpicky_model import spell
    from . import everyday_t6 as t6
    from .everyday_others import owner_fixed
    from .pf import rows_of, score as pf_score
    use(name)
    t6.adopted()
    c.load_labels(LABELS)
    n = len(spell.LABEL_CACHE)
    props, rw = (c.read(c.MLM_CACHE), c.read(c.RW_CACHE))
    got = c.read(RESULT)
    for set_name in sets.split(","):
        pairs = c.pairs_of(tier, set_name)
        if pairs is None:
            print(f"{name} {tier} {set_name}: no outputs")
            continue
        layers, memo, line = {"standard": [o for _, o in pairs]}, {}, {}
        if name not in ("bundle-b", "cap1-b"):  # the browser tier has no MLM
            layers["+mlm"] = c.with_mlm(pairs, props, rw)
        if c.COMMAS and "+mlm" in layers:  # CS2 (adopted 12a7494) after the MLM, as consolidate.score
            from .cs2 import apply
            layers["+mlm+commas"] = apply(layers["+mlm"])
        layers = {k: c.final(tier, pairs, v) for k, v in layers.items()}  # CAP1's last step (the arm's CAP; empty = as recorded)
        for layer, outs in layers.items():
            line[layer] = pf_score(set_name, pairs, outs, memo)
            if set_name == "dev":
                rs = rows_of("dev")
                line[layer]["owner"] = owner_fixed({r["id"]: o for r, o in zip(rs, outs)}, rs)
        got.setdefault(name, {}).setdefault(tier, {})[set_name] = line
        print(name, tier, set_name, json.dumps(line), flush=True)
        RESULT.write_text(json.dumps(got, indent=1), encoding="utf-8")
    if len(spell.LABEL_CACHE) > n:
        LABELS.write_text(json.dumps(spell.LABEL_CACHE), encoding="utf-8")


def spot(name, out, browser="bundle-b", rows="runs/spot-grammarly.tsv"):
    """The consolidated spot file's rows on the arm: ext as recorded, (a) from the browser arm, (b)-(d) from the arm + MLM + CS2's
    commas (consolidate.COMMAS). MLM / detector passes the cache lacks are made here."""
    from . import everyday_mlm as m
    from . import everyday_t6 as t6
    from .cs2 import apply
    from .pf import rows_of
    t6.adopted()
    c.load_labels(LABELS)
    texts = [line.split("	")[3] for line in Path(rows).read_text(encoding="utf-8").splitlines()[1:] if line.split("	")[1] == "source"]
    by = {r["text"]: r for r in rows_of("dev")}
    use("ref")
    ext = dict(c.pairs_of("ext", "dev"))
    use(browser)
    std_b = {x: c.final("std", [(x, None)], [o])[0] for x, o in c.pairs_of("std", "dev")}
    use(name)
    props, rw = c.read(c.MLM_CACHE), c.read(c.RW_CACHE)
    cols = [("e extension today", None), ("a Standard-browser", None), ("b Standard + MLM", "std"), ("c Thorough + MLM", "thorough"),
            ("d 12B + spelling + MLM", "12b")]
    got = {t: dict(c.pairs_of(t, "dev")) for _, t in cols if t}
    for t in got:
        for x in texts:
            k, o = m.key(x, got[t][x]), got[t][x]
            if k not in props:
                props[k] = m.propose(o, *m.free_spans(x, o), has_caps=any(ch.isupper() for ch in o))
            if k not in rw:
                spans = [(it["s"], it["e"]) for it in props[k]["real"] if it["cls"] == "real" and it["cands"]]
                rw[k] = {f"{s},{e}": p for (s, e), p in m.rw_probs(o, spans).items()} if spans else {}
    c.MLM_CACHE.write_text(json.dumps(props), encoding="utf-8")
    c.RW_CACHE.write_text(json.dumps(rw), encoding="utf-8")
    lines, exact = ["id	tier	same as gold	text"], {}
    for x in texts:
        r = by[x]
        lines += [f"{r['id']}	source		{x}", f"{r['id']}	gold fixed		{r['fixed']}"]
        for label, t in cols:
            o = ext[x] if label[0] == "e" else std_b[x] if label[0] == "a" else c.final(t, [(x, None)], apply(c.with_mlm([(x, got[t][x])], props, rw)))[0]
            exact[label[0]] = exact.get(label[0], 0) + (o == r["fixed"])
            lines.append(f"{r['id']}	{label}	{'yes' if o == r['fixed'] else 'no'}	{o}")
    Path(out).write_text(NL.join(lines) + NL, encoding="utf-8")
    print(f"{len(texts)} rows -> {out}; exact", " ".join(f"{k}{v}" for k, v in exact.items()))


TOUCHES = {"case": ("std", "thorough"), "rerank": ("std", "thorough", "12b"), "rerank2": ("std", "thorough", "12b"), "keep": ("std", "thorough", "12b")}
LAYERS = {"a": "standard", "mlm": "+mlm+commas"}


def value(cell, name):
    if name == "dev":
        return cell["score"]
    if name.startswith("casual-real"):
        return cell["all"]
    return cell


def check(arm_name, ref="ref"):
    """The pass rule for one fix against the reference, per tier and layer (Standard-browser is std's standard
    layer); the named-failure check is separate (dev outputs)."""
    got, verdicts = c.read(RESULT), {}
    for tier in TOUCHES[arm_name]:
        for layer in (("a", "mlm") if tier == "std" and arm_name != "keep" else ("mlm",)):
            fails, line = [], {}
            for name in ("dev", "casual-real-dev", "bea19-dev", "conll14", "cweb-tune", "voice", "casual"):
                a, r = got.get(arm_name, {}).get(tier, {}).get(name), got.get(ref, {}).get(tier, {}).get(name)
                if a is None or r is None:
                    continue
                x, y = value(a[LAYERS[layer]], name), value(r[LAYERS[layer]], name)
                line[name] = (round(y, 2), round(x, 2))
                bad = {"dev": x < y - 0.3, "casual-real-dev": x > y + 0.5, "bea19-dev": x < y - 0.5, "conll14": x < y - 0.5,
                       "cweb-tune": x <= y if arm_name == "keep" else x < y - 0.5, "voice": x > 5.0, "casual": x > 5.0}[name]
                if bad:
                    fails.append(name)
            verdicts[f"{tier}/{layer}"] = (line, fails)
            print(arm_name, tier, layer, "PASS" if not fails else f"FAIL {fails}", json.dumps(line))
    return verdicts


def selftest():
    assert value({"score": 1.5}, "dev") == 1.5 and value({"all": 2.0}, "casual-real-dev") == 2.0 and value(3.0, "voice") == 3.0
    assert arm("sp1-common") == (".bf-sp1-common", {"SP": {"vowelless", "foreign_text"}}, {})
    assert arm("keep") == ("", {}, {"keep": KEEP}) and arm("case")[1] == {"BF": {"agree_case"}}
    use("ref")
    assert c.OVERRIDE == {"BF": set(), "CAP": set()} and c.KNOBS == {"keep": None}
    assert arm("cap1") == (".bf1", {"BF": BUNDLE["BF"], "CAP": CAP1}, {"keep": KEEP}) and arm("cap1-b")[1]["CAP"] == CAP1
    from nitpicky_model import spell
    from .easy_merge import agree
    e, cand = {"start": 0, "end": 4, "replacement": "Were"}, [{"start": 0, "end": 4, "replacement": "where", "p": 0.64, "set": 7}]
    old, spell.BF = spell.BF, set()
    assert agree("were you able", e, cand)["replacement"] == "where"  # the failure, without the fix
    spell.BF = {"agree_case"}
    assert agree("were you able", e, cand)["replacement"] == "Were"
    spell.BF = old
    print("ok")


if __name__ == "__main__":
    {"std": std, "mlm": mlm, "score": score, "spot": spot, "check": check, "selftest": selftest}[sys.argv[1]](*sys.argv[2:])
