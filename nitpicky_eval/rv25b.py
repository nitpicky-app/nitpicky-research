"""RV25b/c: real-slip guards and an open-weights meaning verifier, scored on RV25 (ii)'s agreed Claude labels (evaluation only).

  python -m nitpicky_eval.rv25b guards     RV25b: each token guard, the half-A combination -> runs/rv/rv25b.json
  python -m nitpicky_eval.rv25b push [M]   RV25c: A-mid's 500 dev pairs (no labels) into training/job_rv25c.py on two GPUs
  python -m nitpicky_eval.rv25b status|fetch
  python -m nitpicky_eval.rv25b verifier   RV25c: each model's P(CHANGED), threshold on half A -> runs/rv/rv25c.json
  python -m nitpicky_eval.rv25b job-prep MODELS [THINK]   RV25d: data/rv/rv25d/{verifier.py,job.env} for training/launch_rvtrain.py
  python -m nitpicky_eval.rv25b verifier-d RV25d: the GPU outputs -> runs/rv/rv25d.json
  python -m nitpicky_eval.rv25b test       self-check
"""
import hashlib
import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from . import rv25

KINDS = Path("data/rv/rv25b-kinds.json")
RUN = "rvt-Amid.retry1"
SLUG = "your-name/nitpicky-rv25c"
OUT_DIR = Path("data/job-push/rv25c-out")
MAX_FLAGS, MIN_RECALL, MARGIN = 0.08, 0.40, 3.0  # the pre-registered bar

# ---------------------------------------------------------------- guards: a token MULTISET differs (added, dropped or swapped)

CALENDAR = set("January February March April May June July August September October November December "
               "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split())  # capitalized only: "may", "march" are other words
QUANT = set("all most some many few every each both none only also even just".split())
CERTAINTY = {**{w: w for w in "may might must will would can could should likely probably reportedly allegedly apparently".split()},
             **{w: "seem" for w in ("seem", "seems", "seemed")}, **{w: "appear" for w in ("appear", "appears", "appeared")}}
NEG = set("not no never without".split())
ATTRIB = {**{w: "say" for w in ("say", "says", "said")}, **{w: "report" for w in ("report", "reports", "reported")},
          **{w: "claim" for w in ("claim", "claims", "claimed")}}


def tokens(text):
    """Words with contractions split (won't -> will not, can't/cannot -> can not, X n't -> X not, 'll -> will), case kept."""
    t = text.replace("’", "'")
    t = re.sub(r"\b([Ww])on't\b", r"\1ill not", t)
    t = re.sub(r"\b([Cc])an(?:'t|not)\b", r"\1an not", t)
    t = re.sub(r"\b([Ss])han't\b", r"\1hall not", t)
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"'ll\b", " will", t)
    return re.findall(r"[A-Za-z]+", t)


def _words(text, table):
    return Counter(table[w.lower()] if isinstance(table, dict) else w.lower() for w in tokens(text)
                   if w.lower() in table and not (w == "May" and table is CERTAINTY))


UNITS = {w: n for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
TENS = {w: 10 * n for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
MULT = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9, "dozen": 12}
SPECIAL = {"decade": 10, "decades": 10, "century": 100, "couple": 2, "twice": 2, "half": 0.5, "fortnight": 14}  
ORDINALS = {w: n for n, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}
RELATIVE = {("the", "following", "year"): 1, ("the", "next", "year"): 1, ("the", "previous", "year"): -1, ("the", "year", "before"): -1}


def _numbers(text):
    """Numbers, years and dates as exact values, so exact equivalents match (ten = 10, a decade = 10, a dozen = 12, half = 50% = 0.5,
    "the following year" = Y+1 after a year Y earlier in the passage) and real changes don't (2006 -> 2007)."""
    toks = re.findall(r"\d+(?:\.\d+)?%?|[A-Za-z]+", re.sub(r"(?<=\d),(?=\d)", "", text))
    low = [t.lower() for t in toks]
    found, year, i = Counter(), None, 0
    while i < len(toks):
        t, w, v, nxt = toks[i], low[i], None, low[i + 1] if i + 1 < len(toks) else ""
        rel = next((d for p, d in RELATIVE.items() if tuple(low[i:i + 3]) == p), None)
        if rel is not None:
            found[year + rel if year else f"rel{rel:+d}"] += 1
            year = year + rel if year else None
            i += 3
            continue
        if t[0].isdigit():
            v = float(t.rstrip("%"))
            if nxt in ("st", "nd", "rd", "th"):
                found[f"ord{int(v)}"] += 1
                i += 2
                continue
            if t.endswith("%") or nxt == "percent" or (nxt == "per" and low[i + 2:i + 3] == ["cent"]):
                v, i = v / 100, i + (0 if t.endswith("%") else 1 if nxt == "percent" else 2)
        elif w in UNITS or w in TENS:
            v = UNITS.get(w, TENS.get(w))
            if w in TENS and nxt in UNITS and 0 < UNITS[nxt] < 10:
                v, i = v + UNITS[nxt], i + 1
        elif w in ("a", "an") and nxt in MULT:
            v, i = MULT[nxt], i + 1
        elif w in MULT or w in SPECIAL:
            v = MULT.get(w, SPECIAL.get(w))
        elif w in ORDINALS:
            found[f"ord{ORDINALS[w]}"] += 1
        elif t in CALENDAR:
            found[t] += 1
        if v is not None:
            nxt = low[i + 1] if i + 1 < len(toks) else ""
            if nxt in MULT:
                v, i = v * MULT[nxt], i + 1
            if t[0].isdigit() and v == int(v) and 1000 <= v <= 2100:
                year = int(v)
            found[round(v, 6) if v != int(v) else int(v)] += 1
        i += 1
    return found


def _tense(src, out):
    from .rv import tense_shift
    return tense_shift(src, out)


def _attribution(text):
    return _words(text, ATTRIB) + Counter({"according to": len(re.findall(r"\baccording to\b", text, re.I))})


GUARDS = {
    "numbers": lambda s, o: _numbers(s) != _numbers(o),
    "quantifiers": lambda s, o: _words(s, QUANT) != _words(o, QUANT),
    "certainty": lambda s, o: _words(s, CERTAINTY) != _words(o, CERTAINTY),
    "negation": lambda s, o: _words(s, NEG) != _words(o, NEG),
    "tense": _tense,
    "attribution": lambda s, o: +_attribution(s) != +_attribution(o),
}

# ---------------------------------------------------------------- the labelled set and the bar


def labelled():
    """[{qid, passage, original, rewrite, label, kind, half}] for the 278 agreed items; half A = the first 139 by sha1(qid)."""
    amap = json.loads(rv25.JUDGE_MAP.read_text(encoding="utf-8"))
    labels, judges, void, _ = rv25.agreed(sorted(rv25.JUDGE_DIR.glob("ans-*.json")), amap)
    assert len(judges) == 2 and not void, (judges.keys(), void)
    items = {i["qid"]: i for i in json.loads(rv25.JUDGE_FILE.read_text(encoding="utf-8"))["items"]}
    kinds = json.loads(KINDS.read_text(encoding="utf-8"))
    order = sorted(labels, key=lambda q: hashlib.sha1(q.encode()).hexdigest())
    out = [{"qid": q, "passage": amap["items"][q]["passage"], "original": items[q]["original"], "rewrite": items[q]["rewrite"],
            "label": labels[q], "kind": kinds.get(q), "half": "A" if n < len(order) // 2 else "B"} for n, q in enumerate(order)]
    assert all((x["kind"] is not None) == (x["label"] == "changed") for x in out)
    return out


def rates(items, flag):
    slips = [x for x in items if x["label"] == "changed"]
    same = [x for x in items if x["label"] == "same"]
    return {"slips": len(slips), "caught": sum(flag[x["qid"]] for x in slips), "recall": sum(flag[x["qid"]] for x in slips) / max(1, len(slips)),
            "faithful": len(same), "flagged": sum(flag[x["qid"]] for x in same), "flags": sum(flag[x["qid"]] for x in same) / max(1, len(same))}


def dev_impact(flag_passage, items):
    """Bar part 2 on A-mid's dev outputs (fixed): rv1-usable outputs the guard flags; labelled ones count by label, unlabelled ones as
    slips at the flagged labelled items' precision (0 if none flagged). Points of 500."""
    from . import rv
    per = json.loads((rv.RUNS / f"{RUN}.dev.score.json").read_text(encoding="utf-8"))["per"]
    by_pid = {x["passage"]: x["label"] for x in items}
    removed = [p["id"] for p in per if p["usable"] and flag_passage[p["id"]]]
    lab = [by_pid[i] for i in removed if i in by_pid]
    precision = sum(v == "changed" for v in lab) / len(lab) if lab else 0.0
    true = sum(v == "changed" for v in lab) + precision * sum(i not in by_pid for i in removed)
    n = len(per)
    drop, true_pts = 100 * len(removed) / n, 100 * true / n
    usable = 100 * sum(p["usable"] for p in per) / n
    return {"usable_rv1": round(usable, 1), "usable_new": round(usable - drop, 1), "removed": len(removed), "removed_labelled": len(lab),
            "drop_pts": round(drop, 1), "est_true_slip_pts": round(true_pts, 1), "est_faithful_pts": round(drop - true_pts, 1),
            "pass_dev": drop <= true_pts + MARGIN}


def report(name, items, flag, flag_passage):
    a, b = [x for x in items if x["half"] == "A"], [x for x in items if x["half"] == "B"]
    kinds = Counter(x["kind"] for x in items if x["kind"])
    row = {"name": name, "full": rates(items, flag), "A": rates(a, flag), "B": rates(b, flag),
           "by_kind": {k: f"{sum(flag[x['qid']] for x in items if x['kind'] == k)}/{n}" for k, n in kinds.most_common()},
           "dev": dev_impact(flag_passage, items)}
    row["pass_B"] = row["B"]["recall"] >= MIN_RECALL and row["B"]["flags"] <= MAX_FLAGS
    row["pass"] = row["pass_B"] and row["dev"]["pass_dev"]
    return row


def dev_pairs():
    from . import rv
    outs = rv.load(RUN, "dev")
    return [{"id": r["id"], "src": r["text"], "out": outs[r["id"]]["out"]} for r in rv.rows("dev")]


def guards():
    items, pairs = labelled(), dev_pairs()
    by_pid = {p["id"]: p for p in pairs}
    assert all(by_pid[x["passage"]]["out"] == x["rewrite"] and by_pid[x["passage"]]["src"] == x["original"] for x in items)
    hit = {g: {x["qid"]: f(x["original"], x["rewrite"]) for x in items} for g, f in GUARDS.items()}
    hit_p = {g: {p["id"]: f(p["src"], p["out"]) for p in pairs} for g, f in GUARDS.items()}
    union = lambda gs, table, keys: {k: any(table[g][k] for g in gs) for k in keys}
    rows = [report(g, items, hit[g], hit_p[g]) for g in GUARDS]
    # the combination: highest half-A recall with half-A faithful flags <= 8% (ties: fewer guards), chosen on A only
    best = None
    for n in range(1, len(GUARDS) + 1):
        for gs in combinations(GUARDS, n):
            r = rates([x for x in items if x["half"] == "A"], union(gs, hit, [x["qid"] for x in items]))
            if r["flags"] <= MAX_FLAGS and (best is None or r["recall"] > best[1]):
                best = (gs, r["recall"])
    rows.append(report("+".join(best[0]), items, union(best[0], hit, [x["qid"] for x in items]), union(best[0], hit_p, by_pid)))
    rows.append(report("all six", items, union(GUARDS, hit, [x["qid"] for x in items]), union(GUARDS, hit_p, by_pid)))
    Path("runs/rv/rv25b.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    table(rows)
    return rows


def table(rows):
    pct = lambda r: f"{r['caught']}/{r['slips']} ({100 * r['recall']:.0f}%) | {r['flagged']}/{r['faithful']} ({100 * r['flags']:.1f}%)"
    for r in rows:
        d = r["dev"]
        print(f"| {r['name']} | {pct(r['full'])} | {pct(r['A'])} | {pct(r['B'])} | {d['usable_rv1']} -> {d['usable_new']} "
              f"(-{d['drop_pts']}, est. slips {d['est_true_slip_pts']}) | {'PASS' if r['pass'] else 'fail'} |")
        print("   by kind:", r["by_kind"])

# ---------------------------------------------------------------- RV25c: the open-weights verifier on the GPU machine


def push(only=""):
    from training.launch_push import ROOT, launch
    folder = ROOT / "data" / "job-push" / SLUG.split("/")[1]
    folder.mkdir(parents=True, exist_ok=True)
    script = (ROOT / "training/job_rv25c.py").read_text(encoding="utf-8")
    pairs = dev_pairs()  # the dev half only (rv.rows refuses the test half); no labels
    (folder / "job_rv25c.py").write_text(script.replace("__PAIRS__", repr(json.dumps(pairs, ensure_ascii=False)), 1).replace("__ONLY__", only), encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": SLUG, "title": SLUG.split("/")[1], "code_file": "job_rv25c.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, indent=1), encoding="utf-8")
    return launch("kernels", "push", "-p", str(folder))


D_WORK = Path("data/rv/rv25d")


def launch_prep(models, think=""):
    """RV25d: the same script and pairs as RV25c, filled in for GPU (training/launch_rvtrain.py with RVT_WORK=data/rv/rv25d,
    RVT_JOB=data/rv/rv25d/verifier.py), and its job.env."""
    D_WORK.mkdir(parents=True, exist_ok=True)
    script = Path("training/job_rv25c.py").read_text(encoding="utf-8")
    (D_WORK / "verifier.py").write_text(script.replace("__PAIRS__", repr(json.dumps(dev_pairs(), ensure_ascii=False)), 1)
                                        .replace("__ONLY__", ""), encoding="utf-8")
    env = f"RV25_MODELS={models} RV25_OUT=rv25d.outputs.jsonl RV25_LAT=rv25d-latency.outputs.jsonl RV25_MODEL_DIR=/workspace/models" + (f" RV25_THINK={think}" if think else "")
    (D_WORK / "job.env").write_text(env + "\n", encoding="utf-8")
    print(env)


def threshold(faithful_scores, max_flags=MAX_FLAGS):
    """The lowest cut flagging (score > cut) at most max_flags of these faithful scores."""
    s = sorted(faithful_scores, reverse=True)
    k = int(max_flags * len(s))
    return s[k] if k < len(s) else -1.0


def verifier(outputs=None, result=Path("runs/rv/rv25c.json")):
    """RV25c (each the GPU machine version's fetch: v1 4B + E4B, v2 9B) or RV25d (outputs = [(scores.jsonl, latency.json)] from the GPU machine)."""
    items = labelled()
    outputs = outputs or [(d / "rv25c.jsonl", d / "rv25c-latency.json") for d in sorted(OUT_DIR.parent.glob(OUT_DIR.name + "*"))]
    got, latency = [], {}
    for scores, lat in outputs:  # no model twice
        new = [json.loads(l) for l in scores.read_text(encoding="utf-8").splitlines() if l.strip()]
        seen = {g["model"] for g in got}
        got += [g for g in new if g["model"] not in seen]
        latency.update({k: v for k, v in json.loads(lat.read_text(encoding="utf-8")).items() if k not in latency})
    rows = []
    for model in dict.fromkeys(g["model"] for g in got):
        p = {g["id"]: g["p_changed"] for g in got if g["model"] == model}
        compliant = sum(g["answer_token"] for g in got if g["model"] == model) / len(p)
        q = {x["qid"]: p[x["passage"]] for x in items}
        t = threshold([q[x["qid"]] for x in items if x["half"] == "A" and x["label"] == "same"])
        for name, cut in ((f"{model} @A-8% (t={t:.3g})", t), (f"{model} greedy (p>0.5)", 0.5)):
            row = report(name, items, {k: v > cut for k, v in q.items()}, {k: v > cut for k, v in p.items()})
            row.update(threshold=cut, answer_token_rate=round(compliant, 3), latency=latency.get(model))
            rows.append(row)
    result.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    table(rows)
    for r in rows[::2]:
        print(r["name"], "latency", r["latency"], "answer-token rate", r["answer_token_rate"])
    return rows


def test():
    from .rewrite import passes
    # The "2006 -> 2007" slip was RV25's planted attention item (m317005), not an A-mid output: passes() rejects it.
    src = "Khaleda Zia ended her five-year term in October 2006, and the alliance said it would continue."
    assert not passes(src, src.replace("2006", "2007").replace("would continue", "will keep going on"))
    g = GUARDS
    assert g["numbers"]("He left in October 2006.", "He left in October 2007.") and not g["numbers"]("In 2006 he left.", "He left in 2006.")
    assert g["numbers"]("Two men came.", "Three men came.") and g["numbers"]("On Friday it fell.", "On Monday it fell.")
    assert not g["numbers"]("He may go in May.", "In May, he may go.")
    # exact equivalents (written before the code)
    assert not g["numbers"]("It came 10 years later.", "It came a decade later.")
    assert not g["numbers"]("We met in 2006 and in 2007.", "We met in 2006 and the following year.")
    assert g["numbers"]("We met in 2006 and in 2008.", "We met in 2006 and the following year.")
    assert g["numbers"]("It ended in October 2006.", "It ended in October 2007.")
    assert not g["numbers"]("There were ten people.", "There were 10 people.")
    assert not g["numbers"]("It took about 10 years.", "It took a decade.")
    assert not g["numbers"]("A dozen came, half of them twice.", "12 came, 50% of them 2 times.")
    assert not g["numbers"]("It cost a hundred dollars, twenty-five more than 2005's.", "It cost 100 dollars, 25 more than 2005's.")
    assert not g["numbers"]("She won in 2010 and lost the year before.", "She won in 2010 and lost in 2009.")
    assert g["numbers"]("He left the following year.", "He left in 2007.")  # no base year earlier: not checkable, so it differs
    assert not g["numbers"]("It was the first time.", "It was the 1st time.") and g["numbers"]("The first try.", "The second try.")
    assert g["quantifiers"]("Most lives were saved.", "All lives were saved.") and not g["quantifiers"]("Only he came.", "He only came.")
    assert g["certainty"]("It seemed broken.", "It must have been broken.") and g["certainty"]("He would go.", "He will go.")
    assert not g["certainty"]("It seemed odd.", "It seems odd.") and not g["certainty"]("He won't go.", "He will not go.")
    assert g["certainty"]("The lens won't focus that close.", "The lens can't focus that far.")
    assert not g["certainty"]("We met in May.", "In May we met.")
    assert g["negation"]("It is not safe.", "It is unsafe.") and not g["negation"]("He didn't go.", "He did not go.")
    assert g["tense"]("It was red and he had one.", "It is red and he has one.") and not g["tense"]("It was red.", "Red it was.")
    assert g["attribution"]("He reportedly left.", "He left.") is False  # "reportedly" is a certainty word, not an attribution verb
    assert g["certainty"]("He reportedly left.", "He left.")
    assert g["attribution"]("He left, officials said.", "He left.") and not g["attribution"]("She says it works.", "She said it works.")
    assert g["attribution"]("According to police, he fled.", "Police think he fled.")
    assert threshold([0.9, 0.8, 0.1, 0.0], 0.25) == 0.8 and threshold([0.5], 0.0) == 0.5
    print("ok")


if __name__ == "__main__":
    cmd = sys.argv[1] if sys.argv[1:] else ""
    if cmd == "guards":
        guards()
    elif cmd == "push":
        sys.exit(push(sys.argv[2] if sys.argv[2:] else ""))
    elif cmd == "status":
        from training.launch_push import launch
        sys.exit(launch("kernels", "status", SLUG))
    elif cmd == "fetch":
        from training.launch_push import launch
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        sys.exit(launch("kernels", "output", SLUG, "-p", str(OUT_DIR)))
    elif cmd == "verifier":
        verifier()
    elif cmd == "job-prep":
        launch_prep(sys.argv[2], sys.argv[3] if sys.argv[3:] else "")
    elif cmd == "verifier-d":
        verifier([(D_WORK / "out" / "rv25d.outputs.jsonl", D_WORK / "out" / "rv25d-latency.outputs.jsonl")], Path("runs/rv/rv25d.json"))
    elif cmd == "test":
        test()
    else:
        raise SystemExit(__doc__)
