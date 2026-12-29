"""A learned edit combiner in the style of ESC (Qorib, Na and Ng, NAACL 2022), reimplemented from the paper (ESC's own
code is GPL-3.0 and was not used). Logistic regression over which members proposed an edit, crossed with its ERRANT type, plus
agreement count and edit length; scored from saved outputs, cross-fitted on BEA dev by essay, by a rule fixed before scoring.

uv run --no-sync python -m nitpicky_eval.esc [max|browser] [reannotate] > runs/esc1[-browser].txt
"""
import json
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import g15b
from .baselines import BENCHMARKS
from .grammar import NOOP, annotator, read_m2, score
from .l5v import G22, PROBE, T5, bench_inputs, saved
from .l7_essays import essay_of, filled
from .sweep import m2_block
from .voice import only_added_commas
from .vote_plus import TYPES

SETS = ("bea19-dev", "cweb-tune", "gmeg-wiki-dev", "conll14", "voice", "casual")
MAX = {"12B": PROBE, "G22": G22, "T5": T5}  # exactly the models 12B Max runs
BROWSER = {"Standard": "standard-tier", "G22": G22}  # informational: the browser tiers' two models
GRID = [round(0.20 + 0.05 * k, 2) for k in range(13)]
LAM = 1.0
RULE = {"bea19-dev": 62.90, "cweb-tune": 61.35, "gmeg-wiki-dev": 64.03, "conll14": 65.42}  # floors 
CAPS = {"voice": 3.10, "casual": 2.44}  # style ceilings, % of sentences changed beyond commas
KIND = {}  # set -> {(sentence, edit): ERRANT type}, filled by candidates()
# True: kept edits go straight to the hypothesis M2 with the members' own ERRANT lines. Deviation: re-annotating
# turned tokenization-only differences, which ERRANT marks UNK and the scorer ignores, into R:ORTH false alarms (CoNLL 12B 62.34).
DIRECT = {"on": True}


# ---- the combiner (pure; nitpicky_eval/test_esc.py) ----

def feats(kind, who, span, ncorr):
    n = min(max(span, ncorr), 3)
    return ["bias", f"t={kind}", f"n={len(who)}", f"len={n}"] + [f"m={m}" for m in who] + [f"m={m}|t={kind}" for m in who]


def matrix(rows, vocab=None):
    vocab = vocab or {f: i for i, f in enumerate(sorted({f for r in rows for f in r}))}
    X = np.zeros((len(rows), len(vocab)))
    for i, r in enumerate(rows):
        for f in r:
            if f in vocab:
                X[i, vocab[f]] = 1.0
    return X, vocab


def predict(w, X):
    return 1 / (1 + np.exp(-(X @ w)))


def fit(X, y, lam):
    """L2-regularised logistic regression by Newton steps."""
    w = np.zeros(X.shape[1])
    for _ in range(100):
        p = predict(w, X)
        step = np.linalg.solve((X.T * (p * (1 - p))) @ X + lam * np.eye(len(w)), X.T @ (p - y) + lam * w)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def conflict(a, b):
    return a[0] < b[1] and b[0] < a[1] or a[0] == b[0]


def select(cands, probs, t):
    """Edits with probability >= t, greedily by probability; one that overlaps a kept edit is dropped."""
    kept = []
    for p, c in sorted(zip(probs, cands), key=lambda x: -x[0]):
        if p >= t and not any(conflict(c, k) for k in kept):
            kept.append(c)
    return sorted(kept)


def apply(src, edits):
    toks = src.split()
    for s, e, c in sorted(edits, reverse=True):
        toks[s:e] = c.split()
    return " ".join(toks)


def choose_t(cands, probs, labels, gold_counts):
    """The grid threshold with the best edit-level F0.5 on the fitting data (after overlap resolution)."""
    best = None
    for t in GRID:
        tp = fp = 0
        for c, p, y in zip(cands, probs, labels):
            lab = dict(zip(c, y))
            for k in select(c, p, t):
                tp, fp = tp + lab[k], fp + (1 - lab[k])
        fn = sum(gold_counts) - tp
        f = 1.25 * tp / (1.25 * tp + 0.25 * fn + fp) if tp else 0.0
        if best is None or f > best[0]:
            best = (f, t)
    return best[1]


# ---- data from saved outputs ----

def tier(b, budget=150):
    """g15b.tier (the shipped Standard tier as benchmarks score it), resumable: its spelling and run-on layers run live (~0.1 s a
    sentence), so outputs are appended to runs/esc-tier.<set>.jsonl and each call works for at most `budget` seconds."""
    import time
    from . import easy_merge as em
    inputs, path = bench_inputs(b)[1], Path(f"runs/esc-tier.{b}.jsonl")
    done = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    if len(done) < len(inputs):
        t0, em.WEAK_KINDS["on"] = time.time(), True
        try:
            parts = zip(inputs, g15b.outputs(g15b.BASE, b), g15b.outputs(g15b.EASY, b), em.sound_edits(b, inputs), em.possessive_edits(b, inputs))
            with path.open("a", encoding="utf-8", newline="\n") as fh:
                for k, (s, base, e, h, p) in enumerate(parts):
                    if k >= len(done):
                        fh.write(json.dumps(em.merge(s, base, e, True, True, sound=h, possessive=p)) + "\n")
                        if time.time() - t0 > budget:
                            break
        finally:
            em.WEAK_KINDS["on"] = False
        done = path.read_text(encoding="utf-8").splitlines()
    if len(done) < len(inputs):
        raise SystemExit(f"standard tier on {b}: {len(done)}/{len(inputs)} sentences so far; run again")
    return [json.loads(x) for x in done]


def outputs(name, b):
    return tier(b) if name == "standard-tier" else saved(name, b)


def srcs_of(b):
    return read_m2(BENCHMARKS[b])[0]  # tokenized sources (the style sets' M2 files hold the tokenized inputs)


def member_edits(name, b):
    """Per sentence {(start, end, correction): ERRANT type} of one member, cached in runs/esc-edits.<name>.<set>.json."""
    path = Path(f"runs/esc-edits.{name}.{b}.json")
    if not path.exists():
        srcs, inputs, outs = srcs_of(b), bench_inputs(b)[1], outputs(name, b)
        assert len(srcs) == len(inputs) == len(outs), (name, b)
        memo = {}
        rows = [[[*k, t] for k, t in g15b.m2_edits(m2_block(s, r, o, memo)).items()] for s, r, o in zip(srcs, inputs, outs)]
        path.write_text(json.dumps(rows), encoding="utf-8")
    return [{(s, e, c): t for s, e, c, t in row} for row in json.loads(path.read_text(encoding="utf-8"))]


def candidates(members, b):
    """Per sentence: [((start, end, correction), type, [proposers])], the union of the members' edits."""
    per = {m: member_edits(name, b) for m, name in members.items()}
    out = []
    for i in range(len(next(iter(per.values())))):
        u = {}
        for m in members:
            for k, t in per[m][i].items():
                u.setdefault(k, [t, []])[1].append(m)
        out.append([(k, t, who) for k, (t, who) in sorted(u.items())])
        KIND.setdefault(b, {}).update({(i, k): t for k, (t, _) in u.items()})
    return out


def rows_of(cands):
    return [feats(t, who, k[1] - k[0], len(k[2].split())) for sent in cands for k, t, who in sent]


def labels(cands, gold):
    return [[int(k in g) for k, _, _ in sent] for sent, g in zip(cands, gold)]


def split(flat, cands):
    out, i = [], 0
    for sent in cands:
        out.append(list(flat[i:i + len(sent)]))
        i += len(sent)
    return out


def train(cands, gold):
    """(weights, vocab, threshold) fitted on these sentences only."""
    X, vocab = matrix(rows_of(cands))
    y = np.array([v for s in labels(cands, gold) for v in s], float)
    w = fit(X, y, LAM)
    keys = [[k for k, _, _ in s] for s in cands]
    t = choose_t(keys, split(predict(w, X), cands), labels(cands, gold), [len(g) for g in gold])
    return w, vocab, t


def combine(model, cands):
    w, vocab, t = model
    probs = split(predict(w, matrix(rows_of(cands), vocab)[0]), cands) if any(cands) else [[] for _ in cands]
    return [select([k for k, _, _ in s], p, t) for s, p in zip(cands, probs)]


# ---- scoring ----

@lru_cache(maxsize=None)
def block(src, cor):
    if cor == src:
        return f"S {src}\n{NOOP}"
    a = annotator()
    edits = [e.to_m2() for e in a.annotate(a.parse(src), a.parse(cor))]
    return "\n".join([f"S {src}", *(edits or [NOOP])])


def evaluate(b, kept):
    """F0.5 x 100 (benchmarks) or % of sentences changed beyond added commas (style sets), for kept edits per sentence."""
    srcs = srcs_of(b)
    cors = [apply(s, k) for s, k in zip(srcs, kept)]
    if b in ("voice", "casual"):
        return 100 * sum(c != s and not only_added_commas(s.split(), c.split()) for s, c in zip(srcs, cors)) / len(srcs)
    if DIRECT["on"]:
        line = lambda i, k: f"A {k[0]} {k[1]}|||{KIND[b][(i, k)]}|||{k[2]}|||REQUIRED|||-NONE-|||0"
        blocks = ["\n".join([f"S {s}", *([line(i, x) for x in sorted(k)] or [NOOP])]) for i, (s, k) in enumerate(zip(srcs, kept))]
    else:
        blocks = [block(s, c) for s, c in zip(srcs, cors)]
    with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as fh:
        fh.write("\n\n".join(blocks) + "\n\n")
    f = score(fh.name, BENCHMARKS[b])["f0.5"] * 100
    Path(fh.name).unlink()
    return f


def alone(m, cands):
    return [[k for k, _, who in s if m in who] for s in cands]


def l2c(cands):
    """L2c's rule in this pipeline: 2 of 3, plus the 12B's lone edits of vote_plus.TYPES."""
    pick = lambda who, t: len(who) >= 2 or (who == ["12B"] and t in TYPES)
    return [select([k for k, _, _ in s], [len(who) + 0.5 * (who == ["12B"]) for _, _, who in s], 0)
            if s else [] for s in [[x for x in s if pick(x[2], x[1])] for s in cands]]


def oof(cands, gold):
    """Cross-fitted on BEA dev: fit on one half of the essays, combine the other, swap; pooled kept edits and the thresholds."""
    half = [o % 2 for o in filled(essay_of())]
    assert len(half) == len(cands)
    kept, ts = [None] * len(cands), []
    for h in (0, 1):
        fit_i = [i for i in range(len(cands)) if half[i] != h]
        test_i = [i for i in range(len(cands)) if half[i] == h]
        model = train([cands[i] for i in fit_i], [gold[i] for i in fit_i])
        ts.append(model[2])
        for i, k in zip(test_i, combine(model, [cands[i] for i in test_i])):
            kept[i] = k
    return kept, ts


def run(members, refs):
    """Rows {name: {set: value}}: each reference (name -> fn(cands)) and the combiner (OOF on BEA dev, all-dev fit elsewhere)."""
    table = {n: {} for n in [*refs, "ESC"]}
    gold = g15b.gold("bea19-dev")
    dev = candidates(members, "bea19-dev")
    kept, ts = oof(dev, gold)
    table["ESC"]["bea19-dev"] = evaluate("bea19-dev", kept)
    full = train(dev, gold)
    print(f"  thresholds: fold A {ts[0]}, fold B {ts[1]}, all-dev {full[2]}; features {len(full[1])}", flush=True)
    for b in SETS:
        c = dev if b == "bea19-dev" else candidates(members, b)
        for n, fn in refs.items():
            table[n][b] = evaluate(b, fn(c))
        if b != "bea19-dev":
            table["ESC"][b] = evaluate(b, combine(full, c))
        print(f"  {b} done", flush=True)
    return table, full


def show(table):
    print(f"{'':<16}" + "".join(f"{b:>15}" for b in SETS))
    for n, r in table.items():
        print(f"{n:<16}" + "".join(f"{r.get(b, float('nan')):>15.2f}" for b in SETS))


def main(part="max"):
    if part == "browser":
        print("Browser variant (informational):", BROWSER, flush=True)
        btable, _ = run(BROWSER, {"Standard alone": lambda c: alone("Standard", c), "G22 alone": lambda c: alone("G22", c)})
        show(btable)
        Path("runs/esc1-browser.json").write_text(json.dumps(btable, indent=1), encoding="utf-8")
        return
    # pipeline check (frozen): the 12B alone through this token pipeline must reproduce its BEA dev 60.01 +- 0.10
    dev = candidates(MAX, "bea19-dev")
    check = evaluate("bea19-dev", alone("12B", dev))
    print(f"pipeline check: 12B alone BEA dev {check:.2f} (must be 60.01 +- 0.10)", flush=True)
    assert abs(check - 60.01) <= 0.10, "pipeline check failed: nothing is judged"

    print("12B Max members:", MAX, flush=True)
    table, full = run(MAX, {"L2c (this pipeline)": l2c, "12B alone": lambda c: alone("12B", c)})
    show(table)
    e = table["ESC"]
    ok = all(e[b] >= v for b, v in RULE.items()) and all(e[b] <= v for b, v in CAPS.items())
    fails = [f"{b} {e[b]:.2f} < {v}" for b, v in RULE.items() if e[b] < v] + [f"{b} {e[b]:.2f}% > {v}%" for b, v in CAPS.items() if e[b] > v]
    print("ESC1 RULE:", "PASS: adopted as the 12B Max combination" if ok else "FAIL (" + "; ".join(fails) + "): L2c stays", flush=True)
    w, vocab, t = full
    top = sorted(vocab, key=lambda f: -abs(w[vocab[f]]))[:15]
    print("  largest weights (all-dev fit):", ", ".join(f"{f} {w[vocab[f]]:+.2f}" for f in top))
    Path("runs/esc1.json").write_text(json.dumps({"max": table, "pass": ok, "check": check}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    import sys
    DIRECT["on"] = "reannotate" not in sys.argv  # 'reannotate': the scoring exactly as frozen
    main(*[a for a in sys.argv[1:] if a != "reannotate"])
