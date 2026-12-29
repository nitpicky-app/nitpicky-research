"""Can something cheap pick the rewrite least likely to have changed the meaning? Every rewrite that blind judges already labelled (RS2, RS2b, RS4, R4B, FDPO,
FORCE, RV25, RV26: 2 to 4 Sonnet verdicts each), a logistic model on cheap features, five folds by passage, and what choosing by it would have done on the
passages where several different rewrites were judged. No model is run and no new judge is asked.

uv run --no-sync python scripts/slip_rank.py            # needs scikit-learn (uv run --with scikit-learn ...)
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

sys.path[:0] = [".", "training"]
import slip_guard as G  # noqa: E402
from force_dpo_checks import changed, passes  # noqa: E402

RV = Path("data/rv")
ROUNDS = {"rs2": ["ans-S1", "ans-S2", "ans-T1", "ans-T2"], "rs2b": ["ans-S1", "ans-S2", "ans-T1", "ans-T2"], "rs4": ["ans-S1", "ans-S2", "ans-T1", "ans-T2"],
          "r4b": ["ans-S1", "ans-S2", "ans-T1", "ans-T2"], "fdpo": ["ans-S1", "ans-S2", "ans-T1", "ans-T2"], "force": ["ans-j1", "ans-j2"],
          "rv26": ["ans-j1", "ans-j2"], "rv25": ["ans-j1", "ans-j2"]}
COUNTS = json.loads(Path("data/spell_counts.json").read_text(encoding="utf-8"))
TOTAL = sum(COUNTS.values())
idf = lambda w: math.log(TOTAL / (COUNTS.get(w, 0) + 1)) / 10
words = lambda t: re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", t.lower().replace("’", "'"))


def stem(w):
    for s in ("ingly", "edly", "ing", "ied", "ies", "ed", "es", "ly", "s", "e"):
        if w.endswith(s) and len(w) - len(s) >= 3:
            return w[:-len(s)]
    return w


def load():
    rows = {}
    for name, files in ROUNDS.items():
        items = json.loads((RV / f"{name}-real.json").read_text(encoding="utf-8"))["items"] if isinstance(json.loads((RV / f"{name}-real.json").read_text(encoding="utf-8")), dict) else json.loads((RV / f"{name}-real.json").read_text(encoding="utf-8"))
        amap = json.loads((RV / f"{name}-real-map.json").read_text(encoding="utf-8"))["items"]
        folder = RV / f"{name}-judge"
        answers = [json.loads((folder / f"{f}.json").read_text(encoding="utf-8")) for f in files]
        for it in items:
            m = amap.get(it["qid"], {})
            if "attention" in m:
                continue
            votes = [str(a.get(it["qid"], "")).lower().startswith("changed") for a in answers if a.get(it["qid"])]
            if votes:
                r = rows.setdefault((it["original"], it["rewrite"]), {"src": it["original"], "out": it["rewrite"], "passage": m.get("passage"), "votes": [], "rounds": []})
                r["votes"] += votes
                r["rounds"].append(name)
    return list(rows.values())


def features(s, o):
    flags = set(G.flags(s, o))
    a, b = words(s), words(o)
    sa, sb = Counter(map(stem, a)), Counter(map(stem, b))
    raw = {stem(w): w for w in a + b}
    lost = [idf(raw[w]) for w, n in (sa - sb).items() for _ in range(n)]
    new = [idf(raw[w]) for w, n in (sb - sa).items() for _ in range(n)]
    ops = [x for x in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if x[0] != "equal"]
    f = {k: float(k in flags) for k in ("numbers", "negation", "certainty", "tense", "quantifiers", "attribution", "names")}
    f.update(changed=changed(s, o), length=len(b) / max(len(a), 1), shorter=max(0, 1 - len(b) / max(len(a), 1)), lost=sum(lost), new=sum(new), lost_max=max(lost, default=0),
             new_max=max(new, default=0), lost_n=len(lost), new_n=len(new), lost_not_replaced=sum(1 for t, i, j, k, l in ops if t == "delete" for w in a[i:j] if idf(w) > .6),
             words=len(a) / 50, ops=len(ops), biggest=max((j - i + l - k for _, i, j, k, l in ops), default=0))
    return f


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    rows = load()
    print(len(rows), "judged rewrites of", len({r["src"] for r in rows}), "passages; mean vote", round(np.mean([np.mean(r["votes"]) for r in rows]), 3))
    F = [features(r["src"], r["out"]) for r in rows]
    names = list(F[0])
    X, y = np.array([[f[n] for n in names] for f in F]), np.array([np.mean(r["votes"]) for r in rows])
    for n in ("numbers", "negation", "certainty", "tense", "quantifiers", "attribution", "names"):
        k = names.index(n)
        print(f"  {n:12} flagged {int(X[:, k].sum()):5}  slip share flagged {y[X[:, k] == 1].mean():.3f}  clean {y[X[:, k] == 0].mean():.3f}")
    any_ = X[:, :7].max(1)
    print(f"  any guard    flagged {int(any_.sum()):5}  flagged {y[any_ == 1].mean():.3f}  clean {y[any_ == 0].mean():.3f}")
    srcs = sorted({r["src"] for r in rows})
    fold = {s: k % 5 for k, s in enumerate(np.random.default_rng(5).permutation(srcs))}
    fo = np.array([fold[r["src"]] for r in rows])
    p = np.zeros(len(rows))
    for k in range(5):
        tr = fo != k
        sc = StandardScaler().fit(X[tr])
        Z, t, w = np.vstack([X[tr], X[tr]]), np.r_[np.ones(tr.sum()), np.zeros(tr.sum())], np.r_[y[tr], 1 - y[tr]]
        m = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(Z), t, sample_weight=w)
        p[~tr] = m.predict_proba(sc.transform(X[~tr]))[:, 1]
    hard = y >= 0.5
    print("AUC (majority says changed):", round(roc_auc_score(hard, p), 3), "| any-guard alone:", round(roc_auc_score(hard, any_), 3), "| changed share alone:", round(roc_auc_score(hard, X[:, names.index("changed")]), 3))
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(np.vstack([X, X])), np.r_[np.ones(len(y)), np.zeros(len(y))], sample_weight=np.r_[y, 1 - y])
    print("weights:", sorted(((round(c, 2), n) for n, c in zip(names, m.coef_[0])), key=lambda t: -abs(t[0])))
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if passes(r["src"], r["out"]):
            by[r["src"]].append(i)
    groups = [g for g in by.values() if len(g) >= 2]
    rnd = np.array([y[g].mean() for g in groups])
    ch = np.array([X[g, names.index("changed")].mean() for g in groups])
    print(len(groups), "passages with 2+ judged rewrites that pass the checks, mean", round(np.mean([len(g) for g in groups]), 2))
    for name, score in (("the model", p), ("fewest guard flags", X[:, :7].sum(1) + 1e-6 * p), ("least changed", X[:, names.index("changed")])):
        pick = [min(g, key=lambda i: score[i]) for g in groups]
        d = y[pick] - rnd
        boot = [np.mean(np.random.default_rng(s).choice(d, len(d))) for s in range(2000)]
        print(f"  picked by {name:20} slips {y[pick].mean():.3f} against {rnd.mean():.3f} at random: {d.mean():+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]; "
              f"words changed {X[pick, names.index('changed')].mean():.3f} against {ch.mean():.3f}")
    print("  best possible", round(np.mean([y[g].min() for g in groups]), 3))
    return rows, X, y, names, p, groups


if __name__ == "__main__":
    main()
