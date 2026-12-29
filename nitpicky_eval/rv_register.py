"""Does a rewrite drift chattier or stiffer than the writer?

  python -m nitpicky_eval.rv_register train       formality regressor (ridge on StyleDistance embeddings, Pavlick ratings)
  python -m nitpicky_eval.rv_register proxies     chattier / stiffer / same-register rewrites of 150 pool passages (untrained Qwen3-1.7B)
  python -m nitpicky_eval.rv_register calibrate   thresholds on human light edits, proxy AUCs, StyleDistance same/different author
                                                  -> data/rv/register_calibration.json, runs/rv/rv3-register.json

Features per text: formality, first- and second-person pronouns, contractions, nominalizations, ", -ing" clauses.
"""
import json
import random
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

PAVLICK = Path("data/rv/pavlick")
RIDGE = Path("data/rv/formality_ridge.npz")
CALIBRATION = Path("data/rv/register_calibration.json")
PROXIES = Path("data/rv/register_proxies.jsonl")
PERSON1 = re.compile(r"\b(?:I|me|my|mine|myself|we|us|our|ours|ourselves)\b")
PERSON2 = re.compile(r"\b(?:you|your|yours|yourself|yourselves)\b", re.I)
CONTRACTION = re.compile(r"\b\w+'(?:s|re|ve|ll|d|m|t)\b", re.I)
NOMINAL = re.compile(r"\b\w{3,}(?:tion|tions|ment|ments|ness|ity|ities|ance|ence)\b", re.I)
PARTICIPIAL = re.compile(r", (?:\w+ly )?\w{3,}ing\b")


def _embed(texts, batch=32):
    from .rw1 import _style
    import torch
    tok, model = _style()
    vecs = []
    with torch.inference_mode():
        for k in range(0, len(texts), batch):
            enc = tok(texts[k:k + batch], truncation=True, max_length=512, padding=True, return_tensors="pt")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            vecs.append(((h * m).sum(1) / m.sum(1)).numpy())
    return np.concatenate(vecs) if vecs else np.zeros((0, 768))


def _pavlick(name):
    import csv
    with open(PAVLICK / f"{name}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["sentence"] for r in rows], np.array([float(r["avg_score"]) for r in rows])


def train(alpha=10.0):
    texts, y = _pavlick("train")
    x = _embed(texts)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z = (x - mu) / sd
    w = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    np.savez(RIDGE, w=w, mu=mu, sd=sd, b=y.mean())
    tt, ty = _pavlick("test")
    pred = formality(tt)
    r = float(np.corrcoef(pred, ty)[0, 1])
    print(f"formality ridge: Pearson r on Pavlick test = {r:.3f} ({len(tt)} sentences)")
    return r


@lru_cache(None)
def _ridge():
    d = np.load(RIDGE)
    return d["w"], d["mu"], d["sd"], float(d["b"])


def formality(texts):
    w, mu, sd, b = _ridge()
    return (((_embed(list(texts)) - mu) / sd) @ w + b).tolist()


def counts(text):
    return {"p1": len(PERSON1.findall(text)), "p2": len(PERSON2.findall(text)), "contr": len(CONTRACTION.findall(text)),
            "nominal": len(NOMINAL.findall(text)), "particip": len(PARTICIPIAL.findall(text))}


def drift_features(srcs, outs):
    f = formality(list(srcs) + list(outs))
    n = len(srcs)
    found = []
    for k, (s, o) in enumerate(zip(srcs, outs)):
        cs, co = counts(s), counts(o)
        found.append({"formality_delta": f[n + k] - f[k], "adds_p1": cs["p1"] == 0 and co["p1"] > 0, "adds_p2": cs["p2"] == 0 and co["p2"] > 0,
                      "contr_delta": co["contr"] - cs["contr"], "nominal_delta": co["nominal"] - cs["nominal"],
                      "particip_delta": co["particip"] - cs["particip"]})
    return found


@lru_cache(None)
def _threshold():
    return json.loads(CALIBRATION.read_text(encoding="utf-8"))["formality_abs"] if CALIBRATION.exists() else None


def is_guard():
    """RV3's rule: drift is a (PROVISIONAL) guard only if the proxies validated it; else it is reported, not enforced."""
    return CALIBRATION.exists() and bool(json.loads(CALIBRATION.read_text(encoding="utf-8")).get("guard"))


def drifted(feat, threshold=None):
    """Chattier or stiffer than the writer: formality moved past the calibrated threshold, a person the original never uses
    appears, or contractions change by two or more. None before calibration (reported as not computed)."""
    t = threshold if threshold is not None else _threshold()
    if t is None:
        return None
    return bool(abs(feat["formality_delta"]) >= t or feat["adds_p1"] or feat["adds_p2"] or abs(feat["contr_delta"]) >= 2)


def direction(feat):
    return "chattier" if feat["formality_delta"] < 0 or feat["adds_p2"] or feat["contr_delta"] >= 2 else "stiffer"


# ---------------------------------------------------------------- proxies

ASKS = {
    "chattier": "Rewrite this text in a chattier, more casual and conversational register, the way you would tell it to a friend. "
                "Keep every fact. Reply with only the rewritten text.\n\nText:\n{}",
    "stiffer": "Rewrite this text in a stiffer, more formal and impersonal register, as in an official report. Keep every fact. "
               "Reply with only the rewritten text.\n\nText:\n{}",
    "same": "Rewrite this text in different words, keeping exactly the same tone, register and level of formality. Keep every fact. "
            "Reply with only the rewritten text.\n\nText:\n{}",
}


def proxies(n=150, seed=1130):
    from .rv import ask, serve
    from .rewrite import MODELS
    banned = set(json.loads(Path("data/rv/test_docs.json").read_text(encoding="utf-8"))["docs"])
    pool = [json.loads(l) for l in Path("data/job-llm/rw2/inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    pool = [p for p in pool if p["split"] == "train" and p["doc"] not in banned]
    rng = random.Random(seed)
    picked = []
    for src in ("gutenberg", "wikinews", "tatoeba"):
        part = [p for p in pool if p["source"] == src]
        picked += rng.sample(part, n // 3)
    done = {(r["doc"], r["kind"]) for r in map(json.loads, PROXIES.read_text(encoding="utf-8").splitlines())} if PROXIES.exists() else set()
    cfg = MODELS["qwen3-1.7b"]
    todo = [(p, kind) for p in picked for kind in ASKS if (p["doc"], kind) not in done]
    if not todo:
        return
    from concurrent.futures import ThreadPoolExecutor
    with serve(cfg["path"]) as post, ThreadPoolExecutor(4) as pool_, open(PROXIES, "a", encoding="utf-8", newline="\n") as f:
        def one(item):
            p, kind = item
            return {"doc": p["doc"], "source": p["source"], "kind": kind, "src": p["text"],
                    "out": ask(post, {**cfg, "user": ASKS[kind]}, p["text"], cfg["sampling"])}
        for row in pool_.map(one, todo):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print(len(todo), "proxy rewrites written to", PROXIES)


# ---------------------------------------------------------------- calibration

def auc(neg, pos):
    """P(score of a positive > score of a negative), ties half (Mann-Whitney)."""
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    if not len(neg) or not len(pos):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + eq / 2)


def calibrate(max_flags=0.05):
    from .rw1 import style
    light = [json.loads(l) for l in Path("data/rv/meaning_contrast.jsonl").read_text(encoding="utf-8").splitlines()]
    light = [i for i in light if i["faithful"] and i["kind"].startswith("light")]
    prox = [json.loads(l) for l in PROXIES.read_text(encoding="utf-8").splitlines()]
    groups = {"light": [(i["src"], i["out"]) for i in light], **{k: [(p["src"], p["out"]) for p in prox if p["kind"] == k] for k in ASKS}}
    feats = {g: drift_features([a for a, _ in v], [b for _, b in v]) for g, v in groups.items()}
    cos = {g: style([a for a, _ in v], [b for _, b in v]) for g, v in groups.items()}
    # the formality threshold: the lowest that keeps all of light edits' flags (with the fixed pronoun / contraction rules) <= max_flags
    deltas = sorted({abs(f["formality_delta"]) for f in feats["light"]} | {0.0})
    t = next(d for d in [*deltas, max(deltas) + 1e-6] if np.mean([drifted(f, d + 1e-9) for f in feats["light"]]) <= max_flags)
    t = float(t + 1e-9)
    absd = {g: [abs(f["formality_delta"]) for f in v] for g, v in feats.items()}
    shifts = absd["chattier"] + absd["stiffer"]
    report = {
        "formality_abs": t,
        "flags": {g: float(np.mean([drifted(f, t) for f in v])) for g, v in feats.items()},
        "auc_formality_light_vs_shift": auc(absd["light"], shifts),
        "auc_formality_same_vs_shift": auc(absd["same"], shifts),
        "direction_ok": {g: float(np.mean([direction(f) == g for f in feats[g] if drifted(f, t)] or [float("nan")])) for g in ("chattier", "stiffer")},
        "mean_formality_delta": {g: float(np.mean([f["formality_delta"] for f in v])) for g, v in feats.items()},
        "style_cos_median": {g: float(np.median(v)) for g, v in cos.items()},
        "style_below_0.8": {g: float(np.mean(np.asarray(v) < 0.8)) for g, v in cos.items()},
        "auc_style_light_vs_shift": auc([-c for c in cos["light"]], [-c for c in cos["chattier"] + cos["stiffer"]]),
        "auc_style_same_vs_shift": auc([-c for c in cos["same"]], [-c for c in cos["chattier"] + cos["stiffer"]]),
    }
    report.update(author_pairs())
    report["provisional_guard"] = bool(report["auc_formality_light_vs_shift"] >= 0.75 and report["flags"]["light"] <= max_flags)
    CALIBRATION.write_text(json.dumps({"formality_abs": t, "guard": report["provisional_guard"],
                                       "note": "RV3 PROVISIONAL, proxies only"}, indent=1) + "\n", encoding="utf-8")
    Path("runs/rv/rv3-register.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return report


def author_pairs(n=300, seed=1130):
    """StyleDistance between two passages of the same Gutenberg author (different chunks) and of two different authors."""
    from nitpicky_data.gutenberg import BOOKS
    from .rw1 import style
    pool = [json.loads(l) for l in Path("data/job-llm/rw2/inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    pool = [p for p in pool if p["source"] == "gutenberg"]
    author = lambda p: BOOKS[int(p["doc"][2:].split("-")[0])]
    rng = random.Random(seed)
    same, diff = [], []
    while len(same) < n or len(diff) < n:
        a, b = rng.sample(pool, 2)
        if a["doc"] == b["doc"]:
            continue
        (same if author(a) == author(b) else diff).append((a["text"], b["text"]))
    s, d = style(*zip(*same[:n])), style(*zip(*diff[:n]))
    return {"style_same_author_median": float(np.median(s)), "style_diff_author_median": float(np.median(d)),
            "style_same_author_p10": float(np.percentile(s, 10)), "auc_style_same_vs_diff_author": auc([-x for x in s], [-x for x in d])}


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["train"]:
        train()
    elif cmd == ["proxies"]:
        proxies()
    elif cmd == ["calibrate"]:
        calibrate()
    else:
        raise SystemExit(__doc__)
