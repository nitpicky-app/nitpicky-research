"""The preference pairs, built from RV26's A-mid samples only (nothing new is generated).

  python -m nitpicky_data.rs2 build     -> data/rv/rs2/rs2.pairs.jsonl + rs2.report.json (then the same self-check as `check`)
  python -m nitpicky_data.rs2 check     the recipe's invariants on the built file
  python -m nitpicky_data.rs2 test      self-check on synthetic data (no models)

Per input: chosen = RV26's ReST pick (first ranked candidate Gemma 4 31B did not flag); rejected, one pair per type: G (a candidate Gemma
flagged), D (a ranked candidate guard A flags while the chosen one is clean), C (the unchanged input, needs_work slice only).
Balance: |change(chosen) - change(rejected)| <= 0.12 for G / D; the G + D rejected sides' mean change within 0.02 of
their chosen sides'; each chosen change bucket holds 15-40% of the pairs (cut by a seeded sample, never padded); C <= 20%.
"""
import json
import os
import random
import re
import sys
from pathlib import Path

RV = Path("data/rv")
WORK = RV / "rv26"
ROUND = os.environ.get("RS2_ROUND", "rs2")  # "rs2b": RV26's data + the new inputs' candidates, one jointly balanced build
OUT = RV / ROUND
SOURCES = [(RV / "rv26_rest_inputs.jsonl", WORK / "verify-out")] + ([(RV / "rs2b/inputs.jsonl", RV / "rs2b/job2/out")] if ROUND == "rs2b" else [])
PAIRS, REPORT = OUT / "rs2.pairs.jsonl", OUT / "rs2.report.json"
THRESHOLD = 0.0331  # RV25d's flag on Gemma's P(CHANGED)
BUCKETS = ((0.0, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 9.0))
CALIPER, MEAN_TOL, BUCKET_MAX, BUCKET_MIN, COPY_MAX, PER_INPUT, SEED = 0.12, 0.02, 0.40, 0.15, 0.20, 3, 52
read = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def bucket(change):
    return next(i for i, (a, b) in enumerate(BUCKETS) if a <= change < b)


def pairs_for(row, ranked, gem, flag_fn):
    """The G / D / C pairs of one input. row: {id, text, slice, ...}; ranked: candidates [{out, change, meaning, ...}] in rank order; gem:
    flagged-by-Gemma booleans for the verified prefix of ranked; flag_fn(src, out, meaning) -> list of guard flags."""
    k = next((i for i, f in enumerate(gem) if not f), None)
    if k is None:
        return []
    src, chosen = row["text"], ranked[k]
    base = {"input": src, "chosen": chosen["out"], "amount": "mid", "id": row["id"], "source": row["source"], "doc": row["doc"],
            "change_chosen": chosen["change"]}
    nearest = lambda cs: min(cs, key=lambda c: abs(c["change"] - chosen["change"]), default=None)
    out = []
    g = nearest([c for c, f in zip(ranked, gem) if f and abs(c["change"] - chosen["change"]) <= CALIPER])
    if g:
        out.append({**base, "rejected": g["out"], "type": "G", "change_rejected": g["change"]})
    clean = not flag_fn(src, chosen["out"], chosen["meaning"])
    d = nearest([c for i, c in enumerate(ranked) if clean and i != k and c is not g and c["out"] not in (chosen["out"], g and g["out"])
                 and flag_fn(src, c["out"], c["meaning"]) and abs(c["change"] - chosen["change"]) <= CALIPER])
    if d:
        out.append({**base, "rejected": d["out"], "type": "D", "change_rejected": d["change"]})
    if row["slice"] == "needs_work":
        out.append({**base, "rejected": src, "type": "C", "change_rejected": 0.0})
    return out[:PER_INPUT]


def gd_gap(pairs):
    gd = [p for p in pairs if p["type"] != "C"]
    return sum(p["change_rejected"] - p["change_chosen"] for p in gd) / len(gd) if gd else 0.0


def balance(pairs, seed=SEED):
    """The frozen balance steps, repeated until stable: C <= 20%, no chosen bucket over 40%, G + D mean gap within 0.02."""
    rng = random.Random(seed)
    pairs = sorted(pairs, key=lambda p: (p["id"], p["type"]))
    for _ in range(20):
        before = len(pairs)
        gd = [p for p in pairs if p["type"] != "C"]
        copies = [p for p in pairs if p["type"] == "C"]
        if len(copies) > COPY_MAX / (1 - COPY_MAX) * len(gd):
            keep = set(map(id, rng.sample(copies, int(COPY_MAX / (1 - COPY_MAX) * len(gd)))))
            pairs = gd + [p for p in copies if id(p) in keep]
        for b in range(len(BUCKETS)):
            members = [p for p in pairs if bucket(p["change_chosen"]) == b]
            excess = len(members) - BUCKET_MAX * len(pairs)
            if excess > 0:
                drop = set(map(id, rng.sample(members, min(len(members), int(excess / (1 - BUCKET_MAX)) + 1))))
                pairs = [p for p in pairs if id(p) not in drop]
        while pairs and abs(gd_gap(pairs)) > MEAN_TOL:
            gd = sorted((p for p in pairs if p["type"] != "C"), key=lambda p: p["change_rejected"] - p["change_chosen"])
            worst = gd[-1] if gd_gap(pairs) > 0 else gd[0]  # the over-represented end
            pairs = [p for p in pairs if p is not worst]
        if len(pairs) == before:
            break
    return pairs


def sentence_keys(text):
    keys = set()
    for s in re.split(r"(?<=[.!?])\s+", text):
        words = re.findall(r"[a-z0-9']+", s.lower())
        if len(words) >= 6:
            keys.add(" ".join(words))
    return keys


def excluded():
    """(document ids of RV1 dev + test, RV28 test and dev; sentence keys of every dev half we may read)."""
    docs = set(json.loads((RV / "test_docs.json").read_text(encoding="utf-8"))["docs"])
    docs |= set(json.loads((RV / "rv28/test_docs.json").read_text(encoding="utf-8"))["docs"])
    keys = set()
    for path in (RV / "dev.jsonl", RV / "rv28/dev.jsonl"):
        for r in read(path):
            docs.add(r["doc"])
            keys |= sentence_keys(r["text"])
    return docs, keys


def report(pairs, extra=None):
    n = len(pairs)
    by = lambda f: {str(k): sum(f(p) == k for p in pairs) for k in sorted({f(p) for p in pairs}, key=str)}
    return {"pairs": n, "inputs": len({p["id"] for p in pairs}), "by_type": by(lambda p: p["type"]),
            "chosen_bucket_share": {f"{a}-{b}": sum(bucket(p["change_chosen"]) == i for p in pairs) / max(n, 1) for i, (a, b) in enumerate(BUCKETS)},
            "gd_mean_gap_rejected_minus_chosen": gd_gap(pairs), "mean_change_chosen": sum(p["change_chosen"] for p in pairs) / max(n, 1),
            "by_source": by(lambda p: p["source"]), **(extra or {})}


def build():
    from nitpicky_eval.rs1 import flags
    inputs = {r["id"]: r for path, _ in SOURCES for r in read(path)}
    ranked = {r["id"]: r["cands"] for _, folder in SOURCES for r in read(folder / "ranked.jsonl") if r["cands"]}
    flagged = {}
    for r in sorted((r for _, folder in SOURCES for r in read(folder / "verify.jsonl")), key=lambda r: (r["id"], r["k"])):
        flagged.setdefault(r["id"], []).append(r["p_changed"] > THRESHOLD)
    docs, keys = excluded()
    cache = {}

    def flag_fn(src, out, meaning):
        if (src, out) not in cache:
            cache[(src, out)] = flags(src, out, meaning)
        return cache[(src, out)]
    raw, dropped = [], {"excluded_doc": 0, "excluded_sentence": 0}
    for i, cands in ranked.items():
        row = inputs[i]
        if row["doc"] in docs:
            dropped["excluded_doc"] += 1
            continue
        if sentence_keys(row["text"]) & keys:
            dropped["excluded_sentence"] += 1
            continue
        raw += pairs_for(row, cands, flagged.get(i, []), flag_fn)
    pairs = balance(raw)
    random.Random(SEED).shuffle(pairs)  # the DPO loop reads the file in order: sorted by id the last batches were one source (the first run was void)
    OUT.mkdir(parents=True, exist_ok=True)
    PAIRS.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8", newline="\n")
    rep = report(pairs, {"before_balance": report(raw), "dropped_inputs": dropped, "ranked_inputs": len(ranked)})
    REPORT.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1))
    check()


def check():
    """The recipe's invariants on the built file (and on the data it was built from)."""
    pairs = read(PAIRS)
    docs, keys = excluded()
    n = len(pairs)
    assert n >= 1, "no pairs"
    assert all(p["doc"] not in docs and not sentence_keys(p["input"]) & keys for p in pairs), "dev / test leak"
    assert all(p["chosen"] != p["rejected"] and p["amount"] == "mid" for p in pairs)
    per = {}
    for p in pairs:
        per[p["id"]] = per.get(p["id"], 0) + 1
    assert max(per.values()) <= PER_INPUT
    ids = [p["id"] for p in pairs]
    assert ids != sorted(ids) and len({p["source"] for p in pairs[-n // 10:]}) >= 2, "the file must be shuffled (DPO reads it in order)"
    assert len({(p["id"], p["type"]) for p in pairs}) == n, "two pairs of one type for one input"
    assert sum(p["type"] == "C" for p in pairs) <= COPY_MAX * n + 1e-9, "too many copy pairs"
    assert all(p["rejected"] == p["input"] for p in pairs if p["type"] == "C")
    assert all(abs(p["change_chosen"] - p["change_rejected"]) <= CALIPER + 1e-9 for p in pairs if p["type"] != "C"), "caliper"
    assert abs(gd_gap(pairs)) <= MEAN_TOL + 1e-9, gd_gap(pairs)
    shares = [sum(bucket(p["change_chosen"]) == i for p in pairs) / n for i in range(len(BUCKETS))]
    assert max(shares) <= BUCKET_MAX + 1e-9, shares
    print(f"check ok: {n} pairs, {len(per)} inputs, bucket shares {[round(s, 3) for s in shares]} (floor {BUCKET_MIN} reported, not padded: "
          f"{[i for i, s in enumerate(shares) if s < BUCKET_MIN]} below), G+D gap {gd_gap(pairs):+.4f}")


def test():
    flag_fn = lambda src, out, meaning: ["numbers"] if "9" in out else []
    row = {"id": "x1", "text": "a b c d e f g h i j", "slice": "needs_work", "source": "se", "doc": "d1"}
    mk = lambda out, ch, m=0.9: {"out": out, "change": ch, "meaning": m}
    ranked = [mk("flagged by gemma", 0.30), mk("chosen text", 0.25), mk("has 9 inside", 0.28), mk("far away", 0.60)]
    got = pairs_for(row, ranked, [True, False], flag_fn)
    assert [p["type"] for p in got] == ["G", "D", "C"], got
    assert all(p["chosen"] == "chosen text" for p in got)
    assert got[0]["rejected"] == "flagged by gemma" and got[1]["rejected"] == "has 9 inside" and got[2]["rejected"] == row["text"]
    assert pairs_for(row, ranked, [True, True], flag_fn) == [], "no unflagged verified candidate: no pair"
    far = pairs_for(row, [mk("flagged", 0.9), mk("chosen text", 0.2)], [True, False], flag_fn)
    assert [p["type"] for p in far] == ["C"], "the caliper drops a flagged candidate far from the chosen one"
    assert not [p for p in pairs_for({**row, "slice": "already_clear"}, ranked, [True, False], flag_fn) if p["type"] == "C"]
    # balance: rejected sides systematically larger -> pairs dropped until the mean gap is within tolerance; buckets capped; C capped
    rng = random.Random(1)
    synth = []
    for i in range(600):
        cc = rng.choice([0.12, 0.2, 0.3, 0.45]) if i % 4 else 0.12
        synth.append({"id": f"s{i}", "type": "G" if i % 2 else "D", "change_chosen": cc, "change_rejected": cc + rng.uniform(-0.05, 0.12),
                      "input": "x", "chosen": "a", "rejected": "b"})
    synth += [{"id": f"c{i}", "type": "C", "change_chosen": rng.choice([0.12, 0.2, 0.3, 0.45]), "change_rejected": 0.0, "input": "x",
               "chosen": "a", "rejected": "x"} for i in range(600)]
    assert gd_gap(synth) > MEAN_TOL
    out = balance(synth)
    n = len(out)
    assert abs(gd_gap(out)) <= MEAN_TOL + 1e-9 and sum(p["type"] == "C" for p in out) <= COPY_MAX * n + 1e-9, (gd_gap(out), n)
    assert max(sum(bucket(p["change_chosen"]) == i for p in out) / n for i in range(4)) <= BUCKET_MAX + 1e-9
    assert balance(synth) == out, "deterministic"
    assert sentence_keys("Short one. This sentence has at least six words in it.") == {"this sentence has at least six words in it"}
    print("rs2 selftest ok")


if __name__ == "__main__":
    {"build": build, "check": check, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
