"""The training files for the two 1.7B SFT runs, from the data worker's RV8-RV10 files (data/rv/).

uv run --no-sync python -m nitpicky_data.rv_train      -> data/rv/train/{rv12,rv13}.{train,dev}.jsonl, ctxarm.jsonl, rv15.prefs.jsonl

Every row gets `amount` = its change bucket (low / mid / high), the change-ratio token run_state.prompt puts in a "Change:" line.
Rulings (training worker): below_floor rows are dropped (their targets change < 10% of words, which the product's gate
throws away as "nearly unchanged", already the biggest failure of the current model); nominal reconstructions are dropped (the
report's fallback: only wordy and run-on read as real drafts); CASIMIR (default_mix false) is out of the default mix.
RV12 = every re-filtered Smaug pair, no context (RW2b had none; context is RV13's lever). RV13 = 40/40/20 Smaug/reconstruction/
revisions, sized by the smallest pool, context kept on about half the rows.
"""
import json
import random
from pathlib import Path

RV = Path("data/rv")
OUT = RV / "train"
SHARES = {"smaug": 0.4, "recon": 0.4, "revisions": 0.2}


def read(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def keep(r):
    return not r.get("below_floor") and r.get("default_mix", True) and r.get("kind") != "nominal"


def tagged(r, context=True):
    out = {**r, "amount": r["change_bucket"]}
    if not context:
        out.pop("context", None)
    return out


def mix(pools, rng, ctx_share=0.5, shares=SHARES):
    """pools: {name: rows}. Kept rows only, sampled to `shares` of a total set by the pool that runs out first; then context is
    blanked on randomly chosen rows until about ctx_share of all rows carry one. Shuffled."""
    pools = {k: [r for r in v if keep(r)] for k, v in pools.items()}
    total = int(min(len(pools[k]) / s for k, s in shares.items()))
    rows = []
    for k, s in shares.items():
        rows += rng.sample(pools[k], min(len(pools[k]), round(total * s)))
    rows = [tagged(r) for r in rows]
    with_ctx = [i for i, r in enumerate(rows) if r.get("context")]
    for i in rng.sample(with_ctx, max(0, len(with_ctx) - round(ctx_share * len(rows)))):
        rows[i].pop("context")
    rng.shuffle(rows)
    return rows


def pref_mix(rows, rng, lamp_n=1800):
    """RV15's ~3k pairs: every on-policy pair, plus lamp_n LAMP single-sentence span edits of the low and mid buckets (paragraphs are
    over MAX_TOKENS; high-change LAMP edits are rewrites of AI text, not light edits), chosen sides with a doubled stop dropped.
    Each pair gets amount = its chosen side's change bucket. Shuffled."""
    on = [r for r in rows if not r["reason"].startswith("lamp")]
    lamp = [r for r in rows if r["reason"] == "lamp_span" and r.get("change_bucket") in ("low", "mid") and ".." not in r["chosen"]]
    out = [{**r, "amount": r.get("change_bucket") or "mid"} for r in on + rng.sample(lamp, min(lamp_n, len(lamp)))]
    rng.shuffle(out)
    return out


def build(seed=1130):
    rng = random.Random(seed)
    smaug, smaug_dev = read(RV / "sft_refiltered.jsonl"), read(RV / "sft_refiltered.dev.jsonl")
    write(OUT / "rv12.train.jsonl", [tagged(r, context=False) for r in smaug if keep(r)])
    write(OUT / "rv12.dev.jsonl", [tagged(r, context=False) for r in smaug_dev if keep(r)])
    pools = {"smaug": smaug, "recon": read(RV / "reconstruction.jsonl"), "revisions": read(RV / "revisions.jsonl")}
    devs = {"smaug": smaug_dev, "recon": read(RV / "reconstruction.dev.jsonl"), "revisions": read(RV / "revisions.dev.jsonl")}
    train = mix(pools, rng)
    dev = [tagged(r) for v in devs.values() for r in v if keep(r)]
    write(OUT / "rv13.train.jsonl", train)
    write(OUT / "rv13.dev.jsonl", dev)
    # RV13's context arm: held-out rows that carry context, rewritten with and without it (the dev half has no neighbours)
    arm = [{"id": f"ctx-{k:04d}", "text": r["input"], "context": r["context"], "origin": r["origin"], "source": r["source"]}
           for k, r in enumerate(r for r in dev if r.get("context"))]
    write(OUT / "ctxarm.jsonl", arm)
    prefs = pref_mix(read(RV / "prefs.jsonl"), random.Random(seed))
    write(OUT / "rv15.prefs.jsonl", prefs)
    print("rv15 prefs", len(prefs), {k: sum(r["reason"] == k for r in prefs) for k in sorted({r["reason"] for r in prefs})}, flush=True)
    count = lambda rows, f: {k: sum(r.get(f) == k for r in rows) for k in sorted({r.get(f) for r in rows}, key=str)}
    for name, rows in (("rv12", read(OUT / "rv12.train.jsonl")), ("rv13", train)):
        print(name, len(rows), "rows; origin", count(rows, "origin"), "amount", count(rows, "amount"),
              "context", sum(bool(r.get("context")) for r in rows), flush=True)
    print("dev", len(read(OUT / "rv12.dev.jsonl")), "/", len(dev), "; context arm", len(arm), flush=True)


if __name__ == "__main__":
    build()
