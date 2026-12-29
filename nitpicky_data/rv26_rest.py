"""The ReST set from A-mid's k=6 samples (least change above the floor among gate-passing samples) and candidate C's
training file.

uv run --no-sync python -m nitpicky_data.rv26_rest filter [MINUTES]   candidates + sentences + grammar_added, resumable (exit 3 =
                                                                      run again) -> data/rv/rv26/cands.jsonl (the GPU machine checks the rest)
uv run --no-sync python -m nitpicky_data.rv26_rest pick               kernel's ranking + RV25d verifier scores -> data/rv/rv26_rest.jsonl
uv run --no-sync python -m nitpicky_data.rv26_rest build              -> data/rv/train/rv26c.{train,dev}.jsonl

Samples come from kernel 1 (nitpicky_eval/rv26.py fetch -> data/rv/rv26/out/Amid.rest{0,1}.jsonl). Gate rv1's model checks
are rw1's: grammar_added here (GECToR, laptop CPU; per text in data/rv/rv26/texts.jsonl), meaning and style on the GPU from
the same models and sentence splits (training/job_rv26_verify.py).
"""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

from nitpicky_eval.rewrite import NEARLY_UNCHANGED
from nitpicky_eval.rv import changed, passes
from nitpicky_eval.rw1 import TEMPLATE_TAG

from .rv_data import LICENSE, REGISTER
from .rv_filters import bucket
from .rv_train import keep, read, tagged, write

RV = Path("data/rv")
WORK = RV / "rv26"
TEXTS = WORK / "texts.jsonl"
CANDS = WORK / "cands.jsonl"
REST = RV / "rv26_rest.jsonl"
SEED = 26
MODEL_NOTE = "own A-mid rewriter outputs (Qwen3.5-2B, Apache-2.0, LoRA on owner-approved Smaug-Humanizer pairs)"


class TimeUp(Exception):
    pass


def candidates(src, outs):
    """{output: change share} for distinct samples that pass rewrite.passes, carry no template tag and change >= 10% of words."""
    found = {}
    for o in outs:
        o = o.strip()
        if o and o not in found and not TEMPLATE_TAG.search(o) and passes(src, o):
            c = changed(src, o)
            if c >= NEARLY_UNCHANGED:
                found[o] = c
    return found


def pick(ranked, flagged=None):
    """{id: (out, change, check)}: the first ranked candidate the verifier did not flag. flagged = None (no verifier): the first;
    else {id: [flag per verified candidate, in rank order]}: inputs it never reached, or whose verified candidates are all flagged,
    are left out."""
    out = {}
    for i, cands in ranked.items():
        if flagged is None:
            out[i] = cands[0]
            continue
        flags = flagged.get(i, [])
        k = next((k for k, f in enumerate(flags) if not f), None)
        if k is not None:
            out[i] = cands[k]
    return out


def text_info(deadline):
    """{text: {"sents": rw1.sentences(text), "edits": the grammar model's edit count}} for every input and candidate, cached in
    TEXTS (resumable; TimeUp past the deadline). grammar_added = edits(out) - edits(src), as rw1.grammar_added sums per sentence."""
    from nitpicky_eval import rw1
    key = lambda s: hashlib.sha1(s.encode()).hexdigest()
    cache = {c["k"]: c for c in read(TEXTS)} if TEXTS.exists() else {}

    def info(texts):
        todo = sorted({key(s): s for s in texts if key(s) not in cache}.items())
        for start in range(0, len(todo), 128):
            if time.time() > deadline:
                raise TimeUp
            part = todo[start:start + 128]
            sents = [rw1.sentences(s) for _, s in part]
            flat = [x for ss in sents for x in ss]
            counts = iter(len(e) for e in rw1._tagger().correct(flat))
            with open(TEXTS, "a", encoding="utf-8", newline="\n") as f:
                for (k, _), ss in zip(part, sents):
                    cache[k] = {"k": k, "sents": ss, "edits": sum(next(counts) for _ in ss)}
                    f.write(json.dumps(cache[k], ensure_ascii=False) + "\n")
            print(f"texts {start + len(part)}/{len(todo)} ({len(cache)} cached)", flush=True)
        return {s: cache[key(s)] for s in texts}
    return info


def samples():
    got = {}
    for path in sorted((WORK / "out").glob("Amid.rest*.jsonl")):
        for r in read(path):
            got.setdefault(r["id"], r["outs"])
    return got


RANKED = WORK / "verify-out/ranked.jsonl"  # ranked by the kernel after its meaning/style checks
VERIFIED = WORK / "verify-out/verify.jsonl"
THRESHOLD = 0.0331  # RV25d: flag when P(CHANGED) > 0.0331 (rv25d-gemma31b, set on half A)


def filter_rest(minutes=2.2):
    """Candidates (rewrite.passes, no template tag, >= 10% changed) with sentences and grammar_added -> CANDS rows {id, src,
    src_sents, cands: [{out, change, out_sents, grammar_added}]} for the kernel (meaning, style, rank, verify)."""
    WORK.mkdir(parents=True, exist_ok=True)
    outs = samples()
    items = [(r["id"], r["text"], candidates(r["text"], outs[r["id"]])) for r in read(RV / "rv26_rest_inputs.jsonl") if r["id"] in outs]
    items = [x for x in items if x[2]]
    try:
        info = text_info(time.time() + 60 * minutes)([s for _, s, _ in items] + [o for _, _, c in items for o in c])
    except TimeUp:
        print("time budget used; run again to continue", flush=True)
        return False
    write(CANDS, [{"id": i, "src": s, "src_sents": info[s]["sents"],
                   "cands": [{"out": o, "change": round(c, 4), "out_sents": info[o]["sents"],
                              "grammar_added": info[o]["edits"] - info[s]["edits"]} for o, c in cs.items()]} for i, s, cs in items])
    print(f"{len(outs)} sampled inputs, {len(items)} with a candidate ({sum(len(c) for _, _, c in items)} candidates) -> {CANDS}", flush=True)
    return True


def pick_rest():
    """REST from RANKED and the verifier's scores (VERIFIED rows {id, k, p_changed}); stats -> data/rv/rv26/rest_stats.json."""
    inputs = read(RV / "rv26_rest_inputs.jsonl")
    ranked = {r["id"]: [(c["out"], c["change"], c) for c in r["cands"]] for r in read(RANKED) if r["cands"]}
    flagged = {}
    for r in sorted(read(VERIFIED), key=lambda r: (r["id"], r["k"])):
        flagged.setdefault(r["id"], []).append(r["p_changed"] > THRESHOLD)
    picked = pick(ranked, flagged)
    byid = {r["id"]: r for r in inputs}
    rows = [{"input": byid[i]["text"], "target": o, "source": byid[i]["source"], "doc": byid[i]["doc"],
             "license": f"{LICENSE.get(byid[i]['source'], byid[i]['license'])}; target: {MODEL_NOTE}", "origin": "rv26-rest",
             "rest_id": i, "slice": byid[i]["slice"], "stratum": byid[i]["stratum"], "change": round(c, 4), "change_bucket": bucket(c),
             "amount": "mid", "register": REGISTER.get(byid[i]["source"], "other"), "meaning": round(f["meaning"], 4),
             "style": round(f["style"], 4), "split": "train"} for i, (o, c, f) in sorted(picked.items())]
    write(REST, rows)
    reached = [i for i in ranked if i in flagged]
    stats = {"inputs": len(inputs), "sampled": len(samples()), "with_usable": len(ranked), "verifier_reached": len(reached),
             "verified_items": sum(len(v) for v in flagged.values()),
             "first_choice_flagged": sum(flagged[i][0] for i in reached) / max(1, len(reached)),
             "all_flagged_dropped": sum(all(flagged[i]) and len(flagged[i]) == len(ranked[i]) for i in reached),
             "kept": len(rows), "kept_not_first_choice": sum(picked[i][0] != ranked[i][0][0] for i in picked),
             "mean_change_kept": sum(r["change"] for r in rows) / max(1, len(rows)),
             "kept_by_slice": {s: sum(r["slice"] == s for r in rows) for s in sorted({r["slice"] for r in rows})},
             "kept_by_bucket": {b: sum(r["change_bucket"] == b for r in rows) for b in ("low", "mid", "high")}}
    (WORK / "rest_stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=1), flush=True)


def build(choppy_max=1500):
    rng = random.Random(SEED)
    rv12 = read(RV / "train/rv12.train.jsonl")
    rest = read(REST)
    rules = read(RV / "rv26_rules.jsonl")
    choppy = [r for r in rules if r["kind"] == "choppy" and keep(r)]
    mid = [r for r in choppy if r["change_bucket"] == "mid"]
    low = [r for r in choppy if r["change_bucket"] != "mid"]
    choppy = mid + rng.sample(low, min(len(low), choppy_max - len(mid)))
    years = [r for r in rules if r["kind"] == "years"]
    rows = rv12 + rest + [tagged(r, context=False) for r in choppy + years]
    rng.shuffle(rows)
    write(RV / "train/rv26c.train.jsonl", rows)
    write(RV / "train/rv26c.dev.jsonl", read(RV / "train/rv12.dev.jsonl"))
    count = lambda f: {k: sum(r.get(f) == k for r in rows) for k in sorted({r.get(f) for r in rows}, key=str)}
    print(len(rows), "rows; origin", count("origin"), "amount", count("amount"), "context", sum(bool(r.get("context")) for r in rows))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "filter":
        sys.exit(0 if filter_rest(float(a[1]) if len(a) > 1 else 2.2) else 3)
    elif a[0] == "pick":
        pick_rest()
    elif a[0] == "build":
        build()
