"""The training pool for the force-rewrite DPO round: clunky inputs (wordy, filler,
passive, run-on) to teach "change more", and clear inputs to teach restraint, both from the vetted RS2b / RV26 ReST inputs (clean train-split
documents, disjoint from every dev and test set). Never the rewrite-clunky eval set; asserted below.

uv run --no-sync python scripts/force_dpo_pool.py [OUT_DIR]         round 3: inputs no earlier round sampled, a third of them with quoted words
uv run --no-sync python scripts/force_dpo_pool.py dev                data/rv/fdpo3-dev.jsonl: round 3's fresh dev set (written once, never rebuilt)
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
from gates import quotes_in  # noqa: E402

FILLER = [r"in order to", r"due to the fact", r"the fact that", r"a (?:number|lot|bit|couple) of", r"kind of", r"sort of", r"\breally\b", r"\bvery\b",
          r"\bquite\b", r"\bactually\b", r"\bbasically\b", r"\bjust\b", r"at this (?:point|time)", r"in the event", r"it is (?:\w+ ){0,2}that", r"there (?:is|are|was|were)",
          r"be able to", r"as well as", r"in terms of", r"with regard to", r"in my opinion", r"\bi think\b", r"\bi feel\b", r"\bperhaps\b", r"\bmaybe\b",
          r"\b(?:was|were|been|being|is|are) \w+ed by\b", r"\bthat (?:i|we|you|they|he|she|it)\b", r"\bwhich (?:is|was|are|were)\b", r"\bwho (?:is|was|are|were)\b",
          r"\bthe (?:reason|thing) (?:is|why|that)\b", r"\bhas (?:been|had)\b", r"\bwill be\b", r"\bgoing to\b", r"\bso that\b"]
FILLER = [re.compile(p, re.I) for p in FILLER]


def clunk(text):
    """A rough count of what makes a sentence wordy: filler phrases, linking 'and's, commas, length."""
    n = len(text.split())
    score = sum(len(p.findall(text)) for p in FILLER) + max(0, len(re.findall(r"\band\b", text, re.I)) - 1) + (n > 28) + (n > 40)
    return score, n


def keys(text):
    return {" ".join(re.findall(r"[a-z0-9']+", s.lower())) for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 6}


DEV3 = ROOT / "data/rv/fdpo3-dev.jsonl"
DEV3_N, DEV3_SEED = 920, 2026


def fresh_dev():
    """920 passages in RS2b's input mix (nitpicky_data.rs2b_inputs' own pool, strata and exclusions), from documents that no rewriter training file, input
    pool or dev / test set has used, one per document. Gutenberg is the exception: training has used every cleared book, so its share is passages none of
    whose sentences are in any of those files, at most 8 per book (dialogue is where quotes matter, so fiction has to be in here)."""
    sys.path.insert(0, str(ROOT))
    from collections import Counter

    from nitpicky_data import rs2, rs2b_inputs as B
    from nitpicky_data.open_set import test_sentences
    from nitpicky_data.rv26_rules import hits, rv25_keys, se_inputs, used_texts
    assert not DEV3.exists(), "the fresh dev set exists already; it is never rebuilt"
    docs, keys_ = B.banned()
    kept_out, seen = set(docs), set()  # dev / test documents stay out for Gutenberg too
    # named one by one, so no sealed file is ever opened
    for name in ("sft_refiltered", "sft_refiltered.dev", "reconstruction", "reconstruction.dev", "revisions", "revisions.dev", "prefs", "prefs_kto", "meaning_contrast",
                 "register_proxies", "rv26_rest", "rv26_rest_inputs", "rv26_rules", "rv26_rules.dev", "rs2/rs2.pairs", "rs2b/inputs", "rs2b/rs2.pairs", "rv28/cand.train",
                 "rv28/cand.dev"):
        rows = B.read(B.RV / f"{name}.jsonl")
        docs |= {r["doc"] for r in rows}
        seen |= {k for r in rows if r.get("source", "gutenberg") == "gutenberg" for f in ("text", "input", "target", "chosen", "src") if r.get(f) for k in rs2.sentence_keys(r[f])}
    bad, taken = rv25_keys() | test_sentences(), used_texts()
    dev920 = {k for r in B.read("data/rv/rs2b/job2/dev.jsonl") for k in rs2.sentence_keys(r["text"])}
    ok = lambda doc, text: doc not in docs and B.half(doc) == "dev" and not rs2.sentence_keys(text) & (keys_ | dev920) and not hits(text, bad)
    cands = {"stackexchange": [r for r in se_inputs(lambda doc, *texts: not ok(doc, " ".join(t for t in texts[:1] if t)))]}
    for r in B.read(B.RV / "rv26/pool.jsonl"):
        if r["source"] == "wikinews" and ok(r["doc"], r["text"]):
            cands.setdefault("wikinews", []).append(r)
        elif (r["source"] == "gutenberg" and r["doc"] not in kept_out and B.half(r["doc"]) == "dev" and not hits(r["text"], bad)
              and rs2.sentence_keys(r["text"]) and not rs2.sentence_keys(r["text"]) & (keys_ | dev920 | seen)):
            cands.setdefault("gutenberg", []).append(r)
    print({k: (len(v), len({r["doc"] for r in v})) for k, v in cands.items()}, "unused (passages, documents)")
    per_book, count = [], Counter()
    for r in random.Random(DEV3_SEED).sample(cands["gutenberg"], len(cands["gutenberg"])):
        count[r["doc"]] += 1
        if count[r["doc"]] <= 8:
            per_book.append(r)
    used = Counter({r["doc"]: 2 for s in ("stackexchange", "wikinews") for r in cands[s]})  # leaves room for one passage each
    rows, got = B.pick({**cands, "gutenberg": [{**r, "doc": f"{r['doc']}#{k}"} for k, r in enumerate(per_book)]}, DEV3_N, taken, used, random.Random(DEV3_SEED))
    for r in rows:
        r["doc"] = r["doc"].split("#")[0]
    assert len(rows) == DEV3_N and max(Counter(r["doc"] for r in rows if r["source"] != "gutenberg").values()) == 1, (len(rows), got)
    DEV3.write_text("".join(json.dumps({"id": f"fdpo3-dev-{k:04d}", "text": r["text"], "slice": r["slice"], "source": r["source"], "set": "fdpo3", "doc": r["doc"]},
                                       ensure_ascii=False) + "\n" for k, r in enumerate(rows)), encoding="utf-8", newline="\n")
    print(got)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    read = lambda p: [json.loads(l) for l in (ROOT / p).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = read("data/rv/rs2b/inputs.jsonl") + read("data/rv/rv26_rest_inputs.jsonl")
    dev = read("data/rv/rs2b/job2/dev.jsonl") + read("data/rv/fdpo3-dev.jsonl")
    sampled = {r["id"] for k in (0, 1) for r in read(f"data/job-force-dpo2-out/out/gen.{k}.jsonl")}  # rounds 1 and 2 used the same inputs
    clunky_eval = read("eval_sets/rewrite-clunky.jsonl")
    banned_text = {r["text"] for r in dev + clunky_eval}
    banned_keys = set().union(*(keys(r["text"]) for r in dev + clunky_eval))
    dev_docs = {r["doc"] for r in dev if "doc" in r}
    ok = [r for r in rows if r["id"] not in sampled and r["doc"] not in dev_docs and r["text"] not in banned_text and not keys(r["text"]) & banned_keys and 12 <= len(r["text"].split()) <= 70 and "\n" not in r["text"]]
    rng = random.Random(61)
    rng.shuffle(ok)
    scored = [(clunk(r["text"])[0], r) for r in ok]
    clunky = [r for s, r in scored if s >= 3] + [r for s, r in scored if s == 2]  # the clunkiest first; round 3 runs out of those
    clear = [r for s, r in scored if s <= 1]
    # a spread of sources and at most 3 per document, as the earlier pools did
    def spread(items, n):
        per, got = {}, []
        for r in items:
            if per.get(r["doc"], 0) < 3:
                per[r["doc"]] = per.get(r["doc"], 0) + 1
                got.append(r)
            if len(got) == n:
                break
        return got
    quoted = spread([r for r in ok if 0 < sum(len(q.split()) for q in quotes_in(r["text"])) <= 0.6 * len(r["text"].split())], 1200)  # quoted words inside other text
    ids = {r["id"] for r in quoted}
    clunky, clear = quoted + spread([r for r in clunky if r["id"] not in ids], 2400), spread([r for r in clear if r["id"] not in ids], 1200)
    for name, items in (("pool_clunky.jsonl", clunky), ("pool_clear.jsonl", clear)):
        (out / name).write_text("".join(json.dumps({k: r[k] for k in ("id", "text", "source", "doc")}, ensure_ascii=False) + "\n" for r in items), encoding="utf-8", newline="\n")
    assert not {r["text"] for r in clunky + clear} & banned_text
    print(len(rows), "vetted inputs;", len(clunky), "clunky,", len(clear), "clear; by source:",
          {n: {s: sum(r["source"] == s for r in items) for s in sorted({r["source"] for r in items})} for n, items in (("clunky", clunky), ("clear", clear))})
    for r in clunky[:4]:
        print(" CLUNKY:", r["text"][:200])
    for r in clear[:3]:
        print(" CLEAR :", r["text"][:200])


if __name__ == "__main__":
    if sys.argv[1:] == ["dev"]:
        sys.exit(fresh_dev())
    main(sys.argv[1] if len(sys.argv) > 1 else "data/job-push/force-dpo-data")
