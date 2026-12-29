"""The NEW ReST inputs (data/rv/rs2b/inputs.jsonl), drawn like RV26's (rv26_rules.rest) from the same clean train-split pool
and disjoint from RV26's 6,000 inputs, every earlier training text, and every dev / test set. No model, no GPU.

uv run --no-sync python -m nitpicky_data.rs2b_inputs build [TOTAL]   -> data/rv/rs2b/inputs.jsonl + report.json (TOTAL default 9000)
uv run --no-sync python -m nitpicky_data.rs2b_inputs test            self-check on synthetic rows

Test sets: RV1 test, RV28 test and RV27 test files are NEVER opened. Their documents are covered by test_docs.json (RV1, RV28) and by
dropping every document whose rv_set.half is "test" (RV27's test half is chosen by that hash; it also covers the other two).
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

from . import rs2
from .rv_data import LICENSE
from .rv26_rules import STRATA, hits, rv25_keys, se_inputs, used_texts
from .rv_filters import tidy_context
from .rv_set import half

RV = Path("data/rv")
OUT = RV / "rs2b"
SHARES = {"stackexchange": 0.4, "gutenberg": 0.2, "wikinews": 0.4}  # RV26's: needs work / already clear / (fresh as Wikinews)
PER_DOC = 3  # RV26's cap, counted with the old inputs
read = rs2.read


def banned():
    """(documents, rs2.sentence_keys keys) of every dev half and the documents of the test halves, plus the old 200-passage test set."""
    docs, keys = rs2.excluded()  # RV1 dev + test docs, RV28 dev + test docs, dev sentence keys (rs2's recipe)
    for r in read(RV / "long/dev.jsonl"):  # RV27 dev (the test half is covered by half(doc) == "test")
        docs.add(r["doc"])
        keys |= rs2.sentence_keys(r["text"])
    for r in read("eval_sets/rewrite_test.jsonl"):
        docs.add(r["doc"])
        keys |= rs2.sentence_keys(r["text"])
    return docs, keys


def pick(rows_by_source, total, taken, old_docs, rng):
    """RV26's loop: per source, the 12-90 word strata filled evenly smallest first (a short stratum's share moves on), <= PER_DOC inputs
    per document counting the old ones. Shortfalls of Stack Exchange and Gutenberg move to Wikinews. -> (rows, per-source report)."""
    want = {s: round(total * w) for s, w in SHARES.items()}
    out, got = [], {}
    for name in ("stackexchange", "gutenberg", "wikinews"):
        seen, per_doc, by_stratum = set(), Counter(old_docs), {}
        rows = rows_by_source[name]
        rng.shuffle(rows)
        for r in rows:
            n = len(r["text"].split())
            s = next((s for lo, hi, s in STRATA if lo <= n <= hi), None)
            if s and r["text"] not in taken and r["text"] not in seen:
                seen.add(r["text"])
                by_stratum.setdefault(s, []).append(r)
        strata = sorted((s for _, _, s in STRATA if by_stratum.get(s)), key=lambda s: len(by_stratum[s]))
        need = want[name] + (want["stackexchange"] + want["gutenberg"] - len(out) if name == "wikinews" else 0)
        start = len(out)
        for k, s in enumerate(strata):
            quota, count = need // (len(strata) - k), 0
            for r in by_stratum[s]:
                if count == quota:
                    break
                if per_doc[r["doc"]] < PER_DOC:
                    per_doc[r["doc"]] += 1
                    count += 1
                    out.append({"source": name, "doc": r["doc"], "text": r["text"], "stratum": s, "license": LICENSE[name],
                                "slice": "needs_work" if name == "stackexchange" else "already_clear",
                                **({"context": c} if (c := tidy_context(r.get("context", ""))) else {})})
            need -= count
        got[name] = {"wanted": want[name], "got": len(out) - start, "strata": dict(Counter(r["stratum"] for r in out[start:]))}
    return out, got


def build(total=9000):
    rng = random.Random(52)
    docs, keys = banned()
    bad = rv25_keys()
    from .open_set import test_sentences
    bad = bad | test_sentences()
    old = read(RV / "rv26_rest_inputs.jsonl")
    taken = used_texts() | {r["target"] for p in ("rv26_rules.jsonl", "rv26_rules.dev.jsonl") for r in read(RV / p)} | {r["text"] for r in old}

    def ok(doc, text):
        return doc not in docs and half(doc) == "dev" and not rs2.sentence_keys(text) & keys and not hits(text, bad)
    cands = {"stackexchange": [r for r in se_inputs(lambda doc, *texts: not ok(doc, " ".join(t for t in texts[:1] if t)))]}
    for r in read(RV / "rv26/pool.jsonl"):
        if r["source"] in ("wikinews", "gutenberg") and ok(r["doc"], r["text"]):
            cands.setdefault(r["source"], []).append(r)
    print({k: len(v) for k, v in cands.items()}, "candidates after the exclusions", flush=True)
    rows, got = pick(cands, total, taken, Counter(r["doc"] for r in old), rng)
    rng.shuffle(rows)  # the sampling job takes them in this order
    for k, r in enumerate(rows):
        r["id"] = f"rs2b-{k:05d}"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inputs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    rep = {"inputs": len(rows), "by_source": got, "slice": dict(Counter(r["slice"] for r in rows)), "candidates": {k: len(v) for k, v in cands.items()}}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1))
    check()


def check():
    """The new inputs against every constraint of the rule (the old inputs, dev / test documents and keys, the half rule, per-document cap)."""
    new, old = read(OUT / "inputs.jsonl"), read(RV / "rv26_rest_inputs.jsonl")
    docs, keys = banned()
    assert not {r["text"] for r in new} & {r["text"] for r in old}, "an input is also an RV26 input"
    assert not {r["doc"] for r in new} & docs, "a document of a dev or test set"
    assert all(half(r["doc"]) == "dev" for r in new), "a document of the test half"
    assert not any(rs2.sentence_keys(r["text"]) & keys for r in new), "a sentence of a dev set"
    per = Counter(r["doc"] for r in new + old)
    assert max(per.values()) <= max(PER_DOC, max(Counter(r["doc"] for r in old).values())), "per-document cap"
    assert len({r["id"] for r in new}) == len(new) and len({r["text"] for r in new}) == len(new)
    print(f"check ok: {len(new)} new inputs, none in RV26's {len(old)}, no dev/test document or sentence, half(doc) == dev for all")


def test():
    rng = random.Random(1)
    mk = lambda i, src, doc, n: {"source": src, "doc": doc, "text": " ".join(f"w{i}x{j}" for j in range(n))}
    rows = {s: [mk(i, s, f"{s}{i // 4}", 30 + i % 40) for i in range(400)] for s in SHARES}
    old_docs = Counter({"wikinews0": 3})
    out, got = pick(rows, 100, {rows["wikinews"][5]["text"]}, old_docs, rng)
    assert len(out) == 100 and got["stackexchange"]["got"] == 40 and got["gutenberg"]["got"] == 20, got
    assert max(Counter(r["doc"] for r in out).values()) <= PER_DOC and "wikinews0" not in {r["doc"] for r in out}
    assert rows["wikinews"][5]["text"] not in {r["text"] for r in out}
    rows["gutenberg"] = rows["gutenberg"][:5]  # a shortfall moves to Wikinews
    out, got = pick(rows, 100, set(), Counter(), random.Random(1))
    assert len(out) == 100 and got["gutenberg"]["got"] <= 5 and got["wikinews"]["got"] >= 55, got
    print("rs2b_inputs selftest ok")


if __name__ == "__main__":
    a = sys.argv[1:] or ["test"]
    {"build": lambda: build(int(a[1]) if len(a) > 1 else 9000), "check": check, "test": test}[a[0]]()
