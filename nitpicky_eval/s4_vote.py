"""Keep the 12B's edits that most of its 5 outputs (greedy + 4 samples at temperature 1.0) agree on.

build: data/job-llm/inputs-s4.jsonl for the GPU run (training/launch_generate.py --llm, EXPORT=out-probe/gemma-4-12B-adapter,
       SAMPLES=4, NO_GGUF=1): the six tuning sets, everyday dev's sentences (without the GitHub Typo Corpus items and our own),
       and 4,000 of the probe's training rows (for step 5, EPO; never scored here).
score: from data/job-llm/out-s4/gemma-4-12B-samples.outputs.jsonl, by a rule fixed before scoring (tau out-of-fold, halves by
       document, the served 12B's voice filters) -> runs/s4-vote.json and a table.

uv run --no-sync python -m nitpicky_eval.s4_vote build
uv run --extra models python -m nitpicky_eval.s4_vote score
"""
import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

LLM = Path("data/job-llm")
OUT = LLM / "out-s4"
INPUTS = LLM / "inputs-s4.jsonl"
SAMPLES = OUT / "gemma-4-12B-samples.outputs.jsonl"
SETS = ("bea19-dev", "cweb-tune", "gmeg-wiki-dev", "conll14", "voice", "casual")
DECIDE = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev")
STYLE = ("voice", "casual")
EXCLUDED = ("github-typo", "github-chat", "owner")  # GitHub Typo Corpus: test-only, never uploaded; our items stay here
TAUS = (1, 2, 3, 4, 5)
SERVED = {"cweb-tune": 55.60, "gmeg-wiki-dev": 63.93, "bea19-dev": 59.93, "conll14": 65.65, "voice": 1.40, "casual": 1.28}


def everyday_rows():
    from .everyday_12b import rows
    return [r for r in rows() if r["source"] not in EXCLUDED]


def build():
    from .everyday_diagnose import sentences
    OUT.mkdir(parents=True, exist_ok=True)
    read = lambda p: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in read(LLM / "inputs-b2.jsonl") if r["benchmark"] in SETS]
    ev = everyday_rows()
    sents = list(dict.fromkeys(s for parts in sentences([r["text"] for r in ev]) for _, s in parts))
    rows += [{"benchmark": "everyday-dev", "i": k, "text": s, "context": ""} for k, s in enumerate(sents)]
    train = random.Random(4).sample(read(LLM / "probe.train.jsonl"), 4000)
    rows += [{"benchmark": "train", "i": k, "text": t["input"], "context": ""} for k, t in enumerate(train)]
    INPUTS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    (OUT / "everyday-sentences.json").write_text(json.dumps(sents, ensure_ascii=False), encoding="utf-8")
    (OUT / "train-rows.jsonl").write_text("".join(json.dumps({"i": k, **t}, ensure_ascii=False) + "\n" for k, t in enumerate(train)),
                                          encoding="utf-8", newline="\n")
    print(f"{INPUTS}: {len(rows)} rows ({len(ev)} everyday dev texts -> {len(sents)} sentences; 4,000 training rows)")


# --- the vote

def vote(src, outs, tau):
    """outs[0] is the greedy output. An edit (span_edits key) is kept iff >= tau outputs make it; overlaps: higher count, then the
    greedy's, then leftmost."""
    from nitpicky_model.edits import apply_edits, span_edits
    counts, first = Counter(), {}
    for n, o in enumerate(outs):
        for e in span_edits(src, o or src, keep_spacing=True):
            key = (e["start"], e["end"], e["replacement"])
            counts[key] += 1
            first.setdefault(key, n)
    kept = []
    for k in sorted((k for k, c in counts.items() if c >= tau), key=lambda k: (-counts[k], first[k] != 0, k[0], k[1])):
        if not any(k[0] < m[1] and m[0] < k[1] or k[0] == m[0] for m in kept):
            kept.append(k)
    return apply_edits(src, [{"start": s, "end": e, "replacement": r} for s, e, r in sorted(kept)])


def system(src, outs, tau, filters=True):
    """tau None = the greedy alone (the served 12B)."""
    from .everyday_12b import filtered
    hyp = (outs[0] or src) if tau is None else vote(src, outs, tau)
    return filtered(src, hyp) if filters else hyp


# --- halves by document

def docs(bench, n):
    from .l7_essays import conll_doc_of, essay_of, filled
    if bench == "bea19-dev":
        return filled(essay_of())
    if bench == "conll14":
        return filled(conll_doc_of())
    return [k // 20 for k in range(n)]


def everyday_docs(rows):
    stems = {}
    return [stems.setdefault(r["id"].removesuffix("-ok"), len(stems)) for r in rows]


# --- scoring

class Scorer:
    def __init__(self):
        from .baselines import BENCHMARKS
        from .grammar import read_m2
        from .__main__ import read_lines
        self.memo, self.data = {}, {}
        saved = {}
        for line in SAMPLES.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            saved[r["benchmark"], r["i"]] = r
        self.saved = saved
        for bench in SETS:
            raw = read_lines(Path(f"runs/llm-probe-gemma4-12b.{bench}.input.txt"))
            greedy = read_lines(Path(f"runs/llm-probe-gemma4-12b.{bench}.txt"))
            assert len(raw) == len(greedy), bench
            outs = [[g] + saved[bench, k]["samples"] for k, g in enumerate(greedy)]
            m2 = None
            if bench not in STYLE:
                srcs, _ = read_m2(BENCHMARKS[bench])
                blocks = Path(BENCHMARKS[bench]).read_text(encoding="utf-8").strip().split("\n\n")
                assert len(srcs) == len(raw) == len(blocks), bench
                m2 = (srcs, blocks)
            self.data[bench] = {"raw": raw, "outs": outs, "m2": m2, "half": [d % 2 for d in docs(bench, len(raw))],
                                "new_greedy_same": sum(saved[bench, k]["greedy"] == g for k, g in enumerate(greedy)) / len(raw)}
        ev = everyday_rows()
        sents = json.loads((OUT / "everyday-sentences.json").read_text(encoding="utf-8"))
        idx = {s: k for k, s in enumerate(sents)}
        from .everyday_diagnose import sentences
        self.ev = {"rows": ev, "parts": sentences([r["text"] for r in ev]), "idx": idx,
                   "outs": [[saved["everyday-dev", k]["greedy"]] + saved["everyday-dev", k]["samples"] for k in range(len(sents))],
                   "half": [d % 2 for d in everyday_docs(ev)]}

    def outputs(self, bench, taus, filters=True):
        """taus: per sentence, the tau to use (None = greedy)."""
        d = self.data[bench]
        return [system(s, o, t, filters) for s, o, t in zip(d["raw"], d["outs"], taus)]

    def score(self, bench, outs, keep=None):
        """F0.5 x 100 (or % of style sentences changed beyond added commas) over the sentences where keep[k] is true."""
        from .everyday import norm
        from .grammar import score
        from .sweep import m2_block
        from .voice import only_added_commas
        d = self.data[bench]
        ks = [k for k in range(len(outs)) if keep is None or keep[k]]
        if bench in STYLE:
            s = d["raw"]
            return 100 * sum(norm(outs[k]) != norm(s[k]) and not only_added_commas(s[k].split(), outs[k].split()) for k in ks) / len(ks)
        srcs, blocks = d["m2"]
        with tempfile.TemporaryDirectory() as tmp:
            hyp, ref = Path(tmp) / "hyp.m2", Path(tmp) / "ref.m2"
            hyp.write_text("\n\n".join(m2_block(srcs[k], d["raw"][k], outs[k], self.memo) for k in ks) + "\n\n", encoding="utf-8", newline="\n")
            ref.write_text("\n\n".join(blocks[k] for k in ks) + "\n\n", encoding="utf-8", newline="\n")
            return score(hyp, ref)["f0.5"] * 100

    def everyday(self, taus, filters=True):
        """taus: per everyday row. Each sentence of a text replaced by its system output, then everyday.score."""
        from .everyday import score as everyday_score
        e, out = self.ev, {}
        for r, parts, t in zip(e["rows"], e["parts"], taus):
            text, pieces, cursor = r["text"], [], 0
            for start, sent in parts:
                pieces += [text[cursor:start], system(sent, e["outs"][e["idx"][sent]], t, filters)]
                cursor = start + len(sent)
            out[r["id"]] = "".join(pieces) + text[cursor:]
        return everyday_score(out, e["rows"])["score"]


def pick(sc, half):
    """tau with the highest mean F0.5 (filters on) of the decision sets on `half` (0 = A, 1 = B; None = whole sets); ties: higher tau."""
    means = {}
    for tau in TAUS:
        vals = []
        for b in DECIDE:
            d = sc.data[b]
            keep = None if half is None else [h == half for h in d["half"]]
            vals.append(sc.score(b, sc.outputs(b, [tau] * len(d["raw"])), keep))
        means[tau] = sum(vals) / len(vals)
        print(f"  tau {tau} on {'all' if half is None else 'AB'[half]}: mean {means[tau]:.2f}", flush=True)
    return max(TAUS, key=lambda t: (round(means[t], 6), t)), means


def score_all():
    sc = Scorer()
    report = {"new_greedy_same_as_saved": {b: sc.data[b]["new_greedy_same"] for b in SETS}}
    # Pipeline check, before any vote score.
    ref = {b: sc.score(b, sc.outputs(b, [None] * len(sc.data[b]["raw"]))) for b in SETS}
    report["reference"] = ref
    print("reference (saved greedy, filters on):", {b: round(v, 2) for b, v in ref.items()}, flush=True)
    bad = [b for b in SETS if abs(ref[b] - SERVED[b]) > (0.10 if b not in STYLE else 0.005)]
    if bad:
        Path("runs/s4-vote.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        raise SystemExit(f"PIPELINE CHECK FAILED on {bad}: nothing judged")
    ev_ref = sc.everyday([None] * len(sc.ev["rows"]))
    report["reference"]["everyday-dev"] = ev_ref
    tau_a, means_a = pick(sc, 0)
    tau_b, means_b = pick(sc, 1)
    report.update(tau_A=tau_a, tau_B=tau_b, means_A=means_a, means_B=means_b)
    ship = tau_a
    if tau_a != tau_b:
        ship, report["means_all"] = pick(sc, None)
    report["tau_ship"] = ship
    # Out-of-fold: tau_A (chosen on A) applied to B halves, tau_B to A halves.
    other = lambda h: tau_a if h == 1 else tau_b
    oof = {}
    for filters in (True, False):
        key = "oof" if filters else "oof_unfiltered"
        res = {b: sc.score(b, sc.outputs(b, [other(h) for h in sc.data[b]["half"]], filters)) for b in SETS}
        res["everyday-dev"] = sc.everyday([other(h) for h in sc.ev["half"]], filters)
        oof[key] = res
        report[key] = res
    report["reference_unfiltered"] = {b: sc.score(b, sc.outputs(b, [None] * len(sc.data[b]["raw"]), False)) for b in SETS}
    report["reference_unfiltered"]["everyday-dev"] = sc.everyday([None] * len(sc.ev["rows"]), False)
    o = oof["oof"]
    mean = lambda d: sum(d[b] for b in DECIDE) / 3
    checks = {"mean >= 60.32": mean(o) >= 60.32, "fiction <= 1.40": o["voice"] <= 1.40 + 1e-9,
              "casual <= 1.28": o["casual"] <= ref["casual"] + 1e-9, "everyday >= reference": o["everyday-dev"] >= ev_ref}
    report.update(mean_ref=mean(ref), mean_oof=mean(o), checks=checks, adopted=all(checks.values()))
    Path("runs/s4-vote.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    table(report)


def table(r):
    cols = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev", "conll14", "voice", "casual", "everyday-dev")
    print(f"tau_A {r['tau_A']}, tau_B {r['tau_B']}, ship {r['tau_ship']}; new greedy = saved on "
          + ", ".join(f"{b} {100 * v:.1f}%" for b, v in r["new_greedy_same_as_saved"].items()))
    print("system | " + " | ".join(cols) + " | mean of 3")
    for name, key in (("served 12B (greedy, filters)", "reference"), ("vote OOF, filters", "oof"),
                      ("greedy, no filters", "reference_unfiltered"), ("vote OOF, no filters", "oof_unfiltered")):
        d = r[key]
        print(f"{name} | " + " | ".join(f"{d[c]:.2f}" for c in cols) + f" | {sum(d[b] for b in DECIDE) / 3:.2f}")
    print("checks:", r["checks"], "ADOPTED" if r["adopted"] else "NOT ADOPTED")


def selftest():
    s = "She go to scool yesterday."
    outs = ["She goes to school yesterday.", "She went to school yesterday.", "She goes to school yesterday.", "She go to school yesterday.",
            "Yesterday she went to school."]
    assert vote(s, outs, 5) == s  # nothing in all five
    assert vote(s, outs, 4) == "She go to school yesterday."  # 'school' in four
    assert vote(s, outs, 2) == "She goes to school yesterday."  # 'goes' x2 beats 'went' x1 for the same span
    assert vote(s, ["She went to scool yesterday.", "She goes to scool yesterday."], 1) == "She went to scool yesterday."  # tie: greedy's
    assert vote(s, ["", "", ""], 1) == s  # an empty answer is no answer
    assert everyday_docs([{"id": "a-1"}, {"id": "a-1-ok"}, {"id": "b"}]) == [0, 0, 1]
    print("selftest ok")


if __name__ == "__main__":
    {"build": build, "score": score_all, "selftest": selftest,
     "table": lambda: table(json.loads(Path("runs/s4-vote.json").read_text(encoding="utf-8")))}[sys.argv[1]]()
