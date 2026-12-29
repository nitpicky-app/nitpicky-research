"""The probe's 100,000 rows (data/job-llm/probe.train.jsonl, in their order)
with NUCLE sentences and SE2's Stack Exchange rows mixed in at random places -> data/job-llm/n12.train.jsonl (+ n12.dev.jsonl =
probe.dev.jsonl), and the scoring inputs data/job-llm/inputs-n12.jsonl (inputs-s5.jsonl + the uploadable everyday test sentences).

NUCLE (BEA-2019 M2, annotator 0, detokenized as everyday_kinds.m2_pairs does): every sentence, unchanged ones too, except those with
an UNK edit (flagged, not corrected: the target would keep the error). SE: SE2's 107,614 rows rebuilt from se2's own functions
(third-party edits whose comment names a writing fix + untouched sentences of the same copyedits, 47.6% unchanged). Both are sampled
(the cost cap), NUCLE at its natural unchanged share, SE at the probe human half's. Dedupe (letters-and-digits key):
se2.protected() (every evaluated set; kinds, casual-real kept in memory as keys, never printed) + the 8 reserved test sites' hashed
keys + the probe's own train/dev rows. Texts of protected sets are never printed or written; only counts are.

uv run --no-sync python -m nitpicky_data.n12 build
uv run --no-sync python -m nitpicky_data.n12 selftest
"""
import json
import random
import sys
from pathlib import Path

from nitpicky_eval.everyday import detok, key

LLM = Path("data/job-llm")
NUCLE = Path("data/nucle/bea2019/nucle.train.gold.bea19.m2")
N_NUCLE, N_SE = 7_000, 6_000  # What the $1.60 cap leaves for ~19 more training minutes (the probe: 121 min)
EXCLUDED = ("github-typo", "github-chat", "owner")  # never uploaded (s4_vote.EXCLUDED)


def apply_m2(block):
    """(source, corrected) of one M2 block, annotator 0; None if an edit is UNK."""
    lines = block.split("\n")
    toks = lines[0][2:].split()
    edits = [l[2:].split("|||") for l in lines[1:]]
    edits = [e for e in edits if e[1] != "noop" and e[5] == "0"]
    if any(e[1] == "UNK" for e in edits):
        return None
    fixed = list(toks)
    # right to left; at one start the wider edit first, so an insertion there doesn't shift it
    for e in sorted(edits, key=lambda e: tuple(-int(x) for x in e[0].split())):
        lo, hi = map(int, e[0].split())
        fixed[lo:hi] = e[2].split()
    return detok(" ".join(toks)), detok(" ".join(fixed))


def nucle():
    blocks = NUCLE.read_text(encoding="utf-8").strip().split("\n\n")
    got = [apply_m2(b) for b in blocks]
    return [{"input": s, "target": t, "source": "nucle"} for s, t in filter(None, got)], len(blocks)


def se_rows():
    """SE2's rows, rebuilt with se2's functions exactly as se2.build picks them (untokenized)."""
    from . import se2
    keys = se2.protected()
    test_site = set((se2.OUT / "test-site-keys.txt").read_text(encoding="utf-8").split())
    picked = se2.chosen(json.loads(l) for l in se2.PAIRS.read_text(encoding="utf-8").splitlines())
    sites = sorted({r["source"].split("-", 1)[1] for r in picked})
    keeps = [json.loads(l) for s in sites for l in (se2.OUT / "unchanged" / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
    pairs, keeps_ok, _ = se2.dedupe(picked, keeps, keys, test_site)
    want = round(len(pairs) * se2.WEB3H_UNCHANGED / (1 - se2.WEB3H_UNCHANGED))
    taken = se2.sample(keeps_ok, want, random.Random(13))
    rows = [{"input": r["input"], "target": r["target"], "source": "se-more"} for r in pairs]
    rows += [{"input": r["text"], "target": r["text"], "source": "se-more"} for r in taken]
    src = (se2.OUT / "se-rows.src").read_text(encoding="utf-8").splitlines()
    assert len(src) == len(rows) and all(key(a) == key(r["input"]) for a, r in zip(src[::997], rows[::997])), "not SE2's rows"
    return rows, keys, test_site


def stratified(rows, n, unchanged_share, rng):
    same = [r for r in rows if r["input"] == r["target"]]
    diff = [r for r in rows if r["input"] != r["target"]]
    k = round(n * unchanged_share)
    return rng.sample(same, k) + rng.sample(diff, n - k)


def mix(base, extra, rng):
    """base in its own order, extra rows at uniformly random places."""
    keyed = [(float(i), 0, r) for i, r in enumerate(base)] + [(rng.uniform(-0.5, len(base) - 0.5), 1, r) for r in extra]
    return [r for *_, r in sorted(keyed, key=lambda x: x[:2])]


def units(r):
    return len(r["input"]) + len(r["target"]) + 52  # characters, prompt included: the training-time proxy


def build():
    read = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    write = lambda p, rs: p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8", newline="\n")
    probe, dev = read(LLM / "probe.train.jsonl"), read(LLM / "probe.dev.jsonl")
    se, keys, test_site = se_rows()
    from .se2 import h
    seen = {key(t) for r in probe + dev for t in (r["input"], r["target"])}
    hits = {"protected": 0, "test-sites": 0, "probe/dup": 0}

    def fresh(r):
        ks = {key(r["input"]), key(r["target"])} - {""}
        if any(k in ks2 for ks2 in keys.values() for k in ks):
            hits["protected"] += 1
        elif any(h(k) in test_site for k in ks):
            hits["test-sites"] += 1
        elif ks & seen or not ks:
            hits["probe/dup"] += 1
        else:
            seen.update(ks)
            return True
        return False

    nu, blocks = nucle()
    nu_ok = [r for r in nu if fresh(r)]
    se_ok = [r for r in se if fresh(r)]
    rng = random.Random(12)
    nu_share = sum(r["input"] == r["target"] for r in nu_ok) / len(nu_ok)
    human = [r for r in probe if r["source"] == "human"]
    hu_share = sum(r["input"] == r["target"] for r in human) / len(human)
    extra = stratified(nu_ok, N_NUCLE, nu_share, rng) + stratified(se_ok, N_SE, hu_share, rng)
    train = mix(probe, extra, rng)
    assert [r for r in train if r["source"] in ("human", "vote")] == probe
    write(LLM / "n12.train.jsonl", train)
    write(LLM / "n12.dev.jsonl", dev)
    # scoring inputs: S5's (six tuning sets + 1,748 uploadable everyday dev sentences) + the uploadable everyday test sentences,
    # scored only if N12 is adopted
    from nitpicky_eval.everyday_diagnose import sentences
    from nitpicky_eval.everyday_kinds import rows_of
    test = [r for r in rows_of("test") if r["source"] not in EXCLUDED]
    sents = list(dict.fromkeys(s for parts in sentences([r["text"] for r in test]) for _, s in parts))
    inputs = read(LLM / "inputs-s5.jsonl") + [{"benchmark": "everyday-test", "i": k, "text": s, "context": ""} for k, s in enumerate(sents)]
    write(LLM / "inputs-n12.jsonl", inputs)
    (LLM / "n12-test-sentences.json").write_text(json.dumps(sents, ensure_ascii=False), encoding="utf-8")
    u = lambda rs: sum(map(units, rs))
    report = {"nucle_blocks": blocks, "nucle_without_unk": len(nu), "nucle_fresh": len(nu_ok), "nucle_unchanged_share": round(nu_share, 4),
              "se_rows": len(se), "se_fresh": len(se_ok), "dedupe_hits": hits, "probe_human_unchanged_share": round(hu_share, 4),
              "taken": {"nucle": N_NUCLE, "se": N_SE}, "taken_unchanged": sum(r["input"] == r["target"] for r in extra),
              "train_rows": len(train), "units_ratio_vs_probe": round(u(train) / u(probe), 4),
              "inputs": len(inputs), "everyday_test_texts_uploadable": len(test), "everyday_test_sentences": len(sents)}
    (LLM / "n12.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def selftest():
    block = "S He go to school , every days .\nA 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0\nA 4 5|||U:PUNCT||||||REQUIRED|||-NONE-|||0\n" \
            "A 5 5|||M:DET|||the|||REQUIRED|||-NONE-|||0\nA 5 7|||R:OTHER|||each day|||REQUIRED|||-NONE-|||0"
    assert apply_m2(block) == ("He go to school, every days.", "He goes to school the each day."), apply_m2(block)
    assert apply_m2("S A b .\nA 0 1|||UNK||||||REQUIRED|||-NONE-|||0") is None
    assert apply_m2("S Fine .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0") == ("Fine.", "Fine.")
    base = [{"i": i} for i in range(50)]
    out = mix(base, [{"x": j} for j in range(20)], random.Random(0))
    assert [r for r in out if "i" in r] == base and len(out) == 70
    rows = [{"input": "a", "target": "a"}] * 10 + [{"input": "a", "target": "b"}] * 10
    assert sum(r["input"] == r["target"] for r in stratified(rows, 10, 0.3, random.Random(0))) == 3
    print("selftest OK")


if __name__ == "__main__":
    {"build": build, "selftest": selftest}[sys.argv[1]]()
