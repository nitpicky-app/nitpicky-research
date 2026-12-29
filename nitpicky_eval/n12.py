"""The pass rule, inside the ADOPTED 12B bundle (S1, with PF1 on).

Per sentence: the model's greedy answer -> careful voice filters (everyday_12b.filtered) -> the spelling layer (everyday_layers.spelled;
on everyday dev with the text's context, as S1) -> the masked-LM check CHOSEN (everyday_mlm, no head). Systems:
  ref    = the probe's NF4 greedy (saved runs/llm-probe-gemma4-12b.<set>.txt; S4's greedy on the everyday dev sentences), PF1 on
  new    = N12's greedy (data/job-llm/out-n12/gemma-4-12B.outputs.jsonl), PF1 on
  refoff = ref with PF1's four parts off, on BEA dev / CoNLL / fiction / casual only: the check against S1's records
  test   = (only if adopted) N12 on the uploadable everyday test texts, and the adopted bundle from S1's test answers (PF1 on)
MLM caches: runs/everyday-mlm.n12<system>-<set>.json; a word's result for the same text is reused from S1's, Standard's or ref's caches.

uv run --extra models python -m nitpicky_eval.n12 bases ref|new|refoff|test
uv run --extra models python -m nitpicky_eval.n12 pass ref|new|refoff|test [seconds]   (repeat until "all cached")
uv run --extra models python -m nitpicky_eval.n12 score                               (the rule -> runs/n12.json)
uv run --extra models python -m nitpicky_eval.n12 testscore                           (ONCE, only if adopted)
"""
import json
import sys
import time
from pathlib import Path

from . import everyday_layers as el  # patches everyday_mlm.pairs for S1's names; ours wrap it
from . import everyday_mlm as mx

LLM = Path("data/job-llm")
NEW = LLM / "out-n12/gemma-4-12B.outputs.jsonl"
S4 = LLM / "out-s4"
SETS6 = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev", "conll14", "voice", "casual")
DECIDE = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev")
S1_BENCHES = ("bea19-dev", "conll14", "voice", "casual")
S1_RECORD = {"bea19-dev": 59.20, "conll14": 64.66, "voice": 2.40, "casual": 2.56}
PF_PARTS = ("final_stop", "affix", "risky", "foreign")
RESULT, TEST_RESULT = Path("runs/n12.json"), Path("runs/n12.test.json")


def bases_path(system):
    return Path(f"runs/n12-bases.{system}.json")


def sets_of(system):
    return {"refoff": S1_BENCHES, "test": ("test", "s1test")}.get(system, ("dev", *SETS6))


_cache = {}


def _bases(system):
    if system not in _cache:
        _cache[system] = json.loads(bases_path(system).read_text(encoding="utf-8"))
    return _cache[system]


_prev_pairs, _prev_made_by = mx.pairs, mx.made_by


def pairs(name):
    if not name.startswith("n12"):
        return _prev_pairs(name)
    system, _, s = name[3:].partition("-")
    return [(r[0], r[2]) for r in _bases(system)[s]]


def made_by(name):
    return f"N12: {name} from {bases_path(name[3:].partition('-')[0])} (careful + spelling layer, PF1 {'off' if 'refoff' in name else 'on'})" \
        if name.startswith("n12") else _prev_made_by(name)


mx.pairs, mx.made_by = pairs, made_by


# --- outputs

def read_lines(p):
    from .__main__ import read_lines as rl
    return rl(Path(p))


def new_outputs():
    got = {}
    for line in NEW.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        got[r["benchmark"], r["i"]] = r["out"]
    return got


def everyday_sentences():
    return json.loads((S4 / "everyday-sentences.json").read_text(encoding="utf-8"))


def answers(system):
    """{set: [answer per sentence]} for the six sets and {sentence: answer} for everyday dev."""
    sents = everyday_sentences()
    if system in ("ref", "refoff"):
        s4 = {}
        for line in (S4 / "gemma-4-12B-samples.outputs.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["benchmark"] == "everyday-dev":
                s4[r["i"]] = r["greedy"]
        return {b: read_lines(f"runs/llm-probe-gemma4-12b.{b}.txt") for b in SETS6}, {s: s4[k] for k, s in enumerate(sents)}
    got = new_outputs()
    inputs = {(r["benchmark"], r["i"]): r["text"] for r in map(json.loads, (LLM / "inputs-n12.jsonl").read_text(encoding="utf-8").splitlines())}
    assert all(inputs["everyday-dev", k] == s for k, s in enumerate(sents)), "everyday sentences out of step"
    sets = {b: [got[b, k] for k in range(len(read_lines(f"runs/llm-probe-gemma4-12b.{b}.input.txt")))] for b in SETS6}
    return sets, {s: got["everyday-dev", k] for k, s in enumerate(sents)}


def bench_inputs(main, b):
    """S1's inputs (Standard's filtered input) where they exist, else the probe's; the same sentences either way."""
    from .everyday import norm
    probe = read_lines(f"runs/llm-probe-gemma4-12b.{b}.input.txt")
    std = Path(f"runs/{main}.{b}.filtered.input.txt")
    if not std.exists():
        return probe
    s = read_lines(std)
    assert [norm(x) for x in s] == [norm(x) for x in probe], b
    return s


def uploadable_test_rows():
    from .everyday_kinds import rows_of
    from nitpicky_data.n12 import EXCLUDED
    return [r for r in rows_of("test") if r["source"] not in EXCLUDED]


def build_bases(system):
    from . import everyday_12b as x
    from . import everyday_flags as ef
    from .s4_vote import everyday_rows
    main, n = el.setup()
    if system == "refoff":
        from . import everyday_t6 as t6
        ef.configure([f for f in t6.CONFIG["flags"] if f not in PF_PARTS], t6.CONFIG["knobs"])
    out = {}
    if system == "test":
        rows = uploadable_test_rows()
        texts = [r["text"] for r in rows]
        sents = json.loads((LLM / "n12-test-sentences.json").read_text(encoding="utf-8"))
        got = new_outputs()
        out["test"] = [r[:3] for r in el.twelve_texts(texts, {s: got["everyday-test", k] for k, s in enumerate(sents)})]
        s1 = el.answers_of("kinds-12b.test.*-*.json", "everyday-layers-12b-test.*.json")  # the adopted bundle's own test answers
        out["s1test"] = [r[:3] for r in el.twelve_texts(texts, s1)]
    else:
        sets, ev = answers(system)
        if system != "refoff":
            out["dev"] = [r[:3] for r in el.twelve_texts([r["text"] for r in everyday_rows()], ev)]
        for b in sets_of(system):
            if b == "dev":
                continue
            ins = bench_inputs(main, b)
            assert len(ins) == len(sets[b]), b
            rows = []
            for s, a in zip(ins, sets[b]):
                careful = x.filtered(s, x.first_line(a) or s)
                rows.append([s, careful, el.spelled(s, careful)])
            out[b] = rows
            print(system, b, "done", flush=True)
    ef.save_labels(n)
    bases_path(system).write_text(json.dumps(out), encoding="utf-8")
    print(f"{bases_path(system)} written", flush=True)


# --- the MLM pass, reusing exact per-word results by text

def by_text(s, system):
    """{output text: result} from caches of the same set that other systems made (a word's result depends on text and span alone)."""
    names = {"dev": ["dev", "12b-dev"], "test": ["test", "12b-test"], "s1test": ["test", "12b-test"]}.get(s, [s, f"12b-{s}"])
    names += [f"n12ref-{s}"] if system != "ref" and s not in ("test", "s1test") else []
    names += ["n12test-s1test"] if s == "test" else []
    got = {}
    for n in names:
        p = mx.cache(n)
        if p.exists():
            got.update({json.loads(k)[1]: v for k, v in json.loads(p.read_text(encoding="utf-8"))["entries"].items()})
    return got


def run_pass(system, budget=480):
    t0 = time.time()
    for s in sets_of(system):
        name = f"n12{system}-{s}"
        mx.old = lambda path, s=s: by_text(s, system)
        total = len(pairs(name))
        done = len(mx.load(mx.cache(name), mx.header(name, mx.mlm_backend())))
        for a in range(0, total, 100):
            if time.time() - t0 > float(budget):
                print(f"{name}: budget spent; run again", flush=True)
                return
            mx.propose_set(name, a, a + 100)
        print(f"{name}: {total} of {total} cached (had {done})", flush=True)
    print(f"{system}: all cached", flush=True)


# --- scoring

def score_set(s, srcs, outs, memo):
    from .everyday import score
    from .everyday_12b import bench_score
    from .s4_vote import everyday_rows
    if s in ("dev", "test", "s1test"):
        rows = everyday_rows() if s == "dev" else uploadable_test_rows()
        assert [r["text"] for r in rows] == srcs
        return score({r["id"]: o for r, o in zip(rows, outs)}, rows)["score"]
    return bench_score(s, srcs, outs, memo)


def system_scores(system, raw=None):
    """{"careful": {set: score}, "bundle": {...}} and, with raw answers, "unfiltered" on the six sets."""
    memo, got = {}, {"careful": {}, "spelling": {}, "bundle": {}}
    for s, rows in _bases(system).items():
        srcs = [r[0] for r in rows]
        got["careful"][s] = score_set(s, srcs, [r[1] for r in rows], memo)
        got["spelling"][s] = score_set(s, srcs, [r[2] for r in rows], memo)
        got["bundle"][s] = score_set(s, srcs, [o for _, o in mx.outputs(f"n12{system}-{s}", el.NO_HEAD)], memo)
    if raw:
        from .everyday_12b import first_line
        got["unfiltered"] = {b: score_set(b, [r[0] for r in _bases(system)[b]],
                                          [first_line(a) or r[0] for r, a in zip(_bases(system)[b], raw[b])], memo) for b in SETS6}
    return got


def rule(ref, new):
    mean = lambda d: sum(d[b] for b in DECIDE) / 3
    e = 1e-9
    checks = {"everyday dev >= ref": new["dev"] >= ref["dev"] - e,
              "mean +0.50 or everyday +1.0": mean(new) >= mean(ref) + 0.50 - e or new["dev"] >= ref["dev"] + 1.0 - e,
              "CoNLL >= ref - 1.0": new["conll14"] >= ref["conll14"] - 1.0 - e,
              **{f"{b} >= ref - 1.0": new[b] >= ref[b] - 1.0 - e for b in DECIDE},
              "fiction <= 5.0%": new["voice"] <= 5.0 + e, "casual <= 5.0%": new["casual"] <= 5.0 + e}
    return all(checks.values()), checks, mean(ref), mean(new)


def score_all():
    import subprocess
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    ref = system_scores("ref", answers("ref")[0])
    new = system_scores("new", answers("new")[0])
    off = system_scores("refoff")["bundle"]
    check = {b: {"pf1_off": round(off[b], 2), "s1_record": S1_RECORD[b], "ok": abs(off[b] - S1_RECORD[b]) <= (0.10 if b not in ("voice", "casual") else 0.005)}
             for b in S1_BENCHES}
    ok, checks, m_ref, m_new = rule(ref["bundle"], new["bundle"])
    report = {"harness_commit": commit, "pf1": "on (fca1664) for ref and new", "s1_check": check, "ref": ref, "new": new,
              "mean_ref": m_ref, "mean_new": m_new, "checks": checks, "adopted": ok}
    RESULT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    cols = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev", "conll14", "voice", "casual", "dev")
    print("S1 check (ref bundle, PF1 off vs S1's records):", check)
    print("system | " + " | ".join(cols) + " | mean of 3")
    for name, d in (("ref bundle", ref["bundle"]), ("N12 bundle", new["bundle"]), ("ref careful", ref["careful"]), ("N12 careful", new["careful"]),
                    ("ref unfiltered", ref["unfiltered"]), ("N12 unfiltered", new["unfiltered"])):
        print(f"{name} | " + " | ".join(f"{d[c]:.2f}" if c in d else "-" for c in cols) + f" | {sum(d[b] for b in DECIDE) / 3:.2f}")
    print("checks:", checks, "ADOPTED" if ok else "NOT ADOPTED")


def score_test():
    """ONCE, only after adoption: N12's bundle and the adopted bundle (S1's test answers, PF1 on) on the uploadable test texts."""
    assert json.loads(RESULT.read_text(encoding="utf-8"))["adopted"], "N12 not adopted: the test half is not scored"
    got = system_scores("test")
    TEST_RESULT.write_text(json.dumps(got, indent=1), encoding="utf-8")
    for kind in ("careful", "bundle"):
        print(f"{kind}: N12 {got[kind]['test']:.2f} | adopted (S1 answers) {got[kind]['s1test']:.2f}")


def selftest():
    ref = {"dev": 40.0, "cweb-tune": 55.0, "gmeg-wiki-dev": 63.0, "bea19-dev": 59.0, "conll14": 64.0, "voice": 2.0, "casual": 2.0}
    assert rule(ref, {**ref, "bea19-dev": 60.5})[0]  # mean +0.50
    assert not rule(ref, {**ref, "bea19-dev": 60.4})[0]
    assert rule(ref, {**ref, "dev": 41.0})[0]  # everyday +1.0
    assert not rule(ref, {**ref, "dev": 41.0, "conll14": 62.9})[0]
    assert not rule(ref, {**ref, "dev": 39.9, "bea19-dev": 63.0})[0]  # everyday falls
    assert not rule(ref, {**ref, "dev": 41.0, "cweb-tune": 53.9})[0]
    assert not rule(ref, {**ref, "dev": 41.0, "voice": 5.1})[0]
    print("selftest OK")


if __name__ == "__main__":
    {"bases": build_bases, "pass": run_pass, "score": score_all, "testscore": score_test, "selftest": selftest}[sys.argv[1]](*sys.argv[2:])
