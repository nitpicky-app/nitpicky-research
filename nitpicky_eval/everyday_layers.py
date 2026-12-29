"""Standard's everyday layers (spelling layer, masked-LM check CHOSEN, insert
head C2) under the two stronger bases, scored against the same base without them by the pass rule.

Bases: Thorough (EV9's Python reproduction: G22 main, voice guard, the Standard stack, which already has the spelling layer) and
the 12B careful as served (EV7's saved answers on everyday dev; the probe's saved outputs through the same filters on the rest).
Order: the 12B -> spelling layer (easy_merge.merge with the 12B's sentence as the base, easy=None, run-ons off) -> MLM -> head;
Thorough -> MLM -> head. The MLM and head passes are everyday_mlm's, cached under the set names "<base>-<set>".

uv run --extra models python -m nitpicky_eval.everyday_layers bases                 (base outputs -> runs/everyday-layers.bases.json)
uv run --extra models python -m nitpicky_eval.everyday_layers seed                  (copy exact Standard cache entries)
uv run --extra models python -m nitpicky_eval.everyday_layers pass 12b-dev propose 0 400   (one slice; also: gaps, head)
uv run --extra models python -m nitpicky_eval.everyday_layers score                 (the rule)
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

from . import easy_merge as em
from . import everyday_mlm as mx
from .everyday_kinds import C2

LAYERS = {**mx.DEFAULT, **mx.CHOSEN, **C2}
NO_HEAD = {**mx.DEFAULT, **mx.CHOSEN}
SETS = ("dev", *mx.BENCHES)
BASES = Path("runs/everyday-layers.bases.json")  # {"thorough": {set: [[src, out]]}, "12b": {set: [[src, careful, +spelling, +guard]]}}
LARGE = "gector-ft-debertalarge-g22-e1"
RESULT = Path("runs/everyday-layers.json")
# The everyday test half, ONCE per adopted bundle (the head failed its own confirmation, so the no-head bundles)
TEST_BASES = Path("runs/everyday-layers.test-bases.json")
TEST_TAGS = Path("runs/everyday-layers.test-tags.json")
G22_PATH = "data/job-gector/out/debertalarge-g22-best"
TEST_RESULT = Path("runs/everyday-layers.test.json")


def setup():
    """The adopted flags and knobs, Standard's context model and label cache (everyday_t6 'ref')."""
    from . import everyday_flags as ef
    from . import everyday_t6 as t6
    main = t6.setup("ref")
    return main, ef.load_labels()


def spelled(sent, careful, dev=None, spelling=True):
    """The 12B's sentence with the spelling layer as Standard's tier calls merge; dev = (text, start) on everyday dev."""
    if dev is None:  # benchmarks and style sets: as g15b.tier (no quote guard, no document)
        return em.merge(sent, careful, None, spelling, False)
    text, start = dev
    from .everyday_flags import STOP
    return em.merge(sent, careful, None, spelling, False, quote_guard=True, doc=em.document([text]), spell_guard=True,
                    after_stop=bool(STOP.search(text[:start])))


def twelve_texts(texts, answers):
    """[[text, careful, careful + spelling layer, careful + guard only]] from the 12B's saved answers, sentence by sentence."""
    from . import everyday_12b as x
    from .everyday_diagnose import sentences
    out = []
    for text, parts in zip(texts, sentences(texts)):
        pieces, cursor = {"careful": [], "spell": [], "guard": []}, 0
        for start, sent in parts:
            a = answers.get(sent)
            careful = sent if a is None else x.filtered(sent, x.first_line(a) or sent)
            for name, new in (("careful", careful), ("spell", spelled(sent, careful, (text, start))),
                              ("guard", spelled(sent, careful, (text, start), spelling=False))):
                pieces[name] += [text[cursor:start], new]
            cursor = start + len(sent)
        out.append([text, *("".join(pieces[n]) + text[cursor:] for n in ("careful", "spell", "guard"))])
    return out


def answers_of(*globs):
    got = {}
    for g in globs:
        for f in Path("runs").glob(g):
            got.update(json.loads(f.read_text(encoding="utf-8"))["answers"])
    return got


def twelve_dev():
    from . import everyday_12b as x
    return twelve_texts([r["text"] for r in x.rows()], answers_of("everyday-12b.*-*.json"))


def bases():
    from . import b1
    from . import everyday_12b as x
    from . import everyday_flags as ef
    from .__main__ import read_lines
    main, n = setup()
    dev_rows = x.rows()
    th = json.loads(Path("runs/everyday-others.thorough.json").read_text(encoding="utf-8"))["outputs"]
    got = {"thorough": {"dev": [[r["text"], th[r["id"]]] for r in dev_rows]}, "12b": {"dev": twelve_dev()}}
    orig = em.merge
    for bench in mx.BENCHES:
        inputs = read_lines(Path(f"runs/{main}.{bench}.filtered.input.txt"))
        em.merge = lambda *a, **k: orig(*a, voice_guard=True, **k)  # the thorough mode's guard, as everyday_others.thorough
        try:
            got["thorough"][bench] = [list(p) for p in zip(inputs, b1.tier_with(LARGE, bench, inputs))]
        finally:
            em.merge = orig
        probe = read_lines(Path(f"runs/llm-probe-gemma4-12b.{bench}.txt"))
        assert len(probe) == len(inputs), bench
        rows = []
        for s, p in zip(inputs, probe):
            careful = x.filtered(s, x.first_line(p) or s)
            rows.append([s, careful, spelled(s, careful), spelled(s, careful, spelling=False)])
        got["12b"][bench] = rows
        print(bench, "done", flush=True)
    ef.save_labels(n)
    BASES.write_text(json.dumps(got), encoding="utf-8")


# --- everyday_mlm on the bases' outputs: set names "<base>-<set>" (the MLM reads Thorough's output, or the 12B + spelling layer's)

_orig_pairs, _orig_made_by = mx.pairs, mx.made_by


def ours(name):
    base, _, s = name.partition("-")
    return base in ("thorough", "12b") and (s in SETS or s == "test")


def pairs(name):
    if not ours(name):
        return _orig_pairs(name)
    base, _, s = name.partition("-")
    return [(r[0], r[1] if base == "thorough" else r[2]) for r in _bases()[base][s]]


def made_by(name):
    return f"S1 everyday_layers: {name} from {BASES} (Thorough output / the 12B careful + spelling layer)" if ours(name) else _orig_made_by(name)


_cache = {}


def _bases():
    if not _cache:
        _cache.update(json.loads(BASES.read_text(encoding="utf-8")))
        if TEST_BASES.exists():  # the everyday test half's base outputs (after adoption only)
            for base, sets in json.loads(TEST_BASES.read_text(encoding="utf-8")).items():
                _cache[base].update(sets)
    return _cache


mx.pairs, mx.made_by = pairs, made_by


def _standard_entries(path):
    """Standard's cache entries for a set: {key(src, std): result}; header not checked (they are only matched by exact key or text)."""
    return json.loads(path.read_text(encoding="utf-8"))["entries"] if path.exists() else {}


@lru_cache(maxsize=4)
def prev_by_text(name, kind):
    """everyday_mlm.old()'s shape ({std text: result}) from Standard's cache of the same set: a word or slot result depends on the
    text and its span alone, so the same text's results are exact."""
    s = name.partition("-")[2]
    path = {"propose": mx.cache, "gaps": mx.gaps_cache}[kind](s)
    return {json.loads(k)[1]: v for k, v in _standard_entries(path).items()}


def seed():
    """Copy every Standard cache entry whose (source, output) key is one of ours: the same input, so the same result."""
    for base in ("thorough", "12b"):
        for s in SETS:
            name = f"{base}-{s}"
            keys = {mx.key(*p) for p in pairs(name)}
            for kind, cache, backend in (("propose", mx.cache, mx.mlm_backend), ("gaps", mx.gaps_cache, mx.gaps_backend),
                                         ("head", mx.head_cache, mx.head_backend)):
                path, head = cache(name), mx.header(name, backend())
                done = mx.load(path, head)
                std = _standard_entries(cache(s))
                new = {k: v for k, v in std.items() if k in keys and k not in done}
                done.update(new)
                mx.save(path, head, done)
                print(f"{name} {kind}: {len(new)} copied, {len(done)} of {len(keys)} cached", flush=True)


def run_pass(name, kind, lo=0, hi=None):
    """One slice of a pass (each call under ~10 min): propose lo hi (or a time budget alone), gaps / head with a time budget (lo seconds)."""
    if kind == "propose":
        import time
        mx.old = lambda path: prev_by_text(name, "propose")
        if hi is None:  # lo = a time budget in seconds: slices of 100 rows (each saved) until it is spent
            t0, n = time.time(), len(pairs(name))
            for a in range(0, n, 100):
                if time.time() - t0 > float(lo or 400):
                    print(f"{name}: budget spent at row {a} of {n}; run again")
                    return
                mx.propose_set(name, a, a + 100)
            return
        mx.propose_set(name, lo, hi)
    elif kind == "gaps":
        mx.old = lambda path: prev_by_text(name, "gaps")
        mx.gaps_set(name, lo or 500)
    else:
        mx.head_set(name, lo or 500)


# --- scoring

def _score_set(s, srcs, outs, memo):
    from .everyday import score
    from .everyday_12b import bench_score, rows
    if s == "dev":
        rs = rows()
        assert [r["text"] for r in rs] == srcs
        return score({r["id"]: o for r, o in zip(rs, outs)}, rs)
    return bench_score(s, srcs, outs, memo)


def systems(base):
    """{system: {set: [outputs]}} for one base: without layers, the decided bundle, and the informational parts."""
    got = {}
    for s in SETS:
        rows = _bases()[base][s]
        srcs = [r[0] for r in rows]
        name = f"{base}-{s}"
        layered = [o for _, o in mx.outputs(name, LAYERS)]
        no_head = [o for _, o in mx.outputs(name, NO_HEAD)]
        if base == "thorough":
            parts = {"Thorough": [r[1] for r in rows], "Thorough + layers": layered, "Thorough + MLM (no head)": no_head}
        else:
            parts = {"12B careful": [r[1] for r in rows], "12B + layers": layered, "12B + guard only (merge, spelling off)": [r[3] for r in rows],
                     "12B + spelling": [r[2] for r in rows], "12B + spelling + MLM (no head)": no_head}
        for k, v in parts.items():
            got.setdefault(k, {})[s] = (srcs, v)
    return got


def rule(b, w):
    """b, w: {dev, bea19-dev, conll14, voice, casual} for the base and base + layers."""
    checks = {"dev": w["dev"] >= b["dev"] + 3.0, "bea": w["bea19-dev"] >= b["bea19-dev"] - 1.0, "conll": w["conll14"] >= b["conll14"] - 1.0,
              "fiction": w["voice"] <= min(b["voice"] + 1.0, 5.0), "casual": w["casual"] <= min(b["casual"] + 1.0, 5.0)}
    return all(checks.values()), checks


def score_all():
    from .everyday import KINDS
    report = {}
    for base, pair in (("thorough", ("Thorough", "Thorough + layers")), ("12b", ("12B careful", "12B + layers"))):
        memo, flat = {}, {}
        for system, by_set in systems(base).items():
            row = {}
            for s, (srcs, outs) in by_set.items():
                got = _score_set(s, srcs, outs, memo)
                if s == "dev":
                    row.update(dev=got["score"], false_alarm=got["false_alarm"], kinds={k: got["kinds"][k]["fixed"] for k in KINDS})
                else:
                    row[s] = got
            flat[system] = row
            print(f"{system}: dev {row['dev']:.2f} (FA {row['false_alarm']:.1f}; " + " ".join(f"{k} {v:.1f}" for k, v in row["kinds"].items())
                  + f") | BEA {row['bea19-dev']:.2f} CoNLL {row['conll14']:.2f} fiction {row['voice']:.2f} casual {row['casual']:.2f}", flush=True)
        ok, checks = rule(flat[pair[0]], flat[pair[1]])
        print(f"S1 RULE {base}: {'ADOPTED' if ok else 'NOT ADOPTED'} {checks}", flush=True)
        report[base] = {"systems": flat, "adopted": ok, "checks": checks}
    RESULT.write_text(json.dumps(report, indent=1), encoding="utf-8")


# --- the everyday test half (after adoption only; rows read through everyday_kinds.rows_of, which checks the SHA)

def test_rows():
    from .everyday_kinds import rows_of
    return rows_of("test")


def thorough_tags(budget=480):
    """G22 (main) and G25 easy tags of the test sentences, 200 at a time (resumable), then everyday_flags.prepare's cache."""
    import time
    from nitpicky_model.edits import apply_edits
    from nitpicky_model.tagger import Tagger
    from .everyday_diagnose import EASY, SHIPPED, VERBS, sentences
    t0, texts = time.time(), [r["text"] for r in test_rows()]
    got = json.loads(TEST_TAGS.read_text(encoding="utf-8")) if TEST_TAGS.exists() else {"cut": sentences(texts), "main": [], "easy": []}
    flat = [s for c in got["cut"] for _, s in c]
    for k, path, extra in (("main", G22_PATH, {}), ("easy", EASY, {"max_length": 128})):
        tagger = None
        while len(got[k]) < len(flat) and time.time() - t0 < float(budget):
            tagger = tagger or Tagger(path, VERBS, **extra)
            part = flat[len(got[k]):len(got[k]) + 200]
            got[k] += [apply_edits(s, sorted(e, key=lambda x: x["start"])) for s, e in
                       zip(part, tagger.correct(part, keep_confidence=SHIPPED[0], min_error_prob=SHIPPED[1]))]
            TEST_TAGS.write_text(json.dumps(got), encoding="utf-8")
        print(f"{k}: {len(got[k])} of {len(flat)}", flush=True)
    if len(got["main"]) == len(got["easy"]) == len(flat):
        Path("runs/everyday-tags.test.thorough.json").write_text(json.dumps(
            {"flat": flat, "main": got["main"], "easy": got["easy"], "texts": texts, "cut": got["cut"]}), encoding="utf-8")
        print("tags done")


def twelve_test(n=100):
    """Ask the 12B (desktop preset, everyday_12b.run) about n test texts with a sentence not yet answered (the KS agent's answers reused)."""
    import time
    from .everyday_12b import run
    from .everyday_diagnose import sentences
    texts = [r["text"] for r in test_rows()]
    answers = answers_of("kinds-12b.test.*-*.json", "everyday-layers-12b-test.*.json")
    todo = [t for t, parts in zip(texts, sentences(texts)) if any(s not in answers for _, s in parts)]
    print(f"{len(todo)} texts left", flush=True)
    if todo:
        run(0, int(n), todo, f"runs/everyday-layers-12b-test.{int(time.time())}")


def test_bases():
    """Both bases' test outputs: Thorough as everyday_others.thorough does on dev; the 12B careful (+ spelling, + guard)."""
    from . import everyday_flags as ef
    rs = test_rows()
    _, n = setup()
    ef.MAIN = G22_PATH
    orig = em.merge
    em.merge = lambda *a, **k: orig(*a, voice_guard=True, **k)
    try:
        th = ef.outputs(ef.prepare(rs, "test.thorough"))
    finally:
        em.merge = orig
    texts = [r["text"] for r in rs]
    tw = twelve_texts(texts, answers_of("kinds-12b.test.*-*.json", "everyday-layers-12b-test.*.json"))
    ef.save_labels(n)
    TEST_BASES.write_text(json.dumps({"thorough": {"test": [[s, o] for s, o in zip(texts, th)]}, "12b": {"test": tw}}), encoding="utf-8")
    print("test bases written")


def seed_test():
    for base in ("thorough", "12b"):
        name = f"{base}-test"
        keys = {mx.key(*p) for p in pairs(name)}
        path, head = mx.cache(name), mx.header(name, mx.mlm_backend())
        done = mx.load(path, head)
        new = {k: v for k, v in _standard_entries(mx.cache("test")).items() if k in keys and k not in done}
        done.update(new)
        mx.save(path, head, done)
        print(f"{name}: {len(new)} copied, {len(done)} of {len(keys)} cached", flush=True)


def score_test():
    """ONCE: each adopted bundle (no head) and its base on the everyday test half."""
    from .everyday import KINDS, score
    rs = test_rows()
    out = {}
    for base, (a, b) in (("thorough", ("Thorough", "Thorough + MLM")), ("12b", ("12B careful", "12B + spelling + MLM"))):
        rows = _bases()[base]["test"]
        assert [r[0] for r in rows] == [r["text"] for r in rs]
        for name, outs in ((a, [r[1] for r in rows]), (b, [o for _, o in mx.outputs(f"{base}-test", NO_HEAD)])):
            got = score({r["id"]: o for r, o in zip(rs, outs)}, rs)
            out[name] = {"score": got["score"], "fixed": got["fixed"], "false_alarm": got["false_alarm"],
                         "kinds": {k: got["kinds"][k]["fixed"] for k in KINDS}}
            print(f"test {name}: {got['score']:.2f} (fixed {got['fixed']:.1f}, FA {got['false_alarm']:.1f}; "
                  + " ".join(f"{k} {got['kinds'][k]['fixed']:.1f}" for k in KINDS) + ")", flush=True)
    TEST_RESULT.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"bases": bases, "seed": seed, "pass": run_pass, "score": score_all, "tags": thorough_tags, "ask12b": twelve_test,
     "testbases": test_bases, "seedtest": seed_test, "test": score_test}[sys.argv[1]](*sys.argv[2:])
