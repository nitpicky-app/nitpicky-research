"""Parts in spell.SP (empty by default; spell.SP1 is the bundle), scored in the
current Python Standard tier: SE2 main (se2_score's arm), everyday_t6.CONFIG (PF1 on), + the masked-LM check MP1.
Dev halves only, until the one test scoring after an adoption.

Everyday dev and casual-real dev run as everyday_flags runs them (SE2's tag caches, runs/everyday-tags.<set>.se2.json); benchmarks
and style through b1.tier_with. MLM passes come from se2_score's and mp's caches (read only); new ones go to runs/sp-mlm.json.
New label probabilities go to runs/sp-labels.json (the shared label files are only read).

uv run --extra models python -m nitpicky_eval.sp edits '<parts json>'          (casual-real-dev spelling-type edits, with origin)
uv run --extra models python -m nitpicky_eval.sp run '<parts json>' [sets] ['<ref parts json>']   (arm vs ref -> runs/sp.jsonl)
uv run --extra models python -m nitpicky_eval.sp test                          (ONCE, after adoption: casual-real-test + everyday test)
"""
import json
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

from . import easy_merge as em
from . import everyday_flags as ef
from . import everyday_mlm as m
from . import everyday_t6 as t6
from . import se2_score as se

OWN = ("dev", "casual-real-dev", "test", "casual-real-test")
SETS = ("dev", "casual-real-dev", "bea19-dev", "conll14", "voice", "casual")
TESTS = ("casual-real-test", "test")
CACHE, LABELS, LOG = Path("runs/sp-mlm.json"), Path("runs/sp-labels.json"), Path("runs/sp.jsonl")
_S, _MLM, LAYER = {}, {}, []


def setup():
    if "main" not in _S:
        from nitpicky_model import spell
        se.register()
        _S["main"] = t6.setup(se.ARM)  # SE2 main + G25 easy, everyday_t6.CONFIG (PF1 on); clears spell's label cache
        ef.load_labels()  # SE2's label file, read only
        if LABELS.exists():
            spell.LABEL_CACHE.update({s: (w, {int(k): {int(i): p for i, p in d.items()} for k, d in f.items()})
                                      for s, (w, f) in json.loads(LABELS.read_text(encoding="utf-8")).items()})
        ef.LABELS = LABELS
        base = em.spelling_edits

        def recorded(src, taken, **kw):  # the spelling layer's own edits, for telling layer from model in `edits`
            got = base(src, taken, **kw)
            LAYER.extend((src[e["start"]:e["end"]], e["replacement"]) for e in got)
            return got
        em.spelling_edits = recorded
    return _S["main"]


def parts_of(parts):
    return set(json.loads(parts) if isinstance(parts, str) else parts or [])


def rows_of(name):
    assert name not in TESTS or Path("runs/sp-adopted.json").exists(), "test halves only after an adoption"
    from .pf import rows_of as pf_rows
    return pf_rows(name)


def standard(name, parts):
    """[(source, Standard output)] in the current tier with spell.SP = parts."""
    from nitpicky_model import spell
    main = setup()
    spell.SP = parts_of(parts)
    n = len(spell.LABEL_CACHE)
    if name in OWN:
        p = ef.prepare(rows_of(name), name + se.TAG)
        got = list(zip(p["texts"], ef.outputs(p)))
    else:
        from . import b1
        from .__main__ import read_lines
        inputs = read_lines(Path(f"runs/{main}.{name}.filtered.input.txt"))
        got = list(zip(inputs, b1.tier_with(main, name, inputs)))
    ef.save_labels(n)
    spell.SP = set()
    return got


def mlm_cache(tests=False):
    if not _MLM:
        _MLM.update(se.cache())
        for f in (Path("runs/mp-mlm.json"), CACHE):
            if f.exists():
                _MLM.update(json.loads(f.read_text(encoding="utf-8")))
    if tests and not _MLM.get("_test"):
        got = json.loads(Path("runs/everyday-mlm.test.json").read_text(encoding="utf-8"))
        if got["header"]["version"] == m.VERSION and got["header"]["backend"].endswith("torch fp32"):
            _MLM.update(got["entries"])
        _MLM["_test"] = 1
    return _MLM


def with_mlm(pairs, budget=150):
    """MP1 on top of each (src, std); new MLM passes until the budget runs out (saved). None when some are left (run again)."""
    c, new, t0 = mlm_cache(), {}, time.time()
    left = [p for p in dict.fromkeys(map(tuple, pairs)) if m.key(*p) not in c]
    if left:
        m.mlm()[2].set_num_threads(6)
    for src, std in left:
        if time.time() - t0 > budget:
            break
        c[m.key(src, std)] = new[m.key(src, std)] = m.propose(std, *m.free_spans(src, std), has_caps=any(ch.isupper() for ch in std))
    if new:
        CACHE.write_text(json.dumps({**(json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}), **new}), encoding="utf-8")
    if len(new) < len(left):
        print(f"MLM: {len(left) - len(new)} passes left; run again", flush=True)
        return None
    return [m.apply_decisions(std, c[m.key(src, std)], m.MP1) for src, std in pairs]


def word_edits(a, b):
    """One-word replacements between a and b whose letters change (spelling-type candidates)."""
    letters = lambda s: re.sub(r"[^\w]", "", s).lower()
    aw, bw, out = a.split(), b.split(), []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, aw, bw, autojunk=False).get_opcodes():
        if op == "replace":
            ps = list(zip(aw[i1:i2], bw[j1:j2])) if i2 - i1 == j2 - j1 else [(" ".join(aw[i1:i2]), " ".join(bw[j1:j2]))]
            out += [(o, n) for o, n in ps if letters(o) and letters(n) and letters(o) != letters(n) and len(o.split()) == 1 and len(n.split()) <= 2]
    return out


def edits(parts="[]"):
    """Casual-real-dev: every Standard edit on a word missing from the dictionary (+ the MLM's word edits, MP1), with its origin, to
    runs/sp-edits.<parts>.tsv for judging."""
    from nitpicky_model import spell
    LAYER.clear()
    ps = standard("casual-real-dev", parts)
    layer = {(re.sub(r"[^\w']", "", o).lower(), n.lower()) for o, n in LAYER}
    fin = with_mlm(ps)
    if fin is None:
        return
    lines = ["id\tsource\torigin\told\tnew\ttext"]
    for r, (src, std), f in zip(rows_of("casual-real-dev"), ps, fin):
        for o, n in word_edits(src, std):
            w = re.sub(r"[^A-Za-z']", "", o)
            if w and not spell.known(w) and not spell.known(w.replace("'", "")):
                origin = "layer" if (w.lower(), re.sub(r"[^\w' ]", "", n).lower()) in layer else "model"
                lines.append(f"{r['id']}\t{r['source']}\t{origin}\t{o}\t{n}\t{src}")
        lines += [f"{r['id']}\t{r['source']}\tmlm\t{o}\t{n}\t{src}" for o, n in word_edits(std, f)]
    label = "+".join(sorted(parts_of(parts))) or "ref"
    Path(f"runs/sp-edits.{label}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines) - 1} edits -> runs/sp-edits.{label}.tsv")


def run(parts, sets=None, ref="[]"):
    """Arm (parts) vs ref (parts), Standard + MP1, on each set -> runs/sp.jsonl; casual-real-dev messages whose final output differs
    go to runs/sp-diff.<arm>.vs.<ref>.tsv for judging."""
    from .pf import score
    sets = sets.split(",") if isinstance(sets, str) else sets or SETS
    line, memo = {"parts": sorted(parts_of(parts)), "ref": sorted(parts_of(ref))}, {}
    for name in sets:
        a, b = standard(name, ref), standard(name, parts)
        fa, fb = with_mlm(a), with_mlm(b)
        if fa is None or fb is None:
            return
        line[name] = {"ref": score(name, a, fa, memo), "arm": score(name, b, fb, memo), "differ": sum(x != y for x, y in zip(fa, fb))}
        if name == "casual-real-dev":
            label = ("+".join(line["parts"]) or "ref") + ".vs." + ("+".join(line["ref"]) or "ref")
            ch = lambda s, t: "; ".join(f"{o} -> {n}" for o, n in word_edits(s, t)) or "(other)"
            rows = ["id\tref\tarm\ttext"] + [f"{r['id']}\t{ch(s, x)}\t{ch(s, y)}\t{s}" for r, (s, _), x, y in
                                             zip(rows_of(name), a, fa, fb) if x != y]
            Path(f"runs/sp-diff.{label}.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(name, json.dumps(line[name]), flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")
    return line


def tune(arms, sets="dev,casual-real-dev"):
    """Dev halves only: each arm [parts, {SP knob: value}] vs the reference (computed once), Standard + MP1 -> runs/sp-tune.jsonl."""
    from nitpicky_model import spell
    from .pf import score
    base = {k: getattr(spell, k) for k in ("SP_KEEP", "SP_COMMON", "SP_FOREIGN_MIN")}
    for name in sets.split(","):
        assert name not in TESTS
        ref = standard(name, [])
        fr = with_mlm(ref)
        out = {"set": name, "ref": score(name, ref, fr, {})}
        for parts, knobs in json.loads(arms):
            for k, v in {**base, **knobs}.items():
                setattr(spell, k, v)
            ps = standard(name, parts)
            f = with_mlm(ps)
            if f is None or fr is None:
                return
            out[json.dumps([parts, knobs])] = {"arm": score(name, ps, f, {}), "differ": sum(x != y for x, y in zip(fr, f))}
            print(name, parts, knobs, json.dumps(out[json.dumps([parts, knobs])]), flush=True)
        for k, v in base.items():
            setattr(spell, k, v)
        with Path("runs/sp-tune.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


def bundle(name):
    """The pass rule on one set: reference, SP1, and SP1 minus each part (Standard + MP1), each scored once -> runs/sp-bundle.jsonl;
    on casual-real-dev the messages whose output differs go to runs/sp-diff.<a>.vs.<b>.tsv (bundle vs ref, bundle vs minus part)."""
    from nitpicky_model import spell
    from .pf import score
    full = sorted(spell.SP1)
    arms = {"ref": [], "SP1": full, **{f"-{p}": [x for x in full if x != p] for p in full}}
    outs, line, memo = {}, {"set": name}, {}
    for arm, parts in arms.items():
        ps = standard(name, parts)
        outs[arm] = (ps, with_mlm(ps))
        if outs[arm][1] is None:
            return
        line[arm] = score(name, ps, outs[arm][1], memo)
        print(name, arm, json.dumps(line[arm]), flush=True)
    line["differ from SP1"] = {arm: sum(x != y for x, y in zip(outs[arm][1], outs["SP1"][1])) for arm in arms}
    if name == "casual-real-dev":
        ch = lambda s, t: "; ".join(f"{o} -> {n}" for o, n in word_edits(s, t)) or "(other)"
        for arm in arms:
            if arm != "SP1":
                (a, fa), (_, fb) = outs[arm], outs["SP1"]
                rows = ["id\tother\tSP1\ttext"] + [f"{r['id']}\t{ch(s, x)}\t{ch(s, y)}\t{s}" for r, (s, _), x, y in
                                                   zip(rows_of(name), a, fa, fb) if x != y]
                Path(f"runs/sp-diff.SP1.vs.{arm}.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    with Path("runs/sp-bundle.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")


def test():
    """ONCE, after adoption: casual-real-test and the everyday test half (hashes checked by pf.rows_of), reference vs SP1."""
    from nitpicky_model import spell
    out = Path("runs/sp-test.json")
    assert not out.exists(), "scored once already"
    mlm_cache(tests=True)
    line = run(sorted(spell.SP1), TESTS)
    if line:
        out.write_text(json.dumps(line, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"edits": edits, "run": run, "tune": tune, "bundle": bundle, "test": test}[sys.argv[1]](*sys.argv[2:])
