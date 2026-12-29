"""Stray quote marks at the sentence cut (llm-engine.js sentencesOf). The Python desktop Standard tier at the sentence stage
(c.setup("std") = what `ship build desk` stacks on: SE2 + G25 + HD1 heads + SP1 + BF1, ef.prepare / ef.outputs per sentence), with the OLD cut
(llm-engine.js at OLD_REV, the quote guard as it was) and the NEW one (extension/public, and easy_merge.QUOTE_TRAIL on: the guard lets a lone trailing quote go;
the new cut alone changes no output, since the guard blocks every tagger deletion of it), on the sets the frozen adoption rule names. Not the MLM / CAP1 / MC8 text layers:
they run after the cut on the whole text and only the rows whose cut differs could change, so the arms differ only there.

Both arms use the same code; the new arm is run only on the rows whose cut differs (the others are identical by construction), and its
outputs replace those rows of the old arm's. The benchmark sets (BEA, CoNLL, cweb-tune, GMEG, fiction, casual) drop the run-on flags, as their
references and the "flags dropped" column do; everyday dev keeps every suggestion, as its reference does.

uv run --extra models python -m nitpicky_eval.t8_cut run <set>|all      -> runs/t8-cut.<set>.json (resumable per set)
uv run --extra models python -m nitpicky_eval.t8_cut probe <set> [row,...]   (the rows whose cut differs, old vs new, no scoring)
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OLD_REV = "1316a18"  # the last commit before the rule
SETS = ("cweb-tune", "bea19-dev", "conll14", "gmeg-wiki-dev", "voice", "casual", "dev")
EVERYDAY = ("dev",)
PUBLIC = Path(__file__).resolve().parent.parent / "extension" / "public"


def old_engine(tmp):
    """A copy of extension/public's engine scripts with llm-engine.js (and the sample engine it reads) as they were at OLD_REV."""
    for f in ("ai-tells.js", "writing-tools.js"):
        shutil.copy(PUBLIC / f, tmp / f)
    for f in ("sample-engine.js", "llm-engine.js"):
        old = subprocess.run(["git", "show", f"{OLD_REV}:extension/public/{f}"], check=True, capture_output=True).stdout
        (tmp / f).write_bytes(old)
    return tmp


def rows_and_texts(name):
    from .pf import rows_of
    from .port_compare import ship_texts
    if name in EVERYDAY:
        rows = rows_of(name)
        return rows, [r["text"] for r in rows]
    texts = ship_texts(name)
    return [{"id": str(k), "text": t} for k, t in enumerate(texts)], texts


def setup():
    from nitpicky_model import spell
    from . import consolidate as c
    from . import everyday_flags as ef
    from . import ship as sh
    sh.configure("desk")
    sh.easy_patch()
    c.LABELS_OUT = Path("runs/t8-labels.json")  # new label probabilities go here; the ship file is only read
    main = c.setup("std")
    c.load_labels(Path(sh.OWN["labels"]))
    return main, spell


def outputs(prep, drop_flags):
    from . import everyday_flags as ef
    keep = ef.with_flags
    if drop_flags:
        ef.with_flags = lambda text, flags: text  # no run-on mark: no flag suggestion; the other case rules are kept
    try:
        return ef.outputs(prep)
    finally:
        ef.with_flags = keep


def arms(name, probe=False):
    """(rows, texts, differing row indexes, old outputs, new outputs). probe: both arms on the differing rows only (lists as long as `differ`)."""
    from nitpicky_model import spell
    from . import everyday_diagnose as ed
    from . import everyday_flags as ef
    rows, texts = rows_and_texts(name)
    drop = name not in EVERYDAY
    with tempfile.TemporaryDirectory() as tmp:
        old_dir = old_engine(Path(tmp))
        old_cut = ed.sentences(texts, old_dir)
        new_cut = ed.sentences(texts)
        differ = [i for i, (a, b) in enumerate(zip(old_cut, new_cut)) if a != b]
        print(f"{name}: {len(texts)} texts, the cut differs in {len(differ)}", flush=True)
        setup()
        n = len(spell.LABEL_CACHE)
        sub = [rows[i] for i in differ]
        from . import easy_merge as em
        keep = ef.sentences
        ef.sentences = lambda ts: ed.sentences(ts, old_dir)  # the old arm cuts as before, and keeps the guard whole
        em.QUOTE_TRAIL["on"] = False
        try:
            old_outs = outputs(ef.prepare(sub, f"t8old-{name}"), drop) if probe else outputs(
                ef.prepare(rows, "dev.se2" if name in EVERYDAY else f"t8old-{name}"), drop)
        finally:
            ef.sentences = keep
    em.QUOTE_TRAIL["on"] = True  # the new arm: the new cut and the guard's one exception (the old arm has neither)
    new_sub = outputs(ef.prepare(sub, f"t8new-{name}"), drop)
    ef.save_labels(n)
    if probe:
        return rows, texts, differ, old_outs, new_sub
    new_outs = list(old_outs)
    for i, o in zip(differ, new_sub):
        new_outs[i] = o
    return rows, texts, differ, old_outs, new_outs


def run(name):
    from . import ship as sh
    rows, texts, differ, old_outs, new_outs = arms(name)
    pairs = [(t, t) for t in texts]
    memo = {}
    old_score, new_score = sh.score_set(name, pairs, old_outs, memo), sh.score_set(name, pairs, new_outs, memo)
    changed = [i for i, (a, b) in enumerate(zip(old_outs, new_outs)) if a != b]
    out = {"set": name, "texts": len(texts), "cut_differs": len(differ), "outputs_differ": len(changed), "old": old_score, "new": new_score,
           "changed_rows": [{"i": i, "text": texts[i], "old": old_outs[i], "new": new_outs[i]} for i in changed]}
    Path(f"runs/t8-cut.{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(name, "old", json.dumps(old_score), "new", json.dumps(new_score), f"({len(changed)} outputs differ of {len(differ)} cut differently)", flush=True)


def probe(name, picks):
    rows, texts, differ, old_sub, new_sub = arms(name, probe=True)
    for i, o, n in zip(differ, old_sub, new_sub):
        if picks and i not in picks:
            continue
        print(f"--- row {i}: {texts[i][-160:]!r}" + ("" if o != n else "  (same output)"))
        if o != n:
            print("   old:", o[-160:], "\n   new:", n[-160:], flush=True)


if __name__ == "__main__":
    cmd, which = sys.argv[1], sys.argv[2]
    if cmd == "run":
        for s in (SETS if which == "all" else which.split(",")):
            if not Path(f"runs/t8-cut.{s}.json").exists():
                run(s)
    else:
        probe(which, {int(x) for x in sys.argv[3].split(",")} if len(sys.argv) > 3 else None)
