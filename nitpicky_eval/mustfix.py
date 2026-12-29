"""Recall on the hand-marked must-fix errors (data/mine/mustfix-dev.jsonl: 150 everyday dev and 150 REALEC dev sentences).

    PYTHONUTF8=1 uv run --no-sync --extra models python -m nitpicky_eval.mustfix light standard thorough 12b-today 12b-clean
"""
import difflib
import json
import sys
from pathlib import Path

ROWS = Path("data/mine/mustfix-dev.jsonl")


def key(words):
    return [w.lower() for w in words]


def fixed(text, out, edit):
    """The marked edit is in the output: a change touching its place holds its new words in order (a deletion: no longer has the old words)."""
    i1, i2, new = edit
    a, b, new = text.split(), out.split(), key(new.split())
    for op, s1, s2, t1, t2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal" or s2 < i1 or s1 > i2 or (s1 != s2 and i1 != i2 and (s2 <= i1 or s1 >= i2)):
            continue
        got = key(b[t1:t2])
        if new and any(got[k:k + len(new)] == new for k in range(len(got) - len(new) + 1)):
            return True
        if not new and key(a[i1:i2]) != got and not any(w in got for w in key(a[i1:i2])):
            return True
    return False


def outputs(system, rows):
    """The system's text for each marked sentence, from saved answers."""
    ev = [json.loads(l)["id"] for l in open("data/everyday/dev.jsonl", encoding="utf-8")]
    if system.startswith("12b"):
        from . import everyday_12b as x
        from . import everyday_layers as el
        from .clean_12b import answers
        arm = system.split("-", 1)[1]
        real = answers(arm, "realec-dev")
        dev = json.loads(Path(f"runs/clean-12b.{arm}.dev.json").read_text(encoding="utf-8"))
        careful = lambda t: el.spelled(t, x.filtered(t, x.first_line(real[t]) or t))
        return [dev[ev.index(r["id"])] if r["set"] == "everyday-dev" else careful(r["text"]) for r in rows]
    from .clean_bars import outputs as tier_outputs
    dev = (json.loads(Path("runs/port-light2.light-ship.dev.json").read_text(encoding="utf-8"))["noflags"] if system == "light" else
           json.loads(Path(f"runs/ship.{'desk' if system == 'standard' else system}.dev.json").read_text(encoding="utf-8")))
    real = tier_outputs(system)
    return [dev[ev.index(r["id"])] if r["set"] == "everyday-dev" else real[r["id"]] for r in rows]


def rate(rows, outs):
    line = {}
    for part in ("everyday-dev", "realec-dev", "all"):
        for mark in ("must", "optional"):
            hits = [fixed(r["text"], o, e) for r, o in zip(rows, outs) if part in (r["set"], "all") for e, m in zip(r["edits"], r["marks"]) if m == mark]
            line[f"{part} {mark}"] = f"{100 * sum(hits) / len(hits):.1f} ({sum(hits)}/{len(hits)})"
    return line


def marked():
    return [json.loads(l) for l in open(ROWS, encoding="utf-8")]


def recall(dev, realec):
    """The rates for whole-set outputs: everyday dev's and REALEC dev's texts in row order."""
    ev = {json.loads(l)["id"]: k for k, l in enumerate(open("data/everyday/dev.jsonl", encoding="utf-8"))}
    rows = marked()
    return rate(rows, [dev[ev[r["id"]]] if r["set"] == "everyday-dev" else realec[r["id"]] for r in rows])


def main(systems):
    rows = marked()
    for system in systems:
        print(system, json.dumps(rate(rows, outputs(system, rows))), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
