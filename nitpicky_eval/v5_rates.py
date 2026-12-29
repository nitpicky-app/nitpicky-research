"""Blind-safe rates and intervals for a score2.py test: exact match alone favours whoever edits like the
editors, so per system also report
- editor-fix hit rate: error items whose output makes every one of the editor's word changes (other edits allowed),
- extra-edit rate: error items whose output changes anything the editor didn't,
- changed-correct rate: correct items the output changes,
and paired bootstrap intervals (same items resampled) for the score difference between systems, in % of perfect.
Only totals are printed; no item text.

Called by g20.blind after scoring; also: uv run python -m nitpicky_eval.v5_rates   (self-check on made-up items)
"""
import difflib
import importlib.util
import json
import random
from pathlib import Path


def load_score2():
    spec = importlib.util.spec_from_file_location("score2", "real-examples/score2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def changes(src, out):
    """Word-level changes from src to out as (start, end, replacement words) on src's words."""
    a, b = src.split(), out.split()
    return {(i1, i2, tuple(b[j1:j2])) for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op != "equal"}


def per_item(s2, items, outs):
    """Per item: (points, best points, hit or None, extra or None, changed-correct or None)."""
    rows = []
    for it, out in zip(items, outs):
        pts = s2.score(it, out)[1]
        src, o = s2.norm(it["text"]), s2.norm(out)
        if it["type"] == "error":
            want, got = changes(src, s2.norm(it["accepted"][0])), changes(src, o)
            rows.append((pts, s2.best(it), want <= got, bool(got - want), None))
        else:
            rows.append((pts, s2.best(it), None, None, o != src))
    return rows


def rates(rows):
    err = [r for r in rows if r[2] is not None]
    ok = [r for r in rows if r[4] is not None]
    pct = 100 * sum(r[0] for r in rows) / sum(r[1] for r in rows)
    return pct, 100 * sum(r[2] for r in err) / max(len(err), 1), 100 * sum(r[3] for r in err) / max(len(err), 1), 100 * sum(r[4] for r in ok) / max(len(ok), 1)


def paired_interval(a, b, n=2000, seed=7):
    """95% interval of (score of a - score of b) in % of perfect, resampling the same items for both."""
    rng, k = random.Random(seed), len(a)
    best = [r[1] for r in a]
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        total = sum(best[i] for i in idx)
        diffs.append(100 * sum(a[i][0] - b[i][0] for i in idx) / total)
    diffs.sort()
    point = 100 * sum(x[0] - y[0] for x, y in zip(a, b)) / sum(best)
    return point, diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


PAIRS = [("default-tier+g25", "default-tier+g24"), ("default-tier+g25", "default-tier"), ("default-tier+g24", "default-tier"),
         ("thorough-tier+g25", "thorough-tier+g24"), ("thorough-tier+g25", "thorough-tier"), ("thorough-tier+g24", "thorough-tier"),
         ("default-tier+g25", "gector-2024"), ("thorough-tier+g25", "gector-2024")]


def report(data, outputs):
    """data: the test file; outputs: system name -> output file (one line per item). Prints totals and intervals only."""
    s2 = load_score2()
    items = json.loads(Path(data).read_text(encoding="utf-8"))["items"]
    per = {}
    for name, path in outputs.items():
        outs = s2.load_outputs(str(path), items)
        per[name] = per_item(s2, items, [outs[it["id"]] for it in items])
    print(f"--- {Path(data).name}: rates (% of error items / correct items)", flush=True)
    for name, rows in per.items():
        pct, hit, extra, changed = rates(rows)
        print(f"{name:<20} score {pct:5.1f}% | editor-fix hit {hit:5.1f}% | extra edits {extra:5.1f}% | correct changed {changed:5.1f}%", flush=True)
    print("--- paired bootstrap, score difference in % of perfect (95% interval)", flush=True)
    for a, b in PAIRS:
        if a in per and b in per:
            point, lo, hi = paired_interval(per[a], per[b])
            print(f"{a} - {b}: {point:+.1f} ({lo:+.1f} to {hi:+.1f}){'  clear' if lo > 0 or hi < 0 else ''}", flush=True)


def demo():
    s2 = load_score2()
    err = {"id": "e", "type": "error", "category": "x", "difficulty": "medium", "text": "He go to the shop now.", "accepted": ["He goes to the shop now."],
           "partial": [], "checks": [], "forbid": [], "points": {"fix": 2, "miss": 0, "wrong_change": -1}}
    ok = {"id": "c", "type": "correct", "category": "correct", "difficulty": "medium", "text": "It was fine.", "also_ok": [], "points": {"keep": 1, "change": -2}}
    rows = per_item(s2, [err, err, ok], ["He goes to the shop now.", "He goes to a shop now.", "It was fine."])
    assert rows[0][2] and not rows[0][3]  # the editor's fix, nothing else
    assert rows[1][2] and rows[1][3]  # the editor's fix plus another edit: a hit and an extra edit
    assert rows[2][4] is False
    point, lo, hi = paired_interval(rows, rows)
    assert point == 0 and lo == 0 and hi == 0
    print("v5_rates demo ok")


if __name__ == "__main__":
    demo()
