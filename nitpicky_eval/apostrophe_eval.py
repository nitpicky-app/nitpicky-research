"""Does an apostrophe step earn its place? The browser tier as it ships, without and with the step, on the tuning sets,
CoNLL, BEA dev, style and casual (pass/fail: changed beyond added commas), and on the independent tests' apostrophe fixes: GitHub
typo pairs and fresh-test pairs whose fix only adds or moves apostrophes. Blind v2 is not used (its apostrophe items were named in
replies). From cached tagger outputs and sound-alike candidates, so it takes minutes.

uv run --extra models python -m nitpicky_eval.apostrophe_eval
"""
import json
import tempfile
from pathlib import Path

from . import easy_merge as em
from .__main__ import read_lines
from .baselines import BENCHMARKS
from .grammar import read_m2, score
from .sweep import m2_block
from .voice import only_added_commas

norm = lambda s: " ".join(s.split())
beyond = lambda s, o: norm(o) != norm(s) and not only_added_commas(s.split(), o.split())
APOS = "'’"


def apostrophe_pair(wrong, right):
    """The fix only adds or moves apostrophes (dont -> don't, dogs -> dog's), nothing else."""
    strip = lambda s: "".join(ch for ch in s if ch not in APOS)
    return strip(wrong) == strip(right) and wrong != right


def tier(texts, taggers, sound):
    return [em.merge(s, b, e, True, True, c, quote_guard=True, sound=h)
            for s, b, e, c, h in zip(texts, taggers["base"], taggers["easy"], taggers["comma"], sound)]


def pairs_report(name, rows, taggers, sound):
    texts = [r["wrong"] for r in rows] + [r["right"] for r in rows]
    out = tier(texts, taggers, sound)
    n = len(rows)
    idx = [i for i, r in enumerate(rows) if apostrophe_pair(r["wrong"], r["right"])]
    fixed = sum(norm(out[i]) == norm(rows[i]["right"]) for i in idx)
    alarms = sum(norm(out[n + i]) != norm(rows[i]["right"]) for i in range(n))
    all_fixed = sum(norm(out[i]) == norm(rows[i]["right"]) for i in range(n))
    return f"{name}: apostrophe fixes {fixed}/{len(idx)}, all fixed {all_fixed / n:.1%}, false alarms {alarms / n:.1%}"


def report():
    for bench in ("cweb-tune", "gmeg-wiki-dev", "conll14", "bea19-dev", "voice", "casual"):
        inputs = read_lines(Path(f"runs/{em.BASE}.{bench}.filtered.input.txt"))
        b, e, c = (read_lines(Path(f"runs/{m}.{bench}.filtered.txt")) for m in (em.BASE, em.EASY, em.COMMA))
        o = [em.merge(s, x, y, True, True, z, sound=h) for s, x, y, z, h in zip(inputs, b, e, c, em.sound_edits(bench, inputs))]
        if bench in ("voice", "casual"):
            print(f"  {bench:<14} {sum(beyond(s, x) for s, x in zip(inputs, o)) / len(inputs):.1%} changed", flush=True)
            continue
        ref = BENCHMARKS[bench]
        srcs, clean = read_m2(ref)
        with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
            f.write("\n\n".join(m2_block(s, r, h, {}) for s, r, h in zip(srcs, inputs, o)) + "\n\n")
        touched = sum(cl and beyond(r, x) for cl, x, r in zip(clean, o, inputs)) / max(sum(clean), 1)
        print(f"  {bench:<14} {score(f.name, ref)['f0.5']:.4f} ({touched:.1%} correct changed)", flush=True)
    from .fresh_test import OUT as FRESH
    from .github_typo import PROSE
    for name, path, cache, key in (("GitHub", PROSE, "runs/github-typo.taggers.json", "github-typo"), ("fresh", FRESH, "runs/fresh.taggers.json", "fresh")):
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        texts = [r["wrong"] for r in rows] + [r["right"] for r in rows]
        print("  " + pairs_report(name, rows, json.loads(Path(cache).read_text(encoding="utf-8")), em.sound_edits(key, texts)), flush=True)


def main():
    for on in (False, True):
        em.FIX_CONTRACTIONS = on
        print(f"=== contractions {'ON' if on else 'off'}", flush=True)
        report()


if __name__ == "__main__":
    main()
