"""E0: can the browser tier drop its two extra models (easy-mistakes, comma), about 280 MB at int8, for heads on the main
model's encoder? First, what each model adds: the tier as it ships, without the easy model, without the comma model, and without
both, on the tuning sets, CoNLL, BEA dev, style and casual, and the independent GitHub, fresh and easy tests. From cached outputs.

uv run --extra models python -m nitpicky_eval.e0_eval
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
VARIANTS = {"tier as shipped": dict(easy=True, comma=True), "no easy model": dict(easy=False, comma=True),
            "no comma model": dict(easy=True, comma=False), "main model + heads only": dict(easy=False, comma=False)}
VARIANTS.update({f"head commas {t}": dict(easy=True, comma="head", t=t) for t in (0.5, 0.7, 0.9)})


def tier(texts, base, easy, comma, sound, use, quote_guard=False, name=None):
    if use["comma"] == "head":
        comma = [em.head_comma_out(s, cs, use["t"]) for s, cs in zip(texts, em.head_comma_cands(name, texts))]
    return [em.merge(s, b, e if use["easy"] else None, True, True, c if use["comma"] else None, quote_guard=quote_guard, sound=h)
            for s, b, e, c, h in zip(texts, base, easy, comma, sound)]


def report(use):
    lines = []
    for bench in ("cweb-tune", "gmeg-wiki-dev", "conll14", "bea19-dev", "voice", "casual"):
        inputs = read_lines(Path(f"runs/{em.BASE}.{bench}.filtered.input.txt"))
        b, e, c = (read_lines(Path(f"runs/{m}.{bench}.filtered.txt")) for m in (em.BASE, em.EASY, em.COMMA))
        o = tier(inputs, b, e, c, em.sound_edits(bench, inputs), use, name=bench)
        if bench in ("voice", "casual"):
            lines.append(f"{bench} {sum(beyond(s, x) for s, x in zip(inputs, o)) / len(inputs):.1%} changed")
            continue
        ref = BENCHMARKS[bench]
        srcs, clean = read_m2(ref)
        with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
            f.write("\n\n".join(m2_block(s, r, h, {}) for s, r, h in zip(srcs, inputs, o)) + "\n\n")
        touched = sum(cl and beyond(r, x) for cl, x, r in zip(clean, o, inputs)) / max(sum(clean), 1)
        lines.append(f"{bench} {score(f.name, ref)['f0.5']:.4f} ({touched:.1%})")
    from .fresh_test import OUT as FRESH
    from .github_typo import PROSE, tally
    for name, path, cache, key in (("GitHub", PROSE, "runs/github-typo.taggers.json", "github-typo"), ("fresh", FRESH, "runs/fresh.taggers.json", "fresh")):
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        texts = [r["wrong"] for r in rows] + [r["right"] for r in rows]
        t = json.loads(Path(cache).read_text(encoding="utf-8"))
        a = tally(rows, tier(texts, t["base"], t["easy"], t["comma"], em.sound_edits(key, texts), use, quote_guard=True, name=key))["ALL"]
        lines.append(f"{name} fixed {a['fixed'] / a['n']:.1%} alarms {a['alarm'] / a['n']:.1%}")
    rows = [json.loads(line) for line in Path("eval_sets/easy_mistakes.jsonl").read_text(encoding="utf-8").splitlines()]
    texts = [r["wrong"] for r in rows] + [r["right"] for r in rows]
    t = json.loads(Path("runs/easy.taggers.json").read_text(encoding="utf-8"))
    o = tier(texts, t["base"], t["easy"], t["comma"], em.sound_edits("easy", texts), use, name="easy")
    n = len(rows)
    lines.append(f"easy {sum(norm(w) == norm(r['right']) for w, r in zip(o[:n], rows))}/{n} "
                 f"(alarms {sum(norm(x) != norm(r['right']) for x, r in zip(o[n:], rows))})")
    return lines


def main(names=None):
    for name, use in VARIANTS.items():
        if names and name not in names:
            continue
        print(f"=== {name}: " + " | ".join(report(use)), flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
