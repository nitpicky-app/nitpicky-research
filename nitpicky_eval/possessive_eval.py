"""The possessive head, set and judged .

Threshold: the lowest at which the head's possessive fixes on half A of the held-back possessives (Wikinews dev/test, never trained
on) are at least 95% right, and CWEB tune's F0.5 doesn't drop with it. Judged on: half B of the held-back possessives, the GitHub
and fresh tests' apostrophe fixes, the benchmarks; style and casual text only as pass/fail checks (no more changed). Blind v2 is
not used (its apostrophe items were named in replies). Writes the chosen threshold into data/possessive/head/head.json.

uv run --extra models python -m nitpicky_eval.possessive_eval
"""
import json
from pathlib import Path

from nitpicky_model.possessive import HEAD_DIR, Possessive, edits

from . import easy_merge as em
from .apostrophe_eval import APOS, apostrophe_pair
from .e0_eval import beyond, norm

GRID = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99]


def heldout_scores(rows, cands, t):
    """Over every -s word of the held-back sentences: right fixes, wrong forms, false alarms (a plain plural changed), misses."""
    right = wrong = alarm = miss = 0
    for r, cs in zip(rows, cands):
        gold = {pos: lab for pos, lab in r["labels"]}
        fixes = {c["start"]: c for c in edits(cs, t, text=r["stripped"])}
        words = r["words"]
        for k, (w, start, end) in enumerate(words):
            lab = gold.get(k)
            if lab is None:
                continue
            fixed = fixes.get(start)
            want = None if lab == 0 else (w[:-1] + "'s" if lab == 1 else w + "'")
            if fixed is None:
                miss += lab > 0
            elif want is None:
                alarm += 1
            elif fixed["replacement"] == want or want in fixed.get("choices", []):
                right += 1
            else:
                wrong += 1
    n_pos = sum(1 for r in rows for _, lab in r["labels"] if lab > 0)
    return {"right": right, "wrong": wrong, "alarms": alarm, "missed": miss, "possessives": n_pos,
            "precision": right / max(right + wrong + alarm, 1), "recall": right / max(n_pos, 1)}


def main():
    head = Possessive()
    rows = [json.loads(line) for line in Path("data/possessive/heldout.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in rows:
        r["stripped"] = " ".join(r["tokens"])
        r["words"] = head.tagger.words(r["stripped"])
    rows = [r for r in rows if [w for w, _, _ in r["words"]] == r["tokens"]]  # the same words the labels count
    half = len(rows) // 2
    sets = {"A (threshold)": rows[:half], "B (test)": rows[half:]}
    cands = {k: head.candidates([r["stripped"] for r in v]) for k, v in sets.items()}
    print(f"held-back sentences: A {half}, B {len(rows) - half}", flush=True)
    for t in GRID:
        print(f"t={t}: " + " | ".join(f"{k} {heldout_scores(v, cands[k], t)}" for k, v in sets.items()), flush=True)
    ok = [t for t in GRID if heldout_scores(sets["A (threshold)"], cands["A (threshold)"], t)["precision"] >= 0.95]
    chosen = min(ok) if ok else 1.01
    # CWEB tune must not lose with it: raise the threshold until it doesn't.
    base_cweb = cweb_score(None)
    for t in [x for x in GRID if x >= chosen] + [1.01]:
        if cweb_score(t) >= base_cweb - 1e-9:
            chosen = t
            break
    print(f"chosen threshold {chosen} (CWEB tune without the head {base_cweb:.4f}, with it {cweb_score(chosen):.4f})", flush=True)
    print("B (test) at the threshold:", heldout_scores(sets["B (test)"], cands["B (test)"], chosen), flush=True)
    meta_path = Path(HEAD_DIR) / "head.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["threshold"] = chosen
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    em.POSSESSIVE_T["t"] = chosen
    for label, on in (("without the head", False), ("with the head", True)):
        print(f"=== tier {label}: " + " | ".join(tier_report(on)), flush=True)


def tier(texts, b, e, c, name, on, quote_guard=False):
    sound = em.sound_edits(name, texts)
    pos = em.possessive_edits(name, texts) if on else [None] * len(texts)
    return [em.merge(s, x, y, True, True, None, quote_guard=quote_guard, sound=h, possessive=p) for s, x, y, z, h, p in zip(texts, b, e, c, sound, pos)]


def cweb_score(t):
    import tempfile

    from .__main__ import read_lines
    from .baselines import BENCHMARKS
    from .grammar import read_m2, score
    from .sweep import m2_block
    bench = "cweb-tune"
    inputs = read_lines(Path(f"runs/{em.BASE}.{bench}.filtered.input.txt"))
    b, e, c = (read_lines(Path(f"runs/{m}.{bench}.filtered.txt")) for m in (em.BASE, em.EASY, em.COMMA))
    if t is not None:
        em.POSSESSIVE_T["t"] = t
    o = tier(inputs, b, e, c, bench, t is not None)
    srcs, _ = read_m2(BENCHMARKS[bench])
    with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(m2_block(s, r, h, {}) for s, r, h in zip(srcs, inputs, o)) + "\n\n")
    return score(f.name, BENCHMARKS[bench])["f0.5"]


def tier_report(on):
    import tempfile

    from .__main__ import read_lines
    from .baselines import BENCHMARKS
    from .fresh_test import OUT as FRESH
    from .github_typo import PROSE, tally
    from .grammar import read_m2, score
    from .sweep import m2_block
    lines = []
    for bench in ("cweb-tune", "gmeg-wiki-dev", "conll14", "bea19-dev", "voice", "casual"):
        inputs = read_lines(Path(f"runs/{em.BASE}.{bench}.filtered.input.txt"))
        b, e, c = (read_lines(Path(f"runs/{m}.{bench}.filtered.txt")) for m in (em.BASE, em.EASY, em.COMMA))
        o = tier(inputs, b, e, c, bench, on)
        if bench in ("voice", "casual"):
            lines.append(f"{bench} {sum(beyond(s, x) for s, x in zip(inputs, o)) / len(inputs):.1%} changed")
            continue
        srcs, clean = read_m2(BENCHMARKS[bench])
        with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
            f.write("\n\n".join(m2_block(s, r, h, {}) for s, r, h in zip(srcs, inputs, o)) + "\n\n")
        touched = sum(cl and beyond(r, x) for cl, x, r in zip(clean, o, inputs)) / max(sum(clean), 1)
        lines.append(f"{bench} {score(f.name, BENCHMARKS[bench])['f0.5']:.4f} ({touched:.1%})")
    for name, path, cache, key in (("GitHub", PROSE, "runs/github-typo.taggers.json", "github-typo"), ("fresh", FRESH, "runs/fresh.taggers.json", "fresh")):
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        texts = [r["wrong"] for r in rows] + [r["right"] for r in rows]
        t = json.loads(Path(cache).read_text(encoding="utf-8"))
        o = tier(texts, t["base"], t["easy"], t["comma"], key, on, quote_guard=True)
        n = len(rows)
        idx = [i for i, r in enumerate(rows) if apostrophe_pair(r["wrong"], r["right"])]
        a = tally(rows, o)["ALL"]
        lines.append(f"{name} apostrophe {sum(norm(o[i]) == norm(rows[i]['right']) for i in idx)}/{len(idx)}, "
                     f"fixed {a['fixed'] / a['n']:.1%}, alarms {a['alarm'] / a['n']:.1%}")
    return lines


if __name__ == "__main__":
    main()
