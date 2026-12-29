"""G15b: the shipped tier plus only some of G15's edit types, by the rule committed before scoring.

G15 (gector-ft-debertabase-g8-web3hfx-e1, trained with 12,512 more real easy-kind fixes) gained on GMEG and CoNLL but changed more
style. Here its edits that the shipped tier doesn't make are labelled with their ERRANT type; types are chosen on CoNLL-2014 only
(correct edits at least twice the wrong ones, and 5 or more correct); then the chosen types are added wherever the tier leaves the
text alone, and every tuning set is scored from saved outputs (no model run).

uv run --no-sync python -m nitpicky_eval.g15b
"""
import tempfile
from collections import Counter
from pathlib import Path

from nitpicky_model.edits import apply_edits, span_edits

from . import easy_merge as em
from .__main__ import read_lines
from .baselines import BENCHMARKS
from .grammar import read_m2, score
from .sweep import m2_block
from .voice import only_added_commas

BASE, EASY, G15 = em.BASE, "gector-ft-debertabase-g25-web3hg25-e1", "gector-ft-debertabase-g8-web3hfx-e1"
SETS = ("cweb-tune", "gmeg-wiki-dev", "conll14", "bea19-dev", "voice", "casual")
MEMO = {}


def outputs(model, bench):
    return read_lines(Path(f"runs/{model}.{bench}.filtered.txt"))


def tier(bench, inputs):
    """The shipped default tier, as benchmarks score it: G8 main + G25 easy (weak kinds on), heads, spelling, run-ons."""
    em.WEAK_KINDS["on"] = True
    try:
        return [em.merge(s, b, e, True, True, sound=h, possessive=p) for s, b, e, h, p in
                zip(inputs, outputs(BASE, bench), outputs(EASY, bench), em.sound_edits(bench, inputs), em.possessive_edits(bench, inputs))]
    finally:
        em.WEAK_KINDS["on"] = False


def m2_edits(block):
    """(start, end, correction) -> ERRANT type, for one hypothesis M2 block."""
    out = {}
    for line in block.split("\n")[1:]:
        span, kind, corr = line[2:].split("|||")[:3]
        if kind != "noop":
            a, b = map(int, span.split())
            out[(a, b, corr)] = kind
    return out


def gold(bench):
    """Every annotator's edits per sentence, as (start, end, correction)."""
    blocks = Path(BENCHMARKS[bench]).read_text(encoding="utf-8").strip().split("\n\n")
    return [{(int(l[2:].split("|||")[0].split()[0]), int(l[2:].split("|||")[0].split()[1]), l.split("|||")[2])
             for l in b.split("\n")[1:] if l.split("|||")[1] != "noop"} for b in blocks]


def extra_edits(src_tok, raw, tier_out, g15_out):
    """G15's edits (character spans on the raw input) that the tier doesn't make and that don't touch a tier edit, each with its
    ERRANT type(s) and token edits."""
    taken = [(e["start"], e["end"]) for e in span_edits(raw, tier_out)]
    found = []
    for e in span_edits(raw, g15_out):
        if any(e["start"] < b and a < e["end"] or e["start"] == a for a, b in taken):
            continue
        single = apply_edits(raw, [e])
        edits = m2_edits(m2_block(src_tok, raw, single, MEMO))
        if edits:
            found.append((e, edits))
    return found


def choose_types():
    """Types kept by the rule, from CoNLL-2014 only: correct >= 2 x wrong, and 5 or more correct."""
    bench = "conll14"
    inputs = read_lines(Path(f"runs/{BASE}.{bench}.filtered.input.txt"))
    srcs, _ = read_m2(BENCHMARKS[bench])
    right, wrong = Counter(), Counter()
    for src, raw, t, g, gold_edits in zip(srcs, inputs, tier(bench, inputs), outputs(G15, bench), gold(bench)):
        for _, edits in extra_edits(src, raw, t, g):
            for key, kind in edits.items():
                (right if key in gold_edits else wrong)[kind] += 1
    table = sorted(set(right) | set(wrong), key=lambda k: -(right[k] - wrong[k]))
    print("CoNLL-2014, G15's extra edits by type (right / wrong):")
    for k in table:
        print(f"  {k:<14} {right[k]:>4} / {wrong[k]:<4}{'  KEPT' if right[k] >= 5 and right[k] >= 2 * wrong[k] else ''}")
    return {k for k in table if right[k] >= 5 and right[k] >= 2 * wrong[k]}


def with_types(srcs, inputs, tiered, g15, kinds):
    """The tier's output plus G15's extra edits whose every ERRANT type is kept."""
    out = []
    for src, raw, t, g in zip(srcs, inputs, tiered, g15):
        add = [e for e, edits in extra_edits(src, raw, t, g) if set(edits.values()) <= kinds]
        out.append(" ".join(apply_edits(raw, sorted(span_edits(raw, t) + add, key=lambda e: e["start"])).split()) if add else t)
    return out


def main():
    kinds = choose_types()
    print(f"kept types: {sorted(kinds) or 'none'}\n")
    norm = lambda s: " ".join(s.split())
    beyond = lambda s, o: norm(o) != norm(s) and not only_added_commas(s.split(), o.split())
    for bench in SETS:
        inputs = read_lines(Path(f"runs/{BASE}.{bench}.filtered.input.txt"))
        tiered = tier(bench, inputs)
        if bench in ("voice", "casual"):
            merged = with_types(inputs, inputs, tiered, outputs(G15, bench), kinds)
            a, b = (sum(beyond(s, o) for s, o in zip(inputs, x)) / len(inputs) for x in (tiered, merged))
            print(f"{bench:<14} style changed: tier {a:.1%} -> with G15 types {b:.1%} ({(b - a) * 100:+.1f} points)")
            continue
        srcs, _ = read_m2(BENCHMARKS[bench])
        merged = with_types(srcs, inputs, tiered, outputs(G15, bench), kinds)
        f = []
        for outs in (tiered, merged):
            with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as fh:
                fh.write("\n\n".join(m2_block(s, r, h, MEMO) for s, r, h in zip(srcs, inputs, outs)) + "\n\n")
            f.append(score(fh.name, BENCHMARKS[bench])["f0.5"] * 100)
            Path(fh.name).unlink()
        print(f"{bench:<14} F0.5: tier {f[0]:.2f} -> with G15 types {f[1]:.2f} ({f[1] - f[0]:+.2f})")


if __name__ == "__main__":
    main()
