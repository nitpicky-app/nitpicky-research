"""The frozen tiers (runs/frozen-g20.json, checked first) scored ONCE on the held-out tests, and the
blind test v3 at the same moment. Default tier: the browser model + easy model + heads + spelling + contractions + run-ons;
thorough tier: the same with the large student (G22) as the main model and the voice guard on.

Held-out: CWEB test and GMEG test (quote guard off, as for every benchmark). Blind v3: real-examples/data3.json scored by the
real-examples/score2.py with --summary; the test file and the outputs are never opened, only the totals
are printed (paragraphs split into sentences and joined again, quote guard on, as the extension runs).

uv run --extra models python -m nitpicky_eval.g20 heldout
uv run --extra models python -m nitpicky_eval.g20 blind
uv run --extra models python -m nitpicky_eval.g20 blind real-examples/data4.json g24   (blind v4: frozen-g24.json, the G24 tiers too)
"""
import json
import subprocess
import sys
from pathlib import Path

from . import easy_merge as em
from .__main__ import read_lines
from .baselines import BENCHMARKS
from .grammar import read_m2, score
from .sweep import m2_block

LARGE = "gector-ft-debertalarge-g22-e1"
LARGE_PATH = "data/job-gector/out/debertalarge-g22-best"
EASY = "gector-easybig"
TIERS = {"default-tier": (em.BASE, False), "thorough-tier": (LARGE, True)}


def frozen(name="g20"):
    if subprocess.run([sys.executable, "-m", "nitpicky_eval.freeze", name, "--check"]).returncode:
        raise SystemExit("The tiers changed since they were frozen: not scoring.")


def heldout():
    frozen()
    norm = lambda x: " ".join(x.split())
    for bench in ("cweb-test", "gmeg-wiki"):
        inputs = read_lines(Path(f"runs/{em.BASE}.{bench}.filtered.input.txt"))
        easy = read_lines(Path(f"runs/{EASY}.{bench}.filtered.txt"))
        sound, pos = em.sound_edits(bench, inputs), em.possessive_edits(bench, inputs)
        srcs, clean = read_m2(BENCHMARKS[bench])
        for tier, (main, guard) in TIERS.items():
            outs = read_lines(Path(f"runs/{main}.{bench}.filtered.txt"))
            merged = [em.merge(s, b, e, True, True, None, sound=h, possessive=p, voice_guard=guard)
                      for s, b, e, h, p in zip(inputs, outs, easy, sound, pos)]
            out = Path(f"runs/{tier}.g20.{bench}.filtered.m2")
            out.write_text("\n\n".join(m2_block(s, r, h, {}) for s, r, h in zip(srcs, inputs, merged)) + "\n\n", encoding="utf-8", newline="\n")
            Path(f"runs/{tier}.g20.{bench}.filtered.txt").write_text("\n".join(merged) + "\n", encoding="utf-8", newline="\n")
            s = score(out, BENCHMARKS[bench])
            touched = sum(c and norm(o) != norm(r) for c, o, r in zip(clean, merged, inputs)) / max(sum(clean), 1)
            print(f"{tier} {bench}: F0.5 {s['f0.5']:.4f} (P {s['precision']:.3f} R {s['recall']:.3f}), correct changed {touched:.1%}", flush=True)


def blind(data="real-examples/data3.json", freeze="g20"):
    frozen(freeze)
    import hashlib
    done = Path(f"runs/blind-{Path(data).stem}.{freeze}.done")  # one score per test and freeze
    if done.exists():
        raise SystemExit(f"{data} was already scored on {freeze} ({done}); a blind test is scored once.")
    from nitpicky_model.tagger import Tagger

    from .github_typo import gector
    from .hardtest import SPLIT
    from .switch import outputs
    data = Path(data)
    tag = "hardtest-v3" if data.name == "data3.json" else f"blind-{data.stem}"
    items = json.loads(data.read_text(encoding="utf-8"))["items"]
    parts = [SPLIT.split(it["text"]) for it in items]
    flat = [s for p in parts for s in p]
    st, verbs = {"keep_confidence": 0.0, "min_error_prob": 0.6}, "data/gector/verb-form-vocab.txt"
    base = outputs(Tagger("data/job-gector/out/debertabase-g8-best", verbs), flat, st)
    large = outputs(Tagger(LARGE_PATH, verbs), flat, st)
    easy = outputs(Tagger("data/job-gector/out/debertabase-g8-easybig-best", verbs, max_length=128), flat, st)
    sound, pos = em.sound_edits(tag, flat), em.possessive_edits(tag, flat)
    tier = lambda main, guard, ez=easy: [em.merge(s, b, e, True, True, None, quote_guard=True, sound=h, possessive=p, voice_guard=guard)
                                         for s, b, e, h, p in zip(flat, main, ez, sound, pos)]
    systems = {"default-tier": tier(base, False), "thorough-tier": tier(large, True)}
    # Every frozen tier with its own easy model (G24, G25, ...), read from the manifest, with the widened kinds on.
    easy_out = {}
    for name, spec in json.loads(Path(f"runs/frozen-{freeze}.json").read_text(encoding="utf-8"))["tiers"].items():
        loaded = LARGE_PATH if spec["voice_guard"] else "data/job-gector/out/debertabase-g8-best"
        assert spec["main"] == loaded, f"{name}: frozen main model {spec['main']} is not the one loaded ({loaded})"
        if "easy" in spec:
            if spec["easy"] not in easy_out:
                easy_out[spec["easy"]] = outputs(Tagger(spec["easy"], verbs, max_length=128), flat, st)
            em.WEAK_KINDS["on"] = True
            systems[name.replace("default", "default-tier").replace("thorough", "thorough-tier")] = tier(
                large if spec["voice_guard"] else base, spec["voice_guard"], easy_out[spec["easy"]])
            em.WEAK_KINDS["on"] = False
    systems["gector-2024"] = gector(flat, "gector-2024")
    written = {}
    for name, outs in systems.items():
        joined, k = [], 0
        for p in parts:
            joined.append(" ".join(outs[k:k + len(p)]))
            k += len(p)
        path = written[name] = Path(f"runs/{tag}.{name}.txt")
        path.write_text("\n".join(joined) + "\n", encoding="utf-8", newline="\n")
        print(f"===== {name}", flush=True)
        subprocess.run([sys.executable, "-I", "real-examples/score2.py", str(data), str(path), "--summary"], check=True)
    from .v5_rates import report
    report(data, written)  # editor-fix hit, extra edits, changed correct, paired bootstrap; totals only
    done.write_text(f"{hashlib.sha256(data.read_bytes()).hexdigest()} {data}" + chr(10), encoding="utf-8")


if __name__ == "__main__":
    {"heldout": heldout, "blind": blind}[sys.argv[1]](*sys.argv[2:])
