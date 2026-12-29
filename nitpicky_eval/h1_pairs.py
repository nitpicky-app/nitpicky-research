"""Blind pairs for 'which version still sounds like the writer?', from real BEA dev essays.

40 passages of 3 consecutive sentences from one essay, each with a gold error and a change by the voice version. 20 compare the voice
version (12B, both filters) with an AI-polished rewrite (Gemma 4 26B-A4B instruct, Apache 2.0, local GGUF, asked to fix and polish as
an assistant would); 20 compare it with 12B Max (the L2c vote), chosen where the two differ. Sides are shuffled; the key is written
apart from the pairs so a judge never sees it.

uv run --no-sync python -m nitpicky_eval.h1_pairs   -> runs/h1-pairs.json (for judges), runs/h1-key.json (which side is which)
"""
import json
import random
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from nitpicky_model.edits import without_hyphen_joins

from .__main__ import read_lines
from .baselines import BENCHMARKS
from .l5v import PROBE, bench_inputs, candidate, saved
from .l7_essays import essay_of, filled

POLISHER = "data/models/gemma-4-26B-A4B-gguf/gemma-4-26B_q4_0-it.gguf"
ASK = ("Fix the grammar in this passage and polish it so it reads smoothly and sounds professional. "
       "Reply with only the revised passage.\n\n{}")
PORT = 8094


def versions():
    srcs, inputs = bench_inputs("bea19-dev")
    filtered = read_lines(Path(f"runs/{PROBE}.bea19-dev.filtered.txt"))
    voice = [" ".join(without_hyphen_joins(s, o).split()) for s, o in zip(read_lines(Path(f"runs/{PROBE}.bea19-dev.filtered.input.txt")), filtered)]
    best = candidate("swap", PROBE, srcs, inputs, lambda m: saved(m, "bea19-dev"), PROBE)
    return srcs, inputs, voice, best


def tidy(text, original):
    """The vote's tokenized output can show 'well - educated'; a judge would spot it, so join a spaced hyphen the writer didn't type."""
    import re
    return re.sub(r"(\w+) - (\w+)", lambda m: m.group(0) if m.group(0) in original else f"{m.group(1)}-{m.group(2)}", text)


def has_gold(block):
    return any("|||noop|||" not in line for line in block.split("\n")[1:])


def passages(inputs, voice, best, gold, owner, rng):
    """(start, kind) for 20 voice-vs-polished and 20 voice-vs-max passages, never overlapping."""
    norm = lambda s: " ".join(s.split())
    starts = [k for k in range(len(inputs) - 2) if owner[k] == owner[k + 2] and any(gold[k:k + 3])
              and any(norm(voice[j]) != norm(inputs[j]) for j in range(k, k + 3))]
    rng.shuffle(starts)
    taken, out = set(), {"polished": [], "max": []}
    for k in starts:
        if taken & {k, k + 1, k + 2}:
            continue
        differ = any(norm(voice[j]) != norm(best[j]) for j in range(k, k + 3))
        kind = "max" if differ and len(out["max"]) < 20 else "polished" if len(out["polished"]) < 20 else None
        if kind:
            out[kind].append(k)
            taken |= {k, k + 1, k + 2}
        if all(len(v) == 20 for v in out.values()):
            break
    return [(k, kind) for kind, ks in out.items() for k in ks]


def polish(texts):
    server = subprocess.Popen([shutil.which("llama-server"), "-m", POLISHER, "--port", str(PORT), "-t", "12", "--device", "none", "-c", "4096"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
                break
            except OSError:
                time.sleep(1)
        out = []
        for t in texts:
            body = {"messages": [{"role": "user", "content": ASK.format(t)}], "temperature": 0, "max_tokens": 400,
                    "chat_template_kwargs": {"enable_thinking": False}}  # with thinking on, it spent the whole budget thinking
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                out.append(" ".join(json.load(r)["choices"][0]["message"]["content"].split()))
        return out
    finally:
        server.kill()


def main():
    srcs, inputs, voice, best = versions()
    gold = [has_gold(b) for b in Path(BENCHMARKS["bea19-dev"]).read_text(encoding="utf-8").strip().split("\n\n")]
    rng = random.Random(41)
    chosen = passages(inputs, voice, best, gold, filled(essay_of()), rng)
    join = lambda xs, k: " ".join(" ".join(x.split()) for x in xs[k:k + 3])
    polished = polish([join(inputs, k) for k, kind in chosen if kind == "polished"])
    pairs, key, p = [], {}, iter(polished)
    for n, (k, kind) in enumerate(chosen, 1):
        other = next(p) if kind == "polished" else tidy(join(best, k), join(inputs, k))
        sides = [("voice", join(voice, k)), (kind, other)]
        rng.shuffle(sides)
        pairs.append({"id": n, "original": join(inputs, k), "A": sides[0][1], "B": sides[1][1]})
        key[n] = {"A": sides[0][0], "B": sides[1][0], "bea19_dev_start": k}
    order = list(range(len(pairs)))
    rng.shuffle(order)
    Path("runs/h1-pairs.json").write_text(json.dumps([pairs[i] for i in order], ensure_ascii=False, indent=1), encoding="utf-8")
    Path("runs/h1-key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(pairs)} pairs ({sum(kind == 'max' for _, kind in chosen)} voice vs Max, {len(polished)} voice vs polished) -> runs/h1-pairs.json")


if __name__ == "__main__":
    main()
