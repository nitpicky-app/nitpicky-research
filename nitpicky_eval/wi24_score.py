"""W1 (G8 + one epoch on W&I 2024 train) scored by the pass rule.

Inside the Standard tier (b1.tier_with: only the main model changes; everyday dev through everyday_t6's harness) with the MLM check
(everyday_mlm.CHOSEN) on top, against the same harness's reference with the same MLM code. MLM results are cached per (source,
Standard output) in runs/wi24-mlm.json, seeded from the reference caches (runs/everyday-mlm.<set>.json) of the same pass version.

uv run --extra models python -m nitpicky_eval.wi24_score pairs ref     (then W1; tier outputs on dev + the six sets)
uv run --extra models python -m nitpicky_eval.wi24_score mlm 600       (MLM pass, resumable, a time budget in seconds)
uv run --extra models python -m nitpicky_eval.wi24_score score         (tables + the rule)
uv run --extra models python -m nitpicky_eval.wi24_score widev g8|W1   (informational: W&I 2024 dev F0.5, model only)
"""
import json
import sys
import tempfile
import time
from pathlib import Path

SETS = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev", "conll14", "voice", "casual")
RULE_SETS = ("cweb-tune", "gmeg-wiki-dev", "bea19-dev")
PAIRS = Path("runs/wi24-pairs.json")
CACHE = Path("runs/wi24-mlm.json")
W1 = "gector-ft-debertabase-wi24-e0"


def dev_rows():
    return [json.loads(l) for l in Path("data/everyday/dev.jsonl").read_text(encoding="utf-8").splitlines()]


def pairs(arm):
    from . import b1
    from . import easy_merge as em
    from . import everyday_flags as ef
    from . import everyday_t6 as t6
    from .__main__ import read_lines
    got = json.loads(PAIRS.read_text(encoding="utf-8")) if PAIRS.exists() else {}
    if arm != "ref":
        t6.dev(arm)  # runs/everyday-out.t6-<arm>.dev.json
    outs = json.loads(Path(f"runs/everyday-out.t6-{arm}.dev.json").read_text(encoding="utf-8"))
    got[arm] = {"dev": [[r["text"], outs[r["id"]]] for r in dev_rows()]}
    main = t6.setup(arm)
    n = ef.load_labels()
    for b in SETS:
        inputs = read_lines(Path(f"runs/{em.BASE}.{b}.filtered.input.txt"))
        if arm != "ref":
            assert read_lines(Path(f"runs/{main}.{b}.filtered.input.txt")) == inputs, b
        got[arm][b] = [list(x) for x in zip(inputs, b1.tier_with(main, b, inputs))]
    ef.save_labels(n)
    PAIRS.write_text(json.dumps(got), encoding="utf-8")
    print(arm, {s: len(v) for s, v in got[arm].items()})


def load_cache():
    from . import everyday_mlm as m
    head = {"version": m.VERSION, "backend": m.mlm_backend()}
    entries = {}
    if CACHE.exists():
        got = json.loads(CACHE.read_text(encoding="utf-8"))
        if got["header"] == head:
            entries = got["entries"]
        else:
            print("stale wi24 MLM cache (pass version changed): starting again", flush=True)
    for name in ("dev", "bea19-dev", "conll14", "voice", "casual"):  # the reference caches may have grown since: merged every time
        p = Path(f"runs/everyday-mlm.{name}.json")
        if p.exists():
            ref = json.loads(p.read_text(encoding="utf-8"))
            if {k: ref["header"].get(k) for k in head} == head:  # same pass code: results for the same (src, std) are exact
                entries = {**ref["entries"], **entries}
    return head, entries


def mlm(budget):
    from . import everyday_mlm as m
    head, done = load_cache()
    got = json.loads(PAIRS.read_text(encoding="utf-8"))
    # dev first (it can settle the rule alone), BEA dev last (the largest; the MLM moved the reference's BEA by 0.00)
    order = ("dev", "voice", "casual", "conll14", "cweb-tune", "gmeg-wiki-dev", "bea19-dev")
    todo = list(dict.fromkeys(m.key(s, o) for name in order for arm in got.values() for s, o in arm[name]))
    todo = [k for k in todo if k not in done]
    print(f"{len(todo)} texts to pass", flush=True)
    t0, n = time.time(), 0
    for k in todo:
        if time.time() - t0 > float(budget):
            break
        src, std = json.loads(k)
        words, gaps = m.free_spans(src, std)
        done[k] = m.propose(std, words, gaps, has_caps=any(ch.isupper() for ch in std))
        n += 1
        if n % 100 == 0:
            CACHE.write_text(json.dumps({"header": head, "entries": done}), encoding="utf-8")
    CACHE.write_text(json.dumps({"header": head, "entries": done}), encoding="utf-8")
    print(f"{n} passed in {time.time() - t0:.0f} s; {len(todo) - n} left", flush=True)


def score():
    from . import everyday_mlm as m
    from .everyday import score as ev_score
    from .everyday_12b import bench_score
    head, props = load_cache()
    got = json.loads(PAIRS.read_text(encoding="utf-8"))
    rows, memo, res = dev_rows(), {}, {}
    for arm, sets in got.items():
        for layer in ("standard", "+mlm"):
            r = {}
            for s, ps in sets.items():
                if layer == "+mlm" and any(m.key(src, o) not in props for src, o in ps):
                    r[s] = float("nan")  # MLM pass not finished on this set: not scored with the MLM
                    continue
                outs = [o if layer == "standard" else m.apply_decisions(o, props[m.key(src, o)], m.CHOSEN) for src, o in ps]
                r[s] = ev_score({row["id"]: o for row, o in zip(rows, outs)}, rows)["score"] if s == "dev" else \
                    bench_score(s, [src for src, _ in ps], outs, memo)
            r["mean"] = sum(r[s] for s in RULE_SETS) / len(RULE_SETS)
            res[f"{arm} {layer}"] = {k: round(v, 2) for k, v in r.items()}
    cols = ("dev", *SETS, "mean")
    print(f"{'':<16}" + "".join(f"{c:>14}" for c in cols))
    for name, r in res.items():
        print(f"{name:<16}" + "".join(f"{r[c]:>14.2f}" for c in cols))
    a, b = res["ref +mlm"], res["W1 +mlm"]
    nan = lambda *v: any(x != x for x in v)  # a set without its MLM pass: the check is open (None)
    check = lambda ok, *v: None if nan(*v) else bool(ok)
    checks = {"mean +0.5": check(b["mean"] - a["mean"] >= 0.5 - 1e-9, a["mean"], b["mean"]),
              "conll -0.5": check(b["conll14"] - a["conll14"] >= -0.5 - 1e-9, a["conll14"], b["conll14"]),
              "dev -0.3": check(b["dev"] - a["dev"] >= -0.3 - 1e-9, a["dev"], b["dev"]),
              "fiction": check(b["voice"] <= min(a["voice"] + 1.0, 5.0) + 1e-9, a["voice"], b["voice"]),
              "casual": check(b["casual"] <= min(a["casual"] + 1.0, 5.0) + 1e-9, a["casual"], b["casual"])}
    verdict = "DOES NOT HELP" if False in checks.values() else "INCOMPLETE" if None in checks.values() else "HELPS"
    print("WI1 rule:", checks, "->", verdict)
    Path("runs/wi24-score.json").write_text(json.dumps({"mlm_cache_header": head, "scores": res, "checks": checks, "verdict": verdict,
                                                        "flag": "NOT RELEASABLE FREELY (W&I 2024)"}, indent=1), encoding="utf-8")


def widev(which):
    """W&I 2024 dev (final versions, sentence m2): F0.5 of the main model alone, the remote_gector settings. Informational."""
    from nitpicky_model.tagger import Tagger

    from .grammar import read_m2, score as m2_score
    from .sweep import m2_block
    path = {"g8": "data/job-gector/out/debertabase-g8-best", "W1": "data/job-gector/out/debertabase-wi24-best"}[which]
    stem = "data/wi2024/user-prompt-final-versions/en-writeandimprove2024-final-versions-dev-sentences"
    raw = Path(f"{stem}.orig").read_text(encoding="utf-8").split("\n")[:-1]
    srcs, _ = read_m2(f"{stem}.m2")
    assert len(srcs) == len(raw)
    found = Tagger(path, "data/gector/verb-form-vocab.txt", max_length=80).correct(raw, keep_confidence=0.0, min_error_prob=0.6, batch_size=64)
    hyps = []
    for text, fixes in zip(raw, found):
        out, cur = [], 0
        for e in sorted(fixes, key=lambda e: e["start"]):
            out += [text[cur:e["start"]], e["replacement"]]
            cur = e["end"]
        hyps.append("".join(out) + text[cur:])
    memo = {}
    with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as fh:
        fh.write("\n\n".join(m2_block(s, r, h, memo) for s, r, h in zip(srcs, raw, hyps)) + "\n\n")
    s = m2_score(fh.name, f"{stem}.m2")
    print(f"W&I 2024 dev, {which} model only: F0.5 {s['f0.5'] * 100:.2f} (P {s['precision'] * 100:.1f}, R {s['recall'] * 100:.1f})")
    with open("runs/wi24-widev.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"model": which, **{k: s[k] for k in ("f0.5", "precision", "recall")}}) + "\n")


if __name__ == "__main__":
    {"pairs": pairs, "mlm": mlm, "score": score, "widev": widev}[sys.argv[1]](*sys.argv[2:])
