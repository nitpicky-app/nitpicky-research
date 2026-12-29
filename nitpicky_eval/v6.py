"""Real fixes by Wikipedia editors from the 14 days before the
build (nitpicky_data.wiki_recent articles 6), after all our training and tuning. A REPORT: nothing is chosen or tuned on it.

Sets: "v6" = real-examples/data6.json (blind: texts are never printed; each system scored ONCE, score2.py --summary);
      "v6-probe" = data/wiki-recent6/probe.json (readable: 50 errors + 25 untouched).
Systems: the tiers as consolidate.py runs them with every adopted piece on (ext, browser, browser + BROWSER MLM, std + MLM + commas,
thorough + MLM + commas, 12B + spelling + MLM + commas) and three public models (everyday_others' runners).
  BROWSER here reads the fp32 MLM passes (BM2 adopted the fp16 graphs, dev 56.79 vs 56.89 with fp32): close, not the exact graph.

uv run --extra models python -m nitpicky_eval.pf prep_slices <set>               (G8 tags + heads; resumable)  [via v6 prep]
uv run --extra models python -m nitpicky_eval.v6 prep <set>                      (every tier's tags and heads; run until "ready")
uv run --no-sync python -m nitpicky_eval.v6 run12 <set> <lo> <hi>                (the 12B: needs a GPU)
HF_HUB_OFFLINE=1 uv run --no-sync python -m nitpicky_eval.v6 others <set> <model> [seconds]
uv run --extra models python -m nitpicky_eval.v6 outputs <set>                   (-> runs/v6-out/<set>.<system>.jsonl)
uv run --no-sync python -m nitpicky_eval.v6 score <set>                          (-> runs/v6-scores.<set>.txt, summary only)
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

DATA = {"v6": Path("real-examples/data6.json"), "v6-probe": Path("data/wiki-recent6/probe.json")}
OUT = Path("runs/v6-out")
PUBLIC = ("gector-2024", "gec-t5-large-clang8", "coedit-large")


def items(name):
    got = json.loads(DATA[name].read_text(encoding="utf-8"))
    if name == "v6":
        return got["items"]
    return [{**r, "id": f"p{k:02d}"} for k, r in enumerate(got, 1)]


def rows(name):
    return [{"id": it["id"], "text": it["text"]} for it in items(name)]


def prep(name, budget=480):
    """One model pass per call (resumable): the G8 reference's tags and heads, then SE2's, HD1's heads, Thorough's tags."""
    from . import consolidate as c
    from . import pf
    if not Path(f"runs/everyday-tags.{name}.json").exists():
        return pf.prep_slices(name, float(budget))
    for tier in ("std", "thorough"):
        if tier == "std" and (not Path(f"runs/everyday-tags.{name}.se2.json").exists()
                              or not Path(f"runs/soundalike-cands.everyday-{name}.se2.hd1.json").exists()):
            return c.prep("std", name, budget)
        if tier == "thorough" and not Path(f"runs/everyday-tags.{name}.thorough.json").exists():
            return c.prep("thorough", name, budget)
    print(name, "ready")


def run12(name, lo, hi):
    from . import everyday_12b as x
    x.run(lo, hi, all_texts=[r["text"] for r in rows(name)], out=f"runs/{name}-12b")


def others(name, model, seconds=480):
    from .baselines import MODELS as BASELINES
    from .everyday_others import RUN, stream
    path = OUT / f"{name}.raw.{model}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    done = {r["s"] for r in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else set()
    pending = [t for t in dict.fromkeys(r["text"] for r in rows(name)) if t not in done]
    n = 0
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        for s, out, sec in stream(model, BASELINES[RUN[model]], sorted(pending, key=len), time.time() + float(seconds)):
            fh.write(json.dumps({"s": s, "out": out, "sec": sec}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{model} {name}: {n} new, {len(done) + n} of {len(set(r['text'] for r in rows(name)))}")


def outputs(name):
    """Every system's outputs on the set, as the tiers run with their adopted defaults (consolidate's arms all empty)."""
    from . import consolidate as c
    from . import everyday_mlm as m
    from . import everyday_t6 as t6
    from .cs2 import apply
    for tier in ("ext", "browser", "std", "thorough", "12b"):
        if c.pairs_of(tier, name) is None:
            c.std(tier, name)
    t6.adopted()  # the MLM's keep knob reads Standard's main model, as consolidate.score
    props, rw = c.read(c.MLM_CACHE), c.read(c.RW_CACHE)
    browser = c.pairs_of("browser", name)
    for s, o in browser + [p for t in c.MLM_TIERS for p in c.pairs_of(t, name)]:  # passes consolidate.mlm has not made
        k = m.key(s, o)
        if k not in props:
            props[k] = m.propose(o, *m.free_spans(s, o), has_caps=any(ch.isupper() for ch in o))
        if k not in rw:
            spans = [(it["s"], it["e"]) for it in props[k]["real"] if it["cls"] == "real" and it["cands"]]
            rw[k] = {f"{a},{b}": p for (a, b), p in m.rw_probs(o, spans).items()} if spans else {}
    c.MLM_CACHE.write_text(json.dumps(props), encoding="utf-8")
    c.RW_CACHE.write_text(json.dumps(rw), encoding="utf-8")
    systems = {"ext extension today": c.final("ext", c.pairs_of("ext", name), [o for _, o in c.pairs_of("ext", name)]),
               "a Standard-browser": c.final("browser", browser, [o for _, o in browser])}
    knobs = {**m.DEFAULT, **m.BROWSER}
    systems["a+ Standard-browser + BROWSER MLM"] = c.final("browser", browser, apply(
        [m.apply_decisions(o, m.rw_props(props[m.key(s, o)], rw[m.key(s, o)]), knobs) for s, o in browser]))
    for tier, label in (("std", "b Standard + MLM"), ("thorough", "c Thorough + MLM"), ("12b", "d 12B + spelling + MLM")):
        if tier == "12b" and not list(Path("runs").glob(f"{name}-12b*")):
            continue  # Never run the 12B on the test machine; its row needs outputs made elsewhere (the GPU machine)
        pairs = c.pairs_of(tier, name)
        systems[label] = c.final(tier, pairs, apply(c.with_mlm(pairs, props, rw)))
    rs = rows(name)
    for model in PUBLIC:
        path = OUT / f"{name}.raw.{model}.jsonl"
        if path.exists():
            got = {r["s"]: r["out"] for r in map(json.loads, path.open(encoding="utf-8"))}
            if all(r["text"] in got for r in rs):
                systems[f"p {model}"] = [got[r["text"]] for r in rs]
    OUT.mkdir(parents=True, exist_ok=True)
    for label, outs in systems.items():
        assert len(outs) == len(rs), label
        slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
        (OUT / f"{name}.{slug}.jsonl").write_text("".join(json.dumps({"id": r["id"], "output": o}, ensure_ascii=False) + "\n"
                                                         for r, o in zip(rs, outs)), encoding="utf-8")
    print(name, "outputs:", ", ".join(systems))


def score(name):
    """score2.py --summary for every system's outputs (totals and categories only), plus fixed / changed-correct rates."""
    test = DATA[name] if name == "v6" else OUT / "v6-probe.items.json"
    if name != "v6":
        test.write_text(json.dumps({"items": items(name)}, ensure_ascii=False), encoding="utf-8")
    n_err = sum(it["type"] == "error" for it in items(name))
    n_ok = len(items(name)) - n_err
    lines = []
    for f in sorted(OUT.glob(f"{name}.*.jsonl")):
        if ".raw." in f.name:
            continue
        rep = subprocess.run([sys.executable, "real-examples/score2.py", str(test), str(f), "--summary"], capture_output=True,
                             text=True, encoding="utf-8", check=True).stdout
        oc = dict((k, int(v)) for k, v in re.findall(r"(\w+) (\d+)", rep.split("outcomes:")[1].split("\n")[0]))
        head = re.search(r"\((-?[\d.]+)% of perfect\)", rep).group(1)
        lines.append(f"{f.name.split('.', 1)[1][:-6]:40s} {head:>6}% of perfect | fixed {100 * oc.get('fixed', 0) / n_err:5.1f}% "
                     f"partial {oc.get('partial', 0)} wrong {oc.get('wrong_change', 0)} | correct changed "
                     f"{100 * oc.get('changed', 0) / max(1, n_ok):4.1f}%")
        lines.append("    " + rep.split("by category:")[1].strip().replace("\n", "\n    "))
    out = Path(f"runs/v6-scores.{name}.txt")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(l for l in lines if not l.startswith("    ")))
    print(f"({n_err} errors, {n_ok} correct) -> {out}")


if __name__ == "__main__":
    {"prep": prep, "run12": run12, "others": others, "outputs": outputs, "score": score}[sys.argv[1]](*sys.argv[2:])
