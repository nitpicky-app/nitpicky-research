"""Other open grammar models on everyday dev, next to ours. Measurement only; dev only.

Each model runs the way baselines.py runs it, on the sentences of the dev texts (the extension's cut, so a multi-sentence text
is corrected sentence by sentence and put back together; a one-sentence text is the whole input). The outputs are saved per sentence
in runs/everyday-others.<model>.jsonl, so a stopped run resumes. Scored by everyday.score, as every other everyday table.

HF_HUB_OFFLINE=1 uv run --no-sync python -m nitpicky_eval.everyday_others cut
HF_HUB_OFFLINE=1 uv run --no-sync python -m nitpicky_eval.everyday_others run <model> [seconds [limit]]   (resumes; stops after `seconds`)
uv run --no-sync python -m nitpicky_eval.everyday_others thorough | light <lo> <hi> | ours | score
"""
import json
import sys
import time
from pathlib import Path

from .baselines import MODELS as BASELINES, detok, gector_outputs, t5_outputs
from .everyday import norm, score as everyday_score

DEV = Path("data/everyday/dev.jsonl")
CUT = Path("runs/everyday-others.cut.json")
# model name -> baselines.py's entry (the way each is meant to run). The three GECToRs are the published checkpoints with their
# README settings (keep confidence 0.0, minimum error probability 0.6), edits applied onto the original text by nitpicky_model.tagger.
RUN = {"coedit-large": "coedit-large", "gec-t5-large-clang8": "gec-t5-large-clang8", "gec-t5-base-clang8": "gec-t5-base-clang8",
       "gec-t5-small": "gec-t5-small", "gector-roberta-large": "gector-roberta-large-tagger",
       "gector-deberta-large": "gector-deberta-large-tagger", "gector-xlnet-large": "gector-xlnet-large-tagger",
       "gector-2024": "gector-2024"}
rows = lambda: [json.loads(l) for l in DEV.read_text(encoding="utf-8").splitlines()]


def cut():
    from .everyday_diagnose import sentences
    texts = [r["text"] for r in rows()]
    CUT.write_text(json.dumps(sentences(texts)), encoding="utf-8")
    parts = json.loads(CUT.read_text(encoding="utf-8"))
    assert all(t[s:s + len(x)] == x for t, p in zip(texts, parts) for s, x in p)
    print(f"{len(texts)} texts, {sum(map(len, parts))} sentences, {len({x for p in parts for _, x in p})} unique")


def parts():
    return [[tuple(x) for x in p] for p in json.loads(CUT.read_text(encoding="utf-8"))]


def unique():
    return list(dict.fromkeys(x for p in parts() for _, x in p))


def saved(model):
    path = Path(f"runs/everyday-others.{model}.jsonl")
    return {r["s"]: r for r in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}


def assemble(texts, done):
    out = []
    for text, p in zip(texts, parts()):
        res, cursor = [], 0
        for start, s in p:
            res += [text[cursor:start], done[s]["out"]]
            cursor = start + len(s)
        out.append("".join(res) + text[cursor:])
    return out


def stream(model, cfg, pending, deadline):
    """(sentence, output, seconds), models loaded once; stops when the deadline passes (checked between batches)."""
    kind = cfg["kind"]
    if kind == "t5":
        for i, out, sec in t5_outputs(cfg, list(enumerate(pending))):
            yield pending[i], out, sec
            if time.time() > deadline:
                return
    elif kind == "tagger":
        from nitpicky_model.edits import apply_edits
        from nitpicky_model.tagger import Tagger
        tagger = Tagger(cfg["path"], cfg["verbs"], max_length=80)
        for lo in range(0, len(pending), 64):
            chunk, began = pending[lo:lo + 64], time.perf_counter()
            edits = tagger.correct(chunk, cfg["keep_confidence"], cfg["min_error_prob"], lambda label: 0.0)
            sec = (time.perf_counter() - began) / len(chunk)
            for s, e in zip(chunk, edits):
                yield s, apply_edits(s, sorted(e, key=lambda x: x["start"])), sec
            if time.time() > deadline:
                return
    elif kind == "gector":  # the official 2024 checkpoint: it reads tokens, so tokenize, and keep the original where nothing changed
        from .grammar import tokenize
        for lo in range(0, len(pending), 200):
            chunk = pending[lo:lo + 200]
            toks = [tokenize(s) for s in chunk]
            for (_, out, sec), s, t in zip(gector_outputs(cfg, None, list(enumerate(chunk)), tokens=toks), chunk, toks):
                yield s, (s if norm(out) == norm(detok(t)) else out), sec
            if time.time() > deadline:
                return


def run(model, seconds=480, limit=None):
    cfg = BASELINES[RUN[model]]
    done = saved(model)
    wanted = unique()[:int(limit)] if limit else unique()
    pending = [s for s in wanted if s not in done]
    deadline = time.time() + float(seconds)
    began, n = time.time(), 0
    with open(f"runs/everyday-others.{model}.jsonl", "a", encoding="utf-8", newline="\n") as fh:
        for s, out, sec in stream(model, cfg, sorted(pending, key=len), deadline):
            fh.write(json.dumps({"s": s, "out": out, "sec": sec}, ensure_ascii=False) + "\n")
            n += 1
        fh.flush()
    print(f"{model}: {n} new, {len(saved(model))}/{len(wanted)} done, {time.time() - began:.0f} s this call", flush=True)


def thorough():
    """Our Thorough tier on dev: the Standard Python tier (everyday_t6 'ref' stack: G25 easy model, heads, spelling, flags, adopted
    layers) with the G22 DeBERTa-large student as the main model and the voice guard on, as g20.py's thorough tier."""
    from . import easy_merge as em
    from . import everyday_flags as ef
    from . import everyday_t6 as t6
    t0 = time.time()
    t6.setup("ref")
    ef.MAIN = "data/job-gector/out/debertalarge-g22-best"
    orig = em.merge
    em.merge = lambda *a, **k: orig(*a, voice_guard=True, **k)
    rs = rows()
    t6.shared_heads("dev", ".thorough")
    n = ef.load_labels()
    outs = ef.outputs(ef.prepare(rs, "dev.thorough"))
    ef.save_labels(n)
    Path("runs/everyday-others.thorough.json").write_text(json.dumps({"outputs": dict(zip((r["id"] for r in rs), outs)),
                                                                     "seconds": time.time() - t0}), encoding="utf-8")
    print(f"thorough: {time.time() - t0:.0f} s; {ef.line(ef.summary(rs, outs))}")


def light(lo, hi):
    """Standard with the int8 weights (Light), through the engine CLI as the baseline runs Standard; a slice per call."""
    from .everyday import STANDARD, extension_outputs
    files = {**STANDARD, "model.onnx": "model.int8.onnx", "easy.onnx": "easy.int8.onnx"}
    texts = [r["text"] for r in rows()][int(lo):int(hi)]
    t0 = time.time()
    outs, _, _ = extension_outputs(texts, timeout=540, files=files)
    Path(f"runs/everyday-others.light.{lo}-{hi}.json").write_text(json.dumps({"outputs": outs, "seconds": time.time() - t0}), encoding="utf-8")
    print(f"light {lo}-{hi}: {time.time() - t0:.0f} s")


def ours():
    """Standard + MLM's dev outputs, from the MLM work's cache (everyday_mlm.CHOSEN)."""
    from . import everyday_mlm as m
    got = m.outputs("dev", m.CHOSEN)
    rs = rows()
    Path("runs/everyday-others.standard-mlm.json").write_text(json.dumps({r["id"]: o for r, (_, o) in zip(rs, got)}), encoding="utf-8")
    print("standard+mlm", m.kinds_line(m.dev_score(m.CHOSEN)))


KIND_COLS = ("spelling", "realword", "capital", "missing", "runon")


def owner_fixed(outs, rs):
    from .github_typo import verdict
    own = [r for r in rs if r["source"] == "owner" and r["text"] != r["fixed"]]
    return sum(verdict(outs[r["id"]], r["text"], r["fixed"]) == "fixed" for r in own), len(own)


def systems():
    """name -> (per-item outputs {id: text} or None, score dict or None, seconds per item, owner fixed (k, n) or None)."""
    rs = rows()
    texts = [r["text"] for r in rs]
    ids = [r["id"] for r in rs]
    out = {}
    for model in RUN:
        done = saved(model)
        if not done or not all(s in done for s in unique()):
            continue
        o = dict(zip(ids, assemble(texts, done)))
        sec = sum(done[s]["sec"] for p in parts() for _, s in p) / len(rs)
        out[model] = (o, sec)
    return rs, out


def main_score():
    from .everyday_12b import STD
    rs, mods = systems()
    table = {}
    std = json.loads(STD.read_text(encoding="utf-8"))["outputs"]
    mlm = json.loads(Path("runs/everyday-others.standard-mlm.json").read_text(encoding="utf-8"))
    table["Standard (shipped)"] = (std, 0.20)  # engine CLI, 800 dev texts
    table["Standard + MLM"] = (mlm, 0.50)  # Standard 0.20 + the MLM pass ~0.3 s a short sentence
    p = Path("runs/everyday-others.thorough.json")
    if p.exists():
        t = json.loads(p.read_text(encoding="utf-8"))
        table["Thorough (G22 tier)"] = (t["outputs"], t["seconds"] / len(rs))
    lights = sorted(Path("runs").glob("everyday-others.light.*-*.json"), key=lambda f: int(f.name.split(".")[2].split("-")[0]))
    if lights:
        outs, secs = [], 0
        for f in lights:
            g = json.loads(f.read_text(encoding="utf-8"))
            outs += g["outputs"]
            secs += g["seconds"]
        if len(outs) == len(rs):
            table["Light (int8 Standard)"] = (dict(zip((r["id"] for r in rs), outs)), secs / len(rs))
    table.update(mods)
    report = {}
    for name, (o, sec) in table.items():
        s = everyday_score(o, rs)
        report[name] = {"score": s["score"], "fixed": s["fixed"], "wrong": s["wrong"], "false_alarm": s["false_alarm"],
                        "kinds": {k: s["kinds"][k]["fixed"] for k in KIND_COLS}, "owner": owner_fixed(o, rs), "sec": sec,
                        "changed_pct": 100 * sum(norm(o[r["id"]]) != norm(r["text"]) for r in rs) / len(rs)}
    twelve = json.loads(Path("runs/everyday-12b.json").read_text(encoding="utf-8"))["systems"]
    for name, key in (("12B careful (as served)", "12B careful (all filters)"), ("12B raw", "12B raw")):
        s = twelve[key]["score"]
        o = twelve[key]["owner"]
        report[name] = {"score": s["score"], "fixed": s["fixed"], "wrong": s["wrong"], "false_alarm": s["false_alarm"],
                        "kinds": {k: s["kinds"][k]["fixed"] for k in KIND_COLS}, "owner": owner_fixed(o, [r for r in rs if r["id"] in o]),
                        "sec": 1.52 * 2648 / 2279, "changed_pct": None}  # 1.52 s a sentence (EV7), 2,648 sentences in 2,279 dev texts
    Path("runs/everyday-others.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("model | dev | fixed | wrong | false alarms | spelling | real-word | caps | missing | run-on | owner | s/item")
    for name, v in sorted(report.items(), key=lambda x: -x[1]["score"]):
        k = v["kinds"]
        print(f"{name} | {v['score']:.2f} | {v['fixed']:.1f} | {v['wrong']:.1f} | {v['false_alarm']:.1f} | " + " | ".join(f"{k[c]:.1f}" for c in KIND_COLS)
              + f" | {v['owner'][0]}/{v['owner'][1]} | " + ("-" if v["sec"] is None else f"{v['sec']:.2f}"))


if __name__ == "__main__":
    {"cut": cut, "run": run, "thorough": thorough, "light": light, "ours": ours, "score": main_score}[sys.argv[1]](*sys.argv[2:])
