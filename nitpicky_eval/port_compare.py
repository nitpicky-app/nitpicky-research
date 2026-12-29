"""The ported tier on general text. The Python tier as the extension runs it (everyday_flags'
outputs: the extension's sentence cut, merge with the adopted layer, document words and capitals, run-on flags) against the engine
CLI's Checker (parity-tested against llm-engine.js in Chrome) on cweb-tune, fiction (voice) and casual, for Standard (fp16) and
Light (int8 with its heads). Every suggestion is applied on both sides. Outputs are saved in runs/port-compare.*.json.

uv run --extra models python -m nitpicky_eval.port_compare python <set>            (the Python tier; runs the taggers once, cached)
uv run --no-sync python -m nitpicky_eval.port_compare cli <set> standard|light      (the built CLI, CARGO_TARGET_DIR's)
uv run --no-sync python -m nitpicky_eval.port_compare report
uv run --no-sync python -m nitpicky_eval.port_compare light2 light|light2|report   (Light vs light2 through the CLI, int8, browser tier -> runs/port-light2.*)
uv run --no-sync python -m nitpicky_eval.port_compare light-ship   (Light as built: the release CLI's browser tier on data/onnx/browser2-heads, every set of the card's table -> runs/port-light2.light.<set>.json, scores added to runs/ship-scores.json as "light")
uv run --extra models python -m nitpicky_eval.port_compare light   (the Python Light tier, consolidate's `ext`, scored with CAP1 off and on -> runs/port-light.json)
uv run --extra models python -m nitpicky_eval.port_compare ship desk|browser|thorough [set,...] [--workers=N] [--chunk=N]
        (`ship-noflags desk|browser` then checks the benchmark sets again without the run-on flags, which their references never apply. The built CLI's Checker as the app runs it (Standard fp16: SE2 + HD1 heads + SP1 / SP_BROWSER + BF1 + SPLIT_STOPS + MLM + CAP1,
        MC8 on the desktop) on every dev set of runs/ship-scores.json, scored as `ship build` scores the Python reference, printed beside it with the
        delta; the gate is 0.1 a set. Also the share of final texts that differ from runs/ship.<tier>.<set>.json. Chunks of --chunk texts are cached in
        runs/port-ship.<tier>.<set>.<k>.json, so a stopped run resumes. Dev sets only.)

`ship` exits 1 when a gated set fails. The benchmark sets (BEA, CoNLL, cweb-tune, GMEG) miss by design as built, since their references never apply the
run-on flags; use `ship-noflags` for those.
"""
import json
import sys
from pathlib import Path

from .__main__ import read_lines

SETS = ("cweb-tune", "voice", "casual")
SHARED = ("config.json", "tokenizer.json", "verb-form-vocab.txt", "head-soundalike.json", "head-possessive.json", "head-punct.json", "spelling.json")
TIERS = {"standard": {"model.onnx": "model.fp16.onnx", "easy.onnx": "easy.fp16.onnx"},
         "light": {"model.onnx": "model.int8-heads.onnx", "easy.onnx": "easy.int8.onnx"}}
norm = lambda s: " ".join(s.split())


def texts(bench):
    return read_lines(Path(f"runs/gector-ft-debertabase-g8-e1.{bench}.filtered.input.txt"))


def out_path(bench, side):
    return Path(f"runs/port-compare.{bench}.{side}.json")


def python(bench):
    from nitpicky_model import spell
    from . import everyday_flags as ef
    spell.SP.clear()  # the ported engines have no SP1 (the Python default)
    rows = [{"id": str(k), "text": t} for k, t in enumerate(texts(bench))]
    prep = ef.prepare(rows, f"port-{bench}")
    n = ef.load_labels()
    outs = ef.outputs(prep)
    ef.save_labels(n)
    out_path(bench, "python").write_text(json.dumps(outs), encoding="utf-8")
    print(f"{bench}: Python tier on {len(outs)} texts")


def cli(bench, tier):
    from nitpicky_model.rust_engine import CLI

    from .everyday import extension_outputs
    files = {**{f: f for f in SHARED}, **TIERS[tier]}
    outs, _, provenance = extension_outputs(texts(bench), cli=CLI, files=files)
    out_path(bench, tier).write_text(json.dumps(outs), encoding="utf-8")
    print(f"{bench}: {tier} through the CLI on {len(outs)} texts")


SHIP_FILES = ["config.json", "tokenizer.json", "verb-form-vocab.txt", "head-soundalike.json", "head-possessive.json", "head-punct.json", "spelling.json",
              "mlm.json", "mlm-tokenizer.json"]
SHIP_FP16 = {"model.onnx": "model.fp16.onnx", "easy.onnx": "easy.fp16.onnx", "mlm.f16.onnx": "mlm.f16.onnx", "detector.f16.onnx": "detector.f16.onnx"}
SHIP_GATE = 0.1


def ship_texts(name):
    """The writer's texts of a set, in the reference's order (the desktop reference's stored pairs: every set's source)."""
    from . import ship as sh
    return [s for s, _ in sh.sentence_pairs("desk", name, None)]


def ship_flat(name, v):
    """{label: number} of a set's score (the dict ship-scores.json holds), for the side-by-side table and the gate."""
    if name == "easy":
        return {"fixed": v["fixed"], "partly": v["partly"], "false_alarms": v["false_alarms"]}
    if name in ("dev", "kinds-dev"):
        return {"score": v["score"], **{f"kind {k}": x for k, x in v["kinds"].items() if name == "dev" or k in ("missing", "runon")}}
    if name.startswith("casual-real-"):
        return {f"changed % {k}": x for k, x in v.items()}
    return {"score": v}


INFO_SETS = ("kinds-dev",)  # info only: its rows are in the port table marked "info, not gated", and never gate the exit status


def is_head(name, label):
    """The labels the 0.1 gate applies to: a set's score (or fixed count), casual's changed shares, and every label of voice, casual and easy.
    Never an INFO_SETS label."""
    if name in INFO_SETS:
        return False
    return label in ("score", "fixed", "changed % all", "changed % reddit", "changed % twitter", "changed % discord") or name in ("voice", "casual", "easy")


def gate_fails(name, ours, want):
    """The gated labels of one set that are more than SHIP_GATE from the ship reference (rounded to 2 places, as printed)."""
    return [label for label in ours if is_head(name, label) and abs(round(ours[label] - want[label], 2)) > SHIP_GATE]


def port_rows(table):
    """One row per gated label of each set (ship()'s table): label, ours with its delta and PASS/FAIL, the ship value, and the set's differing texts on its first row.
    The INFO_SETS rows are in it too, marked "info, not gated"."""
    rows = []
    for name, v in table.items():
        first = True
        for label in v["ours"]:
            info = name in INFO_SETS
            if not (is_head(name, label) or info):
                continue
            d = v["ours"][label] - v["ship"][label]
            status = "info, not gated" if info else ("PASS" if abs(round(d, 2)) <= SHIP_GATE else "FAIL")
            rows.append([f"{name} {label}", f"{v['ours'][label]:.2f} ({d:+.2f} {status})", f"{v['ship'][label]:.2f}",
                         f"{v['differ'][0]} of {v['differ'][1]}" if first else ""])
            first = False
    return rows


def md_table(tier, rows):
    """The port table as markdown, for the built app of a tier (the no-flags and fp32 runs are ship_noflags' own output). Every row has the header's cells."""
    head = ["set / label", f"{tier} built app, every suggestion applied", "ship-scores", "differing texts"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for cells in rows:
        assert len(cells) == len(head), (cells, head)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ship_chunk(tier, name, k, texts, folder, binary, tmp):
    import subprocess
    import time
    path = Path(f"runs/port-ship.{tier}.{name}.{k}.json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    steps = tmp / f"{name}.{k}.steps.json"
    steps.write_text(json.dumps([{"op": "check", "text": t} for t in texts]), encoding="utf-8")
    t0 = time.time()
    out = tmp / f"{name}.{k}.out.json"
    subprocess.run([str(binary), "check", str(folder), str(steps), str(out)] + ([tier] if tier in ("browser", "thorough") else []), check=True, timeout=3 * 3600)
    from .everyday import apply
    results = json.loads(out.read_text(encoding="utf-8"))
    got = {"outputs": [apply(t, r["suggestions"]) for t, r in zip(texts, results)], "seconds": time.time() - t0}
    path.write_text(json.dumps(got), encoding="utf-8")
    return got


def ship(tier, names, workers=2, chunk=400):
    """Scores the built CLI's Checker on each set, beside runs/ship-scores.json; prints the table and writes runs/port-ship.<tier>.table.json.
    Returns the (set, label) pairs that FAIL the 0.1 gate; the CLI exits 1 when there are any."""
    import shutil
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    from . import ship as sh
    from nitpicky_model.rust_engine import CLI
    from nitpicky_model.test_correct_parity import link
    se2 = Path("data/onnx/se2-heads")
    ref_scores = json.loads(Path("runs/ship-scores.json").read_text(encoding="utf-8"))[tier]
    table = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        binary = tmp / "cli.exe"
        shutil.copy(CLI, binary)  # a rebuild elsewhere can't change it mid-run
        folder = tmp / "grammar"
        folder.mkdir()
        for f in SHIP_FILES:
            link(se2 / f, folder / f)
        for dst, src in {**SHIP_FP16, **({"gap.f16.onnx": "gap.f16.onnx"} if tier == "desk" else {})}.items():
            link(se2 / src, folder / dst)
        if tier == "thorough":  # the app's Thorough: Standard's folder with the large model in large/ (fp16 here)
            (folder / "large").mkdir()
            link(Path("data/onnx/large-g22/model.fp16.onnx"), folder / "large" / "model.onnx")
        for name in names:
            texts = ship_texts(name)
            parts = [(k, texts[i:i + chunk]) for k, i in enumerate(range(0, len(texts), chunk))]
            with ThreadPoolExecutor(workers) as pool:
                got = list(pool.map(lambda p: ship_chunk(tier, name, p[0], p[1], folder, binary, tmp), parts))
            outs = [o for g in got for o in g["outputs"]]
            secs = sum(g["seconds"] for g in got)
            assert len(outs) == len(texts), (name, len(outs), len(texts))
            score = sh.score_set(name, [(t, t) for t in texts], outs, {})
            ref = json.loads(Path(f"runs/ship.{tier}.{name}.json").read_text(encoding="utf-8"))
            differ = sum(a != b for a, b in zip(ref, outs))
            ours, want = ship_flat(name, score), ship_flat(name, ref_scores[name])
            table[name] = {"ours": ours, "ship": want, "differ": [differ, len(outs)], "seconds": round(secs), "texts": len(texts)}
            print(f"{tier} {name}: differ from ship {differ} of {len(outs)}, {secs:.0f} s of CLI time", flush=True)
            fails = gate_fails(name, ours, want)
            for label in ours:
                d = ours[label] - want[label]
                print(f"   {label:22s} ours {ours[label]:8.2f}  ship {want[label]:8.2f}  delta {d:+.2f}" + (("  FAIL" if label in fails else "  PASS") if is_head(name, label) else ""), flush=True)
            Path(f"runs/port-ship.{tier}.table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print(md_table(tier, port_rows(table)), flush=True)
    return [(name, label) for name, v in table.items() for label in gate_fails(name, v["ours"], v["ship"])]


BENCH_SETS = ("bea19-dev", "conll14", "cweb-tune", "gmeg-wiki-dev", "voice", "casual")
RUNON = "This sentence runs long. A break could go here."  # edits.rs RUNON_REASON: the run-on FLAG (shown, not a fix)


def ship_noflags(tier, names=BENCH_SETS, fp32=False):
    """The Python references of the benchmark sets (bea19-dev ... casual: consolidate's g15b.tier on whole-line tagger outputs) never apply
    the run-on FLAGS (the extension's "This sentence runs long" suggestions, one comma each), while the references of the everyday sets and `ship` above apply every
    suggestion. Here the rows where `ship` differs from the reference are checked again through the CLI with their suggestions kept, the flags are left out,
    and each set is scored again (runs/port-ship.<tier>.noflags.json). Rows that equal the reference have no flag applied, so they are not run again.
    fp32 (desk only): the app's real Standard tagger files (model.onnx and easy.onnx, fp32: the desktop folder; the MLM, detector and gap graphs stay fp16 as in
    try-it.ps1), ALL rows run, flags left out (runs/port-ship.desk.fp32.noflags.json)."""
    import shutil
    import subprocess
    import tempfile
    from . import ship as sh
    from .everyday import apply
    from nitpicky_model.rust_engine import CLI
    from nitpicky_model.test_correct_parity import link
    se2 = Path("data/onnx/se2-heads")
    ref_scores = json.loads(Path("runs/ship-scores.json").read_text(encoding="utf-8"))[tier]
    table = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        binary = tmp / "cli.exe"
        shutil.copy(CLI, binary)
        folder = tmp / "grammar"
        folder.mkdir()
        for f in SHIP_FILES:
            link(se2 / f, folder / f)
        for dst, src in {**SHIP_FP16, **({"gap.f16.onnx": "gap.f16.onnx"} if tier == "desk" else {}), **({"model.onnx": "model.onnx", "easy.onnx": "easy.onnx"} if fp32 else {})}.items():
            link(se2 / src, folder / dst)
        for name in names:
            texts = ship_texts(name)
            ref = json.loads(Path(f"runs/ship.{tier}.{name}.json").read_text(encoding="utf-8"))
            k, outs = 0, []
            if fp32:  # every row again; `outs` stands in for the reference so that every row is "rerun"
                outs = [t + "\u0000" for t in texts]
            while not fp32 and Path(f"runs/port-ship.{tier}.{name}.{k}.json").exists():
                outs += json.loads(Path(f"runs/port-ship.{tier}.{name}.{k}.json").read_text(encoding="utf-8"))["outputs"]
                k += 1
            assert len(outs) == len(texts), (name, len(outs), len(texts))
            rows = [i for i, (a, b) in enumerate(zip(ref, outs)) if a != b]
            steps, out = tmp / f"{name}.nf.steps.json", tmp / f"{name}.nf.out.json"
            steps.write_text(json.dumps([{"op": "check", "text": texts[i]} for i in rows]), encoding="utf-8")
            subprocess.run([str(binary), "check", str(folder), str(steps), str(out)] + ([tier] if tier in ("browser", "thorough") else []), check=True, timeout=3 * 3600)
            got = json.loads(out.read_text(encoding="utf-8"))
            outs2, flagged = list(outs), 0
            for i, r in zip(rows, got):
                keep = [x for x in r["suggestions"] if x["reason"] != RUNON]
                flagged += len(keep) != len(r["suggestions"])
                outs2[i] = apply(texts[i], keep)
            differ = sum(a != b for a, b in zip(ref, outs2))
            score = sh.score_set(name, [(t, t) for t in texts], outs2, {})
            ours, want = ship_flat(name, score), ship_flat(name, ref_scores[name])
            table[name] = {"ours": ours, "ship": want, "differ": [differ, len(outs2)], "rows rerun": len(rows), "rows with a flag": flagged}
            print(f"{tier} {name} without run-on flags: differ from ship {differ} of {len(outs2)} ({len(rows)} rows rerun, {flagged} had a flag)", flush=True)
            for label in ours:
                d = ours[label] - want[label]
                print(f"   {label:22s} ours {ours[label]:8.2f}  ship {want[label]:8.2f}  delta {d:+.2f}  " + ("PASS" if abs(round(d, 2)) <= SHIP_GATE else "FAIL"), flush=True)
            Path(f"runs/port-ship.{tier}.{'fp32.' if fp32 else ''}noflags.json").write_text(json.dumps(table, indent=1), encoding="utf-8")


LIGHT_SETS = ("dev", "casual-real-dev", "kinds-dev", "voice", "casual", "easy")


def light(names=LIGHT_SETS):
    """Light's Python reference is consolidate's `ext` tier (G8 + G25 taggers, no CAP1); the apps run CAP1 on it in the text stage.
    Scores the tier's whole-text outputs as they are (off) and through easy_merge.cap_starts(spell.CAP1), the way the apps apply it (on). -> runs/port-light.json"""
    from . import consolidate as c
    from . import rt1
    from nitpicky_model import spell
    from .easy_merge import cap_starts
    from .pf import score as pf_score
    rt1.patch_rows()  # pf.rows_of knows "easy"
    c.EVERYDAY = (*c.EVERYDAY, "easy")  # consolidate.std runs it through the everyday path (sentence cut), like ship.EVERYDAY
    # Light's wide easy gate (the engines read config.json's "easy_wide"): the reference adds it to easy_merge's kinds
    from . import easy_merge as em
    from nitpicky_model.easy_wide import wide_kind
    easy_kind = em.easy_kind
    em.easy_kind = lambda old, new, before="", after="": easy_kind(old, new, before, after) or wide_kind(old, new, spell.known)
    spell.REREAD_KNOWN["on"] = True  # the engines turn it on with the same key
    got = {}
    for name in names:
        pairs = c.pairs_of("ext", name)
        if pairs is None:
            c.std("ext", name)
            pairs = c.pairs_of("ext", name)
        arms = {"off": [o for _, o in pairs], "on": [cap_starts(s, o, spell.CAP1) for s, o in pairs]}
        memo = {}
        got[name] = {}
        for a, o in arms.items():
            v = rt1.easy_score(rt1.easy_rows()[0], o) if name == "easy" else pf_score(name, pairs, o, memo)
            got[name][a] = v
        got[name]["cap1 changed texts"] = sum(a != b for a, b in zip(arms["off"], arms["on"]))
        print(name, json.dumps(got[name]), flush=True)
    em.easy_kind = easy_kind
    spell.REREAD_KNOWN["on"] = False
    Path("runs/port-light.json").write_text(json.dumps(got, indent=1), encoding="utf-8")


LIGHT2_SETS = ("dev", "kinds-dev", "casual-real-dev", "voice", "casual", "easy", "bea19-dev", "conll14")
LIGHT2_ARMS = {"light": "data/onnx/browser2-heads", "light2": "data/onnx/light2"}
LIGHT2_FLAGS_DROPPED = ("bea19-dev", "conll14")  # the benchmark references never apply the run-on flags, so these two are scored without them


# Light's confidence sweep and CAP1 (runs/light-sweep-scores.json): each arm is Light's folder with other tagger dials ("keep,minerr", the CLI's
# NITPICKY_TAGGER_DIALS), or with the Standard tier's masked-LM graphs added (so CAP1 and the real-word check run), or with CAP1 forced on without graphs.
SWEEP_ARMS = {"light-me060": {"dials": "0,0.6"}, "light-me055": {"dials": "0,0.55"}, "light-me050": {"dials": "0,0.5"}, "light-me045": {"dials": "0,0.45"},
              "light-me040": {"dials": "0,0.4"}, "light-me050-k05": {"dials": "-0.05,0.5"}, "light-cap1": {"mlm": True}, "light-cap1only": {"cap1": True},
              # Light's tagger files with Standard's newer spelling layer (SP_BROWSER + PF1, BF1 on or with keep_rerank off); other folders by name
              "light-sp": {"folder": "data/onnx/light-sp"}, "light-sp-nobf": {"folder": "data/onnx/light-sp-nobf"},
              # the easy model may also add one-word capitals changes and real-word swaps (NITPICKY_EASY_WIDE=1, scoring only): with G25 as it is, and with the retrained easy tagger
              "light-wide": {"folder": "data/onnx/browser2-heads", "wide": True}, "light-lrcheck": {"folder": "data/onnx/browser2-heads"}, "light-lre1": {"folder": "data/onnx/light-lre1", "wide": True},
              "light-sp-wide": {"folder": "data/onnx/light-sp", "wide": True}, "light-sp-lre1": {"folder": "data/onnx/light-sp-lre1", "wide": True},
              # The shipped folder as it is (no env: its config.json turns the wide gate on), browser tier as every arm above, and the desktop's own tier
              "light-ship": {"folder": "data/onnx/light-lre1-ship"}, "light-ship-desk": {"folder": "data/onnx/light-lre1-ship", "tier": "desktop"}}
MLM_FILES = ("mlm.f16.onnx", "detector.f16.onnx", "mlm.json", "mlm-tokenizer.json")  # data/onnx/se2-heads: what the browser Standard tier adds to Light's files


def light2_run(arm, names=LIGHT2_SETS, texts_of=None, variant=None):
    """Light (data/onnx/browser2-heads) or light2 (data/onnx/light2) through a copy of the release CLI's Checker in the
    browser tier, all graphs int8 and no masked-LM or detector graphs (so no CAP1), on each set's texts. Caches runs/port-light2.<arm>.<set>.json: the
    outputs with every suggestion applied, and with the run-on flags left out. `variant` (a SWEEP_ARMS key) runs Light with other dials or the masked-LM
    graphs and caches under that name instead, leaving arm's own cache alone."""
    import os
    import shutil
    import subprocess
    import tempfile
    from nitpicky_model.rust_engine import CLI
    from nitpicky_model.test_correct_parity import link
    from .everyday import apply
    label, spec = variant or arm, SWEEP_ARMS.get(variant, {})
    src = Path(spec.get("folder") or LIGHT2_ARMS[arm])
    env = {k: v for k, v in os.environ.items() if k not in ("NITPICKY_TAGGER_DIALS", "NITPICKY_CAP1", "NITPICKY_EASY_WIDE")}
    if "dials" in spec:
        env["NITPICKY_TAGGER_DIALS"] = spec["dials"]
    if spec.get("cap1"):
        env["NITPICKY_CAP1"] = "1"
    if spec.get("wide"):
        env["NITPICKY_EASY_WIDE"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        binary = tmp / "cli.exe"
        shutil.copy(CLI, binary)
        folder = tmp / "grammar"
        folder.mkdir()
        for f in SHARED:
            if (src / f).exists() or not f.startswith("head-"):  # a clean folder has no heads; any other missing file is an error
                link(src / f, folder / f)
        for dst, f in TIERS["light"].items():
            link(src / f, folder / dst)
        for f in MLM_FILES if spec.get("mlm") else ():
            link(Path("data/onnx/se2-heads") / f, folder / f)
        assert spec.get("mlm") or not (list(folder.glob("mlm*")) or list(folder.glob("detector*"))), "Light has no masked-LM or detector graph"
        for name in names:
            path = Path(f"runs/port-light2.{label}.{name}.json")
            if path.exists():
                continue
            texts = (texts_of or ship_texts)(name)
            steps, out = tmp / f"{name}.steps.json", tmp / f"{name}.out.json"
            steps.write_text(json.dumps([{"op": "check", "text": t} for t in texts]), encoding="utf-8")
            subprocess.run([str(binary), "check", str(folder), str(steps), str(out), spec.get("tier", "browser")], check=True, timeout=3 * 3600, env=env)
            results = json.loads(out.read_text(encoding="utf-8"))
            path.write_text(json.dumps({
                "all": [apply(t, r["suggestions"]) for t, r in zip(texts, results)],
                "noflags": [apply(t, [x for x in r["suggestions"] if x["reason"] != RUNON]) for t, r in zip(texts, results)],
                "binary": str(CLI), "binary_built": __import__("time").strftime("%Y-%m-%d %H:%M", __import__("time").localtime(Path(CLI).stat().st_mtime))}), encoding="utf-8")
            print(label, name, len(texts), "texts done", flush=True)


def light2_report(names=LIGHT2_SETS):
    """Scores the cached outputs of both arms as `ship` scores a set (rule arm: flags applied, except BEA and CoNLL), prints the table and the pass rule's verdicts."""
    from . import ship as sh
    table = {}
    for name in names:
        table[name] = {}
        for arm in LIGHT2_ARMS:
            got = json.loads(Path(f"runs/port-light2.{arm}.{name}.json").read_text(encoding="utf-8"))
            texts = ship_texts(name)
            both = {k: ship_flat(name, sh.score_set(name, [(t, t) for t in texts], got[k], {})) for k in ("all", "noflags")}
            table[name][arm] = {"rule": both["noflags" if name in LIGHT2_FLAGS_DROPPED else "all"], "all": both["all"], "noflags": both["noflags"],
                                "changed texts": sum(a != b for a, b in zip(texts, got["all"]))}
    Path("runs/port-light2.table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    for name, v in table.items():
        for label in v["light"]["rule"]:
            a, b = v["light"]["rule"][label], v["light2"]["rule"][label]
            print(f"{name:16s} {label:22s} Light {a:8.2f}  light2 {b:8.2f}  delta {b - a:+.2f}")
        print(f"{name:16s} {'texts changed':22s} Light {v['light']['changed texts']:8d}  light2 {v['light2']['changed texts']:8d}")
    r = lambda n, arm, k: table[n][arm]["rule"][k]
    d = lambda n, k: r(n, "light2", k) - r(n, "light", k)
    verdicts = {"1 everyday dev >= +0.5": d("dev", "score") >= 0.5,
                "2 kinds-dev >= -0.1": d("kinds-dev", "score") >= -0.1,
                "3 changed % <= +0.1 (voice, casual, casual-real)": all(d(n, k) <= 0.1 for n, k in (("voice", "score"), ("casual", "score"), ("casual-real-dev", "changed % all"))),
                "4 easy false alarms not higher": d("easy", "false_alarms") <= 0,
                "5 BEA dev and CoNLL >= -0.1": d("bea19-dev", "score") >= -0.1 and d("conll14", "score") >= -0.1}
    for k, v in verdicts.items():
        print("PASS" if v else "FAIL", k)


LIGHT_SHIP_SETS = ("dev", "casual-real-dev", "kinds-dev", "bea19-dev", "conll14", "cweb-tune", "gmeg-wiki-dev", "voice", "casual", "easy")


def light_ship():
    """Light as built, on every set of ship-scores.json. Runs light2_run("light") (cached per set: delete runs/port-light2.light.<set>.json to rerun), then scores the
    outputs as the card's built columns are: BEA, CoNLL, CWEB-tune and GMEG with the run-on flags left out (their references never apply them), every other set with every
    suggestion applied. Adds the "light" entry to runs/ship-scores.json."""
    from . import ship as sh
    light2_run("light", LIGHT_SHIP_SETS)
    ref = json.loads(Path("runs/ship-scores.json").read_text(encoding="utf-8"))
    ref["light"] = {}
    for name in LIGHT_SHIP_SETS:
        got = json.loads(Path(f"runs/port-light2.light.{name}.json").read_text(encoding="utf-8"))
        ref["light"][name] = sh.score_set(name, [(t, t) for t in ship_texts(name)], got["noflags" if name in BENCH_SETS[:4] else "all"], {})
        print(name, json.dumps(ref["light"][name]), flush=True)
    Path("runs/ship-scores.json").write_text(json.dumps(ref, indent=1), encoding="utf-8")


SWEEP_ORDER = ("dev", "bea19-dev", "conll14", "kinds-dev", "voice", "casual", "easy", "casual-real-dev", "cweb-tune", "gmeg-wiki-dev")  # the pass rule's sets first
SWEEP_SCORES = Path("runs/light-sweep-scores.json")
SWEEP_JOBS = [("light-me060", n) for n in ("dev", "bea19-dev")] + [(a, n) for a in ("light-me050", "light-cap1", "light-me055", "light-me045", "light-me040", "light-me050-k05", "light-cap1only")
                                                                 for n in SWEEP_ORDER]


def light_sweep(workers=4):
    """Runs every SWEEP_ARMS job (arm, set) the cache lacks, `workers` CLI processes at once (the dials differ per process, so each job is one light2_run call)."""
    from concurrent.futures import ThreadPoolExecutor
    todo = [(a, n) for a, n in SWEEP_JOBS if not Path(f"runs/port-light2.{a}.{n}.json").exists()]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda j: light2_run("light", (j[1],), variant=j[0]), todo))


def sweep_record(name, texts, outs, memo):
    """One set's score as light_ship records it, plus precision and recall: BEA and CoNLL from ERRANT (fractions to %; BEA dev also ORTH's tp, fp, fn), everyday dev and
    kinds-dev the text-level counterparts (recall = fixed %, precision = fixed / (fixed + twins changed))."""
    from . import ship as sh
    got = sh.score_set(name, [(t, t) for t in texts], outs, memo)
    got = got if isinstance(got, dict) else {"score": got}
    if name in ("bea19-dev", "conll14"):
        from .everyday_12b import bench_score
        full = bench_score(name, texts, outs, memo, full=True)
        got = {"score": round(full["f0.5"] * 100, 2), "p": round(full["precision"] * 100, 2), "r": round(full["recall"] * 100, 2), "tp": full["tp"], "fp": full["fp"], "fn": full["fn"]}
        if name == "bea19-dev":
            got["orth"] = bea_orth(texts, outs, memo)
    elif name in ("dev", "kinds-dev"):
        from .everyday import score as ev_score
        from .pf import rows_of
        rs = rows_of(name)
        full = ev_score({r["id"]: o for r, o in zip(rs, outs)}, rs)
        fixed, alarms = full["fixed"] * full["n"] / 100, full["false_alarm"] * full["twins"] / 100
        got["p"], got["r"] = round(100 * fixed / (fixed + alarms), 2) if fixed + alarms else 0.0, got["fixed"]
    return got


def bea_orth(texts, outs, memo):
    """ERRANT's per-type table (-cat 2) on BEA dev, the ORTH (capitalization, spacing) row: {tp, fp, fn}."""
    import subprocess
    import tempfile
    from .baselines import BENCHMARKS
    from .grammar import read_m2
    from .sweep import m2_block
    srcs, _ = read_m2(BENCHMARKS["bea19-dev"])
    with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as fh:
        fh.write("\n\n".join(m2_block(s, r, h, memo) for s, r, h in zip(srcs, texts, outs)) + "\n\n")
    out = subprocess.run([sys.executable, "-X", "utf8", "-m", "errant.commands.compare_m2", "-hyp", fh.name, "-ref", str(BENCHMARKS["bea19-dev"]), "-cs", "-cat", "2"],
                         capture_output=True, encoding="utf-8", check=True).stdout
    row = next(l.split() for l in out.splitlines() if l.split()[:1] == ["ORTH"])
    return {"tp": int(row[1]), "fp": int(row[2]), "fn": int(row[3])}


def light_sweep_score(memo=None):
    """Scores every cached sweep arm (and the base, Light's own cache) set by set into runs/light-sweep-scores.json (resumable; an arm's set is scored once), then prints
    the table and the pass rules' verdicts."""
    memo = {} if memo is None else memo
    scores = json.loads(SWEEP_SCORES.read_text(encoding="utf-8")) if SWEEP_SCORES.exists() else {}
    for arm in ("light", *SWEEP_ARMS):
        for name in SWEEP_ORDER:
            path = Path(f"runs/port-light2.{arm}.{name}.json")
            if name in scores.get(arm, {}) or not path.exists():
                continue
            try:
                got = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue  # still being written
            texts = ship_texts(name)
            scores.setdefault(arm, {})[name] = {**sweep_record(name, texts, got["noflags" if name in BENCH_SETS[:4] else "all"], memo),
                                                "changed texts": sum(a != b for a, b in zip(texts, got["all"]))}
            SWEEP_SCORES.write_text(json.dumps(scores, indent=1), encoding="utf-8")
            print(arm, name, json.dumps(scores[arm][name]), flush=True)
    return scores


def sweep_verdicts(scores):
    """The pass rules (fixed before any arm ran): per arm, A (new default) and B (opt-in "Catch more") against `light`, the base."""
    base = scores["light"]
    m = lambda v: {"dev": v["dev"]["score"], "bea": v["bea19-dev"]["score"], "conll": v["conll14"]["score"], "kinds": v["kinds-dev"]["score"], "voice": v["voice"]["score"],
                   "casual": v["casual"]["score"], "easy_fa": v["easy"]["false_alarms"], "recall": v["bea19-dev"]["r"]}
    b, out = m(base), {}
    for arm, v in scores.items():
        if arm == "light" or not all(n in v for n in ("dev", "bea19-dev", "conll14", "kinds-dev", "voice", "casual", "easy")):
            continue
        x = m(v)
        a = {"dev >= base-0.1": x["dev"] >= b["dev"] - 0.1, "BEA >= base-0.1": x["bea"] >= b["bea"] - 0.1, "CoNLL >= base-0.1": x["conll"] >= b["conll"] - 0.1,
             "kinds >= base-0.1": x["kinds"] >= b["kinds"] - 0.1, "voice <= 5": x["voice"] <= 5.0, "casual <= 5": x["casual"] <= 5.0, "easy fa <= base": x["easy_fa"] <= b["easy_fa"]}
        bb = {"voice <= 10": x["voice"] <= 10.0, "casual <= 10": x["casual"] <= 10.0, "BEA >= base-1.0": x["bea"] >= b["bea"] - 1.0, "easy fa <= base+1": x["easy_fa"] <= b["easy_fa"] + 1}
        out[arm] = {"A": all(a.values()), "A detail": a, "B": all(bb.values()), "B detail": bb, "BEA dev recall": x["recall"]}
    return out


def light_sweep_report():
    scores = light_sweep_score()
    verdicts = sweep_verdicts(scores)
    cols = [("dev", "score"), ("dev", "r"), ("dev", "fa"), ("bea19-dev", "score"), ("bea19-dev", "p"), ("bea19-dev", "r"), ("conll14", "score"), ("conll14", "p"), ("conll14", "r"),
            ("kinds-dev", "score"), ("voice", "score"), ("casual", "score"), ("easy", "false_alarms"), ("easy", "fixed"), ("casual-real-dev", "all"), ("cweb-tune", "score"), ("gmeg-wiki-dev", "score")]
    head = "arm".ljust(16) + "".join(f"{n[:6]}.{k[:5]}".rjust(12) for n, k in cols)
    print(head)
    for arm, v in scores.items():
        cell = lambda n, k: (str(v[n][k] if isinstance(v.get(n), dict) else v[n]) if n in v and (k in v[n] if isinstance(v[n], dict) else k == "score") else "-")
        print(arm.ljust(16) + "".join(cell(n, k).rjust(12) for n, k in cols))
    for arm, x in verdicts.items():
        print(arm, "A", "PASS" if x["A"] else "fail " + ", ".join(k for k, ok in x["A detail"].items() if not ok), "| B", "PASS" if x["B"] else "fail " + ", ".join(k for k, ok in x["B detail"].items() if not ok))
    SWEEP_SCORES.with_name("light-sweep-verdicts.json").write_text(json.dumps(verdicts, indent=1), encoding="utf-8")


def selftest():
    """The gate and the port table: a set's gated labels, the cell counts of the rows against the header, and a browser table that has no desk fp32 column."""
    sentence = ("`ship` exits 1 when a gated set fails. The benchmark sets (BEA, CoNLL, cweb-tune, GMEG) miss by design as built, since their references "
                "never apply the run-on flags; use `ship-noflags` for those.")
    assert sentence in " ".join(__doc__.split()), "the module docstring must say when ship exits 1 and which sets miss by design"
    fake = {"cweb-tune": {"ours": {"score": 40.0, "kind x": 9.0}, "ship": {"score": 40.05, "kind x": 0.0}, "differ": [3, 2000]},
            "casual-real-dev": {"ours": {"changed % all": 24.6, "changed % reddit": 24.3, "changed % twitter": 17.6, "changed % discord": 31.8},
                                "ship": {"changed % all": 24.6, "changed % reddit": 24.1, "changed % twitter": 17.9, "changed % discord": 31.8},
                                "differ": [6, 3000]}}
    assert gate_fails("cweb-tune", {"score": 40.0}, {"score": 40.05}) == [] and gate_fails("cweb-tune", {"score": 40.5}, {"score": 40.0}) == ["score"]
    assert gate_fails("cweb-tune", {"kind x": 9.0}, {"kind x": 0.0}) == [], "a kind label is not gated"
    assert gate_fails("casual-real-dev", fake["casual-real-dev"]["ours"], fake["casual-real-dev"]["ship"]) == ["changed % reddit", "changed % twitter"]
    rows = port_rows(fake)
    desk, browser = md_table("desk", rows), md_table("browser", rows)
    for text in (desk, browser):
        counts = {line.count("|") for line in text.splitlines()}
        assert len(counts) == 1, f"rows and header have different cell counts: {sorted(counts)}"
    assert "desk built app" in desk and "browser built app" in browser and "fp32" not in browser, browser.splitlines()[0]
    kinds = {"kinds-dev": {"ours": {"score": 30.0, "kind missing": 4.0, "kind runon": 2.0}, "ship": {"score": 40.0, "kind missing": 0.0, "kind runon": 0.0},
                           "differ": [5, 400]}}
    info = [r for r in port_rows({**fake, **kinds}) if r[0].startswith("kinds-dev ")]
    assert [r[0] for r in info] == ["kinds-dev score", "kinds-dev kind missing", "kinds-dev kind runon"], info
    assert all("info, not gated" in r[1] for r in info), info
    assert gate_fails("kinds-dev", kinds["kinds-dev"]["ours"], kinds["kinds-dev"]["ship"]) == [], "kinds-dev rows are info, not gated"
    # benchmark scores are made with the spelling-dialect fix off, on the Python side and through the CLI
    import os
    from nitpicky_model import rules_new
    saved_env, saved_rule = os.environ.pop("NITPICKY_RULES", None), rules_new.RULES["spelling_dialect"]
    try:
        scoring_rules()
        assert rules_new.RULES["spelling_dialect"] is False and json.loads(os.environ["NITPICKY_RULES"]) == {"spelling-dialect": False}
        os.environ["NITPICKY_RULES"] = '{"dup": false}'
        scoring_rules()
        assert json.loads(os.environ["NITPICKY_RULES"]) == {"dup": False, "spelling-dialect": False}, "a rule set by hand is kept"
    finally:
        rules_new.RULES["spelling_dialect"] = saved_rule
        os.environ.pop("NITPICKY_RULES")
        if saved_env is not None:
            os.environ["NITPICKY_RULES"] = saved_env
    print("ok")


def scoring_rules():
    """The scoring runs are made with the spelling-dialect fix off (the app default is on): in Python, and in the CLI through NITPICKY_RULES."""
    import os
    from nitpicky_model import rules_new
    rules_new.for_scoring()
    os.environ["NITPICKY_RULES"] = json.dumps({**json.loads(os.environ.get("NITPICKY_RULES", "{}")), "spelling-dialect": False})


def report():
    for bench in SETS:
        src = texts(bench)
        py = json.loads(out_path(bench, "python").read_text(encoding="utf-8"))
        changed = lambda outs: 100 * sum(norm(o) != norm(s) for o, s in zip(outs, src)) / len(src)
        line = f"{bench} ({len(src)} texts): Python changes {changed(py):.1f}%"
        for tier in TIERS:
            if not out_path(bench, tier).exists():
                continue
            got = json.loads(out_path(bench, tier).read_text(encoding="utf-8"))
            off = [k for k, (a, b) in enumerate(zip(py, got)) if norm(a) != norm(b)]
            line += f"; {tier} changes {changed(got):.1f}%, differs from Python on {len(off)}"
            for k in off[:8]:
                print(f"  [{bench} {tier} {k}] {src[k][:150]!r}\n      Python {py[k][:150]!r}\n      {tier:<6} {got[k][:150]!r}")
        print(line)


if __name__ == "__main__":
    scoring_rules()
    {"python": lambda: python(sys.argv[2]), "cli": lambda: cli(sys.argv[2], sys.argv[3]), "report": report, "selftest": selftest, "light": light, "light-ship": light_ship, "light-sweep": lambda: light_sweep(int(sys.argv[2]) if len(sys.argv) > 2 else 4), "light-sweep-report": light_sweep_report,
     "light2": lambda: (light2_run(sys.argv[2]) if sys.argv[2] in LIGHT2_ARMS else light2_report()),
     "ship-noflags": lambda: ship_noflags(sys.argv[2], fp32="--fp32" in sys.argv),
     "ship": lambda: sys.exit(1 if ship(sys.argv[2], (sys.argv[3].split(",") if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else
                                          ("dev", "casual-real-dev", "kinds-dev", "bea19-dev", "conll14", "cweb-tune", "gmeg-wiki-dev", "voice", "casual", "easy")),
                          workers=int(next((a[10:] for a in sys.argv if a.startswith("--workers=")), 2)),
                          chunk=int(next((a[8:] for a in sys.argv if a.startswith("--chunk=")), 400))) else 0)}[sys.argv[1]]()
