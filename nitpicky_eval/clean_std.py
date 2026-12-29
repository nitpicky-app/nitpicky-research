"""A clean Standard put into the desktop app's own folder layout and scored through the release engine on the selection
sets only (realec-dev, everyday dev, casual-real dev, fiction, casual, must-fix). No W&I, CWEB or GMEG here.

A folder is today's app folder with hard links, the clean main and easy taggers exported in (both share one label list, the main's config.json),
and only the named heads: today's heads read SE2's encoder, so a clean main needs its own. The slip detector and the typo table are the clean ones
(PARTS, built by `parts`); the masked-word model and the gap detector have no non-commercial data and stay.

    PYTHONUTF8=1 uv run --no-sync --extra models python -m nitpicky_eval.clean_std make <name> <main checkpoint> <easy checkpoint> [heads folder]
    PYTHONUTF8=1 uv run --no-sync --extra models python -m nitpicky_eval.clean_std parts              (the clean slip detector and typo table)
    PYTHONUTF8=1 uv run --no-sync --extra models python -m nitpicky_eval.clean_std control            (today's Standard without its three heads, and that with PARTS)
    PYTHONUTF8=1 uv run --no-sync --extra models python -m nitpicky_eval.clean_std score <name|today>[@keep,minerr] [sets]      (@: the taggers' two cutoffs, the app's are 0,0.6)
    PYTHONUTF8=1 uv run --no-sync --extra models python -m nitpicky_eval.clean_std large <name> <clean Standard folder> <DeBERTa-large checkpoint>   (a clean Thorough)
    A folder with large/ is scored in thorough mode; "today-thorough" is today's.
"""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from . import light_bea_test as lb

TODAY, ROOT, OUT = lb.APP, Path("data/onnx/clean"), Path("runs/clean-standard.json")
HEADS = ("head-soundalike.json", "head-punct.json", "head-possessive.json")
OURS = ("config.json", "model.onnx", "model.fp16.onnx", "easy.onnx", "easy.fp16.onnx")  # what a clean folder must not take from today's
PARTS = ("detector.f16.onnx", "spelling.json")
SETS = ("dev", "voice", "casual", "casual-real-dev", "realec-dev")


def link_rest(folder, skip):
    folder.mkdir(parents=True, exist_ok=True)
    for f in TODAY.iterdir():
        if f.is_file() and f.name not in skip and not (folder / f.name).exists():
            os.link(f, folder / f.name)


def parts():
    from nitpicky_model.export_gap import export
    folder = ROOT / "parts"
    export(folder, Path("data/clean/realword/head"), "detector")
    (folder / "detector.onnx").unlink()
    doc = json.loads((TODAY / "spelling.json").read_text(encoding="utf-8"))
    table = json.loads(Path("data/clean/spell_channel.json").read_text(encoding="utf-8"))
    doc["channel"] = {k: table[k] for k in doc["channel"]}
    (folder / "spelling.json").write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")


def link_parts(folder):
    for f in PARTS:
        (folder / f).unlink(missing_ok=True)  # the link only, never today's file
        os.link(ROOT / "parts" / f, folder / f)


def make(name, main, easy, heads=None):
    from nitpicky_model.onnx_export import export
    folder = ROOT / name
    link_rest(folder, OURS + HEADS + PARTS)
    link_parts(folder)
    labels = [json.loads((Path(p) / "config.json").read_text(encoding="utf-8"))["label2id"] for p in (main, easy)]
    assert labels[0] == labels[1], "the easy tagger has another label list"
    for path, target in ((main, "model.onnx"), (easy, "easy.onnx")):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            export(Path(path), Path(tmp), hidden=True)
            os.replace(Path(tmp) / "model.onnx", folder / target)
            if target == "model.onnx":
                shutil.copy(Path(tmp) / "config.json", folder / "config.json")
    for h in HEADS if heads else ():
        shutil.copy(Path(heads) / h, folder / h)
    print("made", folder, sorted(f.name for f in folder.iterdir()))


def large(name, standard, checkpoint):
    """A clean Thorough: a clean Standard's files (links) and the large tagger in large/."""
    from nitpicky_model.onnx_export import export
    folder = ROOT / name
    (folder / "large").mkdir(parents=True)
    for f in (ROOT / standard).iterdir():
        if f.is_file() and f.name != ".made":
            os.link(f, folder / f.name)
    export(Path(checkpoint), folder / "large", hidden=True)
    print("made", folder, sorted(f.name for f in (folder / "large").iterdir()))


def place(folder):
    """(tier, model folder) of a name given to score."""
    if folder in ("today", "today-thorough"):
        return "thorough" if folder != "today" else "standard", TODAY
    return "thorough" if (ROOT / folder / "large").is_dir() else "standard", ROOT / folder


def control():
    link_rest(ROOT / "today-noheads", HEADS)
    link_rest(ROOT / "today-parts", HEADS + PARTS)
    link_parts(ROOT / "today-parts")


def texts_of(name):
    if name == "mustfix":  # everyday dev's marked sentences come from "dev"; only REALEC's need a run
        from .mustfix import marked
        return [r["text"] for r in marked() if r["set"] != "everyday-dev"]
    from .__main__ import read_lines
    from .clean_bars import inputs
    from .easy_merge import BASE
    from .pf import rows_of
    if name == "realec-dev":
        return inputs()
    if name in ("voice", "casual"):
        return read_lines(Path(f"runs/{BASE}.{name}.filtered.input.txt"))
    return [r["text"] for r in rows_of(name)]


def score(name, sets=SETS):
    from .clean_bars import realec_score
    from .mustfix import marked, recall
    from .pf import score as pf_score
    from .port_compare import scoring_rules
    scoring_rules()
    folder, _, dials = name.partition("@")
    tier, lb.APP = place(folder)
    if dials:
        os.environ["NITPICKY_TAGGER_DIALS"] = dials  # the CLI processes app_run starts inherit it
    name = name.replace(",", "_")  # in cache file names
    got = {}
    for bench in sets:
        t0, texts = time.time(), texts_of(bench)
        outs = got[bench] = lb.app_run(tier, f"{name}-{bench}", texts)
        if bench == "mustfix":
            continue
        line = realec_score(outs) if bench == "realec-dev" else pf_score(bench, list(zip(texts, texts)), outs, {})
        save(name, bench, line)
        print(name, bench, json.dumps(line), f"({time.time() - t0:.0f} s)", flush=True)
    if "dev" in got and ("realec-dev" in got or "mustfix" in got):
        realec = got.get("realec-dev") or dict(zip([r["id"] for r in marked() if r["set"] != "everyday-dev"], got["mustfix"]))
        line = recall(got["dev"], realec)
        save(name, "mustfix", line)
        print(name, "mustfix", json.dumps(line), flush=True)


def save(name, bench, line):
    all_ = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    all_.setdefault(name, {})[bench] = line
    OUT.write_text(json.dumps(all_, indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd == "score":
        score(rest[0], tuple(rest[1].split(",")) if rest[1:] else SETS)
    else:
        {"make": make, "control": control, "parts": parts, "large": large}[cmd](*rest)
