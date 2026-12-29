"""A clean Light (a clean Standard's main tagger and the clean easy tagger, both int8) through the release engine's browser tier,
on the selection sets only. "today" is the shipped folder through the same run, so the two compare.

A folder takes the fp32 graphs of data/onnx/clean/<standard> (clean_std make), today's Light tokenizer and verb list, and Light's own spelling
settings with the clean typo table. No heads: today's read G8's encoder. The easy tagger's wide gate is on, as in today's Light.

    PYTHONUTF8=1 uv run --no-sync --extra models python -m nitpicky_eval.clean_light make <name> <standard folder name> [easy checkpoint]
    PYTHONUTF8=1 uv run --no-sync --extra models python -m nitpicky_eval.clean_light score <name|today>[@keep,minerr] [sets]
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

TODAY, ROOT, OUT = Path("data/onnx/light-lre1-ship"), Path("data/onnx/clean-light"), Path("runs/clean-light.json")
STANDARD = Path("data/onnx/clean")
SETS = ("dev", "voice", "casual", "mustfix", "casual-real-dev", "realec-dev")


def int8(source, name, target):
    """One int8 graph made from an fp32 one, in a scratch folder."""
    from nitpicky_model.onnx_export import quantize
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        os.link(source, Path(tmp) / "model.onnx")
        quantize(Path(tmp))
        os.replace(Path(tmp) / name, target)


def spelling(light, table):
    """Light's spelling file with the clean typo table in place of today's: every other setting is Light's own."""
    return {**light, "channel": {k: table[k] for k in light["channel"]}}


def make(name, standard, easy=None):
    folder, src = ROOT / name, STANDARD / standard
    folder.mkdir(parents=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "verb-form-vocab.txt"):
        os.link(TODAY / f, folder / f)
    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    (folder / "config.json").write_text(json.dumps({**config, "easy_wide": True}), encoding="utf-8")
    read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    (folder / "spelling.json").write_text(json.dumps(spelling(read(TODAY / "spelling.json"), read("data/clean/spell_channel.json")), separators=(",", ":")),
                                          encoding="utf-8")
    int8(src / "model.onnx", "model.int8-heads.onnx", folder / "model.int8-heads.onnx")
    if easy:  # another easy tagger than the Standard folder's
        from nitpicky_model.onnx_export import export
        assert read(Path(easy) / "config.json")["label2id"] == config["label2id"], "the easy tagger has another label list"
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            export(Path(easy), Path(tmp), hidden=True)
            int8(Path(tmp) / "model.onnx", "model.int8.onnx", folder / "easy.int8.onnx")
    else:
        int8(src / "easy.onnx", "model.int8.onnx", folder / "easy.int8.onnx")
    print("made", folder, {f.name: f.stat().st_size >> 20 for f in folder.iterdir()})


def score(name, sets=SETS):
    from . import port_compare as pc
    from .clean_bars import realec_score
    from .clean_std import texts_of
    from .mustfix import marked, recall
    from .pf import score as pf_score
    pc.scoring_rules()
    folder, _, dials = name.partition("@")
    arm = "clean-light-" + name.replace(",", "_")
    pc.SWEEP_ARMS[arm] = {"folder": str(TODAY if folder == "today" else ROOT / folder), **({"dials": dials} if dials else {})}
    got = {}

    def save(bench, line):
        all_ = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
        all_.setdefault(name.replace(",", "_"), {})[bench] = line
        OUT.write_text(json.dumps(all_, indent=1), encoding="utf-8")
        print(name, bench, json.dumps(line), flush=True)

    for bench in sets:
        texts = texts_of(bench)
        pc.light2_run("light", [bench], texts_of=lambda _: texts, variant=arm)
        outs = got[bench] = json.loads(Path(f"runs/port-light2.{arm}.{bench}.json").read_text(encoding="utf-8"))["noflags"]
        assert len(outs) == len(texts)
        if bench != "mustfix":
            save(bench, realec_score(outs) if bench == "realec-dev" else pf_score(bench, list(zip(texts, texts)), outs, {}))
    if {"dev", "mustfix"} <= set(got):
        save("mustfix", recall(got["dev"], dict(zip([r["id"] for r in marked() if r["set"] != "everyday-dev"], got["mustfix"]))))


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd == "score":
        score(rest[0], tuple(rest[1].split(",")) if rest[1:] else SETS)
    else:
        make(*rest)
