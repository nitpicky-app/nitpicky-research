"""Freeze the tiers before held-out scoring: every model, head, data file and the code that makes
up the default and thorough tiers, with SHA-256 hashes and the git commit, in runs/frozen-<name>.json. Score held-out sets only on a
frozen version; `--check` confirms nothing has changed since.

uv run python -m nitpicky_eval.freeze g20 --thorough data/job-gector/out/debertalarge-g22-best
uv run python -m nitpicky_eval.freeze g20 --check
uv run python -m nitpicky_eval.freeze g24 --thorough data/job-gector/out/debertalarge-g22-best --easy data/job-gector/out/debertabase-g24-web3hg-best
(G24: both tiers again, plus each with the G24 easy model and easy_merge.WEAK_KINDS on, for blind v4)
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from nitpicky_model import spell

SHARED = ["data/job-gector/out/debertabase-g8-easybig-best/model.safetensors", "data/gector/verb-form-vocab.txt",
          "data/soundalike/head/head.pt", "data/soundalike/head/head.json", "data/punct/head/head.pt", "data/punct/head/head.json",
          "data/possessive/head/head.pt", "data/possessive/head/head.json",
          "nitpicky_eval/easy_merge.py", "nitpicky_model/edits.py", "nitpicky_model/tagger.py", "nitpicky_model/soundalike.py",
          "nitpicky_model/possessive.py", "nitpicky_model/punct_head.py", "nitpicky_model/runons.py", "nitpicky_model/spell.py",
          "nitpicky_data/possessive.py", "nitpicky_eval/tier_bea_test.py",
          # the code that builds the blind tiers (I6)
          "nitpicky_eval/g20.py", "nitpicky_eval/v5_rates.py", "nitpicky_eval/switch.py", "nitpicky_eval/hardtest.py", "nitpicky_eval/soundalike_eval.py",
          # the extension's copy of the same tier
          "data/onnx/browser2-heads/model.fp16.onnx", "data/onnx/browser2-heads/easy.fp16.onnx", "data/onnx/browser2-heads/head-soundalike.json",
          "data/onnx/browser2-heads/head-punct.json", "data/onnx/browser2-heads/head-possessive.json", "data/onnx/browser2-heads/spelling.json",
          "extension/public/grammar-engine.js", "extension/public/heads.js", "extension/public/spell.js", "extension/public/runons.js", "extension/public/llm-engine.js",
          "extension/public/rules.js", "extension/public/rules.json", "nitpicky_model/rules.py",  # the rule switches (Customize rules)
          "extension/public/tagger-engine.js", "extension/public/tagger-core.js"]
SETTINGS = {"keep_confidence": 0.0, "min_error_prob": 0.6, "iterations": 5, "easy_max_length": 128, "comma_model": None,
            "spelling": True, "runon": True, "possessive": True, "flag_min": 0.6}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(thorough, easy=()):
    files = SHARED + [f"{e}/model.safetensors" for e in easy] + ["data/job-gector/out/debertabase-g8-best/model.safetensors", f"{thorough}/model.safetensors"]
    files += [str(spell.find(n)) for n in spell.FILES]
    onnx = Path("data/onnx") / ("large-g22" if thorough.endswith("debertalarge-g22-best") else Path(thorough).name) / "model.fp16.onnx"
    if onnx.exists():
        files.append(str(onnx))
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    tiers = {"default": {"main": "data/job-gector/out/debertabase-g8-best", "voice_guard": False, **SETTINGS},
             "thorough": {"main": thorough, "voice_guard": True, **SETTINGS}}
    for e in easy:
        tag = Path(e).name.split("-")[1]  # debertabase-g25-web3hg25-best -> g25
        tiers |= {f"{k}+{tag}": {**v, "easy": e, "weak_kinds": True} for k, v in [("default", tiers["default"]), ("thorough", tiers["thorough"])]}
    return {"commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), "uncommitted_changes": bool(dirty),
            "tiers": tiers,
            "files": {f: sha(f) for f in sorted(set(files))}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name")
    ap.add_argument("--thorough", help="the thorough tier's main model folder (chosen on the tuning sets only)")
    ap.add_argument("--easy", nargs="*", default=[], help="candidate easy models, each frozen as extra tiers with the widened kinds (G24, G25)")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    path = Path("runs") / f"frozen-{args.name}.json"
    if args.check:
        frozen = json.loads(path.read_text(encoding="utf-8"))
        changed = [f for f, h in frozen["files"].items() if not Path(f).exists() or sha(f) != h]
        print(f"{path}: {'UNCHANGED' if not changed else 'CHANGED: ' + ', '.join(changed)}")
        raise SystemExit(1 if changed else 0)
    doc = manifest(args.thorough, args.easy)
    if doc["uncommitted_changes"]:
        raise SystemExit("Commit first: the manifest records the commit the tiers come from.")
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"{path}: {len(doc['files'])} files at {doc['commit'][:7]}")


if __name__ == "__main__":
    main()
