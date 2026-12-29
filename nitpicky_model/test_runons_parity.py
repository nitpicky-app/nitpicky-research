"""The extension's run-on fixer (extension/runons.js with bpe.js, onnxruntime-web WebAssembly under Node) must give the same fixes and
flags as nitpicky_model/runons.py on the same ONNX file. Cases: every tuning-set output with a 25+ word stretch and
the easy test.

uv run --extra models python -m nitpicky_model.test_runons_parity --node <folder with node_modules/onnxruntime-web> [--onnx ...]
uv run --extra models python -m nitpicky_model.test_runons_parity --rust [--onnx ...]

--rust checks the native engine instead (desktop/engine's runons.rs with its RoBERTa ONNX scorer, through the test CLI's `runons`
subcommand, built by nitpicky_model.rust_engine).
"""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from nitpicky_eval.__main__ import read_lines

from . import rust_engine
from .runons import LONG, RunOns
from .runons_export import OUT, onnx_scorer

SCRIPT = """
import * as ort from "onnxruntime-web";
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const [ext, modelDir, onnx, cases, out] = process.argv.slice(2);
for (const f of ["rules.js", "bpe.js", "runons.js"]) await import(pathToFileURL(ext + "/" + f).href);
const bpe = globalThis.NitpickyBPE.create();
bpe.load(JSON.parse(readFileSync(modelDir + "/tokenizer.json", "utf8")));
ort.env.wasm.numThreads = 4;
const session = await ort.InferenceSession.create(readFileSync(onnx), { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
const fixer = globalThis.NitpickyRunOns.create({ ort, session, bpe });
const texts = JSON.parse(readFileSync(cases, "utf8")), results = [];
const t0 = performance.now();
for (const t of texts) results.push(await fixer.fix(t));
writeFileSync(out, JSON.stringify({ results, seconds: (performance.now() - t0) / 1000 / texts.length }));
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--node", help="folder with node_modules/onnxruntime-web")
    ap.add_argument("--rust", action="store_true", help="check the native Rust engine instead of the JavaScript one")
    ap.add_argument("--onnx", default=str(OUT / "model.onnx"))
    args = ap.parse_args()
    if not args.rust and not args.node:
        ap.error("--node is required unless --rust is given")
    texts = [r["wrong"] for r in map(json.loads, Path("eval_sets/easy_mistakes.jsonl").read_text(encoding="utf-8").splitlines())]
    for bench in ("cweb-tune", "gmeg-wiki-dev", "voice", "casual"):
        texts += read_lines(Path(f"runs/gector-ft-debertabase-g8-e1.{bench}.filtered.txt"))
    texts = [t for t in texts if max(len(s.split()) for s in re.split(r"[,.;:!?]", t)) >= LONG]
    torch_fixer = RunOns()
    fixer = RunOns(scorer=onnx_scorer(Path(args.onnx), torch_fixer.tok))
    want = [{"text": fixer.fix(t), "flags": list(fixer.flags)} for t in texts]
    if args.rust:
        with tempfile.TemporaryDirectory() as d:
            cases, out = Path(d) / "runons_cases.json", Path(d) / "runons_out.json"
            cases.write_text(json.dumps(texts), encoding="utf-8")
            rust_engine.run("runons", str(OUT.resolve()), str(Path(args.onnx).resolve()), str(cases), str(out))
            got = json.loads(out.read_text(encoding="utf-8"))
    else:
        folder = Path(args.node)
        (folder / "runons_parity.mjs").write_text(SCRIPT, encoding="utf-8")
        (folder / "runons_cases.json").write_text(json.dumps(texts), encoding="utf-8")
        subprocess.run(["node", str(folder / "runons_parity.mjs"), str(Path("extension/public").resolve()), str(OUT.resolve()), str(Path(args.onnx).resolve()),
                        str(folder / "runons_cases.json"), str(folder / "runons_out.json")], check=True)
        got = json.loads((folder / "runons_out.json").read_text(encoding="utf-8"))
    side = "Rust" if args.rust else "js"
    same = sum(g == w for g, w in zip(got["results"], want))
    for g, w, t in zip(got["results"], want, texts):
        if g != w:
            print("DIFF", t[:120], "\n  py", w, f"\n  {side}", g)
            break
    print(f"{same}/{len(texts)} identical (fixes and flags); {'Rust' if args.rust else 'browser'} {got['seconds']:.3f} s a sentence")
    assert same == len(texts)


if __name__ == "__main__":
    main()
