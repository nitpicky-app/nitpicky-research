"""End to end: the extension's browser engine (extension/tagger-engine.js with word-split.js, bpe.js and tagger-core.js, running the
ONNX model in onnxruntime-web's WebAssembly build under Node) must give the same edits as nitpicky_model/tagger.py running the same
ONNX file with onnxruntime in Python.

Needs onnxruntime-web installed under the folder given by --node (it holds node_modules/onnxruntime-web). --rust checks the native
engine instead (desktop/engine's Tagger, through the test CLI's `engine` subcommand, built by nitpicky_model.rust_engine).

uv run --extra models python -m nitpicky_model.test_engine_parity --node <folder with node_modules/onnxruntime-web>
uv run --extra models python -m nitpicky_model.test_engine_parity --rust
uv run --extra models python -m nitpicky_model.test_engine_parity --rust --model data/job-gector/out/debertabase-se2-best --onnx data/onnx/se2-heads/model.onnx
                                                                    (SE2, the Standard tagger; its fp16 export is model.fp16.onnx in the same folder)
"""
import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path

from nitpicky_eval.__main__ import read_lines
from nitpicky_eval.baselines import BENCHMARKS

from . import rust_engine
from .tagger import Tagger

MODEL = Path("data/job-gector/out/debertabase-g8-best")
ONNX = Path("data/onnx/browser2/model.int8.onnx")
VERBS = Path("data/gector/verb-form-vocab.txt")
# Over 80 word pieces, so the model reads only its start (pieces past the limit are cut, their words kept); errors on both sides of the cut.
LONG = ("When we arrived at the station yesterday morning their was nobody waiting for us on the platform, so we decided to walk "
        "into town ourself even though it were raining heavily and none of us had brought an umbrella or a coat, and by the time we "
        "reached the hotel we was soaked to the skin and the receptionist, who had been expecting us since the early afternoon, told "
        "us that our rooms was not ready yet because the cleaners has been delayed by a problem with the lift on the third floor.")
SCRIPT = """
import * as ort from "onnxruntime-web";
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const [ext, modelDir, onnx, verbs, cases, out] = process.argv.slice(2);
for (const f of ["ai-tells.js", "rules.js", "rules-new.js", "llm-engine.js", "writing-tools.js", "tagger-core.js", "word-split.js", "bpe.js", "tagger-engine.js"])
  await import(pathToFileURL(ext + "/" + f).href);
globalThis.NitpickyWordSplit.load(JSON.parse(readFileSync(ext + "/tokenizer-rules.json", "utf8")));
globalThis.NitpickyBPE.load(JSON.parse(readFileSync(modelDir + "/tokenizer.json", "utf8")));
ort.env.wasm.numThreads = 4;
const session = await ort.InferenceSession.create(readFileSync(onnx), { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
const engine = globalThis.NitpickyTaggerEngine.create({ ort, session, config: JSON.parse(readFileSync(modelDir + "/config.json", "utf8")),
  decode: globalThis.NitpickyTagger.verbDecoder(readFileSync(verbs, "utf8")) });
const texts = JSON.parse(readFileSync(cases, "utf8"));
const t0 = performance.now();
const edits = await engine.correct(texts);
writeFileSync(out, JSON.stringify({ edits, seconds: (performance.now() - t0) / 1000 / texts.length }));
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--node", help="folder with node_modules/onnxruntime-web")
    ap.add_argument("--rust", action="store_true", help="check the native Rust engine instead of the JavaScript one")
    ap.add_argument("--model", default=str(MODEL), help="the checkpoint folder (config, tokenizer) the export came from; default G8's")
    ap.add_argument("--onnx", default=str(ONNX), help="which export to compare (fp32 shows the logic; int8 kernels differ by build)")
    args = ap.parse_args()
    if not args.rust and not args.node:
        ap.error("--node is required unless --rust is given")
    rng, model = random.Random(9), Path(args.model)
    texts = rng.sample(read_lines(Path(BENCHMARKS["cweb-tune"]).with_suffix(".raw.txt")), 200)
    texts += rng.sample(read_lines(Path(BENCHMARKS["gmeg-wiki-dev"]).with_suffix(".raw.txt")), 100)
    texts += [r[k] for r in map(json.loads, Path("eval_sets/easy_mistakes.jsonl").read_text(encoding="utf-8").splitlines()) for k in ("wrong", "right")]
    texts.append(LONG)
    onnx = Path(args.onnx)
    tagger = Tagger(str(model), str(VERBS), onnx=str(onnx))
    pieces = len(tagger.tok([["$START"] + [w for w, _, _ in tagger.words(LONG)]], is_split_into_words=True)["input_ids"][0])
    assert pieces > 80, f"the long case has only {pieces} pieces"
    want = tagger.correct(texts)
    if args.rust:
        with tempfile.TemporaryDirectory() as d:
            cases, out = Path(d) / "engine_cases.json", Path(d) / "engine_out.json"
            cases.write_text(json.dumps(texts), encoding="utf-8")
            rust_engine.run("engine", str(model.resolve()), str(onnx.resolve()), str(VERBS.resolve()), str(cases), str(out))
            result = json.loads(out.read_text(encoding="utf-8"))
    else:
        folder = Path(args.node)
        (folder / "engine_parity.mjs").write_text(SCRIPT, encoding="utf-8")
        (folder / "engine_cases.json").write_text(json.dumps(texts), encoding="utf-8")
        subprocess.run(["node", str(folder / "engine_parity.mjs"), str(Path("extension/public").resolve()), str(model.resolve()), str(onnx.resolve()),
                        str(VERBS.resolve()), str(folder / "engine_cases.json"), str(folder / "engine_out.json")], check=True)
        result = json.loads((folder / "engine_out.json").read_text(encoding="utf-8"))
    norm = lambda edits: sorted((e["start"], e["end"], e["replacement"]) for e in edits)
    bad = [(t, w, g) for t, w, g in zip(texts, want, result["edits"]) if norm(w) != norm(g)]
    print(f"{'native' if args.rust else 'browser'} engine: {len(texts) - len(bad)} of {len(texts)} sentences give identical edits "
          f"({sum(bool(w) for w in want)} with edits); {result['seconds']:.3f} s a sentence in {'Rust' if args.rust else 'Node'}")
    print(f"long case ({pieces} pieces): Python {norm(want[-1])}, engine {'identical' if norm(want[-1]) == norm(result['edits'][-1]) else 'DIFFERS'}")
    for t, w, g in bad[:5]:
        print(f"  {t[:80]!r}\n     Python {norm(w)}\n     {'Rust' if args.rust else 'JS  '}   {norm(g)}")
    assert len(bad) <= 0.01 * len(texts), "more than 1 in 100 differs"
    assert norm(want[-1]) == norm(result["edits"][-1]), "the long case differs"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
