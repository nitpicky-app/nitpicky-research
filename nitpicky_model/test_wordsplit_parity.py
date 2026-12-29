"""extension/word-split.js must split text into the same words, at the same positions, as the tagger's spaCy tokenizer.

Every benchmark's input sentences, the easy-mistakes test and 3,000 Stack Exchange sentences (casual web writing). Run
nitpicky_model.export_tokenizer first if spaCy's rules change.

uv run --extra models python -m nitpicky_model.test_wordsplit_parity [--rust]

--rust checks the native engine (desktop/engine-cli, built by nitpicky_model.rust_engine) instead of the JavaScript.
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from nitpicky_eval.__main__ import read_lines
from nitpicky_eval.grammar import annotator
from nitpicky_model import rust_engine

SCRIPT = """
const fs = require("fs");
require(process.argv[2] + "/word-split.js");
const W = globalThis.NitpickyWordSplit;
W.load(JSON.parse(fs.readFileSync(process.argv[2] + "/tokenizer-rules.json", "utf8")));
const texts = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
// JavaScript counts positions in UTF-16 units and Python in characters; compare in characters (they differ after an emoji).
const chars = (t, i) => Array.from(t.slice(0, i)).length;
fs.writeFileSync(process.argv[4], JSON.stringify(texts.map((t) => W.words(t).map(([w, s, e]) => [w, chars(t, s), chars(t, e)]))));
"""


def main():
    rust = "--rust" in sys.argv
    name = "Rust" if rust else "JS"
    texts = []
    for bench in ("cweb-tune", "gmeg-wiki-dev", "conll14", "bea19-dev", "cweb-test", "gmeg-wiki", "voice", "casual"):
        texts += read_lines(Path(f"runs/gector-ft-debertabase-g8-e1.{bench}.filtered.input.txt"))  # each set's input as scored
    texts += [r[k] for r in map(json.loads, Path("eval_sets/easy_mistakes.jsonl").read_text(encoding="utf-8").splitlines()) for k in ("wrong", "right")]
    stack = [json.loads(line)["input"] for line in Path("data/stack-edits.jsonl").read_text(encoding="utf-8").splitlines()]
    texts += random.Random(3).sample(stack, 3_000)
    texts.append("Café 😀 naïve.\r\nNext line.")  # emoji, a combining-style accent and CRLF
    nlp = annotator().nlp
    want = [[[t.text, t.idx, t.idx + len(t.text)] for t in nlp.tokenizer(x) if not t.is_space] for x in texts]
    with tempfile.TemporaryDirectory() as d:
        src, got = Path(d) / "texts.json", Path(d) / "got.json"
        src.write_text(json.dumps(texts), encoding="utf-8")
        (Path(d) / "run.js").write_text(SCRIPT, encoding="utf-8")
        if rust:
            rust_engine.run("wordsplit", str(Path("extension/public/tokenizer-rules.json").resolve()), str(src), str(got))
        else:
            subprocess.run(["node", str(Path(d) / "run.js"), str(Path("extension/public").resolve()), str(src), str(got)], check=True)
        result = json.loads(got.read_text(encoding="utf-8"))
    bad = [(x, w, g) for x, w, g in zip(texts, want, result) if w != g]
    print(f"word splitting: {len(texts) - len(bad)} of {len(texts)} sentences identical ({len(bad) / len(texts):.2%} differ)")
    for x, w, g in bad[:8]:
        ws, gs = [t[0] for t in w], [t[0] for t in g]
        k = next((i for i, (a, b) in enumerate(zip(ws, gs)) if a != b), min(len(ws), len(gs)))
        print(f"  {x[:90]!r}\n     spaCy: {ws[max(0, k - 2):k + 3]}\n     {name}:    {gs[max(0, k - 2):k + 3]}")
    assert len(bad) <= 0.001 * len(texts), "more than 1 sentence in 1,000 differs"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
