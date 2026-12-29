"""extension/bpe.js must turn words into the same model input as Hugging Face's tokenizer does for the tagger.

The words of 20,000+ real sentences (as nitpicky_model/test_wordsplit_parity.py collects them), with "$START" first, at the 80 and
128 piece limits: input ids and each piece's word must be identical.

uv run --extra models python -m nitpicky_model.test_bpe_parity [--rust]

--rust checks the native engine (desktop/engine-cli, built by nitpicky_model.rust_engine) instead of the JavaScript.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from nitpicky_eval.__main__ import read_lines
from nitpicky_eval.grammar import annotator
from nitpicky_model import rust_engine

MODEL = Path("data/job-gector/out/debertabase-g8-best")
SCRIPT = """
const fs = require("fs");
require(process.argv[2] + "/bpe.js");
const B = globalThis.NitpickyBPE;
B.load(JSON.parse(fs.readFileSync(process.argv[3], "utf8")));
const cases = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));
fs.writeFileSync(process.argv[5], JSON.stringify(cases.map(([words, n]) => B.encode(words, n))));
"""


def main():
    rust = "--rust" in sys.argv
    name = "Rust" if rust else "JS"
    from transformers import AutoTokenizer
    texts = []
    for bench in ("cweb-tune", "gmeg-wiki-dev", "conll14", "bea19-dev", "cweb-test", "gmeg-wiki", "voice", "casual"):
        texts += read_lines(Path(f"runs/gector-ft-debertabase-g8-e1.{bench}.filtered.input.txt"))
    texts += [r[k] for r in map(json.loads, Path("eval_sets/easy_mistakes.jsonl").read_text(encoding="utf-8").splitlines()) for k in ("wrong", "right")]
    nlp = annotator().nlp
    cases = [(["$START"] + [t.text for t in nlp.tokenizer(x) if not t.is_space], n) for x in texts for n in (80, 128)]
    tok = AutoTokenizer.from_pretrained(MODEL)
    want = []
    for words, n in cases:
        enc = tok([words], is_split_into_words=True, truncation=True, max_length=n, add_special_tokens=True)
        want.append({"ids": enc["input_ids"][0], "owners": enc.word_ids(0)})
    with tempfile.TemporaryDirectory() as d:
        src, got = Path(d) / "cases.json", Path(d) / "got.json"
        src.write_text(json.dumps(cases), encoding="utf-8")
        (Path(d) / "run.js").write_text(SCRIPT, encoding="utf-8")
        if rust:
            rust_engine.run("bpe", str((MODEL / "tokenizer.json").resolve()), str(src), str(got))
        else:
            subprocess.run(["node", str(Path(d) / "run.js"), str(Path("extension/public").resolve()), str((MODEL / "tokenizer.json").resolve()), str(src), str(got)],
                           check=True)
        result = json.loads(got.read_text(encoding="utf-8"))
    bad = [(c, w, g) for c, w, g in zip(cases, want, result) if w != g]
    print(f"model input: {len(cases) - len(bad)} of {len(cases)} identical")
    for (words, n), w, g in bad[:5]:
        k = next((i for i, (a, b) in enumerate(zip(w["ids"], g["ids"])) if a != b), None)
        print(f"  limit {n}: {' '.join(words)[:80]!r}\n     HF {w['ids'][max(0, (k or 0) - 2):(k or 0) + 4]}  {name} {g['ids'][max(0, (k or 0) - 2):(k or 0) + 4]}")
    assert not bad
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
