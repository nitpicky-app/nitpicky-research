"""The extension's extension/tagger-core.js must apply labels and map edits exactly as nitpicky_model/tagger.py does.

1. Edit mapping: the browser model corrects real sentences (cweb-tune, gmeg-wiki-dev, the easy-mistakes test); each final word list
   goes through edits_between in Python and editsBetween in JavaScript, and the edits must be identical.
2. Label application: random label sequences drawn from the model's own 5,000 labels (verb forms and merges included) over real
   word lists, applied in both languages with the same verb dictionary; the words must be identical.

uv run --extra models python -m nitpicky_model.test_tagger_parity [--rust]

--rust checks the native engine (desktop/engine-cli, built by nitpicky_model.rust_engine) instead of the JavaScript.
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from nitpicky_eval.__main__ import read_lines
from nitpicky_eval.baselines import BENCHMARKS
from nitpicky_model import rust_engine

from .tagger import Tagger, apply_labels, edits_between

MODEL = "data/job-gector/out/debertabase-g8-best"
VERBS = "data/gector/verb-form-vocab.txt"
EXT = Path("extension/public")
SCRIPT = """
const fs = require("fs");
for (const f of ["ai-tells.js", "rules.js", "rules-new.js", "llm-engine.js", "writing-tools.js", "tagger-core.js"]) require(process.argv[2] + "/" + f);
const T = globalThis.NitpickyTagger;
const cases = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const decode = T.verbDecoder(fs.readFileSync(process.argv[4], "utf8"));
const out = {
  edits: cases.edits.map(([source, words, final]) => T.editsBetween(source, words, final)),
  labels: cases.labels.map(([tokens, labels]) => T.applyLabels(tokens, labels, decode).map(([t]) => t)),
};
fs.writeFileSync(process.argv[5], JSON.stringify(out));
"""


def final_words(tagger, texts, iterations=5):
    """Tagger.correct's loop, keeping each sentence's final word list instead of its edits."""
    states = [[("$START", None)] + [(w[0], k) for k, w in enumerate(tagger.words(t))] for t in texts]
    active = list(range(len(states)))
    for _ in range(iterations):
        still = []
        for s in range(0, len(active), 32):
            chunk = active[s:s + 32]
            for k, labels in zip(chunk, tagger.tag([[t for t, _ in states[k]] for k in chunk], 0.0, 0.6, lambda label: 0.0)):
                new = apply_labels(states[k], labels, tagger.transform)
                if [t for t, _ in new] != [t for t, _ in states[k]]:
                    still.append(k)
                states[k] = new
        active = still
    return [[t for t, _ in st if t != "$START"] for st in states]


def main():
    rust = "--rust" in sys.argv
    rng = random.Random(5)
    texts = rng.sample(read_lines(Path(BENCHMARKS["cweb-tune"]).with_suffix(".raw.txt")), 250)
    texts += rng.sample(read_lines(Path(BENCHMARKS["gmeg-wiki-dev"]).with_suffix(".raw.txt")), 150)
    easy = [json.loads(line) for line in Path("eval_sets/easy_mistakes.jsonl").read_text(encoding="utf-8").splitlines()]
    texts += [r["wrong"] for r in easy] + [r["right"] for r in easy]
    tagger = Tagger(MODEL, VERBS)
    finals = final_words(tagger, texts)
    edit_cases = [[t, [list(w) for w in tagger.words(t)], f] for t, f in zip(texts, finals)]
    # a change that starts on an attached token (tagger.py edits_between's space before a spaced word)
    edit_cases += [["The children's are here", [["The", 0, 3], ["children", 4, 12], ["'s", 12, 14], ["are", 15, 18], ["here", 19, 23]],
                    ["The", "children", "were", "here"]], ["I don't know", [["I", 0, 1], ["do", 2, 4], ["n't", 4, 7], ["know", 8, 12]], ["I", "do", "not", "know"]],
                   ["they's here", [["they", 0, 4], ["'s", 4, 6], ["here", 7, 11]], ["they", "'re", "here"]]]
    want_edits = [edits_between(t, [tuple(w) for w in ws], f) for t, ws, f in edit_cases]

    labels = [tagger.config.id2label[k] for k in sorted(tagger.config.id2label, key=int)]
    other = [l for l in labels if l not in ("$KEEP", "<PAD>")]
    verbs = [l for l in other if l.startswith("$TRANSFORM_VERB")]
    label_cases = []
    for _ in range(3_000):
        words = [("$START", None)] + [(w[0], k) for k, w in enumerate(tagger.words(rng.choice(texts)))]
        seq = [rng.choice(verbs if rng.random() < 0.3 else other) if rng.random() < 0.3 else "$KEEP" for _ in words]
        label_cases.append([[list(w) for w in words], seq])
    want_labels = [[t for t, _ in apply_labels([tuple(w) for w in ws], seq, tagger.transform)] for ws, seq in label_cases]

    with tempfile.TemporaryDirectory() as d:
        cases, got = Path(d) / "cases.json", Path(d) / "got.json"
        cases.write_text(json.dumps({"edits": edit_cases, "labels": label_cases}), encoding="utf-8")
        (Path(d) / "run.js").write_text(SCRIPT, encoding="utf-8")
        if rust:
            rust_engine.run("tagger", str(cases), str(Path(VERBS).resolve()), str(got))
        else:
            subprocess.run(["node", str(Path(d) / "run.js"), str(EXT.resolve()), str(cases), str(Path(VERBS).resolve()), str(got)], check=True)
        result = json.loads(got.read_text(encoding="utf-8"))
    bad_edits = [(c[0], w, g) for c, w, g in zip(edit_cases, want_edits, result["edits"]) if w != g]
    bad_labels = [(c[1], w, g) for c, w, g in zip(label_cases, want_labels, result["labels"]) if w != g]
    changed = sum(bool(w) for w in want_edits)
    print(f"edit mapping: {len(edit_cases) - len(bad_edits)} of {len(edit_cases)} identical ({changed} sentences with edits)")
    print(f"label application: {len(label_cases) - len(bad_labels)} of {len(label_cases)} identical")
    for case in (bad_edits + bad_labels)[:5]:
        print("  MISMATCH:", json.dumps(case, ensure_ascii=False)[:400])
    assert not bad_edits and not bad_labels
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
