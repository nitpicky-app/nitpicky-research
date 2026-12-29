"""The spelling layer's context gate (would context stop "merch" -> "march"?): a sure
fix is applied only if the browser model's error-detection probability at the word reaches the gate. Scored at several gates on the
GitHub typo test, the tuning sets, CoNLL, BEA dev, fiction, casual and the easy test, all from cached model outputs; detection
probabilities are cached per sentence in runs/spell-gate.detect.json.

uv run --extra models python -m nitpicky_eval.spell_gate
"""
import json
import tempfile
from pathlib import Path

from .__main__ import read_lines
from .baselines import BENCHMARKS
from .easy_merge import BASE, COMMA, EASY, WORD, merge
from .grammar import read_m2, score
from .sweep import m2_block
from .voice import only_added_commas

GATES = (0.0, 0.02, 0.05, 0.1)
CACHE = Path("runs/spell-gate.detect.json")


class Detector:
    def __init__(self):
        self.cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
        self.tagger = None

    def __call__(self, text, start, end):
        if text not in self.cache:
            if self.tagger is None:
                from nitpicky_model.tagger import Tagger
                self.tagger = Tagger("data/job-gector/out/debertabase-g8-best", "data/gector/verb-form-vocab.txt")
            self.cache[text] = self.tagger.detection(text)
        return max((p for s, e, p in self.cache[text] if s < end and start < e), default=0.0)

    def save(self):
        CACHE.write_text(json.dumps(self.cache), encoding="utf-8")


def main():
    import nitpicky_eval.easy_merge as em
    detect = Detector()
    plain = em.spelling_edits
    norm = lambda s: " ".join(s.split())
    beyond = lambda s, o: norm(o) != norm(s) and not only_added_commas(s.split(), o.split())

    def run(gate, fn):
        em.spelling_edits = lambda src, taken: plain(src, taken, detect, gate) if gate else plain(src, taken)
        try:
            return fn()
        finally:
            em.spelling_edits = plain

    from .github_typo import PROSE, tally
    rows = [json.loads(line) for line in PROSE.read_text(encoding="utf-8").splitlines()]
    texts = [r["wrong"] for r in rows] + [r["right"] for r in rows]
    c = json.loads(Path("runs/github-typo.taggers.json").read_text(encoding="utf-8"))
    for gate in GATES:
        outs = run(gate, lambda: [merge(t, b, e, True, True, x) for t, b, e, x in zip(texts, c["base"], c["easy"], c["comma"])])
        k = tally(rows, outs)
        a = k["ALL"]
        print(f"GitHub gate {gate:<5} fixed {a['fixed'] / a['n']:.1%}  wrong {a['wrong'] / a['n']:.1%}  false alarms {a['alarm'] / a['n']:.1%}  "
              f"spelling {k['spelling']['fixed']}/{k['spelling']['n']}", flush=True)
        detect.save()
    for bench in ("cweb-tune", "gmeg-wiki-dev", "conll14", "bea19-dev", "voice", "casual"):
        inputs = read_lines(Path(f"runs/{BASE}.{bench}.filtered.input.txt"))
        models = [read_lines(Path(f"runs/{m}.{bench}.filtered.txt")) for m in (BASE, EASY, COMMA)]
        line = f"{bench:<14}"
        for gate in GATES:
            outs = run(gate, lambda: [merge(s, b, e, True, True, x) for s, b, e, x in zip(inputs, *models)])
            if bench in ("voice", "casual"):
                line += f" | {gate}: {sum(beyond(s, o) for s, o in zip(inputs, outs)) / len(inputs):.1%}"
                continue
            ref = BENCHMARKS[bench]
            srcs, _ = read_m2(ref)
            with tempfile.NamedTemporaryFile("w", suffix=".m2", delete=False, encoding="utf-8", newline="\n") as f:
                f.write("\n\n".join(m2_block(s, r, h, {}) for s, r, h in zip(srcs, inputs, outs)) + "\n\n")
            line += f" | {gate}: {score(f.name, ref)['f0.5']:.4f}"
        print(line, flush=True)
        detect.save()
    easy_rows = [json.loads(line) for line in Path("eval_sets/easy_mistakes.jsonl").read_text(encoding="utf-8").splitlines()]
    texts = [r["wrong"] for r in easy_rows] + [r["right"] for r in easy_rows]
    c = json.loads(Path("runs/easy.taggers.json").read_text(encoding="utf-8"))
    for gate in GATES:
        outs = run(gate, lambda: [merge(t, b, e, True, True, x) for t, b, e, x in zip(texts, c["base"], c["easy"], c["comma"])])
        n = len(easy_rows)
        fixed = [norm(w) == norm(r["right"]) for w, r in zip(outs[:n], easy_rows)]
        print(f"easy gate {gate:<5} fixed {sum(fixed)}/{n}, spelling {sum(f for f, r in zip(fixed, easy_rows) if r['kind'].startswith('spelling'))}/16, "
              f"false alarms {sum(norm(x) != norm(r['right']) for x, r in zip(outs[n:], easy_rows))}", flush=True)
    detect.save()


if __name__ == "__main__":
    main()
